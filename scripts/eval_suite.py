"""Fair scientific evaluation & ablation benchmark suite for ``bin`` (PLAN.md §3.8, §6.2).

Compares ``B0 / B1 / B2 / M1`` (parameter-budget matched) across all 7 benchmark axes:
  1. ID EN & VI accuracy (L0-L1) + Vietnamese natural variation splits
  2. Compositional OOD, cross-lingual (``VI <-> EN``) & MLC zero-shot new-word accuracy
  3. Multi-hop (2-4 hop) reasoning on ``>= 1,000`` distractor facts + ``E[R]`` & ``retrieval_hops``
  4. State-tracking & binary parity (explicitly reporting ``delta_beta_scale``)
  5. Associative recall over ``50-200`` dialogue turns (``MIN_RECALL_TURNS=50``)
  6. Calibration & abstention (``ECE``, ``Brier``, ``AURC``, Split Conformal ``coverage`` & ``q_hat``)
  7. Rule-Abuse Litmus (fresh random untrained ``<= 0.15``) & Wake-Sleep continual learning
"""

from __future__ import annotations

import argparse
import contextlib
import json
import pathlib
import sys
import tempfile
import time
import warnings
from collections.abc import Iterator, Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
from rich.console import Console
from rich.markup import escape as rich_escape
from rich.panel import Panel
from rich.table import Table

_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from scripts._common import (  # noqa: E402
    DEFAULT_INCLUDE_WORLD_SNAPSHOTS,
    DEFAULT_NUM_WORKERS,
    SUPPORTED_ABLATIONS,
    LoadedCheckpoint,
    apply_mup_logit_scale,
    assert_all_finite_json,
    check_checkpoint_config_compat,
    ensure_repo_root,
    extract_mup_settings,
    extract_verifier_sizes,
    extract_verifier_temperature,
    is_der_pp_enabled,
    load_unified_checkpoint,
    open_memory_store,
    parse_ablation_flags,
    parse_variant_list,
    resolve_cli_config,
    temporary_memory_store,
)
from scripts._eval_data import _fork_rng_for  # noqa: E402
from scripts._eval_metrics import (  # noqa: E402
    LITMUS_MAX_ACC,
    build_eval_datasets,
    compute_constructive_parity_reference,
    eval_associative_recall,
    eval_calibration_and_abstention,
    eval_id_and_vi_natural,
    eval_multihop_reasoning,
    eval_ood_cross_lingual_mlc,
    eval_rule_abuse_litmus,
    eval_state_tracking_and_parity,
    eval_wake_sleep_continual,
    prepare_distractor_snapshot,
    snapshot_store_pair,
)
from src.config import load_model_config  # noqa: E402
from src.core.baselines import (  # noqa: E402
    VARIANT_NAMES,
    build_variant_model,
    format_budget_table,
    measure_variant_budgets,
)
from src.core.brain import BinBrain  # noqa: E402
from src.env.curriculum.g3_eval import VERIFIER_CATEGORIES  # noqa: E402
from src.env.curriculum_gen import VARIATION_TYPES  # noqa: E402
from src.experiment import atomic_write_text, configure_torch_runtime, get_git_revision  # noqa: E402
from src.memory.store import MemoryStore  # noqa: E402
from src.utils import require_strict_int  # noqa: E402

SCHEMA_VERSION: int = 1
DEFAULT_DISTRACTORS: int = 1000
_EVAL_CKPT_DIR_ORDER: tuple[str, ...] = ("best.pt", "stable.pt", "last.pt")


def parse_variants(raw: str | Sequence[str]) -> list[str]:
    """Parse and validate variant names via :func:`scripts._common.parse_variant_list`."""
    return parse_variant_list(raw, default=VARIANT_NAMES)


def _resolve_checkpoint_map(
    raw: Sequence[str] | str | None,
    variants: Sequence[str],
    *,
    prefer_ema: bool = True,
    allow_unsafe_pickle: bool = False,
) -> tuple[dict[str, str | None], dict[str, LoadedCheckpoint]]:
    """Parse ``--checkpoint`` and cache any bare checkpoint loaded for variant auto-binding."""
    mapping: dict[str, str | None] = {v: None for v in variants}
    preloaded: dict[str, LoadedCheckpoint] = {}
    if raw is None:
        return mapping, preloaded
    items = [raw] if isinstance(raw, str) else list(raw)
    entries = [s for item in items for seg in str(item).split(",") if (s := seg.strip())]
    if not entries:
        return mapping, preloaded

    if not any("=" in e for e in entries):
        if len(entries) > 1:
            raise ValueError(
                "Multiple unnamed --checkpoint paths given; use VARIANT=path (e.g. M1=best.pt,B0=b0.pt)."
            )
        single = entries[0]
        if len(variants) == 1:
            mapping[variants[0]] = single
            return mapping, preloaded
        ckpt = load_unified_checkpoint(
            single, prefer_ema=prefer_ema, map_location="cpu",
            dir_order=_EVAL_CKPT_DIR_ORDER, allow_unsafe_pickle=allow_unsafe_pickle,
        )
        inferred = str((ckpt.config_resolved or {}).get("variant_name", "")).strip().upper()
        if inferred in mapping:
            mapping[inferred] = single
            preloaded[inferred] = ckpt
            return mapping, preloaded
        raise ValueError(
            f"Single --checkpoint {single!r} passed with multiple --variants {list(variants)} "
            f"and checkpoint metadata variant {inferred!r} did not match any requested variant; "
            "use VARIANT=path (e.g. M1=<path>)."
        )

    for entry in entries:
        if "=" not in entry:
            raise ValueError(
                f"Cannot mix bare path {entry!r} with VARIANT=path entries in --checkpoint."
            )
        var_raw, path_raw = entry.split("=", 1)
        var_name, path_str = var_raw.strip().upper(), path_raw.strip()
        if var_name not in VARIANT_NAMES:
            raise ValueError(f"Unknown checkpoint variant {var_name!r}; expected {list(VARIANT_NAMES)}")
        if var_name not in mapping:
            raise ValueError(
                f"Checkpoint specified for variant {var_name!r}, which is not in --variants {list(variants)}."
            )
        if not path_str:
            raise ValueError(f"Empty checkpoint path for variant {var_name!r}")
        if mapping[var_name] is not None:
            raise ValueError(f"Duplicate --checkpoint entry for variant {var_name!r}")
        mapping[var_name] = path_str
    return mapping, preloaded


def parse_checkpoint_map(
    raw: Sequence[str] | str | None,
    variants: Sequence[str],
    *,
    prefer_ema: bool = True,
    allow_unsafe_pickle: bool = False,
) -> dict[str, str | None]:
    """Parse ``--checkpoint`` accepting either a single path or comma-separated ``VARIANT=path``."""
    mapping, _ = _resolve_checkpoint_map(
        raw, variants, prefer_ema=prefer_ema, allow_unsafe_pickle=allow_unsafe_pickle
    )
    return mapping


def _apply_preloaded_checkpoint(
    model: nn.Module,
    ckpt: LoadedCheckpoint,
    *,
    strict: bool = True,
    device: torch.device | str | None = None,
) -> LoadedCheckpoint:
    """Load an already-parsed :class:`LoadedCheckpoint` without re-reading disk."""
    ckpt_mup, ckpt_db = extract_mup_settings(ckpt)
    model.load_state_dict(ckpt.selected_state_dict, strict=strict)
    if isinstance(ckpt.ema_meta, dict) and isinstance((ema_u := ckpt.ema_meta.get("num_updates")), int) and not isinstance(ema_u, bool):
        model._ckpt_ema_num_updates = int(ema_u)  # type: ignore[attr-defined]
    if ckpt_mup is not None:
        apply_mup_logit_scale(model, use_mup=ckpt_mup, d_base=(128 if ckpt_db is None else ckpt_db))
    if device is not None:
        model.to(device)
    return ckpt


@contextlib.contextmanager
def _open_eval_base_store(
    *,
    db_dir: str | pathlib.Path | None,
    model_config: Any,
    paths_config: Any,
    preset_name: str,
    repo_root: pathlib.Path,
) -> Iterator[tuple[MemoryStore, bool]]:
    """Open either user-specified ``--db-dir`` or a clean temporary seeded store."""
    if db_dir is not None:
        with open_memory_store(
            db_dir=db_dir,
            model_config=model_config,
            paths_config=paths_config,
            preset_name=preset_name,
            auto_seed=True,
            repo_root=repo_root,
        ) as store:
            yield store, False
    else:
        with temporary_memory_store(
            model_config=model_config,
            paths_config=paths_config,
            preset_name=preset_name,
            load_seed=True,
            repo_root=repo_root,
            prefix="bin_eval_base_",
        ) as (store, _):
            yield store, True


def _pct(val: float) -> str:
    return f"{val * 100.0:5.1f}%"


def _opt_pct(val: float | None) -> str:
    return "  n/a" if val is None else _pct(float(val))


def _f3(val: float) -> str:
    return f"{val:.3f}"


def _badge(ok: bool) -> str:
    return "[green]PASS[/green]" if ok else "[yellow]FAIL[/yellow]"


def render_rich_report(report: Mapping[str, Any], console: Console | None = None) -> None:
    """Render concise ASCII-safe Rich tables for budgets and all 7 PLAN §6.2 metrics."""
    con = console or Console(safe_box=True)
    variants: list[str] = list(report["variants"])
    flags = report["effective_flags"]
    ab_str = rich_escape(", ".join(report["ablations"]) if report["ablations"] else "none")
    header = (
        f"preset={rich_escape(str(report['preset']))}  profile={rich_escape(str(report['profile']))}  "
        f"device={rich_escape(str(report['device']))}  seed={report['seed']}  "
        f"mode={'smoke' if report['smoke'] else 'full'}  variants={','.join(variants)}\n"
        f"ablations={ab_str}  beta_scale={flags['delta_beta_scale']:.2f}  "
        f"halting={rich_escape(str(flags['halting_mode']))}  rlvr={rich_escape(str(flags['rlvr_algorithm']))}  "
        f"ema={flags['ema_enabled']}  der_pp={flags['der_pp_enabled']}  "
        f"distractors={report['distractors']}  "
        f"zero_leak={report['dataset_summary'].get('zero_leakage_verified', False)}"
    )
    con.print(Panel(header, title="bin Evaluation & Ablation Suite (PLAN §6.2)", expand=False))

    # 0. Parameter Budget Table
    t_bud = Table(title="Parameter Budgets (Matched vs M1 <= 3%)")
    for col, just in (
        ("Var", "left"), ("d_model", "right"), ("d_ff", "right"), ("Params", "right"),
        ("Delta vs M1", "right"), ("% Diff", "right"), ("D/R/V", "center"), ("<=3%", "center"), ("Checkpoint", "left"),
    ):
        t_bud.add_column(col, justify=just)
    for v in variants:
        b = report["parameter_budgets"][v]
        drv = f"{'D' if b['use_delta_state'] else '-'}/{'R' if b['use_adaptive_recurrence'] else '-'}/{'V' if b['use_verifier_head'] else '-'}"
        ck = report["results"][v]["checkpoint_info"]
        raw_lbl = f"{pathlib.Path(ck['path']).name} ({ck['weights_source']})" if ck["loaded"] else "random/untrained"
        t_bud.add_row(
            v, str(b["d_model"]), str(b["d_ff_used"]), f"{b['params']:,d}",
            f"{b['delta']:+,d}", f"{b['rel_diff'] * 100.0:.2f}%", drv, _badge(bool(b["within_3pct"])),
            rich_escape(raw_lbl),
        )
    con.print(t_bud)

    # 1 & 2. ID EN/VI, VI Natural, OOD Compositional, Cross-Lingual, MLC
    t_acc = Table(title="[1-2] ID (L0-L1), VI Natural, OOD, Cross-Lingual & MLC (graph / text / slot_align)")
    for col, just in (
        ("Var", "left"), ("ID G/T", "right"), ("ID Slot", "right"), ("ID EN", "right"),
        ("ID VI", "right"), ("VI Nat", "right"), ("L0 OOV", "right"),
        ("OOD G/T", "right"), ("OOD Slot", "right"), ("XLing G/T", "right"), ("MLC G/T", "right"),
    ):
        t_acc.add_column(col, justify=just)

    def _gi(d: Mapping[str, Any]) -> str:
        return f"{_pct(d['graph_acc'])}/{_pct(d['intent_acc'])}"

    def _gt(d: Mapping[str, Any]) -> str:
        return f"{_pct(d['graph_acc'])}/{_pct(d['text_acc'])}"

    for v in variants:
        r1 = report["results"][v]["id_accuracy"]
        r2 = report["results"][v]["ood_and_mlc"]
        t_acc.add_row(
            v, _gt(r1["overall"]), _pct(r1["overall"]["slot_align_acc"]),
            _gt(r1["en"]), _gt(r1["vi"]), _gt(r1["vi_natural_split"]["overall"]),
            _pct(r1["l0_oov_detection"]["acc"]), _gt(r2["compositional_ood"]),
            _pct(r2["compositional_ood"]["slot_align_acc"]),
            _gt(r2["cross_lingual"]["overall"]), _gt(r2["mlc_zero_shot"]["overall"]),
        )
    con.print(t_acc)

    # 1b. VI Natural Variation Split Breakdown
    t_vi = Table(title="[1b] VI Natural Variation Split Breakdown (graph_acc / n)")
    t_vi.add_column("Var", justify="left")
    for vt in VARIATION_TYPES:
        t_vi.add_column(vt, justify="right")
    for v in variants:
        bv = report["results"][v]["id_accuracy"]["vi_natural_split"]["by_variation"]
        t_vi.add_row(v, *[f"{_pct(bv[vt]['graph_acc'])} ({bv[vt]['count']})" for vt in VARIATION_TYPES])
    con.print(t_vi)

    # 3. Multi-Hop (2-4 hops on >= 1,000 facts) + E[R] & retrieval_hops
    t_mh = Table(title="[3] Multi-Hop Reasoning (1-4 hops) + E[R], Model vs Oracle T1/T2 Recall")
    for col, just in (
        ("Var", "left"), ("Facts", "right"), ("1h G/I", "right"), ("2-4h G/I", "right"),
        ("E[R] 1h", "right"), ("E[R] 2h", "right"), ("E[R] 3h", "right"), ("E[R] 4h", "right"),
        ("RetHops 1h/3h", "right"), ("Mod T1/T2", "right"), ("Orc T1/T2", "right"),
    ):
        t_mh.add_column(col, justify=just)
    for v in variants:
        mh = report["results"][v]["multihop"]
        bh, m24 = mh["by_hop"], mh["multihop_2_to_4"]
        t_mh.add_row(
            v, str(mh["fact_count"]), _gi(bh["1_hop"]), _gi(m24),
            f"{bh['1_hop']['expected_r']:.2f}", f"{bh['2_hop']['expected_r']:.2f}",
            f"{bh['3_hop']['expected_r']:.2f}", f"{bh['4_hop']['expected_r']:.2f}",
            f"{mh['retrieval_hops_1hop']:.2f}/{mh['retrieval_hops_3hop']:.2f}",
            f"{_pct(m24['tier1_chain_recall'])}/{_pct(m24['tier2_chain_recall'])}",
            f"{_pct(m24['oracle_tier1_recall'])}/{_pct(m24['oracle_tier2_recall'])}",
        )
    con.print(t_mh)

    # 4 & 5. State-Tracking, Parity & Associative Recall
    t_sr = Table(title="[4-5] State-Tracking, Parity (delta_beta_scale) & Associative Recall (50-200 turns)")
    for col, just in (
        ("Var", "left"), ("beta", "right"), ("NegEig", "center"), ("WorldST G/I", "right"),
        ("ParConst", "right"), ("ParOwn", "right"), ("Turns", "center"),
        ("Recall All G/I", "right"), ("Anchor", "right"), ("Overwr", "right"), ("|S_t|", "right"),
    ):
        t_sr.add_column(col, justify=just)
    for v in variants:
        st = report["results"][v]["state_tracking_parity"]
        ar = report["results"][v]["associative_recall"]
        par = st["parity"]
        neg_lbl = "n/a" if not st["uses_delta_state"] else ("yes" if st["delta_spectral"]["excited_has_negative_eigenvalue"] else "no")
        t_sr.add_row(
            v, f"{st['delta_beta_scale']:.2f}", neg_lbl, _gi(st["world_state_tracking"]),
            _opt_pct(par["constructive_parity_acc"]), _opt_pct(par["model_delta_probe_eval_acc"]),
            ",".join(str(x) for x in ar["turn_counts"]), _gi(ar["overall"]),
            _pct(ar["anchor"]["intent_acc"]), _pct(ar["overwritten"]["intent_acc"]),
            f"{ar['final_delta_state_norm']:.2f}",
        )
    con.print(t_sr)

    # 6. Calibration & Abstention
    t_cal = Table(title="[6] Calibration & Split Conformal Abstention (Raw->Scaled ECE, Brier, AURC, q_hat, T)")
    for col, just in (
        ("Var", "left"), ("Source", "left"), ("Raw->ECE", "right"), ("Brier", "right"),
        ("AURC", "right"), ("q_hat", "right"), ("Cov", "right"), ("Abs", "right"),
        ("T(k,c,g)", "center"), ("UnkAbs", "right"), ("CurrCov", "right"),
    ):
        t_cal.add_column(col, justify=just)
    for v in variants:
        cal = report["results"][v]["calibration_abstention"]
        csc = cal["curriculum_split_conformal"]
        src = "verifier" if cal["has_verifier_head"] else "softmax*"
        ts = cal.get("temperatures") or (1.0, 1.0, 1.0)
        t_lbl = f"{ts[0]:.2f},{ts[1]:.2f},{ts[2]:.2f}" if cal["has_verifier_head"] else "n/a"
        t_cal.add_row(
            v, src, f"{_f3(cal['raw_ece'])}->{_f3(cal['ece'])}", _f3(cal["brier"]),
            _f3(cal["aurc"]), _f3(cal["q_hat"]), _pct(cal["coverage"]), _pct(cal["abstain_rate"]),
            t_lbl, _pct(csc["unknown_abstain_rate"]), _pct(csc["coverage"]),
        )
    con.print(t_cal)

    t_vcat = Table(title="[6b] Verifier Accuracy (known / cons / grnd) by Category")
    t_vcat.add_column("Var", justify="left")
    for cat in VERIFIER_CATEGORIES:
        t_vcat.add_column(cat, justify="right")
    for v in variants:
        vc = report["results"][v]["calibration_abstention"]["verifier_by_category"]
        t_vcat.add_row(
            v,
            *[f"{vc[c]['known_acc']:.2f}/{vc[c]['consistent_acc']:.2f}/{vc[c]['grounded_acc']:.2f}" for c in VERIFIER_CATEGORIES],
        )
    con.print(t_vcat)

    # 7. Rule-Abuse Litmus & Wake-Sleep Continual
    t_m7 = Table(title=f"[7] Rule-Abuse Litmus (<= {LITMUS_MAX_ACC:.2f}) & Wake-Sleep Continual Learning")
    for col, just in (
        ("Var", "left"), ("LitMax", "right"), ("Litmus", "center"), ("OldBefore", "right"),
        ("OldAfter", "right"), ("Drop", "right"), ("RegGate", "center"), ("Rollbk", "center"),
        ("NewDelta", "right"), ("LossDelta", "right"), ("DER/EMA/RLVR", "center"),
    ):
        t_m7.add_column(col, justify=just)
    for v in variants:
        lit = report["results"][v]["rule_abuse_litmus"]
        ws = report["results"][v]["wake_sleep_continual"]
        tag = f"{'Y' if ws['der_pp_enabled'] else 'N'}/{'Y' if ws['used_ema'] else 'N'}/{rich_escape(str(ws['rlvr_algorithm']))}"
        t_m7.add_row(
            v, _f3(lit["max_acc"]), _badge(bool(lit["passed"])),
            _pct(ws["old_acc_before"]), _pct(ws["old_acc_after"]), f"{ws['old_acc_drop']:+.3f}",
            _badge(bool(ws["regression_passed"])), "yes" if ws["rolled_back"] else "no",
            f"{ws['new_acc_delta']:+.3f}", f"{ws['new_loss_delta']:+.3f}", tag,
        )
    con.print(t_m7)
    con.print(
        f"Elapsed: {report['elapsed_sec']:.2f}s  "
        "(*softmax fallback used when variant has no VerifierHead; n/a = no GatedDeltaMemory)"
    )


def run_eval_suite(
    *,
    variants: Sequence[str] = VARIANT_NAMES,
    preset: str | None = None,
    profile: str | None = None,
    device: str = "auto",
    seed: int | None = None,
    checkpoints: Sequence[str] | str | None = None,
    ablations: Sequence[str] | str | None = None,
    distractors: int = DEFAULT_DISTRACTORS,
    db_dir: str | pathlib.Path | None = None,
    smoke: bool = False,
    allow_unsafe_pickle: bool = False,
    ver_n: int | None = None,
    ver_cal_n: int | None = None,
    repo_root: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Execute the full 7-metric evaluation suite and return a finite JSON-safe dict."""
    t_start = time.perf_counter()
    root = ensure_repo_root(repo_root)
    var_list = parse_variant_list(variants, default=VARIANT_NAMES)
    dist_n = require_strict_int(distractors, "distractors", minimum=0)
    ab_tokens = parse_ablation_flags(ablations)

    default_mc = load_model_config(root)
    resolved_preset = default_mc.active.preset if preset is None else str(preset).strip()

    # Resolve reference config once (also reused for var_list[0]).
    base_res = resolve_cli_config(
        preset=resolved_preset,
        variant=var_list[0],
        profile=profile,
        device=device,
        seed=seed,
        ablations=ab_tokens,
        repo_root=root,
    )
    eff_ref = base_res.effective
    eff_seed = int(eff_ref.runtime.seed)
    paths_cfg = base_res.paths
    model_cfg = base_res.model_config
    ref_prefer_ema = bool(eff_ref.training.ema.enabled and eff_ref.training.ema.eval_use_ema)
    ckpt_map, preloaded_ckpts = _resolve_checkpoint_map(
        checkpoints, var_list, prefer_ema=ref_prefer_ema, allow_unsafe_pickle=allow_unsafe_pickle
    )
    extra_ver_pairs: list[tuple[int, int]] = []
    for vn_k, cp_v in ckpt_map.items():
        if cp_v is None:
            continue
        if vn_k not in preloaded_ckpts:
            preloaded_ckpts[vn_k] = load_unified_checkpoint(
                cp_v, prefer_ema=ref_prefer_ema, map_location="cpu",
                dir_order=_EVAL_CKPT_DIR_ORDER, allow_unsafe_pickle=allow_unsafe_pickle,
            )
        if (vs := extract_verifier_sizes(preloaded_ckpts[vn_k])) is not None:
            extra_ver_pairs.append(vs)

    configure_torch_runtime(eff_ref)
    torch_dev = torch.device(eff_ref.device)

    budgets_all = measure_variant_budgets(
        presets=(eff_ref.preset_name,),
        variants=var_list,
        cfg=model_cfg,
        profile=eff_ref.profile_name,
        match_param_budget=True,
        strict_budget=False,
    )
    budget_md = format_budget_table(budgets_all, presets=(eff_ref.preset_name,), variants=var_list)
    budgets_preset = budgets_all[eff_ref.preset_name]

    # Variant-independent Delta-rule parity theory & standalone toy probe computed once.
    parity_theory_ref = compute_constructive_parity_reference(
        eff_ref.memory.delta_beta_scale, seed=eff_seed, smoke=bool(smoke)
    )

    tmp_root = pathlib.Path(paths_cfg.cache["tmp"])
    tmp_root.mkdir(parents=True, exist_ok=True)

    results: dict[str, dict[str, Any]] = {}
    with (
        _open_eval_base_store(
            db_dir=db_dir,
            model_config=model_cfg,
            paths_config=paths_cfg,
            preset_name=eff_ref.preset_name,
            repo_root=root,
        ) as (base_store, used_temp_db),
        tempfile.TemporaryDirectory(prefix="bin_eval_tpl_", dir=tmp_root) as tpl_dir,
    ):
        tpl_path = pathlib.Path(tpl_dir)
        base_snap, user_snap = snapshot_store_pair(base_store, tpl_path, stem="eval_source")
        ds = build_eval_datasets(
            base_store, eff_ref, model_config=model_cfg, seed=eff_seed, smoke=bool(smoke),
            ver_n=ver_n, ver_cal_n=ver_cal_n, extra_ver_pairs=extra_ver_pairs,
        )
        tpl_base_db, base_fact_count = prepare_distractor_snapshot(
            model_config=model_cfg,
            paths_config=paths_cfg,
            preset_name=eff_ref.preset_name,
            distractors=dist_n,
            seed=eff_seed,
            work_dir=tpl_path,
            repo_root=root,
            source_base_db=base_snap,
            source_user_db=user_snap,
        )

        for v_idx, var_name in enumerate(var_list):
            vt0 = time.perf_counter()
            vres = (
                base_res
                if v_idx == 0
                else resolve_cli_config(
                    preset=eff_ref.preset_name,
                    variant=var_name,
                    profile=eff_ref.profile_name,
                    device=device,
                    seed=eff_seed,
                    ablations=ab_tokens,
                    repo_root=root,
                )
            )
            veff = vres.effective
            with _fork_rng_for(torch_dev):
                torch.manual_seed(eff_seed + v_idx * 101)
                model = build_variant_model(
                    veff,
                    match_param_budget=True,
                    strict_budget=False,
                    beta_scale_override=veff.memory.delta_beta_scale,
                )

            ckpt_path = ckpt_map.get(var_name)
            prefer_ema = bool(veff.training.ema.enabled and veff.training.ema.eval_use_ema)
            ckpt_q_hat: float | None = None
            ckpt_intent_q_hat: float | None = None
            ckpt_ver_temp: tuple[float, float, float] | None = None
            if ckpt_path is not None:
                cached_ckpt = preloaded_ckpts.get(var_name)
                if cached_ckpt is not None and prefer_ema == ref_prefer_ema:
                    model_errs, train_errs = check_checkpoint_config_compat(cached_ckpt.config_resolved, veff, context=f"Eval ({var_name})")
                    if model_errs:
                        raise ValueError(model_errs[0])
                    loaded = _apply_preloaded_checkpoint(model, cached_ckpt, strict=True, device=torch_dev)
                else:
                    raw_ckpt = load_unified_checkpoint(
                        ckpt_path, prefer_ema=prefer_ema, map_location="cpu",
                        dir_order=_EVAL_CKPT_DIR_ORDER, allow_unsafe_pickle=allow_unsafe_pickle,
                    )
                    model_errs, train_errs = check_checkpoint_config_compat(raw_ckpt.config_resolved, veff, context=f"Eval ({var_name})")
                    if model_errs:
                        raise ValueError(model_errs[0])
                    loaded = _apply_preloaded_checkpoint(model, raw_ckpt, strict=True, device=torch_dev)
                for msg in train_errs:
                    warnings.warn(msg, UserWarning, stacklevel=2)
                ckpt_q_hat = loaded.conformal_q_hat
                ckpt_intent_q_hat = loaded.intent_q_hat
                ckpt_ver_temp = extract_verifier_temperature(loaded)
                ckpt_mup, ckpt_db = extract_mup_settings(loaded)
                ckpt_info: dict[str, Any] = {
                    "loaded": True,
                    "path": str(loaded.path),
                    "weights_source": str(loaded.weights_source),
                    "step": int(loaded.step),
                    "stage": str(loaded.stage),
                    "conformal_q_hat": ckpt_q_hat,
                    "intent_q_hat": ckpt_intent_q_hat,
                    "verifier_temperature": (None if ckpt_ver_temp is None else list(ckpt_ver_temp)),
                    "use_mup": ckpt_mup,
                    "d_base": ckpt_db,
                    "ablation_warnings": list(train_errs),
                }
            else:
                model.to(torch_dev)
                ckpt_info = {
                    "loaded": False,
                    "path": None,
                    "weights_source": "random_init",
                    "step": 0,
                    "stage": "untrained",
                    "conformal_q_hat": None,
                    "intent_q_hat": None,
                    "verifier_temperature": None,
                    "use_mup": None,
                    "d_base": None,
                }
            model.eval()
            brain = BinBrain(
                model,
                store=base_store,
                device=torch_dev,
                conformal_q_hat=ckpt_q_hat,
                verifier_temperature=ckpt_ver_temp,
            )

            m1_id = eval_id_and_vi_natural(brain, ds)
            m2_ood = eval_ood_cross_lingual_mlc(
                brain,
                ds,
                model_config=vres.model_config,
                paths_config=paths_cfg,
                preset_name=veff.preset_name,
                repo_root=root,
                source_base_db=base_snap,
                source_user_db=user_snap,
            )
            m3_mh = eval_multihop_reasoning(
                brain,
                ds,
                template_base_db=tpl_base_db,
                template_user_db=user_snap,
                base_fact_count=base_fact_count,
                distractor_count=dist_n,
                model_config=vres.model_config,
                paths_config=paths_cfg,
                preset_name=veff.preset_name,
                repo_root=root,
            )
            m4_st = eval_state_tracking_and_parity(
                brain, ds, seed=eff_seed, smoke=bool(smoke), parity_ref=parity_theory_ref
            )
            m5_ar = eval_associative_recall(brain, ds)
            m6_cal = eval_calibration_and_abstention(
                brain,
                ds,
                checkpoint_q_hat=ckpt_q_hat,
                checkpoint_intent_q_hat=ckpt_intent_q_hat,
                checkpoint_verifier_temperature=ckpt_ver_temp,
                source_base_db=base_snap,
                source_user_db=user_snap,
                model_config=vres.model_config,
                paths_config=paths_cfg,
                repo_root=root,
            )
            m7_lit = eval_rule_abuse_litmus(veff, base_store, ds, device=torch_dev, seed=eff_seed)
            m7_ws = eval_wake_sleep_continual(
                model,
                veff,
                vres.model_config,
                paths_cfg,
                ds,
                device=torch_dev,
                seed=eff_seed,
                smoke=bool(smoke),
                repo_root=root,
                source_base_db=base_snap,
                source_user_db=user_snap,
            )

            results[var_name] = {
                "variant": var_name,
                "checkpoint": ckpt_info["path"],
                "checkpoint_info": ckpt_info,
                "config_flags": {
                    "use_delta_state": bool(model.use_delta_state),
                    "use_adaptive_recurrence": bool(model.use_adaptive_recurrence),
                    "use_verifier_head": bool(model.use_verifier_head),
                    "use_active_retrieval": bool(model.use_active_retrieval),
                    "delta_beta_scale": float(veff.memory.delta_beta_scale),
                    "halting_mode": str(veff.reasoning.halting.mode),
                    "rlvr_algorithm": str(veff.training.rlvr_algorithm),
                    "ema_enabled": bool(veff.training.ema.enabled),
                    "der_pp_enabled": is_der_pp_enabled(veff),
                    "num_workers": int(veff.hardware.num_workers),
                },
                "id_accuracy": m1_id,
                "ood_and_mlc": m2_ood,
                "multihop": m3_mh,
                "state_tracking_parity": m4_st,
                "associative_recall": m5_ar,
                "calibration_abstention": m6_cal,
                "rule_abuse_litmus": m7_lit,
                "wake_sleep_continual": m7_ws,
                "elapsed_sec": float(time.perf_counter() - vt0),
            }

    ds_summary = ds.summary()
    summary_gates = {
        "all_budgets_within_3pct": all(bool(budgets_preset[v]["within_3pct"]) for v in var_list),
        "all_rule_abuse_litmus_passed": all(bool(results[v]["rule_abuse_litmus"]["passed"]) for v in var_list),
        "all_multihop_1000_facts": all(bool(results[v]["multihop"]["meets_1000_fact_contract"]) for v in var_list),
        "all_recall_min_50_turns": all(bool(results[v]["associative_recall"]["meets_min_turns_contract"]) for v in var_list),
        "all_delta_states_finite": all(
            bool(results[v]["state_tracking_parity"]["world_state_tracking"]["delta_state_finite"])
            and bool(results[v]["associative_recall"]["delta_state_finite"])
            for v in var_list
        ),
        "all_wake_sleep_regression_passed": all(
            bool(results[v]["wake_sleep_continual"]["regression_passed"]) for v in var_list
        ),
        "zero_split_leakage": bool(ds_summary["zero_leakage_verified"]),
    }

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_name": str(model_cfg.model_name),
        "git_rev": get_git_revision(root),
        "preset": str(eff_ref.preset_name),
        "profile": str(eff_ref.profile_name),
        "device": str(eff_ref.device),
        "seed": int(eff_seed),
        "smoke": bool(smoke),
        "distractors": int(dist_n),
        "used_temp_db": bool(used_temp_db),
        "db_dir": None if db_dir is None else str(pathlib.Path(db_dir).expanduser().resolve()),
        "variants": var_list,
        "ablations": ab_tokens,
        "ablations_applied": dict(base_res.ablations_applied),
        "effective_flags": {
            "delta_beta_scale": float(eff_ref.memory.delta_beta_scale),
            "halting_mode": str(eff_ref.reasoning.halting.mode),
            "rlvr_algorithm": str(eff_ref.training.rlvr_algorithm),
            "ema_enabled": bool(eff_ref.training.ema.enabled),
            "ema_eval_use_ema": bool(eff_ref.training.ema.eval_use_ema),
            "der_pp_enabled": is_der_pp_enabled(eff_ref),
            "der_pp_logit_mse_weight": float(eff_ref.memory.der_pp.logit_mse_weight),
            "der_pp_label_ce_weight": float(eff_ref.memory.der_pp.label_ce_weight),
            "conformal_alpha": float(eff_ref.training.conformal_alpha),
            "regression_max_drop": float(eff_ref.memory.regression_max_drop),
            "num_workers": int(DEFAULT_NUM_WORKERS),
            "include_world_snapshots": bool(DEFAULT_INCLUDE_WORLD_SNAPSHOTS),
        },
        "checkpoints": {v: results[v]["checkpoint"] for v in var_list},
        "parameter_budgets": budgets_preset,
        "budget_table_markdown": budget_md,
        "parity_theory_reference": parity_theory_ref,
        "dataset_summary": ds_summary,
        "results": results,
        "summary_gates": summary_gates,
        "elapsed_sec": float(time.perf_counter() - t_start),
    }
    assert_all_finite_json(report)
    return report


def build_parser() -> argparse.ArgumentParser:
    """Build CLI argument parser for ``scripts/eval_suite.py``."""
    parser = argparse.ArgumentParser(
        description="Evaluate & compare bin variants (B0/B1/B2/M1) across all 7 PLAN.md §6.2 metrics."
    )
    parser.add_argument(
        "--variants",
        default=",".join(VARIANT_NAMES),
        help="Comma-separated variants to evaluate (default: B0,B1,B2,M1).",
    )
    parser.add_argument(
        "--preset",
        default=None,
        help="Model preset override (default: active preset from configs/model.yaml).",
    )
    parser.add_argument(
        "--profile",
        default=None,
        help="Hardware profile override (e.g. cpu-debug, rtx3050-6gb).",
    )
    parser.add_argument(
        "--device",
        default="auto",
        help="Execution device: auto, cpu, cuda, or cuda:<index> (default: auto).",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=None,
        help="Deterministic seed override (default: runtime.seed from config).",
    )
    parser.add_argument(
        "--checkpoint",
        action="append",
        default=None,
        help="Optional checkpoint: single path OR comma-separated VARIANT=path entries (repeatable).",
    )
    parser.add_argument(
        "--ablation",
        action="append",
        default=None,
        help=f"Optional ablation flag (repeatable or comma-separated): {', '.join(SUPPORTED_ABLATIONS)}.",
    )
    parser.add_argument(
        "--distractors",
        type=int,
        default=DEFAULT_DISTRACTORS,
        help=f"Distractor facts injected into multi-hop MemoryStore (default: {DEFAULT_DISTRACTORS}).",
    )
    parser.add_argument(
        "--db-dir",
        default=None,
        help="Optional DB directory (read-only snapshot cloned per metric; default creates temp DB).",
    )
    parser.add_argument(
        "--json-out",
        default=None,
        help="Optional path to atomically write structured JSON evaluation report.",
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Use fast small sample counts while still executing every metric section.",
    )
    parser.add_argument(
        "--strict-gates",
        action="store_true",
        help="Exit non-zero (1) if parameter budget (<=3%%) or Rule-Abuse Litmus (<=0.15) fails.",
    )
    parser.add_argument(
        "--ver-n",
        type=int,
        default=None,
        help="Optional G3 verifier train examples per class to exclude from eval splits.",
    )
    parser.add_argument(
        "--ver-cal-n",
        type=int,
        default=None,
        help="Optional G3 verifier calibration examples per class to exclude from eval splits.",
    )
    parser.add_argument(
        "--allow-unsafe-pickle",
        action="store_true",
        help="Allow weights_only=False when loading trusted legacy .pt checkpoints.",
    )
    return parser


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint returning ``0`` on success (or ``1`` if ``--strict-gates`` fails)."""
    args = build_parser().parse_args(argv)
    report = run_eval_suite(
        variants=args.variants,
        preset=args.preset,
        profile=args.profile,
        device=args.device,
        seed=args.seed,
        checkpoints=args.checkpoint,
        ablations=args.ablation,
        distractors=args.distractors,
        db_dir=args.db_dir,
        smoke=bool(args.smoke),
        ver_n=args.ver_n,
        ver_cal_n=args.ver_cal_n,
        allow_unsafe_pickle=bool(args.allow_unsafe_pickle),
    )
    render_rich_report(report)
    if args.json_out:
        out_path = pathlib.Path(args.json_out).expanduser().resolve()
        payload = json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
        atomic_write_text(out_path, payload)
        Console(safe_box=True).print(f"Wrote JSON report atomically to {rich_escape(str(out_path))}")
    if args.strict_gates:
        sg = report["summary_gates"]
        if not (sg["all_budgets_within_3pct"] and sg["all_rule_abuse_litmus_passed"]):
            return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
