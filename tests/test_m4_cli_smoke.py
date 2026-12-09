"""End-to-end M4 CLI smoke & hardening regression tests (``bin-nano``, CPU-safe, ``tmp_path``).

Covers ``scripts/train_curriculum.py``, ``scripts/eval_suite.py``,
``scripts/benchmark_vram.py``, ``scripts/chat.py``, ``scripts/export_bundle.py``,
and ``scripts/_common.py`` without writing to repository ``data/``, ``runs/``, or ``exports/``.
"""

from __future__ import annotations

import dataclasses
import io
import json
import pathlib
import stat
import subprocess
import sys
import zipfile
from typing import Any

import pytest
import torch
import torch.nn.functional as F
import yaml
from rich.console import Console

from scripts import (
    _eval_data,
    _eval_metrics,
    _train_helpers,
    benchmark_vram,
    chat,
    eval_suite,
    export_bundle,
    train_curriculum,
)
from scripts._common import (
    SurfaceBatchCollator,
    apply_checkpoint_to_model,
    assert_all_finite_json,
    encode_target_graph_sequence,
    extract_mup_settings,
    extract_verifier_temperature,
    is_finite_float,
    load_unified_checkpoint,
    make_curriculum_generator,
    resolve_cli_config,
    save_unified_checkpoint,
)
from src.config import load_model_config
from src.core import (
    BinBrain,
    VerifierHead,
    WorkingMemoryBuffer,
    build_variant_model,
    count_parameters,
)
from src.core.coda import CodaOutput
from src.env.curriculum.g3_eval import (
    MIN_RECALL_TURNS,
    VERIFIER_CATEGORIES,
    generate_associative_recall_episode,
    generate_verifier_dataset,
)
from src.env.curriculum_gen import CROSS_LINGUAL_DIRECTIONS, VARIATION_TYPES
from src.env.interface import Observation
from src.learning import (
    apply_temperature_scaling,
    compute_ece,
    fit_temperature_scaler,
    slot_alignment_loss,
)
from src.learning.losses import _coda_pointer_nll_loss, compute_staged_loss
from src.memory.store import MemoryStore
from src.representation.graph import BinGraph, Domain, GraphNode, Intent, Lang, NodeKind
from tests.conftest import REPO_ROOT, SEED_DIR

_M4_SCRIPTS: tuple[str, ...] = (
    "scripts/train_curriculum.py", "scripts/eval_suite.py", "scripts/benchmark_vram.py",
    "scripts/chat.py", "scripts/export_bundle.py",
)

_NULL_B0_PARITY_FIELDS: tuple[str, ...] = (
    "constructive_by_length", "constructive_parity_acc", "learned_probe_seq_len", "learned_probe_steps",
    "learned_probe_train_acc", "learned_probe_eval_acc", "model_delta_beta_scale",
    "model_delta_probe_seq_len", "model_delta_probe_steps", "model_delta_probe_train_acc", "model_delta_probe_eval_acc",
)


_UNSAFE_PICKLE_FIRED: list[str] = []


def _record_unsafe_pickle(marker: str) -> dict[str, Any]:
    _UNSAFE_PICKLE_FIRED.append(marker)
    return {"marker": marker}


class _UnsafePicklePayload:
    """Custom pickle payload with ``__reduce__`` sentinel verifying zero execution under ``weights_only=True``."""

    def __init__(self, marker: str = "unsafe") -> None:
        self.marker = marker

    def __reduce__(self) -> tuple[Any, tuple[str]]:
        return (_record_unsafe_pickle, (self.marker,))


def _single_run_dir(runs_dir: pathlib.Path) -> pathlib.Path:
    dirs = sorted(p for p in runs_dir.iterdir() if p.is_dir())
    assert len(dirs) == 1, f"Expected exactly 1 run dir under {runs_dir}, found {[d.name for d in dirs]}"
    return dirs[0]


def _make_console() -> tuple[Console, io.StringIO]:
    buf = io.StringIO()
    return Console(file=buf, force_terminal=False, no_color=True, highlight=False, width=160), buf


def _mup_scales(model: torch.nn.Module) -> list[float]:
    return [float(m.mup_logit_scale) for m in model.modules() if hasattr(m, "mup_logit_scale")]


def _make_pack_db(path: pathlib.Path) -> pathlib.Path:
    cfg = load_model_config(REPO_ROOT, use_local_override=False)
    path.parent.mkdir(parents=True, exist_ok=True)
    with MemoryStore(path, path.parent / "_pack_u.db", model_config=cfg, preset_name="bin-nano") as st:
        st.upsert_concept("CONCEPT:otter", "ENTITY", gloss_en="otter", gloss_vi="rái cá")
        st.add_semantic_fact("CONCEPT:otter", "IS_A", "CONCEPT:animal", fact_kind="DEFINITIONAL")
    return path


def _make_import_json(path: pathlib.Path) -> pathlib.Path:
    payload = {
        "concepts": [{"concept_id": "CONCEPT:koala", "onto_type": "ENTITY", "parent_id": "CONCEPT:animal", "gloss_en": "koala", "gloss_vi": "gấu túi"}],
        "semantic_facts": [{"src_id": "CONCEPT:koala", "rel_type": "IS_A", "dst_id": "CONCEPT:animal", "fact_kind": "DEFINITIONAL"}],
    }
    path.write_text(json.dumps(payload, ensure_ascii=False), encoding="utf-8")
    return path


def _seed_induction_candidates(store: MemoryStore) -> tuple[int, int]:
    pat = [{"kind": "ROLE", "role": "THEME", "optional": False}, {"kind": "LITERAL", "text": "near", "optional": False}, {"kind": "ROLE", "role": "LOCATION", "optional": False}]
    ft = {"intent": "ASSERT", "predicate": "CONCEPT:at_near"}
    c1 = store.add_induction_candidate("EN", "ASSERT", pat, frame_template=ft, match_count=4, mdl_gain=2.5, roundtrip_acc=1.0, roundtrip_samples=20)
    c2 = store.add_induction_candidate("VI", "ASSERT", pat, frame_template=ft, match_count=3, mdl_gain=1.2, roundtrip_acc=0.8, roundtrip_samples=10)
    return int(c1), int(c2)


def _export_init_bundle(
    tmp_path: pathlib.Path, tag: str, *, preset: str = "bin-nano", variant: str = "M1",
    seed_db: bool = True, extra_concept: tuple[str, str, str] | None = None,
) -> pathlib.Path:
    src = tmp_path / f"pkg_src_{tag}"
    cfg = load_model_config(REPO_ROOT, use_local_override=False)
    with MemoryStore(src / "base_knowledge.db", src / "user_memory.db", model_config=cfg, preset_name=preset) as st:
        if seed_db:
            st.load_seed_dir(SEED_DIR)
        if extra_concept is not None:
            st.upsert_concept(extra_concept[0], "ENTITY", gloss_en=extra_concept[1], gloss_vi=extra_concept[2])
    out = tmp_path / f"{tag}.binpkg"
    export_bundle.export_bundle(output=out, db_dir=src, init_weights=True, preset=preset, variant=variant)
    return out


# 1. Subprocess --help across M4 CLI scripts


@pytest.mark.parametrize("rel_script", _M4_SCRIPTS)
def test_m4_scripts_subprocess_help(rel_script: str) -> None:
    """Every M4 CLI script exits 0 on ``--help`` when invoked as a standalone subprocess."""
    proc = subprocess.run(
        [sys.executable, str(REPO_ROOT / rel_script), "--help"],
        cwd=str(REPO_ROOT),
        capture_output=True,
        text=True,
        timeout=60,
    )
    assert proc.returncode == 0, f"{rel_script} --help failed:\n{proc.stderr}"
    assert "usage:" in proc.stdout.lower()


# 2. scripts/train_curriculum.py & scripts/_common.py


def test_train_curriculum_dry_run_smoke_mup_and_resume(tmp_path: pathlib.Path) -> None:
    """Verify --dry-run, G0 no best.pt, G0->G4 q_hats, B0 q_hat=None, muP .binpkg restore & strict --resume."""
    dry_runs = tmp_path / "dry_runs"
    rc_dry = train_curriculum.main([
        "--preset", "bin-nano", "--variant", "M1", "--device", "cpu",
        "--stages", "G0,G1,G2,G3,G4", "--runs-dir", str(dry_runs), "--dry-run", "--smoke",
    ])
    assert rc_dry == 0 and not dry_runs.exists()

    # G0 alone MUST NOT write best.pt or poison best_score.
    runs_g0 = tmp_path / "runs_g0"
    assert train_curriculum.main([
        "--preset", "bin-nano", "--variant", "M1", "--device", "cpu", "--seed", "13",
        "--stages", "G0", "--steps", "G0:1", "--smoke", "--runs-dir", str(runs_g0),
    ]) == 0
    g0_dir = _single_run_dir(runs_g0)
    assert not (g0_dir / "best.pt").exists() and not (g0_dir / "best_G0.pt").exists()
    assert (g0_dir / "last.pt").is_file() and (g0_dir / "stable.pt").is_file()
    assert load_unified_checkpoint(g0_dir / "last.pt", allow_unsafe_pickle=False).best_score is None

    # Full sequential G0->G4 smoke with explicit --ver-n / --ver-cal-n and per-stage best_G*.pt.
    runs_main = tmp_path / "runs_main"
    db_main = tmp_path / "db_main"
    rc_smoke = train_curriculum.main([
        "--preset", "bin-nano", "--variant", "M1", "--device", "cpu", "--seed", "42",
        "--stages", "G0,G1,G2,G3,G4", "--steps", "1", "--ver-n", "3", "--ver-cal-n", "6", "--smoke",
        "--runs-dir", str(runs_main), "--db-dir", str(db_main), "--seed-dir", str(SEED_DIR),
        "--tag", "m4smoke",
    ])
    assert rc_smoke == 0
    run_dir = _single_run_dir(runs_main)
    for fname in ("config_resolved.yaml", "git_rev.txt", "metrics.jsonl", "best.pt", "best_G1.pt", "best_G2.pt", "best_G3.pt", "last.pt", "stable.pt"):
        assert (run_dir / fname).is_file(), f"Missing expected run artifact {fname}"
    assert not (run_dir / "best_G0.pt").exists()

    cfg_yaml = yaml.safe_load((run_dir / "config_resolved.yaml").read_text(encoding="utf-8"))
    assert cfg_yaml["preset_name"] == "bin-nano" and cfg_yaml["variant_name"] == "M1"
    assert cfg_yaml["hardware"]["num_workers"] == 0
    assert (run_dir / "git_rev.txt").read_text(encoding="utf-8").strip()

    events = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    stage_ends = {e["stage"]: e for e in events if e.get("event") == "stage_end"}
    assert list(stage_ends.keys()) == ["G0", "G1", "G2", "G3", "G4"]
    for st_name, summary in stage_ends.items():
        assert is_finite_float(summary["mean_loss"]) and is_finite_float(summary["final_loss"]), st_name
        assert is_finite_float(summary["weight_norm_f"]), st_name
    assert stage_ends["G2"]["steps"] == 1 and stage_ends["G3"]["steps"] == 1
    assert (run_dir / "best_G4.pt").is_file() == (not bool(stage_ends["G4"]["rolled_back"]))
    for sg in ("G1", "G2", "G3", "G4"):
        assert stage_ends[sg]["eval_score"] == pytest.approx(float(stage_ends[sg]["eval_metrics"]["composite"]))
    assert stage_ends["G3"]["ver_train_n"] == 12 and stage_ends["G3"]["ver_cal_n"] >= 16 and stage_ends["G3"]["temp_fit_n"] >= 1
    assert is_finite_float(stage_ends["G3"]["conformal_q_hat"])
    assert is_finite_float(stage_ends["G3"]["intent_q_hat"])
    g3_vt = stage_ends["G3"]["verifier_temperature"]
    assert isinstance(g3_vt, list) and len(g3_vt) == 3 and all(is_finite_float(t) and 0.0 < float(t) <= 100.0 for t in g3_vt)
    assert any(e.get("event") == "run_end" for e in events)

    # Strict weights_only=True load verifies binary verifier conformal_q_hat, intent_q_hat & verifier_temperature.
    cal_end = (
        stage_ends["G4"]
        if (not bool(stage_ends["G4"]["rolled_back"]) and is_finite_float(stage_ends["G4"].get("conformal_q_hat")))
        else stage_ends["G3"]
    )
    cal_vt = cal_end.get("verifier_temperature") or g3_vt
    stable_ckpt = load_unified_checkpoint(run_dir / "stable.pt", prefer_ema=True, allow_unsafe_pickle=False)
    assert stable_ckpt.step >= 4 and stable_ckpt.weights_source == "ema"
    assert stable_ckpt.conformal_q_hat == pytest.approx(float(cal_end["conformal_q_hat"]))
    assert stable_ckpt.intent_q_hat == pytest.approx(float(cal_end["intent_q_hat"]))
    assert stable_ckpt.verifier_temperature == pytest.approx(tuple(float(t) for t in cal_vt))

    # B0 lacks VerifierHead -> conformal_q_hat & verifier_temperature are None while intent_q_hat stays finite.
    runs_b0 = tmp_path / "runs_b0"
    assert train_curriculum.main([
        "--preset", "bin-nano", "--variant", "B0", "--device", "cpu", "--seed", "19",
        "--stages", "G3", "--steps", "G3:1", "--smoke", "--runs-dir", str(runs_b0),
    ]) == 0
    b0_dir = _single_run_dir(runs_b0)
    assert (b0_dir / "best_G3.pt").is_file()
    b0_ckpt = load_unified_checkpoint(b0_dir / "last.pt", allow_unsafe_pickle=False)
    assert b0_ckpt.conformal_q_hat is None and b0_ckpt.verifier_temperature is None and is_finite_float(b0_ckpt.intent_q_hat)

    # --use-mup (--d-base 32 on bin-nano d_model=128 -> mup_logit_scale=0.25) auto-restore via .pt & .binpkg.
    runs_mup = tmp_path / "runs_mup"
    assert train_curriculum.main([
        "--preset", "bin-nano", "--variant", "M1", "--device", "cpu", "--seed", "7",
        "--stages", "G1", "--steps", "G1:1", "--use-mup", "--d-base", "32", "--smoke",
        "--runs-dir", str(runs_mup),
    ]) == 0
    mup_dir = _single_run_dir(runs_mup)
    mup_start = json.loads((mup_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines()[0])
    assert mup_start["event"] == "run_start" and mup_start["use_mup"] is True
    mup_ckpt_path = mup_dir / "stable.pt"
    assert mup_ckpt_path.is_file()

    nano_eff = resolve_cli_config(preset="bin-nano", variant="M1", device="cpu").effective
    m_pt = build_variant_model(nano_eff)
    loaded_pt = apply_checkpoint_to_model(m_pt, mup_ckpt_path, allow_unsafe_pickle=False)
    assert extract_mup_settings(loaded_pt) == (True, 32)
    pt_scales = _mup_scales(m_pt)
    assert pt_scales and all(s == pytest.approx(0.25) for s in pt_scales)

    mup_pkg = tmp_path / "mup_nano.binpkg"
    exp_mup = export_bundle.export_bundle(output=mup_pkg, db_dir=db_main, checkpoint=mup_ckpt_path, preset="bin-nano", variant="M1")
    assert exp_mup.manifest.get("use_mup") is True and exp_mup.manifest.get("d_base") == 32
    m_pkg = build_variant_model(nano_eff)
    loaded_pkg = apply_checkpoint_to_model(m_pkg, mup_pkg, allow_unsafe_pickle=False)
    assert extract_mup_settings(loaded_pkg) == (True, 32)
    assert all(s == pytest.approx(0.25) for s in _mup_scales(m_pkg))

    con_mup, _ = _make_console()
    with chat.ChatSession(
        db_dir=tmp_path / "chat_mup_db", checkpoint=mup_pkg, preset="bin-nano",
        variant="M1", device="cpu", session_id="mup_s", console=con_mup,
    ) as smup:
        assert all(s == pytest.approx(0.25) for s in _mup_scales(smup.brain.model))

    # Bundle exported from G0->G4 stable.pt propagates conformal_q_hat, intent_q_hat & verifier_temperature in manifest.
    q_pkg = tmp_path / "q_nano.binpkg"
    exp_q = export_bundle.export_bundle(output=q_pkg, db_dir=db_main, checkpoint=run_dir / "stable.pt", preset="bin-nano", variant="M1")
    assert exp_q.manifest.get("conformal_q_hat") == pytest.approx(float(stable_ckpt.conformal_q_hat))
    assert exp_q.manifest.get("intent_q_hat") == pytest.approx(float(stable_ckpt.intent_q_hat))
    assert exp_q.manifest.get("verifier_temperature") == pytest.approx(list(stable_ckpt.verifier_temperature or ()))
    assert extract_verifier_temperature(load_unified_checkpoint(q_pkg, allow_unsafe_pickle=False)) == pytest.approx(stable_ckpt.verifier_temperature)

    # --resume from stable.pt into G2 deterministically advances step strictly past stable_ckpt.step.
    runs_res = tmp_path / "runs_resume"
    rc_res = train_curriculum.main([
        "--preset", "bin-nano", "--variant", "M1", "--device", "cpu", "--seed", "42",
        "--resume", str(run_dir / "stable.pt"), "--stages", "G2", "--steps", "G2:1", "--smoke",
        "--runs-dir", str(runs_res), "--db-dir", str(db_main),
    ])
    assert rc_res == 0
    res_dir = _single_run_dir(runs_res)
    res_events = [json.loads(line) for line in (res_dir / "metrics.jsonl").read_text(encoding="utf-8").splitlines() if line.strip()]
    resumed_ev = next(e for e in res_events if e.get("event") == "resumed")
    assert resumed_ev["global_step"] == stable_ckpt.step
    assert resumed_ev["conformal_q_hat"] == pytest.approx(float(stable_ckpt.conformal_q_hat))
    assert resumed_ev["intent_q_hat"] == pytest.approx(float(stable_ckpt.intent_q_hat))
    res_last = load_unified_checkpoint(res_dir / "last.pt", prefer_ema=False, allow_unsafe_pickle=False)
    assert res_last.step > stable_ckpt.step
    assert res_last.verifier_temperature == pytest.approx(stable_ckpt.verifier_temperature)

    # Invalid --resume (mismatched variant & nonexistent file) must create 0 orphan run dirs.
    orphan_runs = tmp_path / "orphan_runs"
    for bad_argv in (
        ["--preset", "bin-nano", "--variant", "B0", "--device", "cpu", "--resume", str(run_dir / "stable.pt"), "--runs-dir", str(orphan_runs), "--smoke"],
        ["--preset", "bin-nano", "--variant", "M1", "--device", "cpu", "--resume", str(tmp_path / "missing.pt"), "--runs-dir", str(orphan_runs), "--smoke"],
    ):
        with pytest.raises((ValueError, FileNotFoundError)):
            train_curriculum.main(bad_argv)
        assert not orphan_runs.exists() or list(orphan_runs.iterdir()) == []


def test_train_curriculum_g3_g4_grad_flow_and_unsafe_pickle_rejection(tmp_path: pathlib.Path) -> None:
    """Verify non-zero grads on fact_encoder.pair_proj, local_window_attn & delta_memory.w_alpha on G3/G4, plus unsafe pickle rejection."""
    bad_pt = tmp_path / "unsafe.pt"
    torch.save({"model_state_dict": {"w": torch.zeros(2)}, "evil": _UnsafePicklePayload("m4_smoke")}, bad_pt)
    _UNSAFE_PICKLE_FIRED.clear()
    try:
        with pytest.raises(ValueError, match="weights_only=True"):
            load_unified_checkpoint(bad_pt, allow_unsafe_pickle=False)
        for bad_flag in (1, "true", None):
            with pytest.raises(TypeError, match="allow_unsafe_pickle must be a bool"):
                load_unified_checkpoint(bad_pt, allow_unsafe_pickle=bad_flag)  # type: ignore[arg-type]
        assert _UNSAFE_PICKLE_FIRED == []
    finally:
        _UNSAFE_PICKLE_FIRED.clear()

    res = resolve_cli_config(preset="bin-nano", variant="M1", device="cpu", seed=42)
    eff, mcfg = res.effective, res.model_config
    dev = torch.device("cpu")
    with MemoryStore(tmp_path / "gb.db", tmp_path / "gu.db", model_config=mcfg, preset_name="bin-nano") as store:
        store.load_seed_dir(SEED_DIR)
        gen = make_curriculum_generator(store, eff, model_config=mcfg, seed=42)
        ex_l1, _ = gen.generate_level_1(2, split="train", seed=42)
        recall_ep = generate_associative_recall_episode(
            num_turns=4, num_queries=1, lang=Lang.EN, seed=42,
            include_world_snapshots=False, store=store, model_config=mcfg, allow_short_debug=True,
        )
        torch.manual_seed(42)
        model = build_variant_model(eff).to(dev).train()
        coll = SurfaceBatchCollator(store, eff, model=model)
        batch = _train_helpers.ensure_fallback_facts(coll.collate_curriculum(ex_l1[:2]), store, coll)
        mt_ctx = _train_helpers.build_multiturn_context(
            model, coll, recall_ep, step_idx=1, batch_size=2,
            window_turns=int(eff.memory.local_window_turns), device=dev,
        )
        jepa_pair = _train_helpers.collate_jepa_pair(coll, recall_ep, step_idx=1, batch_size=2)
        fwd_kw = {"fixed_steps": 2, "tbptt_steps_override": 2, "enable_halting": False, "enable_delta_update": True}

        for stage_key, use_jepa in (("stage_2_calibration", False), ("stage_3_interactive", True)):
            model.zero_grad(set_to_none=True)
            weights = mcfg.loss_stages[stage_key]
            comps, _ = _train_helpers.compute_batch_loss(
                model, batch, weights, store=store, eff=eff, forward_kwargs=fwd_kw,
                smoke=True, multiturn_ctx=mt_ctx, jepa_pair=(jepa_pair if use_jepa else None),
            )
            total, _ = compute_staged_loss(comps, weights)
            assert torch.isfinite(total)
            total.backward()
            named = dict(model.named_parameters())
            for prefix in ("fact_encoder.pair_proj.", "local_window_attn.", "delta_memory.w_alpha."):
                matched = [p for n, p in named.items() if n.startswith(prefix)]
                assert matched, f"Missing params for {prefix}"
                assert all(p.grad is not None and torch.isfinite(p.grad).all() and float(p.grad.abs().max().item()) > 0.0 for p in matched), f"Zero/None grad for {prefix} in {stage_key}"


def test_common_load_unified_checkpoint_rejects_unverified_binpkg(tmp_path: pathlib.Path) -> None:
    """``load_unified_checkpoint`` enforces strict SHA-256, uniqueness & non-symlink on ``.binpkg``."""
    good_pkg = _export_init_bundle(tmp_path, "good_chk", seed_db=False, extra_concept=("CONCEPT:cat", "cat", "mèo"))
    assert load_unified_checkpoint(good_pkg, allow_unsafe_pickle=False).model_state_dict

    with zipfile.ZipFile(good_pkg, "r") as zin:
        items = [(i, zin.read(i.filename)) for i in zin.infolist()]
        manifest = json.loads(zin.read("manifest.json").decode("utf-8"))

    # Missing sha256 entry must fail closed.
    no_sha_pkg = tmp_path / "no_sha.binpkg"
    m_bad = {**manifest, "sha256": {}}
    with zipfile.ZipFile(no_sha_pkg, "w", compression=zipfile.ZIP_STORED) as zout:
        for info, data in items:
            zout.writestr(info.filename, json.dumps(m_bad).encode("utf-8") if info.filename == "manifest.json" else data)
    with pytest.raises(ValueError, match=r"manifest\.sha256"):
        load_unified_checkpoint(no_sha_pkg)

    # Symlink weights_file (manifested) must be rejected.
    sym_pkg = tmp_path / "sym.binpkg"
    with zipfile.ZipFile(sym_pkg, "w", compression=zipfile.ZIP_STORED) as zout:
        for info, data in items:
            zi = zipfile.ZipInfo(info.filename)
            zi.compress_type = zipfile.ZIP_STORED
            zi.external_attr = ((stat.S_IFLNK | 0o777) << 16) if info.filename == "weights.pt" else info.external_attr
            zout.writestr(zi, data)
    with pytest.raises(ValueError, match=r"Symlink/directory/special file forbidden"):
        load_unified_checkpoint(sym_pkg)

    # Case-colliding duplicate member must be rejected.
    dup_pkg = tmp_path / "dup.binpkg"
    with zipfile.ZipFile(dup_pkg, "w", compression=zipfile.ZIP_STORED) as zout:
        for info, data in items:
            zout.writestr(info.filename, data)
        zout.writestr("WEIGHTS.PT", b"shadow")
    with pytest.raises(ValueError, match=r"Duplicate archive member"):
        load_unified_checkpoint(dup_pkg)


# 3. scripts/benchmark_vram.py


def test_benchmark_vram_cpu_fallback_and_json_schema(tmp_path: pathlib.Path) -> None:
    """Verify safe CPU fallback, multi-horizon latency/schema, and single-horizon ``is_o1_flat is None``."""
    out_json = tmp_path / "vram_cpu.json"
    rc = benchmark_vram.main([
        "--device", "cpu", "--preset", "bin-nano", "--turns", "5,10",
        "--train-step", "--json-out", str(out_json),
    ])
    assert rc == 0 and out_json.is_file()
    assert [p.name for p in tmp_path.iterdir()] == ["vram_cpu.json"]

    report = json.loads(out_json.read_text(encoding="utf-8"))
    assert_all_finite_json(report)
    assert report["schema_version"] == 1
    assert report["preset"] == "bin-nano" and report["variants"] == ["M1"]
    assert report["turns"] == [5, 10] and report["overall_passed"] is True

    env = report["environment"]
    assert env["device_type"] == "cpu" and env["fallback_used"] is True and env["num_workers"] == 0

    m1 = report["results"]["M1"]
    assert m1["params_total"] > 0 and m1["delta_state_bytes_snap"] == 8192
    horizons = m1["inference"]["horizons"]
    assert [h["turns"] for h in horizons] == [5, 10]
    for h in horizons:
        for lf in ("total_ms", "mean_ms_per_turn", "p50_ms", "p95_ms", "turns_per_sec"):
            assert is_finite_float(h[lf]) and h[lf] >= 0.0
        assert h["steady_allocated_mib"] is None and h["cumulative_peak_allocated_mib"] is None
        assert is_finite_float(h["cpu_tracemalloc_cumulative_peak_mib"]) and h["state_finite"] is True

    verd = m1["inference"]["verdict"]
    assert verd["passed"] is True and verd["is_o1_flat"] is True and verd["status"] == "CPU_FALLBACK_OK"
    assert verd["max_cumulative_peak_allocated_mib"] is None

    ts = m1["train_step"]
    assert ts is not None and ts["passed"] is True and ts["loss_finite"] is True and ts["grads_finite"] is True
    assert ts["peak_allocated_mib"] is None and is_finite_float(ts["cpu_tracemalloc_peak_mib"])
    assert is_finite_float(ts["mean_ms_per_step"]) and ts["mean_ms_per_step"] > 0.0

    # Single-horizon must report is_o1_flat=None (never vacuously True).
    out_single = tmp_path / "vram_single.json"
    assert benchmark_vram.main([
        "--device", "cpu", "--preset", "bin-nano", "--turns", "5", "--smoke", "--json-out", str(out_single),
    ]) == 0
    s_rep = json.loads(out_single.read_text(encoding="utf-8"))
    assert_all_finite_json(s_rep)
    s_verd = s_rep["results"]["M1"]["inference"]["verdict"]
    assert s_verd["passed"] is True and s_verd["is_o1_flat"] is None
    assert s_verd["o1_flat_label"] == "N/A (single horizon)" and s_verd["cpu_growth_mib"] is None


# 4. scripts/eval_suite.py


def test_eval_suite_smoke_variants_all_7_metrics_and_ablations(tmp_path: pathlib.Path) -> None:
    """Verify B0 vs M1 budgets, variant-honest parity, zero split leakage, all 7 metrics & 5 ablations."""
    assert eval_suite.DEFAULT_DISTRACTORS == 1000
    out_cmp = tmp_path / "eval_cmp.json"
    rc_cmp = eval_suite.main([
        "--variants", "B0,M1", "--preset", "bin-nano", "--device", "cpu", "--seed", "42",
        "--distractors", "60", "--smoke", "--strict-gates", "--json-out", str(out_cmp),
    ])
    assert rc_cmp == 0 and out_cmp.is_file()
    report = json.loads(out_cmp.read_text(encoding="utf-8"))
    assert_all_finite_json(report)

    assert report["schema_version"] == 1 and report["preset"] == "bin-nano"
    assert report["variants"] == ["B0", "M1"] and report["smoke"] is True and report["used_temp_db"] is True
    assert report["effective_flags"]["num_workers"] == 0
    assert report["effective_flags"]["include_world_snapshots"] is False
    assert isinstance(report["budget_table_markdown"], str) and "B0" in report["budget_table_markdown"] and "M1" in report["budget_table_markdown"]

    # Top-level parity theory reference & zero-leakage overlap audit.
    pref = report["parity_theory_reference"]
    assert is_finite_float(pref["constructive_parity_acc"]) and is_finite_float(pref["learned_probe_eval_acc"])
    assert pref["train_eval_bitstring_overlap"] == 0
    ds_sum = report["dataset_summary"]
    audit = ds_sum["overlap_audit"]
    # 18 baseline overlap counters + 5 verifier_*_key_overlap counters added in scripts/_eval_data.py.
    assert len(audit) == 23 and all(int(v) == 0 for v in audit.values()), f"Non-zero split overlap: {audit}"
    for ok in ("verifier_cal_vs_eval_claim_overlap", "verifier_cal_vs_g3_train_claim_overlap", "verifier_eval_vs_g3_train_claim_overlap", "verifier_cal_vs_g3_cal_claim_overlap", "verifier_eval_vs_g3_cal_claim_overlap"):
        assert audit[ok] == 0
    assert ds_sum["zero_leakage_verified"] is True and report["summary_gates"]["zero_split_leakage"] is True

    for var in ("B0", "M1"):
        bud = report["parameter_budgets"][var]
        assert bud["params"] > 0 and bud["within_3pct"] is True
        vr = report["results"][var]

        # 1. ID accuracy (EN & VI) + VI natural split + slot_align_acc
        id_m = vr["id_accuracy"]
        assert id_m["overall"]["count"] > 0 and id_m["en"]["count"] > 0 and id_m["vi"]["count"] > 0
        assert is_finite_float(id_m["overall"]["slot_align_acc"]) and "slot_align_count" in id_m["overall"]
        assert "acc" in id_m["l0_oov_detection"]
        vi_nat = id_m["vi_natural_split"]
        assert "clean_vi" in vi_nat and "overall" in vi_nat
        assert set(VARIATION_TYPES) <= set(vi_nat["by_variation"].keys())

        # 2. Compositional OOD, cross-lingual (VI <-> EN) & MLC zero-shot
        ood = vr["ood_and_mlc"]
        assert ood["compositional_ood"]["count"] > 0
        assert set(CROSS_LINGUAL_DIRECTIONS) <= set(ood["cross_lingual"]["by_direction"].keys())
        assert ood["mlc_zero_shot"]["num_episodes"] >= 1 and ood["mlc_zero_shot"]["overall"]["count"] > 0

        # 3. Multi-hop + E[R] + retrieval_hops + separate oracle upper bounds
        mh = vr["multihop"]
        assert mh["fact_count"] >= 60
        assert set(mh["by_hop"].keys()) == {"1_hop", "2_hop", "3_hop", "4_hop"}
        for k in ("expected_r_1hop", "expected_r_3hop", "expected_r_2_to_4hop", "retrieval_hops_1hop", "retrieval_hops_3hop"):
            assert is_finite_float(mh[k])
        for rk in ("tier1_chain_recall", "tier2_chain_recall", "oracle_tier1_recall", "oracle_tier2_recall"):
            assert is_finite_float(mh["multihop_2_to_4"][rk])

        # 4. State-tracking & variant-honest parity
        st = vr["state_tracking_parity"]
        assert st["delta_beta_scale"] == pytest.approx(2.0)
        assert st["world_state_tracking"]["delta_state_finite"] is True
        par = st["parity"]
        if var == "B0":
            assert par["applicable"] is False and par["train_eval_bitstring_overlap"] == 0
            for nf in _NULL_B0_PARITY_FIELDS:
                assert par[nf] is None, f"Expected B0 parity[{nf!r}] to be None, got {par[nf]!r}"
        else:
            assert par["applicable"] is True
            assert is_finite_float(par["constructive_parity_acc"])
            assert is_finite_float(par["learned_probe_eval_acc"])
            assert is_finite_float(par["model_delta_probe_eval_acc"])
            assert par["train_eval_bitstring_overlap"] == 0 and par["ref_train_eval_bitstring_overlap"] == 0

        # 5. Associative recall (>= MIN_RECALL_TURNS = 50 even in --smoke)
        ar = vr["associative_recall"]
        assert ar["meets_min_turns_contract"] is True and min(ar["turn_counts"]) >= MIN_RECALL_TURNS
        assert ar["num_queries"] > 0 and ar["delta_state_finite"] is True
        assert "anchor" in ar and "overwritten" in ar

        # 6. Calibration & abstention (raw vs scaled ECE, Brier, AURC, temperatures & disjoint folds)
        cal = vr["calibration_abstention"]
        for ck in ("raw_ece", "raw_brier", "raw_aurc", "raw_q_hat", "raw_coverage", "ece", "brier", "aurc", "q_hat", "coverage", "avg_set_size"):
            assert is_finite_float(cal[ck])
        assert cal["temp_fit_vs_conformal_cal_overlap"] == 0
        assert len(cal["temperatures"]) == 3 and all(is_finite_float(t) and 0.0 < float(t) <= 100.0 for t in cal["temperatures"])
        assert set(VERIFIER_CATEGORIES) <= set(cal["verifier_by_category"].keys())
        assert "checkpoint_conformal" in cal and "checkpoint_intent_conformal" in cal
        csc = cal["curriculum_split_conformal"]
        assert is_finite_float(csc["coverage"]) and is_finite_float(csc["q_hat"])

        # 7. Rule-Abuse Litmus & Wake-Sleep continual regression
        lit = vr["rule_abuse_litmus"]
        assert lit["passed"] is True and lit["max_acc"] <= 0.15 and lit["forced_zero_abstain"] is True
        ws = vr["wake_sleep_continual"]
        for wk in ("old_acc_before", "old_acc_after", "old_acc_drop", "new_acc_delta", "new_loss_delta"):
            assert is_finite_float(ws[wk])
        assert isinstance(ws["regression_passed"], bool) and isinstance(ws["rolled_back"], bool)

    # All 5 --ablation flags on M1 (repeatable + comma-separated).
    out_abl = tmp_path / "eval_abl.json"
    rc_abl = eval_suite.main([
        "--variants", "M1", "--preset", "bin-nano", "--device", "cpu", "--seed", "42",
        "--ablation", "beta_scale=1.0,halting=ponder_kl,no_ema,no_der_pp",
        "--ablation", "rlvr=grpo",
        "--distractors", "40", "--smoke", "--strict-gates", "--json-out", str(out_abl),
    ])
    assert rc_abl == 0 and out_abl.is_file()
    abl = json.loads(out_abl.read_text(encoding="utf-8"))
    assert_all_finite_json(abl)
    ef = abl["effective_flags"]
    assert ef["delta_beta_scale"] == pytest.approx(1.0)
    assert ef["halting_mode"] == "ponder_kl" and ef["rlvr_algorithm"] == "grpo"
    assert ef["ema_enabled"] is False and ef["der_pp_enabled"] is False
    m1_abl = abl["results"]["M1"]
    assert m1_abl["state_tracking_parity"]["delta_beta_scale"] == pytest.approx(1.0)
    assert m1_abl["state_tracking_parity"]["delta_spectral"]["excited_has_negative_eigenvalue"] is False
    ws_abl = m1_abl["wake_sleep_continual"]
    assert ws_abl["used_ema"] is False and ws_abl["der_pp_enabled"] is False and ws_abl["der_pp_mean_mse"] == 0.0
    assert ws_abl["rlvr_algorithm"] == "grpo" and ws_abl["halting_mode"] == "ponder_kl"
    assert sorted(p.name for p in tmp_path.iterdir()) == ["eval_abl.json", "eval_cmp.json"]


def test_eval_suite_hardening_unit_regressions(monkeypatch: pytest.MonkeyPatch) -> None:
    """Fast unit regressions for WM snapshot/restore, binary conformal UNKNOWN->abstain, checkpoint map & --strict-gates."""
    # P0 #6: _snapshot_wm / _restore_wm preserves _turns, len(wm), turn_count, delta_state & surprise_ema.
    eff = resolve_cli_config(preset="bin-nano", variant="M1", device="cpu").effective
    wm = WorkingMemoryBuffer.from_config(eff, batch_size=1)
    for t in range(12):
        vec = torch.full((1, eff.preset.d_model), float(t + 1))
        ds = torch.full((1, eff.preset.n_heads, eff.preset.d_head, eff.preset.d_head), float(t + 1) * 0.1)
        wm.push_turn(vec, surprise=0.25 + 0.01 * t, delta_state=ds)
    assert len(wm) == int(eff.memory.local_window_turns) and wm.turn_count == 12
    snap = _eval_data._snapshot_wm(wm)
    ref_turns = [x.clone() for x in wm._turns]
    assert wm.delta_state is not None
    ref_ds, ref_ema = wm.delta_state.clone(), float(wm.surprise_ema)
    wm.push_turn(torch.full((1, eff.preset.d_model), 999.0), surprise=5.0, delta_state=torch.zeros_like(ref_ds))
    assert wm.turn_count == 13
    _eval_data._restore_wm(wm, snap)
    assert len(wm) == len(ref_turns) and wm.turn_count == 12 and wm.surprise_ema == pytest.approx(ref_ema)
    assert wm.delta_state is not None and torch.equal(wm.delta_state, ref_ds)
    assert all(torch.equal(a, b) for a, b in zip(wm._turns, ref_turns, strict=True))

    # P1 #5: binary conformal {UNKNOWN} singleton (p_known=0.0, q_hat=0.05) -> "abstain".
    thr = eff.reasoning.verifier_thresholds
    assert VerifierHead.decide_action((0.0, 0.95, 0.95), thr, conformal_q_hat=0.05).action == "abstain"
    acts = _eval_metrics._decide_verifier_actions(
        torch.tensor([0.0, 0.99, 0.99, 0.99]),
        torch.tensor([0.95, 0.05, 0.95, 0.95]),
        torch.tensor([0.95, 0.95, 0.05, 0.95]),
        thresholds=thr,
        q_hat=0.05,
    )
    assert acts == ["abstain", "clarify", "abstain", "answer"]

    # P2: parse_checkpoint_map rejects unused VARIANT=path.
    with pytest.raises(ValueError, match="unused|not in|B2"):
        eval_suite.parse_checkpoint_map("B2=dummy.pt", variants=("B0", "M1"))

    # --strict-gates exits 1 when a gate fails.
    monkeypatch.setattr(
        eval_suite,
        "run_eval_suite",
        lambda **_kw: {"summary_gates": {"all_budgets_within_3pct": True, "all_rule_abuse_litmus_passed": False}},
    )
    monkeypatch.setattr(eval_suite, "render_rich_report", lambda *_a, **_kw: None)
    assert eval_suite.main(["--variants", "M1", "--smoke", "--strict-gates"]) == 1


# 5. scripts/chat.py


def test_chat_once_full_repl_commands_zero_backward_and_state_persistence(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str],
) -> None:
    """Exercise --once, --script, all slash commands, 0-backward Wake, hardening guards & S_t reload."""
    db_dir = tmp_path / "chat_db"
    assert chat.main([
        "--db-dir", str(db_dir), "--preset", "bin-nano", "--variant", "M1",
        "--device", "cpu", "--session-id", "once_s", "--seed", "11", "--once", "/help",
    ]) == 0
    assert (db_dir / "base_knowledge.db").is_file() and (db_dir / "user_memory.db").is_file()

    # --script valid file exits 0; missing file exits 2.
    valid_script = tmp_path / "cmds.txt"
    valid_script.write_text("/help\n/stats\n/quit\n", encoding="utf-8")
    assert chat.main([
        "--db-dir", str(db_dir), "--preset", "bin-nano", "--variant", "M1",
        "--device", "cpu", "--session-id", "script_s", "--script", str(valid_script),
    ]) == 0
    assert chat.main([
        "--db-dir", str(db_dir), "--preset", "bin-nano", "--variant", "M1",
        "--device", "cpu", "--script", str(tmp_path / "no_such_script.txt"),
    ]) == 2
    capsys.readouterr()

    # Prepare external artifacts for /import: valid M1, cross-preset bin-base, cross-variant B0, .db pack, .json.
    pack_db = _make_pack_db(tmp_path / "packs" / "pack_bio.db")
    import_json = _make_import_json(tmp_path / "extra_seed.json")
    pkg_m1 = _export_init_bundle(tmp_path, "upgrade_m1", preset="bin-nano", variant="M1", extra_concept=("CONCEPT:narwhal", "narwhal", "kỳ lân biển"))
    pkg_base = _export_init_bundle(tmp_path, "cross_base", preset="bin-base", variant="M1", seed_db=False, extra_concept=("CONCEPT:whale", "whale", "cá voi"))
    pkg_b0 = _export_init_bundle(tmp_path, "cross_b0", preset="bin-nano", variant="B0")

    orig_t_bwd, orig_a_bwd = torch.Tensor.backward, torch.autograd.backward

    def _forbid_backward(*_a: Any, **_kw: Any) -> None:
        raise AssertionError("backward() must NEVER run during Wake turns or /teach / /fix")

    con1, buf1 = _make_console()
    with chat.ChatSession(
        db_dir=db_dir, preset="bin-nano", variant="M1", device="cpu",
        session_id="persist_s", seed=42, console=con1,
    ) as s1:
        assert s1.snapshot_byte_size() == 8192
        before_params = {k: v.detach().cpu().clone() for k, v in s1.brain.model.state_dict().items()}
        monkeypatch.setattr(torch.Tensor, "backward", _forbid_backward)
        monkeypatch.setattr(torch.autograd, "backward", _forbid_backward)

        for wake_line in (
            "/help",
            "/[/red]",
            "The cat is in the red box.",
            "Con mèo ở trong cái hộp đỏ ạ.",
            "/teach concept penguin | chim cánh cụt | bird",
            "/teach concept a[/b] | c[bold] | bird",
            "/teach fact cat AT_IN box transient",
            "/teach fact cat AT_IN bag transient",
            "/teach fact penguin IS_A bird definitional",
            "/teach fact penguin IS_A bird definitional --neg",
        ):
            assert s1.handle_line(wake_line) is True

        # TRANSIENT supersede verified in DB (valid_to_tick set on box, NULL on bag).
        cat_rows = s1.store.conn.execute(
            "SELECT dst_id, valid_to_tick FROM main.semantic_facts WHERE src_id='CONCEPT:cat' AND rel_type='AT_IN' ORDER BY fact_id ASC"
        ).fetchall()
        assert len(cat_rows) >= 2
        assert cat_rows[-2]["dst_id"] == "CONCEPT:box" and cat_rows[-2]["valid_to_tick"] is not None
        assert cat_rows[-1]["dst_id"] == "CONCEPT:bag" and cat_rows[-1]["valid_to_tick"] is None

        # Unconfirmed DEFINITIONAL conflict MUST be staged as CANDIDATE (not VERIFIED).
        staged_rows = s1.store.conn.execute(
            "SELECT status, polarity FROM main.semantic_facts WHERE src_id='CONCEPT:penguin' AND rel_type='IS_A' AND polarity=-1 ORDER BY fact_id DESC LIMIT 1"
        ).fetchall()
        assert len(staged_rows) == 1 and staged_rows[0]["status"] == "CANDIDATE"

        assert s1.handle_line("/teach cancel") is True
        cancelled = s1.store.conn.execute(
            "SELECT status FROM main.semantic_facts WHERE src_id='CONCEPT:penguin' AND rel_type='IS_A' AND polarity=-1 ORDER BY fact_id DESC LIMIT 1"
        ).fetchone()
        assert cancelled is not None and cancelled["status"] == "REJECTED"

        assert s1.handle_line("/teach fact penguin IS_A bird definitional --neg") is True
        assert s1.handle_line("/teach confirm") is True
        confirmed = s1.store.conn.execute(
            "SELECT status, valid_to_tick FROM main.semantic_facts WHERE src_id='CONCEPT:penguin' AND rel_type='IS_A' AND polarity=-1 ORDER BY fact_id DESC LIMIT 1"
        ).fetchone()
        assert confirmed is not None and confirmed["status"] == "VERIFIED" and confirmed["valid_to_tick"] is None

        # Malformed /fix inputs with empty LHS/RHS must be rejected (0 new rows).
        pre_corr = s1.store.table_counts()["corrections"]
        for bad_fix in ("/fix bad =>", "/fix => good", "/fix bad ->", "/fix bad |"):
            assert s1.handle_line(bad_fix) is True
        assert s1.store.table_counts()["corrections"] == pre_corr

        for wake_line in (
            "/fix Con mèo đang nằm trong cái hộp đỏ ạ.",
            "/fix cat in box => The cat is inside the box.",
            "/trace",
            "/trace on",
            "/trace off",
            "/trace last",
        ):
            assert s1.handle_line(wake_line) is True

        monkeypatch.setattr(torch.Tensor, "backward", orig_t_bwd)
        monkeypatch.setattr(torch.autograd, "backward", orig_a_bwd)
        for k, v in s1.brain.model.state_dict().items():
            assert torch.equal(v.cpu(), before_params[k]), f"Wake mutated weight {k}"

        assert s1.store.get_concept("CONCEPT:penguin") is not None
        assert s1.last_trace is not None and "conformal_set_size" in s1.last_trace
        corr_rows = s1.store.conn.execute(
            "SELECT bad_text, fixed_text FROM user_mem.corrections ORDER BY correction_id ASC"
        ).fetchall()
        assert len(corr_rows) == pre_corr + 2
        assert corr_rows[-1]["bad_text"] == "cat in box" and corr_rows[-1]["fixed_text"] == "The cat is inside the box."
        rep_corr = s1.store.conn.execute(
            "SELECT priority, teacher_logits FROM user_mem.replay_buffer WHERE bucket='correction' ORDER BY item_id ASC"
        ).fetchall()
        assert len(rep_corr) >= 2 and float(rep_corr[0]["priority"]) > 0.0 and rep_corr[0]["teacher_logits"] is not None

        # /candidates, /approve <id>, /reject <id> (real rows + missing ID).
        cand_ok, cand_rej = _seed_induction_candidates(s1.store)
        for cmd in ("/candidates", f"/approve {cand_ok}", f"/reject {cand_rej}", "/approve 999999", "/reject 999999"):
            assert s1.handle_line(cmd) is True
        assert cand_ok in {int(r["candidate_id"]) for r in s1.store.list_induction_candidates(status="VERIFIED")}
        assert cand_rej in {int(r["candidate_id"]) for r in s1.store.list_induction_candidates(status="REJECTED")}

        for cmd in (
            "/world status",
            "/world reset 42",
            "/world step move kitchen",
            "/world ask cat AT_IN",
            "/world sync",
            "/sleep quick 1",
        ):
            assert s1.handle_line(cmd) is True

        # Verify /sleep populated ema_state_dict when not rolled back (or seed sentinel to verify /import clears it).
        if "ROLLED BACK" not in buf1.getvalue():
            assert s1.ema_state_dict is not None
        else:
            s1.ema_state_dict = {"shadow": {}, "decay": 0.999, "warmup": True, "num_updates": 1}

        # Cross-preset .binpkg (bin-base d_c=64) must fail cleanly leaving store._closed == False.
        assert s1.handle_line(f'/import "{pkg_base}"') is True
        assert s1.store._closed is False and s1.store.table_counts()["concepts"] > 0

        # Cross-variant .binpkg (bin-nano B0 into M1) must mutate 0 live tensors.
        snap_m1 = {k: v.detach().cpu().clone() for k, v in s1.brain.model.state_dict().items()}
        assert s1.handle_line(f'/import "{pkg_b0}"') is True
        assert s1.store._closed is False
        assert sum(not torch.equal(v.detach().cpu(), snap_m1[k]) for k, v in s1.brain.model.state_dict().items()) == 0

        # Valid .binpkg, .json, .db pack imports + missing file error.
        for cmd in (
            f'/import "{pkg_m1}"',
            f'/import "{import_json}"',
            f'/import "{pack_db}"',
            "/import nonexistent_file.binpkg",
        ):
            assert s1.handle_line(cmd) is True
        assert s1.ema_state_dict is None
        assert s1.store.get_concept("CONCEPT:narwhal") is not None
        assert s1.store.get_concept("CONCEPT:koala") is not None
        assert s1.store.get_concept("CONCEPT:otter", include_packs=True) is not None
        assert s1.store.table_counts()["episodes"] >= 2

        # RO-pack DEFINITIONAL conflict: panel shows [pack_*] & conflict_flag=1 retained after /teach confirm.
        mark_pos = len(buf1.getvalue())
        assert s1.handle_line("/teach fact otter IS_A animal definitional --neg") is True
        assert "[pack_" in buf1.getvalue()[mark_pos:]
        otter_cand = s1.store.conn.execute(
            "SELECT status FROM main.semantic_facts WHERE src_id='CONCEPT:otter' AND rel_type='IS_A' AND polarity=-1 ORDER BY fact_id DESC LIMIT 1"
        ).fetchone()
        assert otter_cand is not None and otter_cand["status"] == "CANDIDATE"
        assert s1.handle_line("/teach confirm") is True
        otter_row = s1.store.conn.execute(
            "SELECT status, conflict_flag, conflict_group FROM main.semantic_facts WHERE src_id='CONCEPT:otter' AND rel_type='IS_A' AND polarity=-1 ORDER BY fact_id DESC LIMIT 1"
        ).fetchone()
        assert otter_row is not None and otter_row["status"] == "VERIFIED" and int(otter_row["conflict_flag"]) == 1

        assert s1.handle_line("/stats") is True
        assert s1.handle_line("/quit") is False
        saved_state = s1.brain.working_memory.delta_state
        assert saved_state is not None
        expected_bf16 = saved_state.detach().cpu().to(torch.bfloat16).to(torch.float32)

    out1 = buf1.getvalue()
    assert "BinGraph" in out1 and "retrieval_hops" in out1 and "|C(x)|" in out1 and "Sleep Consolidation Complete" in out1

    # Session 2: reload bfloat16 S_t snapshot from user_memory.db + exercise piped stdin via main().
    con2, _ = _make_console()
    with chat.ChatSession(
        db_dir=db_dir, preset="bin-nano", variant="M1", device="cpu",
        session_id="persist_s", seed=42, console=con2,
    ) as s2:
        row = s2.store.get_session("persist_s")
        assert row is not None and row["state_dtype"] == "bfloat16"
        assert len(bytes(row["state_blob"])) == 8192
        assert s2.restored_snapshot is True
        assert s2.brain.working_memory.delta_state is not None
        assert torch.equal(s2.brain.working_memory.delta_state.detach().cpu(), expected_bf16)

    class _FakePipe(io.StringIO):
        def isatty(self) -> bool:
            return False

    monkeypatch.setattr(sys, "stdin", _FakePipe("/stats\n/quit\n"))
    assert chat.main([
        "--db-dir", str(db_dir), "--preset", "bin-nano", "--variant", "M1",
        "--device", "cpu", "--session-id", "persist_s",
    ]) == 0
    piped_out = capsys.readouterr().out
    assert "persist_s" in piped_out and "Goodbye" in piped_out


# 6. Phase 3 upgrade regressions (log-space slot/pointer grads, temp scaling, chat T parity)


def test_phase3_slot_pointer_grads_temp_scaling_and_chat_calibration(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify exact bin-nano M1 params, saturated slot/copy grads, ontology retrieval, temp scaling & chat T."""
    res = resolve_cli_config(preset="bin-nano", variant="M1", device="cpu", seed=42)
    eff, mcfg = res.effective, res.model_config
    model = build_variant_model(eff).eval()
    assert count_parameters(model)["total"] == 1_745_668  # -3969 from CR-09 (domain/intent/node_kind_embed + inactive ponder_head)

    # Saturated slot_alignment_loss with slot_attn_logits escapes clamp_min(1e-8) dead zone.
    s_logits = torch.tensor([[[-40.0, 40.0, 0.0], [40.0, -40.0, 0.0]]], requires_grad=True)
    s_attn = torch.softmax(s_logits, dim=-1)
    s_loss = slot_alignment_loss(s_attn, torch.tensor([[0, 1, -100]]), torch.ones((1, 2), dtype=torch.bool), slot_attn_logits=s_logits)
    assert torch.isfinite(s_loss) and float(s_loss.item()) > 10.0
    s_loss.backward()
    assert s_logits.grad is not None and torch.isfinite(s_logits.grad).all()
    assert abs(float(s_logits.grad[0, 0, 0].item())) > 0.1 and abs(float(s_logits.grad[0, 1, 1].item())) > 0.1

    # Saturated CodaOutput.copy_logits escapes clamp_min(1e-8) pointer dead zone.
    lv = torch.tensor([[[40.0, -40.0, -40.0]]], requires_grad=True)
    lp = torch.tensor([[[-40.0, 40.0]]], requires_grad=True)
    cl = torch.tensor([[[-40.0]]], requires_grad=True)
    gc = torch.sigmoid(cl)
    pc = torch.cat([(1.0 - gc) * torch.softmax(lv, dim=-1), gc * torch.softmax(lp, dim=-1)], dim=-1)
    z = torch.zeros((1, 1, 1))
    cout = CodaOutput(lv, lp, gc, pc, z, z[:, 0], z, z, z[:, 0], z.unsqueeze(-1), copy_logits=cl)
    p_loss = _coda_pointer_nll_loss(cout, torch.tensor([[3]]), mask=torch.ones((1, 1), dtype=torch.bool), ignore_index=-100, eps_f=1e-8)
    assert torch.isfinite(p_loss) and float(p_loss.item()) > 20.0
    p_loss.backward()
    assert cl.grad is not None and abs(float(cl.grad.item())) > 0.5
    assert lp.grad is not None and abs(float(lp.grad[0, 0, 0].item())) > 0.5

    # fit_temperature_scaler / apply_temperature_scaling strictly lower BCE & ECE on overconfident logits.
    g = torch.Generator().manual_seed(77)
    base_l = torch.randn((300, 1), generator=g) * 1.2
    y_bin = torch.bernoulli(torch.sigmoid(base_l), generator=g)
    over_l = base_l * 4.0
    raw_bce = float(F.binary_cross_entropy_with_logits(over_l, y_bin).item())
    raw_ece = float(compute_ece(torch.sigmoid(over_l[:, 0]), y_bin[:, 0]))
    fitted_t = fit_temperature_scaler(over_l, y_bin, from_logits=True)
    assert len(fitted_t) == 1 and fitted_t[0] > 1.5
    cal_p = apply_temperature_scaling(over_l, fitted_t, from_logits=True)
    assert float(F.binary_cross_entropy(cal_p.clamp(1e-6, 1.0 - 1e-6), y_bin).item()) < raw_bce
    assert float(compute_ece(cal_p[:, 0], y_bin[:, 0])) < raw_ece

    # BinBrain.think() retrieves ontology IS_A (include_ontology=True) & disjoint verifier splits have 0 overlap.
    ont_dir = tmp_path / "ont_db"
    with MemoryStore(ont_dir / "base_knowledge.db", ont_dir / "user_memory.db", model_config=mcfg, preset_name="bin-nano") as st:
        st.load_seed_dir(SEED_DIR)
        assert st.table_counts()["semantic_facts"] == 0
        brain = BinBrain(model, store=st, device="cpu")
        brain.observe(Observation(text="cat", lang=Lang.EN, domain=Domain.NL))
        tr = brain.think()
        assert int(tr.get("retrieval_tier1_count", 0)) >= 1
        va = generate_verifier_dataset(num_positive=8, num_unknown=8, num_contradiction=8, num_ungrounded=8, seed=101, store=st, model_config=mcfg)
        ca = {_eval_data._norm_claim(x.claim_text) for x in va}
        vb = generate_verifier_dataset(num_positive=8, num_unknown=8, num_contradiction=8, num_ungrounded=8, seed=202, store=st, model_config=mcfg, exclude_claims=ca)
        cb = {_eval_data._norm_claim(x.claim_text) for x in vb}
        assert len(ca) == len(va) and len(cb) == len(vb) and len(ca & cb) == 0

    # chat.py verifier_temperature load (.pt & .binpkg), clear on uncalibrated /import, invalid T 0-mutation & |C(x)|==0 parity.
    t_exp = (1.5, 2.0, 0.75)
    cal_pt = save_unified_checkpoint(tmp_path / "cal.pt", model=model, config_resolved=eff, conformal_q_hat=0.85, verifier_temperature=t_exp)
    bad_pt = tmp_path / "bad_t.pt"
    raw_pay = torch.load(cal_pt, map_location="cpu", weights_only=True)
    raw_pay["verifier_temperature"] = [0.0, 1.0, 1.0]
    torch.save(raw_pay, bad_pt)
    cal_pkg = tmp_path / "cal.binpkg"
    export_bundle.export_bundle(output=cal_pkg, db_dir=ont_dir, checkpoint=cal_pt, preset="bin-nano", variant="M1")
    uncal_pkg = _export_init_bundle(tmp_path, "uncal_t", preset="bin-nano", variant="M1")

    con, buf = _make_console()
    with chat.ChatSession(db_dir=tmp_path / "tchat", checkpoint=cal_pt, preset="bin-nano", variant="M1", device="cpu", console=con) as cs:
        assert cs.verifier_temperature == pytest.approx(t_exp) and cs.brain.verifier_temperature == pytest.approx(t_exp)
        cs.handle_line("Where is the cat?")
        cs.handle_line("/trace last")
        cs.handle_line("/stats")
        txt = buf.getvalue()
        assert txt.count("T=(1.500,2.000,0.750)") >= 2

        snap = {k: v.detach().cpu().clone() for k, v in cs.brain.model.state_dict().items()}
        with pytest.raises(ValueError):
            cs._apply_checkpoint(cs.brain.model, bad_pt)
        assert cs.verifier_temperature == pytest.approx(t_exp)
        assert all(torch.equal(v.detach().cpu(), snap[k]) for k, v in cs.brain.model.state_dict().items())

        assert cs.handle_line(f'/import "{uncal_pkg}"') is True
        assert cs.verifier_temperature is None and cs.brain.verifier_temperature is None
        assert cs.handle_line(f'/import "{cal_pkg}"') is True
        assert cs.verifier_temperature == pytest.approx(t_exp) and cs.brain.verifier_temperature == pytest.approx(t_exp)

        # Forced-logit parity: T=(0.25,1.0,1.0) turns raw [-1.0,2.5,2.5] at q_hat=0.85 into |C(x)|==0 abstain in both trace & act().
        cs.conformal_q_hat = cs.brain.conformal_q_hat = 0.85
        cs.verifier_temperature = cs.brain.verifier_temperature = (0.25, 1.0, 1.0)
        orig_fwd = cs.brain.model.forward
        fl = torch.tensor([[-1.0, 2.5, 2.5]], dtype=torch.float32)

        def _forced_fwd(*a: Any, **kw: Any) -> Any:
            return dataclasses.replace(orig_fwd(*a, **kw), p_ver=torch.sigmoid(fl), verifier_logits=fl)

        monkeypatch.setattr(cs.brain.model, "forward", _forced_fwd)
        act = cs.handle_turn("Where is the cat?")
        assert act.abstain is True and act.text_out == "I don't know."
        assert cs.last_trace is not None and cs.last_trace["conformal_set_size"] == 0 and cs.last_trace["verifier_decision"] == "abstain"


def test_ts04_compute_batch_loss_stage_grad_coverage_g1_to_g4(tmp_path: pathlib.Path) -> None:
    """TS-04: real compute_batch_loss gradient audit across G1..G4 loss stages on bin-nano M1."""
    res = resolve_cli_config(preset="bin-nano", variant="M1", device="cpu", seed=42, use_local_override=False)
    eff, mcfg = res.effective, res.model_config
    dev = torch.device("cpu")
    always_active = (
        "byte_encoder.",
        "prelude.",
        "fact_encoder.",
        "reasoning_core.shared_block.",
        "coda.",
        "construction_scorer.",
    )
    # Intentionally stage-gated modules expected to stay grad-None in earlier stages.
    stage_specs = (
        (
            "stage_0_grounding",
            False,
            False,
            False,
            always_active,
            (
                "reasoning_core.active_retrieval_head.",
                "reasoning_core.halting_gate.",
                "reasoning_core.world_model.",
                "verifier.",
                "local_window_attn.",
                "delta_memory.w_alpha",
                "delta_memory.w_beta",
                "delta_memory.w_k",
                "delta_memory.w_v",
            ),
        ),
        (
            "stage_1_reasoning",
            False,
            False,
            False,
            (*always_active, "reasoning_core.active_retrieval_head.", "reasoning_core.halting_gate."),
            (
                "reasoning_core.world_model.",
                "verifier.",
                "local_window_attn.",
                "delta_memory.w_alpha",
                "delta_memory.w_beta",
                "delta_memory.w_k",
                "delta_memory.w_v",
            ),
        ),
        (
            "stage_2_calibration",
            True,
            False,
            True,
            (
                *always_active,
                "reasoning_core.active_retrieval_head.",
                "reasoning_core.halting_gate.",
                "delta_memory.",
                "local_window_attn.",
                "verifier.",
            ),
            ("reasoning_core.world_model.",),
        ),
        (
            "stage_3_interactive",
            True,
            True,
            True,
            (
                *always_active,
                "reasoning_core.active_retrieval_head.",
                "reasoning_core.halting_gate.",
                "delta_memory.",
                "local_window_attn.",
                "verifier.",
                "reasoning_core.world_model.",
            ),
            (),
        ),
    )

    with MemoryStore(tmp_path / "b.db", tmp_path / "u.db", model_config=mcfg, preset_name="bin-nano") as store:
        store.load_seed_dir(SEED_DIR)
        gen = make_curriculum_generator(store, eff, model_config=mcfg, seed=42)
        ex_l1, _ = gen.generate_level_1(2, split="train", seed=42)
        ex_l3, _ = gen.generate_level_3(2, split="train", seed=42)
        recall_ep = generate_associative_recall_episode(
            num_turns=4, num_queries=1, lang=Lang.EN, seed=42,
            include_world_snapshots=False, store=store, model_config=mcfg, allow_short_debug=True,
        )
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(42)
            model = build_variant_model(eff).to(dev).train()
        coll = SurfaceBatchCollator(store, eff, model=model)
        exs = [ex_l1[0], ex_l3[0], ex_l3[1]]
        batch = _train_helpers.ensure_fallback_facts(coll.collate_curriculum(exs), store, coll)
        mt_ctx = _train_helpers.build_multiturn_context(
            model, coll, recall_ep, step_idx=1, batch_size=len(exs),
            window_turns=int(eff.memory.local_window_turns), device=dev,
        )
        jepa_pair = _train_helpers.collate_jepa_pair(coll, recall_ep, step_idx=1, batch_size=len(exs))

        # Parameters that receive finite (typically 0.0) gradients by mathematical design here:
        # - concept_encoder.w_id.weight (CR-09): zero input when seed concepts have NULL embed.
        # - construction_scorer.score_head.bias: shared scalar bias cancels out in softmax CE & pairwise SimPO.
        shift_or_optional_zero = {"concept_encoder.w_id.weight", "construction_scorer.score_head.bias"}
        named = dict(model.named_parameters())
        union_nonzero: set[str] = set()
        for stage_key, use_mt, use_jp, use_delta, active_prefixes, gated_prefixes in stage_specs:
            model.zero_grad(set_to_none=True)
            weights = mcfg.loss_stages[stage_key]
            fwd_kw = {
                "fixed_steps": 3,
                "tbptt_steps_override": 3,
                "enable_halting": False,
                "enable_delta_update": use_delta,
            }
            comps, _ = _train_helpers.compute_batch_loss(
                model, batch, weights, store=store, eff=eff, forward_kwargs=fwd_kw,
                smoke=True,
                multiturn_ctx=(mt_ctx if use_mt else None),
                jepa_pair=(jepa_pair if use_jp else None),
            )
            total, _ = compute_staged_loss(comps, weights)
            assert torch.isfinite(total), f"Non-finite total loss in {stage_key}"
            total.backward()

            for pname, param in named.items():
                if param.grad is not None:
                    assert torch.isfinite(param.grad).all(), f"Non-finite grad for {pname} in {stage_key}"
                    if float(param.grad.abs().max().item()) > 0.0:
                        union_nonzero.add(pname)

            for pfx in active_prefixes:
                matched = [n for n in named if n.startswith(pfx)]
                assert matched, f"Missing parameters for prefix {pfx!r}"
                dead = [
                    n for n in matched
                    if named[n].grad is None
                    or (n not in shift_or_optional_zero and float(named[n].grad.abs().max().item()) == 0.0)
                ]
                assert not dead, f"Expected active grads in {stage_key} for {pfx!r}, dead={dead}"

            for pfx in gated_prefixes:
                matched = [n for n in named if n.startswith(pfx)]
                assert matched, f"Missing stage-gated parameters for prefix {pfx!r}"
                leaked = [n for n in matched if named[n].grad is not None]
                assert not leaked, f"Expected stage-gated grad=None in {stage_key} for {pfx!r}, got={leaked}"

        uncovered = set(named) - union_nonzero
        assert uncovered <= shift_or_optional_zero, f"Parameters never received non-zero grad across G1..G4: {sorted(uncovered)}"
        for opt_name in shift_or_optional_zero:
            if opt_name in named:
                assert named[opt_name].grad is not None
                assert torch.isfinite(named[opt_name].grad).all()


def test_ts05_train_eval_chat_alignment_and_slot_pointer_decode(tmp_path: pathlib.Path) -> None:
    """TS-05: Train<->Eval<->Chat tensor/calibration parity, _decode_slot_pointers indexing, NaN export & reset."""
    res = resolve_cli_config(preset="bin-nano", variant="M1", device="cpu", seed=42)
    eff, mcfg = res.effective, res.model_config
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(505)
        model = build_variant_model(eff).eval()

    t_exp = (1.5, 2.0, 0.75)
    q_exp = 0.72
    cal_pt = save_unified_checkpoint(
        tmp_path / "ts05_cal.pt",
        model=model,
        config_resolved=eff,
        conformal_q_hat=q_exp,
        verifier_temperature=t_exp,
    )
    other_pt = save_unified_checkpoint(tmp_path / "ts05_other_uncal.pt", model=model, config_resolved=eff)
    uncal_pkg = _export_init_bundle(tmp_path, "ts05_uncal", preset="bin-nano", variant="M1")

    align_dir = tmp_path / "align_db"
    chat_dir = tmp_path / "chat_db"
    chat_dir.mkdir(parents=True, exist_ok=True)
    with MemoryStore(align_dir / "base_knowledge.db", align_dir / "user_memory.db", model_config=mcfg, preset_name="bin-nano") as store:
        store.load_seed_dir(SEED_DIR)
        store.add_semantic_fact("CONCEPT:cat", "AT_IN", "CONCEPT:box", fact_kind="TRANSIENT", status="VERIFIED")
        store.safe_snapshot(chat_dir / "base_knowledge.db", which="base")
        store.safe_snapshot(chat_dir / "user_memory.db", which="user")

        coll = SurfaceBatchCollator(store, eff, model=model)
        eval_brain = BinBrain(model, store=store, device="cpu", conformal_q_hat=q_exp, verifier_temperature=t_exp)
        con, _ = _make_console()
        with chat.ChatSession(
            db_dir=chat_dir, checkpoint=cal_pt, preset="bin-nano", variant="M1",
            device="cpu", session_id="ts05_sess", console=con,
        ) as cs:
            assert cs.conformal_q_hat == pytest.approx(q_exp)
            assert cs.verifier_temperature == pytest.approx(t_exp)
            for lang, text in ((Lang.EN, "Where is the cat?"), (Lang.VI, "Con mèo ở đâu?")):
                padded = coll._pad_surfaces([coll.analyze_text(text, lang)], {})
                obs = Observation(text=text, lang=lang, domain=Domain.NL)
                eval_brain.reset(episode_id=f"ts05_{lang.name}")
                eval_brain.default_target_lang = lang
                eval_brain.observe(obs)
                assert eval_brain._pending_inputs is not None
                for key in ("surf_bytes", "surf_mask", "cand_closed_ids", "cand_concept_vecs", "cand_mask"):
                    assert torch.equal(eval_brain._pending_inputs[key].cpu(), padded[key].cpu()), (lang.name, key)

                eval_brain.think()
                eval_act = eval_brain.act()
                eval_out = eval_brain._last_output
                assert eval_out is not None and eval_out.verifier_logits is not None
                scaled_p = apply_temperature_scaling(eval_out.verifier_logits[0], t_exp, from_logits=True).detach().cpu().tolist()

                cs.brain.reset(episode_id=f"ts05_{lang.name}")
                cs.brain.default_target_lang = lang
                chat_act = cs.handle_turn(text)
                assert cs.last_trace is not None
                assert chat_act.trace["predicted_intent"] == eval_act.trace["predicted_intent"]
                assert chat_act.trace["verifier_decision"] == eval_act.trace["verifier_decision"]
                assert chat_act.trace["conformal_set_size"] == eval_act.trace["conformal_set_size"]
                assert chat_act.graph == eval_act.graph and chat_act.text_out == eval_act.text_out
                assert [
                    float(cs.last_trace["p_known"]),
                    float(cs.last_trace["p_consistent"]),
                    float(cs.last_trace["p_grounded"]),
                ] == pytest.approx(scaled_p, abs=1e-5)

            # Direct _decode_slot_pointers step-index alignment against encode_target_graph_sequence.
            vocab = model.coda.vocab
            vs = vocab.vocab_size
            m_slots = eff.structure.max_entity_slots
            ref_graph = BinGraph(
                Domain.NL,
                Intent.ASSERT,
                (
                    GraphNode(0, NodeKind.ENTITY, "CONCEPT:cat"),
                    GraphNode(2, NodeKind.ENTITY, "CONCEPT:box"),
                ),
                (),
                source_lang=Lang.EN,
                target_lang=Lang.EN,
            )
            di, tg, ph = encode_target_graph_sequence(ref_graph, vocab, max_entity_slots=m_slots, input_graph=ref_graph)
            ptr_positions = [idx for idx, phase in enumerate(ph) if phase == "PTR_SLOT"]
            assert ptr_positions == [3, 5]
            assert (tg[3], tg[5]) == (vs + 0, vs + 2)

            assert eval_brain._last_output is not None
            out = eval_brain._last_output
            seen_dec: list[list[int]] = []
            seen_probs: list[torch.Tensor] = []
            orig_coda_fwd = model.coda.forward

            def _spy_coda(*args: Any, **kwargs: Any) -> Any:
                seen_dec.append(kwargs["dec_input_ids"][0].detach().cpu().tolist())
                co = orig_coda_fwd(*args, **kwargs)
                seen_probs.append(co.probs_combined[0].detach().float().cpu())
                return co

            model.coda.forward = _spy_coda  # type: ignore[method-assign]
            try:
                with torch.no_grad():
                    decoded_ptrs = eval_brain._decode_slot_pointers(
                        out, Intent.ASSERT, Lang.EN, [0, 2], {0: NodeKind.ENTITY, 2: NodeKind.ENTITY},
                    )
            finally:
                model.coda.forward = orig_coda_fwd  # type: ignore[method-assign]
            assert len(seen_dec) == 1 and seen_dec[0] == di[:6]
            assert decoded_ptrs == {
                0: int(seen_probs[0][3].argmax().item()),
                2: int(seen_probs[0][5].argmax().item()),
            }

            # Verify _decode_graph handles marker-None, internal slot copy & external fact copy via slot_tokens.
            valid = [m for m, ok in enumerate(out.node_mask[0].tolist()) if ok]
            pres = out.prelude_out.slot_presence_logits[0].detach().cpu().float().tolist()
            active = sorted([m for m in valid if pres[m] > 0.0] or [max(valid, key=lambda m: pres[m])])
            s0 = active[0]
            s_src = valid[-1]
            slot_concepts = {m: f"CONCEPT:slot_{m}" for m in valid}
            facts = [{"dst_id": "CONCEPT:ext_target"}]
            obs_en = Observation(text="cat", lang=Lang.EN, domain=Domain.NL)
            g_none = eval_brain._decode_graph(out, obs_en, Lang.EN, Lang.EN, slot_concepts, facts, None, slot_tokens={s0: vocab.copy_slot_marker_id})
            g_int = eval_brain._decode_graph(out, obs_en, Lang.EN, Lang.EN, slot_concepts, facts, None, slot_tokens={s0: vs + s_src})
            g_ext = eval_brain._decode_graph(out, obs_en, Lang.EN, Lang.EN, slot_concepts, facts, None, slot_tokens={s0: vs + m_slots})
            assert {n.slot_id: n.concept_id for n in g_none.nodes}[s0] is None
            assert {n.slot_id: n.concept_id for n in g_int.nodes}[s0] == f"CONCEPT:slot_{s_src}"
            assert {n.slot_id: n.concept_id for n in g_ext.nodes}[s0] == "CONCEPT:ext_target"

            # Uncalibrated /import clears both conformal_q_hat and verifier_temperature (SC-05).
            assert cs.handle_line(f'/import "{uncal_pkg}"') is True
            assert cs.conformal_q_hat is None and cs.brain.conformal_q_hat is None
            assert cs.verifier_temperature is None and cs.brain.verifier_temperature is None

            # Restore calibrated state before exiting so session persistence writes conformal_q_hat=q_exp.
            cs._apply_checkpoint(cs.brain.model, cal_pt)
            cs.brain.conformal_q_hat = cs.conformal_q_hat
            cs.brain.verifier_temperature = cs.verifier_temperature
            assert cs.conformal_q_hat == pytest.approx(q_exp)

        # Reopening the same session_id with a different uncalibrated checkpoint must discard stale q_hat (SC-05).
        con2, _ = _make_console()
        with chat.ChatSession(
            db_dir=chat_dir, checkpoint=other_pt, preset="bin-nano", variant="M1",
            device="cpu", session_id="ts05_sess", console=con2,
        ) as cs2:
            assert cs2.conformal_q_hat is None and cs2.brain.conformal_q_hat is None
            assert cs2.verifier_temperature is None and cs2.brain.verifier_temperature is None

        # export_bundle rejects non-finite (NaN / Inf) weight tensors (SC-14).
        for tag, bad_val in (("nan", float("nan")), ("inf", float("inf"))):
            bad_ckpt = tmp_path / f"bad_{tag}.pt"
            torch.save({"model_state_dict": {"w": torch.tensor([1.0, bad_val])}}, bad_ckpt)
            with pytest.raises(ValueError, match=r"(?i)nan|inf|finite"):
                export_bundle.export_bundle(
                    output=tmp_path / f"bad_{tag}.binpkg",
                    db_dir=align_dir,
                    checkpoint=bad_ckpt,
                    preset="bin-nano",
                    variant="M1",
                )
