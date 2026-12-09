"""Sequential staged curriculum trainer ``G0 -> G4`` for ``bin`` (``B0 / B1 / B2 / M1``).

Implements ``docs/PLAN.md`` §4–5 and ``docs/AI_RESEARCH_FOUNDATIONS.md`` §3.3 & §4.5.
Enforces ``num_workers = 0``, ``include_world_snapshots = False``, ``weights_only=True``
atomic checkpoints, full step budgets on ``G2/G3`` (no premature early-stopping before
grokking), calibrated binary-verifier ``conformal_q_hat`` + separate ``intent_q_hat``,
and clean ``.close()`` on ``SleepTrainer`` and ``MemoryStore``.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import math
import os
import pathlib
import random
import sys
import time
import uuid
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import yaml
from rich.console import Console
from rich.table import Table

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts import _train_helpers as _TH  # noqa: E402
from scripts._common import (  # noqa: E402
    DEFAULT_INCLUDE_WORLD_SNAPSHOTS,
    DEFAULT_NUM_WORKERS,
    SUPPORTED_ABLATIONS,
    LoadedCheckpoint,
    SurfaceBatchCollator,
    apply_mup_logit_scale,
    capture_rng_state,
    check_checkpoint_config_compat,
    encode_batch_facts,
    ensure_repo_root,
    extract_mup_settings,
    extract_verifier_sizes,
    is_der_pp_enabled,
    load_unified_checkpoint,
    make_curriculum_generator,
    normalize_verifier_temperature,
    open_memory_store,
    parse_pack_args,
    resolve_cli_config,
    restore_rng_state,
    save_unified_checkpoint,
    temporary_memory_store,
    temporary_store_overlay,
)

_build_multiturn_context = _TH.build_multiturn_context
_calibrate_conformal = _TH.calibrate_conformal
_chunk_examples = _TH.chunk_examples
_clone_sd_preserving_ties = _TH.clone_sd_preserving_ties
_collate_jepa_pair = _TH.collate_jepa_pair
_compute_batch_loss = _TH.compute_batch_loss
_compute_rlvr_term = _TH.compute_rlvr_term
_ensure_fallback_facts = _TH.ensure_fallback_facts
_eval_composite_metrics = _TH.eval_composite_metrics
_eval_intent_accuracy_batches = _TH.eval_intent_accuracy_batches
_weight_frobenius_norm = _TH.weight_frobenius_norm
from src.config import EffectiveConfig, ModelConfig  # noqa: E402
from src.core.baselines import VARIANT_NAMES, build_variant_model, count_parameters  # noqa: E402
from src.core.dynamic_embed import mup_width_mult  # noqa: E402
from src.env.curriculum.g3_eval import (  # noqa: E402
    VerifierExample,
    generate_associative_recall_episode,
    generate_verifier_dataset,
    render_frame,
)
from src.env.curriculum.models import (  # noqa: E402
    ContextTurn,
    _extract_frame_combo_triples,
    _extract_split_combo_triples,
)
from src.env.curriculum_gen import CurriculumBundle, CurriculumExample  # noqa: E402
from src.env.mini_world import MiniWorld  # noqa: E402
from src.experiment import (  # noqa: E402
    append_jsonl,
    configure_torch_runtime,
    create_run_dir,
    get_git_revision,
    save_checkpoint_atomic,
)
from src.learning.formula_inducer import FormulaInducer, ObservedUtterance  # noqa: E402
from src.learning.plasticity import WSDScheduler  # noqa: E402
from src.learning.replay import PrioritizedReplayManager, ReplayRecord  # noqa: E402
from src.learning.sleep_trainer import SleepTrainer, make_g0_sanity_config  # noqa: E402
from src.memory.store import MemoryStore  # noqa: E402
from src.representation.frames import FrameArgument, FrameEntity, SemanticFrame  # noqa: E402
from src.representation.graph import EdgeType, Intent, Lang, NodeKind  # noqa: E402
from src.representation.realizer import SurfaceRealizer  # noqa: E402
from src.representation.surface_common import clear_store_cache, scoped_store_cache  # noqa: E402
from src.utils import require_finite_float, require_strict_int  # noqa: E402

STAGE_ORDER: tuple[str, ...] = ("G0", "G1", "G2", "G3", "G4")
STAGE_TO_LOSS: dict[str, str] = {
    "G0": "stage_0_grounding",
    "G1": "stage_0_grounding",
    "G2": "stage_1_reasoning",
    "G3": "stage_2_calibration",
    "G4": "stage_3_interactive",
}
LOSS_TO_STAGE: dict[str, str] = {
    "stage_0_grounding": "G1",
    "stage_1_reasoning": "G2",
    "stage_2_calibration": "G3",
    "stage_3_interactive": "G4",
}
DEFAULT_FULL_STEPS: dict[str, int] = {"G0": 150, "G1": 400, "G2": 600, "G3": 400, "G4": 80}
DEFAULT_SMOKE_STEPS: dict[str, int] = {"G0": 2, "G1": 2, "G2": 2, "G3": 2, "G4": 2}
DEFAULT_D_BASE: int = 128


# --- CLI parsing & resume compatibility helpers ---


def parse_stages_arg(raw: str) -> list[str]:
    """Parse stage spec like ``'G0,G1,G2,G3,G4'``, ``'G0-G4'``, or ``'G0,G2-G4'``."""
    out: list[str] = []
    for part in str(raw).split(","):
        tok = part.strip().upper()
        if not tok:
            continue
        if "-" in tok:
            lo, hi = (b.strip() for b in tok.split("-", 1))
            if lo not in STAGE_ORDER or hi not in STAGE_ORDER:
                raise ValueError(f"Unknown stage range {tok!r}; valid stages: {list(STAGE_ORDER)}")
            i0, i1 = STAGE_ORDER.index(lo), STAGE_ORDER.index(hi)
            if i1 < i0:
                raise ValueError(f"Descending stage range {tok!r} is invalid")
            for st in STAGE_ORDER[i0 : i1 + 1]:
                if st not in out:
                    out.append(st)
        elif tok in STAGE_ORDER:
            if tok not in out:
                out.append(tok)
        else:
            raise ValueError(f"Unknown stage {tok!r}; valid stages: {list(STAGE_ORDER)}")
    if not out:
        raise ValueError("At least one training stage must be selected")
    return out


def parse_steps_arg(raw: str | None, stages: Sequence[str], *, smoke: bool, sleep_steps: int | None = None) -> dict[str, int]:
    """Parse ``--steps`` as either a single int or per-stage ``'G0:5,G1:10'`` mapping."""
    base = dict(DEFAULT_SMOKE_STEPS if smoke else DEFAULT_FULL_STEPS)
    if not smoke and sleep_steps is not None:
        base["G4"] = int(sleep_steps)
    if raw is None or not str(raw).strip():
        return {s: base[s] for s in stages}
    text = str(raw).strip()
    if ":" not in text:
        try:
            n = require_strict_int(int(text), "steps", minimum=1)
        except ValueError as exc:
            raise ValueError(f"Invalid --steps integer {raw!r}") from exc
        return {s: n for s in stages}
    overrides: dict[str, int] = {}
    for part in text.split(","):
        tok = part.strip()
        if not tok:
            continue
        if ":" not in tok:
            raise ValueError(f"Invalid per-stage --steps entry {tok!r}; expected STAGE:INT")
        st_raw, val_raw = tok.split(":", 1)
        st = st_raw.strip().upper()
        if st not in STAGE_ORDER:
            raise ValueError(f"Unknown stage {st!r} in --steps; valid: {list(STAGE_ORDER)}")
        try:
            overrides[st] = require_strict_int(int(val_raw.strip()), f"steps[{st}]", minimum=1)
        except ValueError as exc:
            raise ValueError(f"Invalid step count for {st!r}: {val_raw!r}") from exc
    return {s: overrides.get(s, base[s]) for s in stages}


def build_arg_parser() -> argparse.ArgumentParser:
    """Create the CLI argument parser for ``scripts/train_curriculum.py``."""
    p = argparse.ArgumentParser(description="Run sequential staged G0 -> G4 curriculum training for bin.")
    p.add_argument("--stages", default=None, help="Stages to run (e.g. G0,G1,G2,G3,G4 or G0-G4). Default: G0-G4 (or remaining on --resume).")
    p.add_argument("--preset", default=None, help="Model preset override (bin-nano|bin-tiny|bin-base|bin-small|bin-medium).")
    p.add_argument("--variant", choices=VARIANT_NAMES, default=None, help="Ablation variant (B0|B1|B2|M1).")
    p.add_argument("--profile", default=None, help="Hardware profile override (auto|cpu-debug|rtx3050-6gb|...).")
    p.add_argument("--device", default=None, help="Device override (auto|cuda|cpu|cuda:<idx>).")
    p.add_argument("--steps", default=None, help="Step budget: single int (e.g. 20) or per-stage map (e.g. G0:5,G1:10).")
    p.add_argument("--batch-size", type=int, default=None, help="Optional batch size override.")
    mup_grp = p.add_mutually_exclusive_group()
    mup_grp.add_argument("--use-mup", dest="use_mup", action="store_true", default=None, help="Enable muP initialization & 1/m AdamW LR scaling.")
    mup_grp.add_argument("--no-mup", dest="use_mup", action="store_false", default=None, help="Explicitly disable muP scaling.")
    p.add_argument("--d-base", type=int, default=None, help=f"muP base width proxy (default: {DEFAULT_D_BASE} for bin-nano, or inherited on --resume).")
    p.add_argument("--resume", default=None, help="Resume from checkpoint path (e.g. stable.pt) or run directory.")
    p.add_argument("--allow-unsafe-pickle", action="store_true", help="Allow weights_only=False only when resuming a trusted legacy .pt checkpoint.")
    p.add_argument("--seed", type=int, default=None, help="Random seed override.")
    p.add_argument("--tag", default=None, help="Optional tag appended to runs/<run_id>/.")
    p.add_argument("--runs-dir", default=None, help="Root runs directory (default: paths.yaml storage.runs_dir).")
    p.add_argument("--db-dir", default=None, help="Dual-SQLite directory (default: temp store in --smoke, else paths.yaml).")
    p.add_argument("--seed-dir", default=None, help="Optional seed JSON directory override.")
    p.add_argument("--pack", action="append", default=None, help="Optional read-only .db knowledge pack path (repeatable/comma-separated).")
    p.add_argument("--ablation", action="append", default=None, help=f"Ablation flag (repeatable/comma-separated): {', '.join(SUPPORTED_ABLATIONS)}.")
    p.add_argument("--sleep-schedule", choices=("quick", "standard", "deep"), default="quick", help="Sleep schedule used in G4 Wake-Sleep cycle.")
    p.add_argument("--ver-n", type=int, default=None, help="G3 verifier train examples per class (default: 80 full = 320 total, 2 smoke).")
    p.add_argument("--ver-cal-n", type=int, default=None, help="G3 verifier calibration examples per class (default: 80 full = 320 total, 4 smoke).")
    p.add_argument("--distractors", type=int, default=0, help="Distractor facts injected for L3 world scenarios.")
    p.add_argument("--delta-alpha-bias", type=float, default=3.9, help="Initial delta_memory.w_alpha.bias on fresh non-resumed runs (default: 3.9).")
    p.add_argument("--dry-run", action="store_true", help="Resolve config & print stage plan without creating files or training.")
    p.add_argument("--smoke", action="store_true", help="Fast tiny dataset + 2 steps/stage end-to-end smoke mode.")
    return p


def _canonical_gate(raw_stage: str, raw_loss_stage: str = "") -> str:
    st = str(raw_stage or "").strip()
    if (up := st.upper()) in STAGE_ORDER:
        return up
    if (mapped := LOSS_TO_STAGE.get(st.lower())) is not None:
        return mapped
    return LOSS_TO_STAGE.get(str(raw_loss_stage or "").strip().lower(), "")


def _completed_from_ckpt(ckpt: LoadedCheckpoint | None) -> list[str]:
    if ckpt is None:
        return []
    raw = ckpt.metadata.get("completed_stages")
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        seen = {str(s).strip().upper() for s in raw}
        return [s for s in STAGE_ORDER if s in seen]
    gate = _canonical_gate(ckpt.stage, ckpt.loss_stage)
    if gate in STAGE_ORDER:
        idx = STAGE_ORDER.index(gate)
        end = idx + 1 if bool(ckpt.metadata.get("stage_completed", False)) else idx
        return list(STAGE_ORDER[:end])
    return []


def _resolve_resume_stages(explicit_stages: str | None, ckpt: LoadedCheckpoint | None) -> list[str]:
    if explicit_stages is not None:
        return parse_stages_arg(explicit_stages)
    if ckpt is None:
        return list(STAGE_ORDER)
    gate = _canonical_gate(ckpt.stage, ckpt.loss_stage)
    done = set(_completed_from_ckpt(ckpt))
    if isinstance(ckpt.metadata.get("completed_stages"), Sequence) and not isinstance(ckpt.metadata.get("completed_stages"), (str, bytes)):
        rem = [s for s in STAGE_ORDER if s not in done]
        if gate in STAGE_ORDER and not bool(ckpt.metadata.get("stage_completed", False)) and gate not in rem:
            rem.insert(0, gate)
        return rem if rem else [STAGE_ORDER[-1]]
    if gate not in STAGE_ORDER:
        return list(STAGE_ORDER)
    idx = STAGE_ORDER.index(gate)
    if bool(ckpt.metadata.get("stage_completed", False)):
        return list(STAGE_ORDER[idx + 1 :]) if idx + 1 < len(STAGE_ORDER) else [STAGE_ORDER[-1]]
    return list(STAGE_ORDER[idx:])


def _validate_resume_compat(
    ckpt: LoadedCheckpoint, eff: EffectiveConfig, *, use_mup_cli: bool | None, d_base_cli: int | None, console: Console,
) -> tuple[bool, int]:
    """Validate checkpoint preset/variant/ablations/muP BEFORE creating any run directory."""
    model_errs, train_errs = check_checkpoint_config_compat(ckpt.config_resolved, eff, context="Resume")
    if all_errs := [*model_errs, *train_errs]:
        raise ValueError(all_errs[0])
    ckpt_mup, ckpt_db = extract_mup_settings(ckpt)
    if use_mup_cli is None:
        use_mup = bool(ckpt_mup) if ckpt_mup is not None else False
        if ckpt_mup is True:
            console.print(f"[yellow]Note:[/yellow] inherited use_mup=True (d_base={ckpt_db or DEFAULT_D_BASE}) from checkpoint.")
    else:
        if ckpt_mup is not None and bool(use_mup_cli) != ckpt_mup:
            raise ValueError(f"Resume muP mismatch: checkpoint has use_mup={ckpt_mup}, CLI requested use_mup={bool(use_mup_cli)}")
        use_mup = bool(use_mup_cli)
    if d_base_cli is None:
        d_base = int(ckpt_db) if ckpt_db is not None else DEFAULT_D_BASE
    else:
        d_base = require_strict_int(d_base_cli, "d_base", minimum=1)
        if ckpt_db is not None and d_base != ckpt_db:
            raise ValueError(f"Resume d_base mismatch: checkpoint has d_base={ckpt_db}, CLI requested d_base={d_base}")
    return use_mup, d_base


def _atomic_write_yaml(path: pathlib.Path, data: Mapping[str, Any]) -> None:
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")
    text = yaml.safe_dump(dict(data), sort_keys=False, allow_unicode=True)
    try:
        with tmp.open("w", encoding="utf-8") as fh:
            fh.write(text)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def _capture_local_rng(rng: random.Random) -> tuple[int, list[int], float | None]:
    st = rng.getstate()
    return (int(st[0]), [int(x) for x in st[1]], None if st[2] is None else float(st[2]))


def _restore_local_rng(rng: random.Random, raw: Any) -> None:
    if isinstance(raw, (list, tuple)) and len(raw) == 3 and isinstance(raw[1], (list, tuple)):
        rng.setstate((int(raw[0]), tuple(int(x) for x in raw[1]), None if raw[2] is None else float(raw[2])))


# --- Checkpoint snapshot / restore & curriculum bundle helpers ---


def _restore_trainer_from_ckpt(
    trainer: SleepTrainer, ckpt: LoadedCheckpoint, *, use_mup: bool, d_base: int, console: Console,
) -> tuple[float | None, float | None, tuple[float, float, float] | None, str]:
    """Restore model weights, EMA, muP readout scale, optimizer, scaler, CBP, step, and RNG."""
    trainer.model.load_state_dict(ckpt.model_state_dict, strict=True)
    apply_mup_logit_scale(trainer.model, use_mup=use_mup, d_base=d_base, d_model=trainer.cfg.preset.d_model)
    if trainer.ema is not None:
        if ckpt.ema_meta is not None:
            trainer.ema.load_state_dict(ckpt.ema_meta)
        elif ckpt.ema_state_dict is not None:
            for k, v in ckpt.ema_state_dict.items():
                if k in trainer.ema.shadow and trainer.ema.shadow[k].shape == v.shape:
                    trainer.ema.shadow[k].copy_(v.to(device=trainer.ema.shadow[k].device, dtype=torch.float32))
        else:
            trainer.ema.load_from(trainer.model)
    if ckpt.optimizer_state_dict is not None:
        try:
            trainer.optimizer.state.clear()
            trainer.optimizer.load_state_dict(ckpt.optimizer_state_dict)
        except (ValueError, RuntimeError) as exc:
            console.print(f"[yellow]Warning:[/yellow] skipped optimizer state restore ({exc})")
    if trainer.scaler is not None and ckpt.scaler_state_dict is not None:
        trainer.scaler.load_state_dict(ckpt.scaler_state_dict)
    if trainer.cbp is not None and ckpt.cbp_state_dict is not None:
        with contextlib.suppress(ValueError, KeyError):
            trainer.cbp.load_state_dict(ckpt.cbp_state_dict)
    trainer.global_step = int(ckpt.step)
    trainer.best_score = ckpt.best_score
    if ckpt.loss_stage in trainer.available_loss_stages:
        trainer.set_loss_stage(ckpt.loss_stage)
    if ckpt.rng_state is not None:
        restore_rng_state(ckpt.rng_state)
    return ckpt.conformal_q_hat, ckpt.intent_q_hat, ckpt.verifier_temperature, _canonical_gate(ckpt.stage, ckpt.loss_stage)


def _build_curriculum_bundle(store: MemoryStore, eff: EffectiveConfig, model_cfg: ModelConfig, *, smoke: bool, distractors: int) -> CurriculumBundle:
    gen = make_curriculum_generator(store, eff, model_config=model_cfg, seed=eff.runtime.seed, distractor_count=distractors)
    if smoke:
        return gen.generate_bundle(
            seed=eff.runtime.seed, train_counts={0: 4, 1: 4, 2: 6, 3: 4}, eval_id_counts={0: 2, 1: 2, 2: 2, 3: 2},
            eval_ood_pairs=4, calibration_size=8, mlc_train_episodes=1, mlc_eval_episodes=1,
            distractor_count=distractors, include_world_snapshots=DEFAULT_INCLUDE_WORLD_SNAPSHOTS,
        )
    return gen.generate_bundle(
        seed=eff.runtime.seed, train_counts={0: 24, 1: 32, 2: 32, 3: 24}, eval_id_counts={0: 8, 1: 12, 2: 12, 3: 8},
        eval_ood_pairs=20, calibration_size=40, mlc_train_episodes=3, mlc_eval_episodes=2,
        distractor_count=distractors, include_world_snapshots=DEFAULT_INCLUDE_WORLD_SNAPSHOTS,
    )


def _frames_from_recall_query(q: Any, *, max_slots: int, max_depth: int) -> tuple[SemanticFrame, Any, SemanticFrame] | None:
    """Reconstruct matching ``(input_frame, input_graph, target_frame)`` from a ``RecallQuery``."""
    eg = q.expected_graph
    by_sid = {int(n.slot_id): n for n in eg.nodes if n.kind != NodeKind.PAD}
    th_edge = next((e for e in eg.edges if e.edge_type == EdgeType.THEME and int(e.dst) in by_sid), None)
    if th_edge is None:
        return None
    pred_node = by_sid.get(int(th_edge.src)) or by_sid.get(0)
    pred_cid = str(pred_node.concept_id) if (pred_node is not None and pred_node.concept_id) else "CONCEPT:at_in"

    def _to_fe(sid: int) -> FrameEntity:
        nd = by_sid[sid]
        props = tuple(
            str(by_sid[int(e.dst)].concept_id)
            for e in eg.edges
            if int(e.src) == sid and e.edge_type == EdgeType.HAS_PROP and int(e.dst) in by_sid and by_sid[int(e.dst)].concept_id
        )
        return FrameEntity(concept_id=nd.concept_id, kind=nd.kind, modifiers=int(nd.modifiers), literal_value=nd.literal_value, properties=props)

    th_fe = _to_fe(int(th_edge.dst))
    q_var = FrameEntity(kind=NodeKind.QUERY_VAR, is_query=True)
    qf = SemanticFrame(intent=Intent.ASK_WH, predicate="CONCEPT:at_in", arguments=(FrameArgument(EdgeType.THEME, th_fe), FrameArgument(EdgeType.LOCATION, q_var)), source_lang=q.lang, target_lang=q.lang)
    q_gr = qf.to_bin_graph(max_entity_slots=max_slots, max_frame_depth=max_depth)
    loc_edge = next((e for e in eg.edges if e.edge_type == EdgeType.LOCATION and int(e.dst) in by_sid), None)
    if loc_edge is None:
        loc_edge = next((e for e in eg.edges if e.edge_type not in (EdgeType.NO_EDGE, EdgeType.THEME, EdgeType.HAS_PROP) and int(e.dst) in by_sid), None)
    af_args = (FrameArgument(EdgeType.THEME, th_fe), FrameArgument(EdgeType.LOCATION, _to_fe(int(loc_edge.dst)))) if loc_edge is not None else (FrameArgument(EdgeType.THEME, th_fe),)
    af = SemanticFrame(intent=eg.intent, predicate=pred_cid, arguments=af_args, source_lang=q.lang, target_lang=q.lang)
    return qf, q_gr, af


def _build_v4_aux_train_pools(
    store: MemoryStore,
    eff: EffectiveConfig,
    model_cfg: ModelConfig,
    bundle: CurriculumBundle,
    *,
    seed: int,
) -> tuple[list[CurriculumExample], list[CurriculumExample], list[CurriculumExample], list[CurriculumExample]]:
    """Build strictly disjoint auxiliary L1/L2/L3 and multi-turn WST/AR training pools."""
    forbidden_sigs: set[str] = set()
    forbidden_pairs: set[tuple[str, str]] = set()
    for sp in (bundle.eval_id, bundle.eval_ood, bundle.calibration):
        forbidden_sigs.update(sp.signatures)
        for ex in sp.examples:
            if ex.signature:
                forbidden_sigs.add(ex.signature)
            forbidden_pairs.add((ex.input_text, ex.target_text))
    reserved_sigs = set(forbidden_sigs) | set(bundle.train.signatures)
    forbidden_ck: set[tuple[str, str, str]] = (
        set(bundle.held_out_combo_keys)
        | set(bundle.eval_id.combo_keys)
        | set(bundle.eval_ood.combo_keys)
        | set(bundle.calibration.combo_keys)
        | set(_extract_split_combo_triples(bundle.eval_ood))
    )

    aux_seed = int(seed) + 300_000
    base_gen = make_curriculum_generator(store, eff, model_config=model_cfg, seed=int(seed), distractor_count=0)
    _, eid_part, ood_part, cal_part = base_gen._partition_combo_universe(int(seed))
    forbidden_ck.update(sp.combo_key for sp in (*eid_part, *ood_part, *cal_part))
    cal_ev_sp = base_gen.generate_calibration_split(
        size=200, seed=int(seed) + 202,
        exclude_signatures=set(reserved_sigs), exclude_combo_keys=forbidden_ck,
        include_world_snapshots=DEFAULT_INCLUDE_WORLD_SNAPSHOTS,
    )
    forbidden_sigs.update(cal_ev_sp.signatures)
    reserved_sigs.update(cal_ev_sp.signatures)
    for ex in cal_ev_sp.examples:
        if ex.signature:
            forbidden_sigs.add(ex.signature)
            reserved_sigs.add(ex.signature)
        forbidden_pairs.add((ex.input_text, ex.target_text))
    aux_gen = make_curriculum_generator(store, eff, model_config=model_cfg, seed=aux_seed, distractor_count=0)

    def _keep_aux(items: Sequence[CurriculumExample]) -> list[CurriculumExample]:
        out: list[CurriculumExample] = []
        for ex in items:
            if ex.signature and ex.signature in forbidden_sigs:
                continue
            if (ex.input_text, ex.target_text) in forbidden_pairs:
                continue
            if ex.combo_key is not None and ex.combo_key in forbidden_ck:
                continue
            if (_extract_frame_combo_triples(ex.input_frame) | _extract_frame_combo_triples(ex.target_frame)) & forbidden_ck:
                continue
            out.append(ex)
        return out

    raw_l1, _ = aux_gen.generate_level_1(
        48, split="train_aux", seed=aux_seed, variation_bounds=None,
        reserved_signatures=reserved_sigs, forbidden_combo_keys=forbidden_ck,
    )
    raw_l2, _, _ = aux_gen.generate_level_2(
        32, split="train", seed=aux_seed, variation_bounds=None, include_cross_lingual=True,
        mlc_episode_count=0, reserved_signatures=reserved_sigs, forbidden_combo_keys=forbidden_ck,
    )
    raw_l3, _ = aux_gen.generate_level_3(
        48, split="train_aux", seed=aux_seed, variation_bounds=None, unknown_bounds=None,
        distractor_count=0, sync_store=None, reserved_signatures=reserved_sigs,
        forbidden_combo_keys=forbidden_ck, include_world_snapshots=DEFAULT_INCLUDE_WORLD_SNAPSHOTS,
    )
    aux_l1, aux_l2, aux_l3 = _keep_aux(raw_l1), _keep_aux(raw_l2), _keep_aux(raw_l3)

    ms, md = int(model_cfg.structure.max_entity_slots), int(model_cfg.structure.max_frame_depth)
    rz = SurfaceRealizer(store)
    multiturn_pool: list[CurriculumExample] = []
    with scoped_store_cache(store):
        # 8 WST episodes (4 EN, 4 VI) in disjoint seed band s + 200_000 + k.
        for idx in range(8):
            lang = Lang.EN if idx % 2 == 0 else Lang.VI
            w_seed = int(seed) + 200_000 + idx
            w, wrng = MiniWorld(seed=w_seed, model_config=model_cfg, max_history=64), random.Random(w_seed + 500)
            rooms, agent = list(w.rooms), w.agents[0]
            openables = [c for c in w.containers if (ce := w.get_entity(c)) and ce.openable and not ce.is_locked]
            items = [it for it in w.items if (ie := w.get_entity(it)) and ie.portable and ie.held_by is None and ie.location_id in rooms]
            ctx_turns: list[ContextTurn] = []
            tracked = items[0] if items else None

            def _append_frame(fr_obj: SemanticFrame, *, _ct: list[ContextTurn] = ctx_turns, _lg: Lang = lang) -> None:
                _ct.append(ContextTurn("world", _lg, render_frame(fr_obj, _lg, realizer=rz), fr_obj, fr_obj.to_bin_graph(max_entity_slots=ms, max_frame_depth=md), len(_ct) + 1))

            for step in range(8):
                rec = None
                if openables and step % 2 == 0:
                    ct_id, ce, ae = openables[0], w.get_entity(openables[0]), w.get_entity(agent)
                    if ce and ae and ce.location_id and ae.location_id != ce.location_id and w.move(ce.location_id, agent_id=agent).accepted:
                        rec = w.history[-1]
                    elif ce is not None and (w.close_container(ct_id, agent_id=agent) if ce.is_open else w.open_container(ct_id, agent_id=agent)).accepted:
                        rec = w.history[-1]
                elif tracked is not None:
                    ie, ae = w.get_entity(tracked), w.get_entity(agent)
                    if ie and ie.held_by == agent and ae and ae.location_id:
                        dest = wrng.choice([r for r in rooms if r != ae.location_id] or rooms)
                        if w.move(dest, agent_id=agent).accepted and (fm := w.event_to_frame(w.history[-1], source_lang=lang, target_lang=lang)):
                            _append_frame(fm)
                        if w.put(tracked, dest, agent_id=agent).accepted:
                            rec = w.history[-1]
                    elif ie and ae and ie.location_id in rooms:
                        if ae.location_id != ie.location_id and w.move(ie.location_id, agent_id=agent).accepted:
                            if fm := w.event_to_frame(w.history[-1], source_lang=lang, target_lang=lang):
                                _append_frame(fm)
                        if w.take(tracked, agent_id=agent).accepted:
                            rec = w.history[-1]
                if rec is None:
                    cur = (ae.location_id if (ae := w.get_entity(agent)) else None) or rooms[0]
                    if w.move(next((r for r in rooms if r != cur), rooms[0]), agent_id=agent).accepted:
                        rec = w.history[-1]
                if rec is not None and (fr := w.event_to_frame(rec, source_lang=lang, target_lang=lang)):
                    _append_frame(fr)
            if not ctx_turns:
                continue
            qe = tracked if (tracked and w.query_location(tracked).known) else agent
            ch = w.query_location(qe, transitive=True)
            qf = w.query_to_frame(qe, "LOCATION", source_lang=lang, target_lang=lang)
            af = w.answer_to_frame(ch, source_lang=lang, target_lang=lang)
            if (_extract_frame_combo_triples(qf) | _extract_frame_combo_triples(af)) & forbidden_ck:
                continue
            q_gr = qf.to_bin_graph(max_entity_slots=ms, max_frame_depth=md)
            a_gr = af.to_bin_graph(max_entity_slots=ms, max_frame_depth=md)
            multiturn_pool.append(CurriculumExample(
                example_id=f"aux_wst_{idx:02d}_{lang.name.lower()}", split="train_aux", level=3, task_type="aux_wst",
                input_lang=lang, target_lang=lang, direction=f"{lang.name}->{lang.name}",
                input_text=render_frame(qf, lang, realizer=rz), target_text=render_frame(af, lang, realizer=rz),
                input_frame=qf, target_frame=af, input_graph=q_gr, target_graph=a_gr,
                surface_frame=qf, surface_graph=q_gr, construction_id="",
                context_turns=tuple(ctx_turns), signature=f"AUX_WST|{w_seed}|{lang.name}",
                hop_chain=None, hop_depth=1, is_unknown=False,
            ))

        # 6 associative recall episodes (3 EN, 3 VI; 12/20/32 turns) in disjoint seed band s + 100_000 + k.
        turn_cycle = (12, 20, 32)
        for k in range(6):
            lang = Lang.EN if k % 2 == 0 else Lang.VI
            nt = turn_cycle[(k // 2) % len(turn_cycle)]
            ep_seed = int(seed) + 100_000 + k
            ep = generate_associative_recall_episode(
                num_turns=nt, num_queries=6, lang=lang, seed=ep_seed,
                include_world_snapshots=DEFAULT_INCLUDE_WORLD_SNAPSHOTS,
                store=store, model_config=model_cfg, allow_short_debug=True,
            )
            for qi, q in enumerate(ep.queries):
                ctx_q = tuple(t.to_context_turn() for t in ep.turns if t.tick <= q.query_tick)
                if not ctx_q:
                    continue
                built = _frames_from_recall_query(q, max_slots=ms, max_depth=md)
                if built is None:
                    continue
                qf, q_gr, af = built
                if (_extract_frame_combo_triples(qf) | _extract_frame_combo_triples(af)) & forbidden_ck:
                    continue
                multiturn_pool.append(CurriculumExample(
                    example_id=f"aux_ar_{k:02d}_{qi:02d}_{q.lang.name.lower()}", split="train_aux", level=3, task_type="aux_ar",
                    input_lang=q.lang, target_lang=q.lang, direction=f"{q.lang.name}->{q.lang.name}",
                    input_text=q.text, target_text=q.expected_text,
                    input_frame=qf, target_frame=af, input_graph=q_gr, target_graph=q.expected_graph,
                    surface_frame=qf, surface_graph=q_gr, construction_id="",
                    context_turns=ctx_q, signature=f"AUX_AR|{ep_seed}|{qi}|{q.lang.name}",
                    hop_chain=None, hop_depth=1, is_unknown=False,
                ))
    return aux_l1, aux_l2, aux_l3, multiturn_pool


def _make_g3_verifier_datasets(
    store: MemoryStore, model_cfg: ModelConfig, *, seed: int, ver_n: int, ver_cal_n: int,
    held_out_combo_keys: frozenset[tuple[str, str, str]], console: Console | None = None,
) -> tuple[list[VerifierExample], list[VerifierExample]]:
    """Generate disjoint G3 verifier train & calibration sets excluding claim keys and held-out combos."""
    try:
        ver_ds = generate_verifier_dataset(
            num_positive=ver_n, num_unknown=ver_n, num_contradiction=ver_n, num_ungrounded=ver_n,
            seed=seed, store=store, model_config=model_cfg, exclude_combo_keys=held_out_combo_keys,
        )
        ver_cal_ds = generate_verifier_dataset(
            num_positive=ver_cal_n, num_unknown=ver_cal_n, num_contradiction=ver_cal_n, num_ungrounded=ver_cal_n,
            seed=seed + 10_000, store=store, model_config=model_cfg,
            exclude_claims={e.claim_text for e in ver_ds},
            exclude_claim_keys={e.claim_key for e in ver_ds},
            exclude_combo_keys=held_out_combo_keys,
        )
        return ver_ds, ver_cal_ds
    except RuntimeError as exc:
        if "Exhausted unique verifier pool" not in str(exc) or not held_out_combo_keys:
            raise
        if console is not None:
            console.print(f"[yellow]Warning:[/yellow] verifier pool exhausted with held_out_combo_keys ({exc}); retrying with disjoint claim keys only.")
        ver_ds = generate_verifier_dataset(
            num_positive=ver_n, num_unknown=ver_n, num_contradiction=ver_n, num_ungrounded=ver_n,
            seed=seed, store=store, model_config=model_cfg,
        )
        ver_cal_ds = generate_verifier_dataset(
            num_positive=ver_cal_n, num_unknown=ver_cal_n, num_contradiction=ver_cal_n, num_ungrounded=ver_cal_n,
            seed=seed + 10_000, store=store, model_config=model_cfg,
            exclude_claims={e.claim_text for e in ver_ds},
            exclude_claim_keys={e.claim_key for e in ver_ds},
        )
        return ver_ds, ver_cal_ds


def _snapshot_unified_payload(
    trainer: SleepTrainer, *, stage: str, stage_completed: bool, stage_step: int, stage_total_steps: int,
    completed_stages: Sequence[str], metrics: Mapping[str, Any], conformal_q_hat: float | None,
    intent_q_hat: float | None, verifier_temperature: Sequence[float] | None,
    use_mup: bool, d_base: int, local_rng_state: Any, repo_root: pathlib.Path,
    ver_n: int | None = None, ver_cal_n: int | None = None,
) -> dict[str, Any]:
    """Capture an in-memory ``weights_only=True``-safe checkpoint payload (used for G4 ``stable_end``)."""
    model_sd = _clone_sd_preserving_ties(trainer.model.state_dict())
    ema_meta = ema_sd = None
    if trainer.ema is not None:
        es = trainer.ema.state_dict()
        ema_sd = {str(k): v.detach().cpu().clone() for k, v in es["shadow"].items()}
        ema_meta = {**es, "shadow": ema_sd}
    opt_sd = trainer.optimizer.state_dict() if trainer.cfg.checkpoint.save_optimizer else None
    sched_sd = trainer.scheduler.state_dict() if trainer.scheduler is not None else None
    vt_t = normalize_verifier_temperature(verifier_temperature)
    vt_list = list(vt_t) if vt_t is not None else None
    cfg_d = {**trainer.cfg.to_dict(), "use_mup": bool(use_mup), "d_base": int(d_base)}
    meta: dict[str, Any] = {
        "stage": stage, "stage_completed": bool(stage_completed),
        "stage_step": int(stage_step), "stage_total_steps": int(stage_total_steps),
        "completed_stages": list(completed_stages), "use_mup": bool(use_mup), "d_base": int(d_base),
        "local_rng_state": local_rng_state, "phase": "stable_end",
    }
    if ver_n is not None:
        meta["ver_n"] = int(ver_n)
    if ver_cal_n is not None:
        meta["ver_cal_n"] = int(ver_cal_n)
    if conformal_q_hat is not None:
        meta["conformal_q_hat"] = float(conformal_q_hat)
    if intent_q_hat is not None:
        meta["intent_q_hat"] = float(intent_q_hat)
    if vt_list is not None:
        meta["verifier_temperature"] = list(vt_list)
        cfg_d["verifier_temperature"] = list(vt_list)
    return {
        "model_state_dict": model_sd, "model": model_sd, "ema_state_dict": ema_sd, "ema": ema_meta,
        "optimizer_state_dict": opt_sd, "optimizer": opt_sd, "scheduler_state_dict": sched_sd, "scheduler": sched_sd,
        "scaler": trainer.scaler.state_dict() if trainer.scaler is not None else None,
        "cbp": trainer.cbp.state_dict() if trainer.cbp is not None else None,
        "step": int(trainer.global_step), "global_step": int(trainer.global_step),
        "stage": stage, "loss_stage": str(trainer.loss_stage_name),
        "best_score": trainer.best_score, "metrics": dict(metrics),
        "config_resolved": cfg_d, "resolved_config": cfg_d,
        "conformal_q_hat": conformal_q_hat, "intent_q_hat": intent_q_hat, "verifier_temperature": vt_list,
        "rng_state": capture_rng_state() if trainer.cfg.checkpoint.save_rng_state else None,
        "git_rev": get_git_revision(repo_root), "metadata": meta,
    }


def _save_run_ckpts(
    run_dir: pathlib.Path, trainer: SleepTrainer, *, stage: str, stage_completed: bool,
    stage_step: int, stage_total_steps: int, completed_stages: Sequence[str],
    metrics: Mapping[str, Any], conformal_q_hat: float | None, intent_q_hat: float | None,
    verifier_temperature: Sequence[float] | None, use_mup: bool, d_base: int,
    local_rng_state: Any, eval_score: float | None, save_stable: bool, force_best: bool,
    repo_root: pathlib.Path, save_stage_best: bool = False, save_calibrated_best: bool = False,
    ver_n: int | None = None, ver_cal_n: int | None = None, best_ckpt_stage: str = "",
) -> bool:
    write_best = False
    if eval_score is not None and (trainer.best_score is None or eval_score > trainer.best_score or force_best):
        if trainer.best_score is None or eval_score > trainer.best_score or force_best:
            trainer.best_score = float(eval_score)
        write_best = True
    elif force_best and not (run_dir / "best.pt").is_file():
        write_best = True
    eff_best_stage = stage if write_best else best_ckpt_stage
    meta: dict[str, Any] = {
        "stage": stage, "stage_completed": bool(stage_completed),
        "stage_step": int(stage_step), "stage_total_steps": int(stage_total_steps),
        "completed_stages": list(completed_stages), "use_mup": bool(use_mup), "d_base": int(d_base),
        "local_rng_state": local_rng_state,
    }
    if eff_best_stage:
        meta["best_ckpt_stage"] = eff_best_stage
    if ver_n is not None:
        meta["ver_n"] = int(ver_n)
    if ver_cal_n is not None:
        meta["ver_cal_n"] = int(ver_cal_n)
    common_kw = dict(
        model=trainer.model, ema=trainer.ema, optimizer=trainer.optimizer, scheduler=trainer.scheduler,
        scaler=trainer.scaler, cbp=trainer.cbp, step=trainer.global_step, stage=stage,
        loss_stage=trainer.loss_stage_name, best_score=trainer.best_score, metrics=metrics,
        config_resolved=trainer.cfg, conformal_q_hat=conformal_q_hat, intent_q_hat=intent_q_hat,
        verifier_temperature=verifier_temperature, use_mup=use_mup, d_base=d_base,
        save_optimizer=trainer.cfg.checkpoint.save_optimizer,
        save_rng_state=trainer.cfg.checkpoint.save_rng_state, repo_root=repo_root, metadata=meta,
    )
    if save_stable:
        save_unified_checkpoint(run_dir / "stable.pt", **common_kw)
    if save_stage_best and stage in ("G1", "G2", "G3", "G4"):
        save_unified_checkpoint(run_dir / f"best_{stage}.pt", **common_kw)
    if save_calibrated_best:
        save_unified_checkpoint(run_dir / "best_calibrated.pt", **common_kw)
    if write_best:
        save_unified_checkpoint(run_dir / "best.pt", **common_kw)
    save_unified_checkpoint(run_dir / "last.pt", **common_kw)
    return write_best


def _loss_stats(losses: Sequence[float]) -> tuple[float, float]:
    return (float(sum(losses) / len(losses)), float(losses[-1])) if losses else (0.0, 0.0)


def _run_training(args: argparse.Namespace, console: Console) -> int:
    t0 = time.perf_counter()
    res = resolve_cli_config(
        preset=args.preset, variant=args.variant, profile=args.profile, device=args.device,
        seed=args.seed, sleep_schedule=args.sleep_schedule, ablations=args.ablation,
    )
    eff, model_cfg, paths = res.effective, res.model_config, res.paths
    assert eff.hardware.num_workers == DEFAULT_NUM_WORKERS
    if args.batch_size is not None:
        bs = require_strict_int(args.batch_size, "batch_size", minimum=1)
    elif args.smoke:
        bs = min(int(eff.hardware.batch_size), 4)
    else:
        bs = int(eff.hardware.batch_size)
    if bs != int(eff.hardware.batch_size):
        eff = dataclasses.replace(eff, hardware=dataclasses.replace(eff.hardware, batch_size=bs), effective_batch_size=bs * eff.hardware.grad_accum)
    batch_size = int(eff.hardware.batch_size)
    distractors = require_strict_int(args.distractors, "distractors", minimum=0)
    ver_n_cfg = (2 if args.smoke else 80) if args.ver_n is None else require_strict_int(args.ver_n, "ver_n", minimum=1)
    ver_cal_n_cfg = (4 if args.smoke else 80) if args.ver_cal_n is None else require_strict_int(args.ver_cal_n, "ver_cal_n", minimum=1)

    # Load & validate --resume BEFORE create_run_dir (and during --dry-run!) so bad inputs create zero orphan dirs.
    resume_ckpt: LoadedCheckpoint | None = None
    if args.resume is not None:
        resume_ckpt = load_unified_checkpoint(args.resume, prefer_ema=False, map_location="cpu", allow_unsafe_pickle=bool(args.allow_unsafe_pickle))
        use_mup, d_base = _validate_resume_compat(resume_ckpt, eff, use_mup_cli=args.use_mup, d_base_cli=args.d_base, console=console)
        if args.ver_n is None or args.ver_cal_n is None:
            ckpt_vs = extract_verifier_sizes(resume_ckpt)
            if ckpt_vs is not None:
                if args.ver_n is None:
                    ver_n_cfg = ckpt_vs[0]
                if args.ver_cal_n is None:
                    ver_cal_n_cfg = ckpt_vs[1]
    else:
        use_mup = bool(args.use_mup) if args.use_mup is not None else False
        d_base = require_strict_int(args.d_base, "d_base", minimum=1) if args.d_base is not None else DEFAULT_D_BASE

    stages = _resolve_resume_stages(args.stages, resume_ckpt)
    stage_steps = parse_steps_arg(args.steps, stages, smoke=bool(args.smoke), sleep_steps=eff.sleep_schedule.steps)
    resumed_gate_preview = _canonical_gate(resume_ckpt.stage, resume_ckpt.loss_stage) if resume_ckpt is not None else ""
    if (
        resume_ckpt is not None and args.steps is None and resumed_gate_preview in stage_steps
        and not bool(resume_ckpt.metadata.get("stage_completed", False))
        and isinstance((prev_tot := resume_ckpt.metadata.get("stage_total_steps")), int)
        and not isinstance(prev_tot, bool) and prev_tot >= 1
    ):
        stage_steps[resumed_gate_preview] = int(prev_tot)
    runs_root = pathlib.Path(args.runs_dir).expanduser().resolve() if args.runs_dir else pathlib.Path(paths.storage["runs_dir"])
    packs = parse_pack_args(args.pack)
    db_mode = str(pathlib.Path(args.db_dir).expanduser().resolve()) if args.db_dir else ("<ephemeral-tmp>" if args.smoke else paths.storage["base_knowledge_db"])

    plan_tbl = Table(title="bin Staged Curriculum Plan (G0 -> G4)")
    for col in ("Setting", "Value"):
        plan_tbl.add_column(col)
    plan_tbl.add_row("preset / variant", f"{eff.preset_name} / {eff.variant_name}")
    plan_tbl.add_row("profile / device / dtype", f"{eff.profile_name} / {eff.device} / {eff.compute_dtype}")
    plan_tbl.add_row("batch_size / num_workers", f"{batch_size} / {eff.hardware.num_workers}")
    plan_tbl.add_row("stages & steps", ", ".join(f"{s}:{stage_steps[s]}" for s in stages))
    plan_tbl.add_row("muP / width_mult", f"{use_mup} (d_base={d_base}, m={mup_width_mult(eff.preset.d_model, d_base):.3f})")
    plan_tbl.add_row("ema / halting / rlvr / beta", f"{eff.training.ema.enabled} / {eff.reasoning.halting.mode} / {eff.training.rlvr_algorithm} / {eff.memory.delta_beta_scale}")
    plan_tbl.add_row("ablations", str(res.ablations_applied or "none"))
    plan_tbl.add_row("db / runs_dir / resume", f"{db_mode} | {runs_root} | {args.resume or 'none'}")
    plan_tbl.add_row("world_snapshots / early_stop", f"{DEFAULT_INCLUDE_WORLD_SNAPSHOTS} / disabled (full G2/G3 grokking budgets)")
    console.print(plan_tbl)
    if args.dry_run:
        console.print("[green]Dry run complete (no files created, no training executed).[/green]")
        return 0

    configure_torch_runtime(eff)
    device = torch.device(eff.device)
    model = build_variant_model(eff, use_mup=use_mup, d_base=d_base)
    delta_alpha_bias = None if args.delta_alpha_bias is None else require_finite_float(args.delta_alpha_bias, "delta_alpha_bias")
    if resume_ckpt is None and delta_alpha_bias is not None and getattr(model, "delta_memory", None) is not None:
        with torch.no_grad():
            model.delta_memory.w_alpha.bias.fill_(delta_alpha_bias)  # type: ignore[union-attr]
    mup_scale = apply_mup_logit_scale(model, use_mup=use_mup, d_base=d_base, d_model=eff.preset.d_model)
    p_counts = count_parameters(model)
    run_paths = create_run_dir(runs_root, eff, tag=args.tag or ("smoke" if args.smoke else None), repo_root=res.repo_root)
    _atomic_write_yaml(run_paths.config_file, {**eff.to_dict(), "use_mup": use_mup, "d_base": d_base, "mup_logit_scale": mup_scale, "delta_alpha_bias": delta_alpha_bias})
    append_jsonl(run_paths.metrics_file, {
        "event": "run_start", "run_id": run_paths.run_id, "preset": eff.preset_name, "variant": eff.variant_name,
        "device": eff.device, "params_total": p_counts["total"], "use_mup": use_mup, "d_base": d_base,
        "mup_logit_scale": mup_scale, "width_mult": mup_width_mult(eff.preset.d_model, d_base),
        "delta_alpha_bias": delta_alpha_bias,
        "ver_n": ver_n_cfg, "ver_cal_n": ver_cal_n_cfg,
        "stages": stages, "stage_steps": stage_steps, "ablations": res.ablations_applied, "resumed_from": args.resume,
    })

    store_cm = (
        open_memory_store(db_dir=args.db_dir, model_config=model_cfg, paths_config=paths, preset_name=eff.preset_name, seed_dir=args.seed_dir, auto_seed=True, packs=packs, repo_root=res.repo_root)
        if (args.db_dir is not None or not args.smoke)
        else temporary_memory_store(model_config=model_cfg, paths_config=paths, preset_name=eff.preset_name, seed_dir=args.seed_dir, load_seed=True, packs=packs, repo_root=res.repo_root, prefix="bin_train_")
    )

    stage_summaries: list[dict[str, Any]] = []
    conformal_q_hat: float | None = None
    intent_q_hat: float | None = None
    verifier_temperature: tuple[float, float, float] | None = None
    completed_stages: list[str] = _completed_from_ckpt(resume_ckpt)
    with store_cm as opened:
        store: MemoryStore = opened[0] if isinstance(opened, tuple) else opened
        with SleepTrainer(model, eff, model_config=model_cfg, device=device, use_mup=use_mup, d_base=d_base, total_steps=max(1, sum(stage_steps.values())), repo_root=res.repo_root) as trainer:
            rng = random.Random(eff.runtime.seed)
            resumed_stage = ""
            pending_resume = resume_ckpt
            if resume_ckpt is not None:
                conformal_q_hat, intent_q_hat, verifier_temperature, resumed_stage = _restore_trainer_from_ckpt(trainer, resume_ckpt, use_mup=use_mup, d_base=d_base, console=console)
                _restore_local_rng(rng, resume_ckpt.metadata.get("local_rng_state"))
                append_jsonl(run_paths.metrics_file, {"event": "resumed", "path": resume_ckpt.path, "global_step": trainer.global_step, "stage": resumed_stage, "completed_stages": completed_stages, "conformal_q_hat": conformal_q_hat, "intent_q_hat": intent_q_hat, "verifier_temperature": list(verifier_temperature) if verifier_temperature is not None else None, "use_mup": use_mup, "d_base": d_base})

            bundle = _build_curriculum_bundle(store, eff, model_cfg, smoke=bool(args.smoke), distractors=distractors)
            aux_l1, aux_l2, aux_l3, multiturn_qa_pool = (
                ([], [], [], [])
                if args.smoke
                else _build_v4_aux_train_pools(store, eff, model_cfg, bundle, seed=eff.runtime.seed)
            )
            if multiturn_qa_pool:
                rng.shuffle(multiturn_qa_pool)
            collator = SurfaceBatchCollator(store, eff, model=model)
            tr_by_lv: dict[int, list[CurriculumExample]] = {0: [], 1: [], 2: [], 3: []}
            for ex in bundle.train.examples:
                tr_by_lv.setdefault(int(ex.level), []).append(ex)
            mlc_queries = [q for ep in bundle.train.mlc_episodes for q in ep.query_examples]
            mlc_ep_by_id = {q.example_id: ep for ep in bundle.train.mlc_episodes for q in ep.query_examples}
            held_out_ck = frozenset(bundle.held_out_combo_keys)
            cached_ver_ds: list[VerifierExample] | None = None
            cached_ver_cal_ds: list[VerifierExample] | None = None
            raw_best_st = str(resume_ckpt.metadata.get("best_ckpt_stage", "")).strip().upper() if resume_ckpt is not None else ""
            best_ckpt_stage = raw_best_st if raw_best_st in STAGE_ORDER else (resumed_stage if resumed_stage in STAGE_ORDER else "")
            best_cal_score: float | None = (
                float(trainer.best_score)
                if (best_ckpt_stage in ("G3", "G4") and trainer.best_score is not None)
                else None
            )
            eval_l01 = [e for e in bundle.eval_id.examples if e.level in (0, 1)] or list(bundle.eval_id.examples)
            eval_l02 = [e for e in bundle.eval_id.examples if e.level in (0, 1, 2)] or list(bundle.eval_id.examples)
            eval_all = list(bundle.eval_id.examples)
            eval_ood = list(bundle.eval_ood.examples)
            ckpt_ver_kw = {"ver_n": ver_n_cfg, "ver_cal_n": ver_cal_n_cfg}

            def _pick_examples(pool: Sequence[CurriculumExample], step_i: int) -> list[CurriculumExample]:
                return [pool[(step_i * batch_size + j) % len(pool)] for j in range(min(batch_size, len(pool)))]

            def _make_batch(pool: Sequence[CurriculumExample], step_i: int) -> dict[str, Any]:
                picks = _pick_examples(pool, step_i)
                return _ensure_fallback_facts(collator.collate_curriculum(picks), store, collator)

            def _step_with_mlc_overlay(pool: Sequence[CurriculumExample], step_i: int, fk: Mapping[str, Any], *, stage_multihop: bool = False) -> Any:
                picks = _pick_examples(pool, step_i)
                eps: list[Any] = []
                seen_ep: set[str] = set()
                for ex in picks:
                    ep = mlc_ep_by_id.get(ex.example_id)
                    if ep is not None and ep.episode_id not in seen_ep:
                        seen_ep.add(ep.episode_id)
                        eps.append(ep)
                if not eps:
                    b = _ensure_fallback_facts(collator.collate_curriculum(picks, stage_multihop=stage_multihop), store, collator)
                    return trainer.train_step(b, loss_fn=lambda m, bt, w, _fk=fk: _compute_batch_loss(m, bt, w, store=store, eff=eff, forward_kwargs=_fk), step_cbp=False)
                with temporary_store_overlay(store) as ov_store:
                    for ep in eps:
                        ep.register_in_store(ov_store, status="VERIFIED")
                    ov_store.invalidate_graph_cache()
                    clear_store_cache(ov_store)
                    b = _ensure_fallback_facts(collator.collate_curriculum(picks, stage_multihop=stage_multihop), ov_store, collator)
                    return trainer.train_step(b, loss_fn=lambda m, bt, w, _fk=fk, _st=ov_store: _compute_batch_loss(m, bt, w, store=_st, eff=eff, forward_kwargs=_fk), step_cbp=False)

            def _step_multiturn_qa(step_i: int, cursor: int, fk: Mapping[str, Any]) -> Any:
                mt_bs = min(8, batch_size, len(multiturn_qa_pool))
                mt_picks = [multiturn_qa_pool[(cursor * mt_bs + j) % len(multiturn_qa_pool)] for j in range(mt_bs)]
                mt_batch = collator.collate_curriculum(mt_picks, retrieve_facts=False, include_constructions=False, max_facts=0, max_ep_concepts=64)
                mt_fk = {**fk, "enable_delta_update": True}

                def _mt_loss(m: Any, bt: Mapping[str, Any], w: Any) -> Any:
                    mt_ctx = _build_multiturn_context(
                        m, collator, None, step_idx=step_i, batch_size=int(bt["num_examples"]),
                        window_turns=win_turns, device=device, examples=mt_picks,
                        grad_last_turns=4, max_window_override=8, cbp=trainer.cbp,
                    )
                    return _compute_batch_loss(m, bt, w, store=store, eff=eff, forward_kwargs=mt_fk, multiturn_ctx=mt_ctx)

                return trainer.train_step(mt_batch, loss_fn=_mt_loss, step_cbp=False)

            def _mark_done(st_name: str) -> None:
                if st_name not in completed_stages:
                    completed_stages.append(st_name)

            g0_sanity_cfg = make_g0_sanity_config(model_cfg, preset=eff.preset_name, profile=eff.profile_name, fixed_steps=2)
            recall_ep = generate_associative_recall_episode(
                num_turns=(4 if args.smoke else 50), num_queries=(2 if args.smoke else 6), lang=Lang.EN,
                seed=eff.runtime.seed, include_world_snapshots=DEFAULT_INCLUDE_WORLD_SNAPSHOTS,
                store=store, model_config=model_cfg, allow_short_debug=bool(args.smoke),
            ) if any(s in stages for s in ("G3", "G4")) else None
            win_turns = int(eff.memory.local_window_turns)
            use_staged_mh = bool(getattr(model, "use_active_retrieval", False) and getattr(model, "use_adaptive_recurrence", False))

            for stage in stages:
                n_steps = stage_steps[stage]
                loss_stage = STAGE_TO_LOSS[stage]
                trainer.set_loss_stage(loss_stage)
                resuming_here = pending_resume is not None and stage == resumed_stage and not bool(pending_resume.metadata.get("stage_completed", False))
                raw_done = pending_resume.metadata.get("stage_step", 0) if resuming_here and pending_resume is not None else 0
                done_in_stage = int(raw_done) if (isinstance(raw_done, int) and not isinstance(raw_done, bool) and raw_done >= 0) else 0
                start_idx = (done_in_stage + 1) if (resuming_here and 0 < done_in_stage < n_steps) else 1
                if stage != "G4":
                    # Restore base lr_scale (0.5x in G3 calibration, 1.0x in G0-G2).
                    trainer._apply_lr_scale_to_optimizer(0.5 if stage == "G3" else 1.0)
                warmup_ov = 0 if (pending_resume is not None or n_steps <= 4) else min(eff.training.warmup_steps, max(1, n_steps // 5))
                trainer.scheduler = WSDScheduler.from_config(trainer.optimizer, trainer.cfg, total_steps=n_steps, warmup_override=warmup_ov)
                if resuming_here and pending_resume is not None and pending_resume.scheduler_state_dict is not None:
                    with contextlib.suppress(ValueError, KeyError):
                        sd = pending_resume.scheduler_state_dict
                        if int(sd.get("current_step", 0)) < n_steps:
                            trainer.scheduler.load_state_dict(sd)

                if stage == "G0":
                    fwd_kw = trainer.configure_g0_sanity(fixed_steps=int(g0_sanity_cfg.hardware.r_max_train))
                    pool_g0 = (tr_by_lv[0] + tr_by_lv[1]) or list(bundle.train.examples)
                    fixed_batch = _ensure_fallback_facts(collator.collate_curriculum(pool_g0[: min(16, batch_size if args.smoke else 16, len(pool_g0))]), store, collator)
                    losses_s: list[float] = []
                    for idx in range(start_idx, n_steps + 1):
                        sm = trainer.train_step(fixed_batch, loss_fn=lambda m, b, w, fk=fwd_kw: _compute_batch_loss(m, b, w, store=store, eff=eff, forward_kwargs=fk), step_cbp=False, update_ema=False)
                        if not sm.skipped_non_finite and math.isfinite(sm.total_loss):
                            losses_s.append(sm.total_loss)
                        if idx == start_idx or idx % eff.diagnostics.log_every_steps == 0 or idx == n_steps:
                            append_jsonl(run_paths.metrics_file, {"event": "train_step", "stage": "G0", "stage_step": idx, **sm.to_dict()})
                    last_acc = _eval_intent_accuracy_batches(model, [fixed_batch], device, forward_kwargs={"fixed_steps": int(g0_sanity_cfg.hardware.r_max_train), "enable_halting": False, "enable_delta_update": False})
                    # Sync EMA from G0 live weights and reset num_updates=0 so G1 starts warmup at mu=0.1.
                    if trainer.ema is not None:
                        trainer.ema.load_from(model)
                        trainer.ema.num_updates = 0
                        trainer.ema.last_decay = 0.0
                    ml, fl = _loss_stats(losses_s)
                    _mark_done("G0")
                    summary: dict[str, Any] = {"stage": "G0", "loss_stage": loss_stage, "steps": n_steps, "steps_run_this_call": max(0, n_steps - start_idx + 1), "global_step": trainer.global_step, "mean_loss": ml, "final_loss": fl, "train_overfit_acc": last_acc, "eval_score": last_acc, "fixed_r": int(g0_sanity_cfg.hardware.r_max_train), "gate_passed": bool(bool(losses_s) and fl < 0.01 and last_acc >= 0.999), "weight_norm_f": _weight_frobenius_norm(model)}
                    # Never let G0 overfit accuracy poison trainer.best_score or write best.pt.
                    _save_run_ckpts(run_paths.run_dir, trainer, stage="G0", stage_completed=True, stage_step=n_steps, stage_total_steps=n_steps, completed_stages=completed_stages, metrics=summary, conformal_q_hat=conformal_q_hat, intent_q_hat=intent_q_hat, verifier_temperature=verifier_temperature, use_mup=use_mup, d_base=d_base, local_rng_state=_capture_local_rng(rng), eval_score=None, save_stable=True, force_best=False, repo_root=res.repo_root, **ckpt_ver_kw)

                elif stage == "G1":
                    r_g1 = min(4, int(eff.hardware.r_max_eval))
                    fwd_kw = {"fixed_steps": r_g1, "enable_halting": False, "enable_delta_update": False}
                    pool = list(tr_by_lv[0] + tr_by_lv[1] + aux_l1) or list(bundle.train.examples)
                    rng.shuffle(pool)
                    losses_s, wrote_mid_stable = [], False
                    for idx in range(start_idx, n_steps + 1):
                        sm = trainer.train_step(_make_batch(pool, idx - 1), loss_fn=lambda m, b, w, fk=fwd_kw: _compute_batch_loss(m, b, w, store=store, eff=eff, forward_kwargs=fk), step_cbp=False)
                        if not sm.skipped_non_finite and math.isfinite(sm.total_loss):
                            losses_s.append(sm.total_loss)
                        if trainer.scheduler.is_stable_end and idx < n_steps and not wrote_mid_stable:
                            _save_run_ckpts(run_paths.run_dir, trainer, stage="G1", stage_completed=False, stage_step=idx, stage_total_steps=n_steps, completed_stages=completed_stages, metrics={"stage_step": idx, "loss": sm.total_loss}, conformal_q_hat=conformal_q_hat, intent_q_hat=intent_q_hat, verifier_temperature=verifier_temperature, use_mup=use_mup, d_base=d_base, local_rng_state=_capture_local_rng(rng), eval_score=None, save_stable=True, force_best=False, repo_root=res.repo_root, best_ckpt_stage=best_ckpt_stage, **ckpt_ver_kw)
                            wrote_mid_stable = True
                        if idx == start_idx or idx % eff.diagnostics.log_every_steps == 0 or idx == n_steps:
                            append_jsonl(run_paths.metrics_file, {"event": "train_step", "stage": "G1", "stage_step": idx, **sm.to_dict()})
                    em_g1_all: dict[str, float] = {}
                    em_g1_l01: dict[str, float] = {}

                    def _eval_g1(m: nn.Module, *, _all: dict[str, float] = em_g1_all, _sc: dict[str, float] = em_g1_l01) -> float:
                        _all.update(_eval_composite_metrics(m, collator, eval_all, batch_size, device, strip_hops=True))  # type: ignore[arg-type]
                        _sc.update(_eval_composite_metrics(m, collator, eval_l01, batch_size, device, strip_hops=True))  # type: ignore[arg-type]
                        return _all["composite"]

                    eval_acc, used_ema = trainer.evaluate_with_ema(_eval_g1)
                    ml, fl = _loss_stats(losses_s)
                    _mark_done("G1")
                    summary = {"stage": "G1", "loss_stage": loss_stage, "steps": n_steps, "steps_run_this_call": max(0, n_steps - start_idx + 1), "global_step": trainer.global_step, "mean_loss": ml, "final_loss": fl, "eval_score": eval_acc, "eval_metrics": em_g1_all, "eval_l01": em_g1_l01, "slot_align_acc": em_g1_all.get("slot_align_acc", 0.0), "graph_iso_acc": em_g1_all.get("graph_iso_acc", 0.0), "used_ema": used_ema, "fixed_r": r_g1, "weight_norm_f": _weight_frobenius_norm(model), "lr_groups": [float(g["lr"]) for g in trainer.optimizer.param_groups]}
                    if _save_run_ckpts(run_paths.run_dir, trainer, stage="G1", stage_completed=True, stage_step=n_steps, stage_total_steps=n_steps, completed_stages=completed_stages, metrics=summary, conformal_q_hat=conformal_q_hat, intent_q_hat=intent_q_hat, verifier_temperature=verifier_temperature, use_mup=use_mup, d_base=d_base, local_rng_state=_capture_local_rng(rng), eval_score=eval_acc, save_stable=(not wrote_mid_stable), force_best=False, save_stage_best=True, repo_root=res.repo_root, best_ckpt_stage=best_ckpt_stage, **ckpt_ver_kw):
                        best_ckpt_stage = "G1"

                elif stage == "G2":
                    # Full configured step budget — NO premature early-stopping while waiting for L2/L3 grokking.
                    fwd_kw = {"fixed_steps": None, "tbptt_steps_override": int(eff.reasoning.tbptt_steps), "enable_halting": False, "enable_delta_update": False}
                    pool = list(tr_by_lv[0] + tr_by_lv[1] + tr_by_lv[2] + aux_l1 + aux_l2 + aux_l3 + mlc_queries + tr_by_lv[3]) or list(bundle.train.examples)
                    rng.shuffle(pool)
                    losses_s, step_hist, wrote_mid_stable = [], {}, False
                    mt_cursor_g2 = 0
                    for idx in range(start_idx, n_steps + 1):
                        if not args.smoke and multiturn_qa_pool and idx % 4 == 0:
                            sm = _step_multiturn_qa(idx, mt_cursor_g2, fwd_kw)
                            mt_cursor_g2 += 1
                        else:
                            sm = _step_with_mlc_overlay(pool, idx - 1, fwd_kw, stage_multihop=use_staged_mh)
                        if not sm.skipped_non_finite and math.isfinite(sm.total_loss):
                            losses_s.append(sm.total_loss)
                        if sm.steps_run is not None:
                            step_hist[sm.steps_run] = step_hist.get(sm.steps_run, 0) + 1
                        if trainer.scheduler.is_stable_end and idx < n_steps and not wrote_mid_stable:
                            _save_run_ckpts(run_paths.run_dir, trainer, stage="G2", stage_completed=False, stage_step=idx, stage_total_steps=n_steps, completed_stages=completed_stages, metrics={"stage_step": idx, "loss": sm.total_loss}, conformal_q_hat=conformal_q_hat, intent_q_hat=intent_q_hat, verifier_temperature=verifier_temperature, use_mup=use_mup, d_base=d_base, local_rng_state=_capture_local_rng(rng), eval_score=None, save_stable=True, force_best=False, repo_root=res.repo_root, best_ckpt_stage=best_ckpt_stage, **ckpt_ver_kw)
                            wrote_mid_stable = True
                        if idx == start_idx or idx % eff.diagnostics.log_every_steps == 0 or idx == n_steps:
                            append_jsonl(run_paths.metrics_file, {"event": "train_step", "stage": "G2", "stage_step": idx, **sm.to_dict()})
                    em_g2_all: dict[str, float] = {}
                    em_g2_l02: dict[str, float] = {}
                    em_g2_ood: dict[str, float] = {}

                    def _eval_g2(m: nn.Module, *, _all: dict[str, float] = em_g2_all, _sc: dict[str, float] = em_g2_l02, _od: dict[str, float] = em_g2_ood) -> float:
                        _all.update(_eval_composite_metrics(m, collator, eval_all, batch_size, device, strip_hops=True))  # type: ignore[arg-type]
                        _sc.update(_eval_composite_metrics(m, collator, eval_l02, batch_size, device, strip_hops=True))  # type: ignore[arg-type]
                        if eval_ood:
                            _od.update(_eval_composite_metrics(m, collator, eval_ood, batch_size, device, strip_hops=True))  # type: ignore[arg-type]
                        return _all["composite"]

                    id_acc, used_ema = trainer.evaluate_with_ema(_eval_g2)
                    ood_acc = float(em_g2_ood.get("composite", 0.0))
                    ml, fl = _loss_stats(losses_s)
                    _mark_done("G2")
                    summary = {"stage": "G2", "loss_stage": loss_stage, "steps": n_steps, "steps_run_this_call": max(0, n_steps - start_idx + 1), "global_step": trainer.global_step, "mean_loss": ml, "final_loss": fl, "eval_score": id_acc, "eval_metrics": em_g2_all, "eval_l02": em_g2_l02, "eval_ood": em_g2_ood, "eval_ood_acc": ood_acc, "slot_align_acc": em_g2_all.get("slot_align_acc", 0.0), "graph_iso_acc": em_g2_all.get("graph_iso_acc", 0.0), "used_ema": used_ema, "step_histogram": step_hist, "tbptt_k": int(eff.reasoning.tbptt_steps), "weight_norm_f": _weight_frobenius_norm(model)}
                    if _save_run_ckpts(run_paths.run_dir, trainer, stage="G2", stage_completed=True, stage_step=n_steps, stage_total_steps=n_steps, completed_stages=completed_stages, metrics=summary, conformal_q_hat=conformal_q_hat, intent_q_hat=intent_q_hat, verifier_temperature=verifier_temperature, use_mup=use_mup, d_base=d_base, local_rng_state=_capture_local_rng(rng), eval_score=id_acc, save_stable=(not wrote_mid_stable), force_best=False, save_stage_best=True, repo_root=res.repo_root, best_ckpt_stage=best_ckpt_stage, **ckpt_ver_kw):
                        best_ckpt_stage = "G2"

                elif stage == "G3":
                    # Full configured step budget — NO premature early-stopping while calibrating Delta/Verifier/Halting.
                    ver_ds, ver_cal_ds = _make_g3_verifier_datasets(
                        store, model_cfg, seed=eff.runtime.seed, ver_n=ver_n_cfg, ver_cal_n=ver_cal_n_cfg,
                        held_out_combo_keys=held_out_ck, console=console,
                    )
                    cached_ver_ds = ver_ds
                    cached_ver_cal_ds = ver_cal_ds
                    ver_chunks = _chunk_examples(ver_ds, batch_size)
                    pool = list(bundle.train.examples) + aux_l1 + aux_l2 + aux_l3
                    rng.shuffle(pool)
                    fwd_kw = {"fixed_steps": None, "tbptt_steps_override": int(eff.reasoning.tbptt_steps), "enable_halting": False, "enable_delta_update": True}
                    losses_s, delta_norms, wrote_mid_stable = [], [], False
                    stable_q_hat: float | None = None
                    mt_cursor_g3 = 0
                    for idx in range(start_idx, n_steps + 1):
                        if not args.smoke and multiturn_qa_pool and idx % 2 == 1 and idx % 6 == 5:
                            sm = _step_multiturn_qa(idx, mt_cursor_g3, fwd_kw)
                            mt_cursor_g3 += 1
                        else:
                            if idx % 2 == 0 and ver_chunks:
                                cur_picks: list[CurriculumExample] | None = None
                                batch_cur = collator.collate_verifier(ver_chunks[(idx // 2) % len(ver_chunks)], include_constructions=True)
                            else:
                                cur_picks = _pick_examples(pool, idx - 1)
                                batch_cur = _ensure_fallback_facts(collator.collate_curriculum(cur_picks, stage_multihop=use_staged_mh), store, collator)
                            mt_ctx = _build_multiturn_context(model, collator, recall_ep, step_idx=idx, batch_size=int(batch_cur["num_examples"]), window_turns=win_turns, device=device, examples=cur_picks)
                            sm = trainer.train_step(batch_cur, loss_fn=lambda m, b, w, fk=fwd_kw, mt=mt_ctx: _compute_batch_loss(m, b, w, store=store, eff=eff, forward_kwargs=fk, multiturn_ctx=mt), step_cbp=False)
                        if not sm.skipped_non_finite and math.isfinite(sm.total_loss):
                            losses_s.append(sm.total_loss)
                        if sm.delta_state_norm is not None:
                            delta_norms.append(sm.delta_state_norm)
                        if trainer.scheduler.is_stable_end and idx < n_steps and not wrote_mid_stable:
                            mid_cal: dict[str, Any] = {}

                            def _mid_cal_fn(m: nn.Module, *, _mc: dict[str, Any] = mid_cal, _vc: list[VerifierExample] = ver_cal_ds) -> float:
                                _mc.update(_calibrate_conformal(m, collator, bundle.calibration.examples, _vc, batch_size, device, eff.training.conformal_alpha))  # type: ignore[arg-type]
                                return 0.0

                            trainer.evaluate_with_ema(_mid_cal_fn)
                            stable_q_hat = mid_cal.get("conformal_q_hat")
                            mid_vt = normalize_verifier_temperature(mid_cal.get("verifier_temperature"))
                            _save_run_ckpts(run_paths.run_dir, trainer, stage="G3", stage_completed=False, stage_step=idx, stage_total_steps=n_steps, completed_stages=completed_stages, metrics={"stage_step": idx, "loss": sm.total_loss, **mid_cal}, conformal_q_hat=stable_q_hat, intent_q_hat=mid_cal.get("intent_q_hat"), verifier_temperature=mid_vt, use_mup=use_mup, d_base=d_base, local_rng_state=_capture_local_rng(rng), eval_score=None, save_stable=True, force_best=False, repo_root=res.repo_root, **ckpt_ver_kw)
                            wrote_mid_stable = True
                        if idx == start_idx or idx % eff.diagnostics.log_every_steps == 0 or idx == n_steps:
                            append_jsonl(run_paths.metrics_file, {"event": "train_step", "stage": "G3", "stage_step": idx, **sm.to_dict()})

                    cal_stats: dict[str, Any] = {}
                    em_g3: dict[str, float] = {}

                    def _run_cal(m: nn.Module, *, _stats: dict[str, Any] = cal_stats, _em: dict[str, float] = em_g3, _vc: list[VerifierExample] = ver_cal_ds) -> float:
                        _stats.update(_calibrate_conformal(m, collator, bundle.calibration.examples, _vc, batch_size, device, eff.training.conformal_alpha))  # type: ignore[arg-type]
                        _em.update(_eval_composite_metrics(m, collator, eval_all, batch_size, device, strip_hops=True, enable_delta_update=True))  # type: ignore[arg-type]
                        return _em["composite"]

                    eval_acc, used_ema = trainer.evaluate_with_ema(_run_cal)
                    conformal_q_hat = cal_stats.get("conformal_q_hat")
                    intent_q_hat = cal_stats.get("intent_q_hat")
                    verifier_temperature = normalize_verifier_temperature(cal_stats.get("verifier_temperature"))
                    ml, fl = _loss_stats(losses_s)
                    _mark_done("G3")
                    upgrade_best = best_ckpt_stage in ("", "G1", "G2")
                    best_cal_score = float(eval_acc)
                    summary = {"stage": "G3", "loss_stage": loss_stage, "steps": n_steps, "steps_run_this_call": max(0, n_steps - start_idx + 1), "global_step": trainer.global_step, "mean_loss": ml, "final_loss": fl, "eval_score": eval_acc, "eval_metrics": em_g3, "slot_align_acc": em_g3.get("slot_align_acc", 0.0), "graph_iso_acc": em_g3.get("graph_iso_acc", 0.0), "used_ema": used_ema, "delta_beta_scale": float(eff.memory.delta_beta_scale), "halting_mode": eff.reasoning.halting.mode, "mean_delta_norm": (sum(delta_norms) / len(delta_norms)) if delta_norms else None, "ver_n": ver_n_cfg, "ver_cal_per_class": ver_cal_n_cfg, "ver_train_n": len(ver_ds), **cal_stats, "stable_conformal_q_hat": stable_q_hat, "weight_norm_f": _weight_frobenius_norm(model)}
                    if _save_run_ckpts(run_paths.run_dir, trainer, stage="G3", stage_completed=True, stage_step=n_steps, stage_total_steps=n_steps, completed_stages=completed_stages, metrics=summary, conformal_q_hat=conformal_q_hat, intent_q_hat=intent_q_hat, verifier_temperature=verifier_temperature, use_mup=use_mup, d_base=d_base, local_rng_state=_capture_local_rng(rng), eval_score=eval_acc, save_stable=(not wrote_mid_stable), force_best=upgrade_best, save_stage_best=True, save_calibrated_best=True, repo_root=res.repo_root, best_ckpt_stage=best_ckpt_stage, **ckpt_ver_kw):
                        best_ckpt_stage = "G3"

                elif stage == "G4":
                    replay_mgr = PrioritizedReplayManager(store, eff)
                    pool = list(bundle.train.examples)
                    seed_n = min(len(pool), 6 if args.smoke else 24)
                    if cached_ver_ds is None:
                        cached_ver_ds, cached_ver_cal_ds = _make_g3_verifier_datasets(
                            store, model_cfg, seed=eff.runtime.seed, ver_n=ver_n_cfg, ver_cal_n=ver_cal_n_cfg,
                            held_out_combo_keys=held_out_ck, console=console,
                        )
                    g4_ver_chunks = _chunk_examples(cached_ver_ds, batch_size) if cached_ver_ds else []
                    g4_der_steps = min(4, int(eff.hardware.r_max_train))
                    by_lv_idx: dict[int, list[int]] = {}
                    for pi_lv, p_ex in enumerate(pool):
                        by_lv_idx.setdefault(int(p_ex.level), []).append(pi_lv)
                    lv_keys = sorted(by_lv_idx)
                    lv_pos = dict.fromkeys(lv_keys, 0)
                    seed_indices: list[int] = []
                    while len(seed_indices) < seed_n:
                        progressed = False
                        for lk in lv_keys:
                            if len(seed_indices) >= seed_n:
                                break
                            lst_k = by_lv_idx[lk]
                            if lv_pos[lk] < len(lst_k):
                                seed_indices.append(lst_k[lv_pos[lk]])
                                lv_pos[lk] += 1
                                progressed = True
                        if not progressed:
                            break
                    inserted_replay_ids: list[int] = []
                    inserted_correction_ids: list[int] = []
                    g4_run_tag = str(run_paths.run_id)
                    rem_steps = max(1, n_steps - start_idx + 1)
                    step_base = start_idx - 1
                    g4_stable_box: list[dict[str, Any] | None] = [None]
                    prev_best = trainer.best_score
                    try:
                        with torch.no_grad():
                            ctx_m = trainer.ema.use_ema_weights(model) if (trainer.ema is not None and eff.training.ema.eval_use_ema) else contextlib.nullcontext()
                            model.eval()
                            try:
                                with ctx_m:
                                    for s_ord, ri in enumerate(seed_indices):
                                        ex = pool[ri]
                                        sb_one = _ensure_fallback_facts(collator.collate_curriculum([ex]), store, collator)
                                        me_o, em_o = encode_batch_facts(model, sb_one, device=device)
                                        ep_o = {k: sb_one[k].to(device) for k in ("ep_concept_vecs", "ep_concept_mask") if sb_one.get(k) is not None}
                                        t_out = model(sb_one["surf_bytes"].to(device), sb_one["surf_mask"].to(device), sb_one["cand_closed_ids"].to(device), sb_one["cand_concept_vecs"].to(device), cand_mask=sb_one["cand_mask"].to(device), m_ext=me_o, ext_mask=em_o, dec_input_ids=sb_one["dec_input_ids"].to(device), grammar_phases=sb_one["grammar_phases"], fixed_steps=g4_der_steps, enable_halting=False, enable_delta_update=True, **ep_o)
                                        t_log = t_out.intent_logits[0].detach().cpu()
                                        bucket = ("new", "mini_world", "review")[s_ord % 3]
                                        if s_ord == 1:
                                            corr_id, r_rec = replay_mgr.record_correction(ex.target_lang.name if ex.target_lang in (Lang.EN, Lang.VI) else "EN", ex.input_text, ex.target_text, payload={"pool_idx": ri, "synthetic_g4": True, "run_id": g4_run_tag}, level=int(ex.level), teacher_logits=t_log)
                                            inserted_correction_ids.append(int(corr_id))
                                        else:
                                            r_rec = replay_mgr.record_wake_item({"pool_idx": ri, "example_id": ex.example_id, "synthetic_g4": True, "run_id": g4_run_tag}, bucket=bucket, level=int(ex.level), teacher_logits=t_log)
                                        inserted_replay_ids.append(int(r_rec.item_id))
                            finally:
                                model.train()

                        def _g4_batch_fn(
                            step_idx: int, recs: list[ReplayRecord] | None, *,
                            _pool: list[CurriculumExample] = pool, _sbase: int = step_base, _ntot: int = n_steps,
                            _box: list[dict[str, Any] | None] = g4_stable_box, _cq: float | None = conformal_q_hat,
                            _iq: float | None = intent_q_hat, _vt: tuple[float, float, float] | None = verifier_temperature,
                            _rtag: str = g4_run_tag, _vchunks: list[list[VerifierExample]] = g4_ver_chunks,
                            _der_steps: int = g4_der_steps,
                        ) -> dict[str, Any]:
                            if step_idx >= 2 and _box[0] is None and trainer.scheduler is not None and trainer.scheduler.is_stable_end:
                                _box[0] = _snapshot_unified_payload(
                                    trainer, stage="G4", stage_completed=False, stage_step=_sbase + step_idx - 1,
                                    stage_total_steps=_ntot, completed_stages=completed_stages,
                                    metrics={"stage_step": _sbase + step_idx - 1, "phase": "stable_end"},
                                    conformal_q_hat=_cq, intent_q_hat=_iq, verifier_temperature=_vt,
                                    use_mup=use_mup, d_base=d_base,
                                    local_rng_state=_capture_local_rng(rng), repo_root=res.repo_root,
                                    **ckpt_ver_kw,
                                )
                            abs_step = _sbase + step_idx
                            if abs_step % 4 == 0 and _vchunks:
                                cur_picks: list[CurriculumExample] | None = None
                                cur = collator.collate_verifier(_vchunks[(abs_step // 4) % len(_vchunks)], include_constructions=True)
                            else:
                                cur_picks = _pick_examples(_pool, abs_step - 1)
                                cur = _ensure_fallback_facts(collator.collate_curriculum(cur_picks, stage_multihop=use_staged_mh), store, collator)
                            der_pair: tuple[dict[str, Any], torch.Tensor] | None = None
                            if recs:
                                valid_r = [
                                    (int(r.payload["pool_idx"]), r.teacher_logits)
                                    for r in recs
                                    if isinstance(r.payload, Mapping)
                                    and r.payload.get("run_id") == _rtag
                                    and "pool_idx" in r.payload
                                    and r.teacher_logits is not None
                                    and 0 <= int(r.payload["pool_idx"]) < len(_pool)
                                ]
                                if valid_r:
                                    rb = _ensure_fallback_facts(collator.collate_curriculum([_pool[i] for i, _ in valid_r]), store, collator)
                                    rb["teacher_fixed_steps"] = _der_steps
                                    tl = torch.stack([torch.as_tensor(t, dtype=torch.float32) for _, t in valid_r], dim=0)
                                    der_pair = (rb, tl)
                            jp = _collate_jepa_pair(collator, recall_ep, step_idx=abs_step, batch_size=batch_size)
                            mt = _build_multiturn_context(model, collator, recall_ep, step_idx=abs_step, batch_size=int(cur["num_examples"]), window_turns=win_turns, device=device, examples=cur_picks)
                            return {"batch": cur, "der_pair": der_pair, "jepa_pair": jp, "multiturn_ctx": mt}

                        fwd_kw = {"fixed_steps": None, "tbptt_steps_override": int(eff.reasoning.tbptt_steps), "enable_halting": False, "enable_delta_update": True}
                        utts = [ObservedUtterance(e.input_text, e.input_lang, e.input_frame) for e in (tr_by_lv[1] + tr_by_lv[2])[: (6 if args.smoke else 24)] if e.input_lang in (Lang.EN, Lang.VI)]
                        inducer = FormulaInducer(store, eff)
                        em_g4: dict[str, float] = {}

                        def _g4_reg_eval(m: nn.Module, *, _em: dict[str, float] = em_g4) -> float:
                            res_m = _eval_composite_metrics(m, collator, eval_all, batch_size, device, strip_hops=True, enable_delta_update=True)  # type: ignore[arg-type]
                            _em.clear()
                            _em.update(res_m)
                            return res_m["composite"]

                        cyc = trainer.run_sleep_cycle(
                            args.sleep_schedule, batch_iter=_g4_batch_fn,
                            loss_fn=lambda m, pkt, w, fk=fwd_kw: _compute_batch_loss(m, pkt["batch"], w, store=store, eff=eff, forward_kwargs=fk, ema=trainer.ema, smoke=bool(args.smoke), multiturn_ctx=pkt["multiturn_ctx"], jepa_pair=pkt["jepa_pair"], der_replay_batch=pkt["der_pair"]),
                            replay_manager=replay_mgr, replay_batch_size=min(batch_size, max(1, seed_n)),
                            formula_inducer=inducer, induction_examples=utts,
                            regression_eval_fn=_g4_reg_eval,
                            loss_stage="stage_3_interactive", steps_override=rem_steps,
                            warmup_override=(0 if pending_resume is not None else None),
                            run_dir=run_paths.run_dir, resume_from_stable=(pending_resume is not None),
                            save_checkpoints=False, log_metrics=True,
                        )
                    finally:
                        if not getattr(store, "_closed", False) and (inserted_replay_ids or inserted_correction_ids):
                            with store.transaction():
                                if inserted_replay_ids:
                                    ph_r = ", ".join("?" for _ in inserted_replay_ids)
                                    store.conn.execute(f"DELETE FROM user_mem.replay_buffer WHERE item_id IN ({ph_r})", inserted_replay_ids)
                                if inserted_correction_ids:
                                    ph_c = ", ".join("?" for _ in inserted_correction_ids)
                                    store.conn.execute(f"DELETE FROM user_mem.corrections WHERE correction_id IN ({ph_c})", inserted_correction_ids)
                    eval_acc = cyc.regression_gate.post_score if (not cyc.rolled_back and cyc.regression_gate.post_score is not None) else trainer.evaluate_with_ema(_g4_reg_eval)[0]
                    cal_stats_g4: dict[str, Any] = {}
                    if not cyc.rolled_back:
                        if cached_ver_cal_ds is None:
                            _, cached_ver_cal_ds = _make_g3_verifier_datasets(
                                store, model_cfg, seed=eff.runtime.seed, ver_n=ver_n_cfg, ver_cal_n=ver_cal_n_cfg,
                                held_out_combo_keys=held_out_ck, console=console,
                            )

                        def _run_g4_cal(m: nn.Module, *, _st: dict[str, Any] = cal_stats_g4, _vc: list[VerifierExample] = cached_ver_cal_ds) -> float:
                            _st.update(_calibrate_conformal(m, collator, bundle.calibration.examples, _vc, batch_size, device, eff.training.conformal_alpha))  # type: ignore[arg-type]
                            return 0.0

                        trainer.evaluate_with_ema(_run_g4_cal)
                        conformal_q_hat = cal_stats_g4.get("conformal_q_hat")
                        intent_q_hat = cal_stats_g4.get("intent_q_hat")
                        verifier_temperature = normalize_verifier_temperature(cal_stats_g4.get("verifier_temperature"))
                    ind_n = len(cyc.induction_result.admitted) if (cyc.induction_result is not None and hasattr(cyc.induction_result, "admitted")) else 0
                    if not cyc.rolled_back:
                        _mark_done("G4")
                    upgrade_best = (not cyc.rolled_back) and best_ckpt_stage in ("", "G1", "G2")
                    g4_improved = (not cyc.rolled_back) and (upgrade_best or prev_best is None or eval_acc > prev_best)
                    g4_cal_improved = (not cyc.rolled_back) and (best_cal_score is None or eval_acc > best_cal_score)
                    if g4_cal_improved:
                        best_cal_score = float(eval_acc)
                    if g4_improved:
                        trainer.best_score = float(eval_acc)
                    elif not cyc.rolled_back:
                        trainer.best_score = prev_best
                    summary = {"stage": "G4", "loss_stage": loss_stage, "steps": n_steps, "steps_run_this_call": cyc.steps_completed, "global_step": trainer.global_step, "mean_loss": cyc.mean_loss, "final_loss": cyc.final_loss, "eval_score": eval_acc, "eval_metrics": em_g4, "slot_align_acc": em_g4.get("slot_align_acc", 0.0), "graph_iso_acc": em_g4.get("graph_iso_acc", 0.0), "rlvr_algorithm": eff.training.rlvr_algorithm, "der_pp_enabled": is_der_pp_enabled(eff), "cbp_replaced": cyc.total_cbp_replaced, "induced_candidates": ind_n, "rolled_back": cyc.rolled_back, "regression_gate": cyc.regression_gate.to_dict(), "recalibrated": bool(not cyc.rolled_back), **cal_stats_g4, "weight_norm_f": _weight_frobenius_norm(model)}
                    if not cyc.rolled_back and g4_stable_box[0] is not None:
                        snap = g4_stable_box[0]
                        vt_list = list(verifier_temperature) if verifier_temperature is not None else None
                        snap["best_score"] = trainer.best_score
                        snap["conformal_q_hat"] = conformal_q_hat
                        snap["intent_q_hat"] = intent_q_hat
                        snap["verifier_temperature"] = vt_list
                        if isinstance((smeta := snap.get("metadata")), dict):
                            eff_b_st = "G4" if g4_improved else best_ckpt_stage
                            if eff_b_st:
                                smeta["best_ckpt_stage"] = eff_b_st
                            if conformal_q_hat is not None:
                                smeta["conformal_q_hat"] = float(conformal_q_hat)
                            else:
                                smeta.pop("conformal_q_hat", None)
                            if intent_q_hat is not None:
                                smeta["intent_q_hat"] = float(intent_q_hat)
                            else:
                                smeta.pop("intent_q_hat", None)
                            if vt_list is not None:
                                smeta["verifier_temperature"] = list(vt_list)
                            else:
                                smeta.pop("verifier_temperature", None)
                        if isinstance((scfg := snap.get("config_resolved")), dict):
                            if vt_list is not None:
                                scfg["verifier_temperature"] = list(vt_list)
                            else:
                                scfg.pop("verifier_temperature", None)
                        save_checkpoint_atomic(run_paths.run_dir / "stable.pt", snap)
                        save_stable_end = False
                    else:
                        save_stable_end = (not cyc.rolled_back) or (not (run_paths.run_dir / "stable.pt").is_file())
                    if _save_run_ckpts(
                        run_paths.run_dir, trainer, stage="G4", stage_completed=(not cyc.rolled_back),
                        stage_step=(n_steps if not cyc.rolled_back else done_in_stage), stage_total_steps=n_steps,
                        completed_stages=completed_stages, metrics=summary, conformal_q_hat=conformal_q_hat,
                        intent_q_hat=intent_q_hat, verifier_temperature=verifier_temperature,
                        use_mup=use_mup, d_base=d_base,
                        local_rng_state=_capture_local_rng(rng),
                        eval_score=(None if cyc.rolled_back else eval_acc),
                        save_stable=save_stable_end,
                        force_best=(g4_improved or (not cyc.rolled_back and not (run_paths.run_dir / "best.pt").is_file())),
                        save_stage_best=(not cyc.rolled_back),
                        save_calibrated_best=g4_cal_improved,
                        repo_root=res.repo_root,
                        best_ckpt_stage=best_ckpt_stage,
                        **ckpt_ver_kw,
                    ):
                        best_ckpt_stage = "G4"

                pending_resume = None
                stage_summaries.append(summary)
                append_jsonl(run_paths.metrics_file, {"event": "stage_end", **summary})

    elapsed = time.perf_counter() - t0
    append_jsonl(run_paths.metrics_file, {"event": "run_end", "elapsed_sec": elapsed, "conformal_q_hat": conformal_q_hat, "intent_q_hat": intent_q_hat, "verifier_temperature": list(verifier_temperature) if verifier_temperature is not None else None, "completed_stages": completed_stages, "stages_completed": [s["stage"] for s in stage_summaries if not s.get("rolled_back", False)]})

    out_tbl = Table(title=f"Run Complete: {run_paths.run_id} ({elapsed:.2f}s)")
    for col in ("Stage", "Loss Stage", "Steps", "GStep", "Mean Loss", "Final Loss", "Eval Score", "||W||_F"):
        out_tbl.add_column(col)
    for s in stage_summaries:
        out_tbl.add_row(str(s["stage"]), str(s["loss_stage"]), str(s["steps"]), str(s["global_step"]), f"{s['mean_loss']:.4f}", f"{s['final_loss']:.4f}", f"{s['eval_score']:.3f}", f"{s['weight_norm_f']:.2f}")
    console.print(out_tbl)
    q_parts = ([f"conformal_q_hat={conformal_q_hat:.4f}"] if conformal_q_hat is not None else []) + ([f"intent_q_hat={intent_q_hat:.4f}"] if intent_q_hat is not None else []) + ([f"T=({verifier_temperature[0]:.2f},{verifier_temperature[1]:.2f},{verifier_temperature[2]:.2f})"] if verifier_temperature is not None else [])
    console.print(f"Artifacts saved to: [bold]{run_paths.run_dir}[/bold]" + (f" | {' | '.join(q_parts)}" if q_parts else ""))
    return 0


def main(argv: list[str] | None = None) -> int:
    """CLI entrypoint for sequential ``G0 -> G4`` curriculum training."""
    ensure_repo_root()
    args = build_arg_parser().parse_args(argv)
    return _run_training(args, Console())


if __name__ == "__main__":
    raise SystemExit(main())
