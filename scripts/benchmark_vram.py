"""Benchmark O(1) multi-turn inference VRAM/latency and AMP training-step VRAM for ``bin``.

Measures persistent ``GatedDeltaMemory`` (``S_t``) + bounded ``local_window_turns`` + bounded
external fact buffer across sequential conversation horizons (default ``10 -> 100 -> 500 -> 1,000``)
to verify flat ``O(1)`` memory usage, plus optional real BF16/compute-dtype core forward + backward
+ AdamW (+ EMA) training-step peak VRAM. Falls back safely to CPU (``tracemalloc``) when
``--device cpu`` is requested or CUDA is unavailable.
"""

from __future__ import annotations

import argparse
import contextlib
import dataclasses
import datetime as dt
import gc
import json
import math
import pathlib
import sys
import time
import tracemalloc
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from rich import box
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from scripts._common import (  # noqa: E402
    DEFAULT_NUM_WORKERS,
    ResolvedCliConfig,
    assert_all_finite_json,
    move_batch_to_device,
    parse_variant_list,
    resolve_cli_config,
)
from src.config import EffectiveConfig  # noqa: E402
from src.core import (  # noqa: E402
    BinCoreModel,
    WorkingMemoryBuffer,
    build_variant_model,
    count_parameters,
    default_graph_phases,
    masked_mean_pool,
)
from src.experiment import atomic_write_text, configure_torch_runtime  # noqa: E402
from src.learning.plasticity import EMAModel, build_optimizer  # noqa: E402
from src.representation.graph import EdgeType, PosTag, closed_vocab_sizes  # noqa: E402
from src.representation.oov import BOS_ID, EOS_ID, MAX_LATTICE_CANDIDATES  # noqa: E402
from src.representation.surface_common import ParticleHint  # noqa: E402

SCHEMA_VERSION = 1
_MIB, _GIB = float(1024**2), float(1024**3)
DEFAULT_TURNS: tuple[int, ...] = (10, 100, 500, 1000)
SMOKE_TURNS: tuple[int, ...] = (5, 10)
INFERENCE_IDEAL_VRAM_GB = 2.0
INFERENCE_HARD_VRAM_GB = 4.0
O1_FLAT_TOLERANCE_MIB = 32.0
DEFAULT_TRAIN_TARGET_VRAM_GB = 5.0
_TURN_POOL_SIZE = 8
_DEFAULT_TRAIN_DEC_LEN = 8
_TRAIN_SCOPE_NOTE = (
    "core forward+backward+AdamW+EMA (covers fact_encoder, prelude, working_memory, "
    "reasoning_core, verifier, world_model, coda; excludes construction_scorer, "
    "concept_encoder, and G4 second DER++ replay pass)"
)


def _parse_turns(raw: str) -> tuple[int, ...]:
    parts = [p.strip() for p in raw.split(",") if p.strip()]
    if not parts:
        raise ValueError("--turns must contain at least one positive integer (e.g. 10,100,500,1000)")
    out: list[int] = []
    for part in parts:
        try:
            val = int(part)
        except ValueError as exc:
            raise ValueError(f"Invalid integer in --turns: {part!r}") from exc
        if val < 1:
            raise ValueError(f"All --turns horizons must be >= 1, got {val}")
        out.append(val)
    return tuple(sorted(set(out)))


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="Benchmark O(1) recurrent inference VRAM/latency and core training-step VRAM for bin."
    )
    p.add_argument("--turns", default=None, help="Comma-separated sequential turn horizons (default: 10,100,500,1000; --smoke: 5,10).")
    p.add_argument("--preset", default="bin-base", help="Model preset from configs/model.yaml (default: bin-base).")
    p.add_argument("--variant", default="M1", help="Single variant or comma list of B0,B1,B2,M1 (default: M1).")
    p.add_argument("--profile", default=None, help="Optional hardware profile override from configs/model.yaml.")
    p.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto", help="Target device; safely falls back to CPU when unavailable.")
    p.add_argument("--train-step", action="store_true", help="Benchmark a real compute_dtype core forward+backward+AdamW (+EMA) training step.")
    p.add_argument("--batch-size", type=int, default=None, help="Optional batch size override for --train-step.")
    p.add_argument("--seq-len", type=int, default=None, help="Optional surface token length override.")
    p.add_argument("--seed", type=int, default=None, help="Optional RNG seed override (default: runtime.seed).")
    p.add_argument("--warmup-turns", type=int, default=None, help="Warmup turns before resetting peak stats (default: 2; --smoke: 1).")
    p.add_argument("--no-match-budget", action="store_true", help="Disable M1 parameter-budget matching for B0/B1/B2.")
    p.add_argument("--json-out", default=None, help="Optional output path for atomic JSON benchmark report (supports ~ expansion).")
    p.add_argument("--smoke", action="store_true", help="Fast smoke mode (turns=5,10, 1 warmup, compact batch/seq unless overridden).")
    return p


def _resolve_benchmark_config(
    *, requested_device: str, profile_override: str | None, preset_name: str,
    first_variant: str, seed: int | None,
) -> tuple[ResolvedCliConfig, dict[str, Any]]:
    """Resolve config once via ``scripts._common.resolve_cli_config`` with safe CPU fallback.

    Never invokes ``torch.cuda.*`` when ``--device cpu`` is requested.
    """
    fb_used, fb_reason = False, None
    cuda_hw: bool | None = None
    if requested_device == "cpu":
        resolved = resolve_cli_config(
            preset=preset_name, variant=first_variant, profile=profile_override,
            device="cpu", seed=seed, repo_root=ROOT,
        )
        fb_used, fb_reason = True, "requested_cpu"
    else:
        try:
            resolved = resolve_cli_config(
                preset=preset_name, variant=first_variant, profile=profile_override,
                device=requested_device, seed=seed, repo_root=ROOT,
            )
            cuda_hw = resolved.effective.device_type == "cuda"
            if not cuda_hw:
                # Re-resolve under CPU profile when active local profile is CUDA but CUDA is unavailable.
                if profile_override is None and resolved.effective.hardware.device == "cuda":
                    resolved = resolve_cli_config(
                        preset=preset_name, variant=first_variant, profile=None,
                        device="cpu", seed=seed, repo_root=ROOT,
                    )
                fb_used = True
                fb_reason = (
                    f"cpu_profile_{resolved.effective.profile_name}"
                    if (profile_override is not None and resolved.effective.hardware.device == "cpu")
                    else "cuda_unavailable"
                )
        except (RuntimeError, ValueError) as exc:
            msg = str(exc)
            if "CUDA is unavailable" not in msg and "CUDA device_index" not in msg:
                raise
            resolved = resolve_cli_config(
                preset=preset_name, variant=first_variant, profile=profile_override,
                device="cpu", seed=seed, repo_root=ROOT,
            )
            cuda_hw, fb_used = False, True
            fb_reason = "cuda_requested_but_unavailable" if requested_device == "cuda" else "cuda_unavailable"

    eff = resolved.effective
    gpu_name = gpu_cc = None
    vram_mib = vram_gib = None
    bf16_ok: bool | None = None if requested_device == "cpu" else False
    if eff.device_type == "cuda":
        props = torch.cuda.get_device_properties(eff.runtime.device_index)
        gpu_name, gpu_cc = str(props.name), f"{props.major}.{props.minor}"
        vram_mib = round(float(props.total_memory) / _MIB, 2)
        vram_gib = round(float(props.total_memory) / _GIB, 3)
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        cuda_hw = True

    env_meta = {
        "python": sys.version.split()[0], "torch": str(torch.__version__), "cuda_version": torch.version.cuda,
        "cuda_available": cuda_hw, "requested_device": requested_device, "effective_device": eff.device,
        "device_type": eff.device_type, "fallback_used": fb_used, "fallback_reason": fb_reason,
        "profile_name": eff.profile_name, "gpu_name": gpu_name, "gpu_cc": gpu_cc,
        "gpu_total_vram_mib": vram_mib, "gpu_total_vram_gib": vram_gib, "bf16_supported": bf16_ok,
        "param_dtype": eff.param_dtype, "compute_dtype": eff.compute_dtype,
        "state_dtype": eff.state_dtype, "state_snapshot_dtype": eff.state_snapshot_dtype,
        "use_autocast": bool(eff.use_autocast), "use_fused_optimizer": bool(eff.use_fused_optimizer),
        "pin_memory": bool(eff.hardware.pin_memory), "num_workers": DEFAULT_NUM_WORKERS,
    }
    return resolved, env_meta


def _make_surface_tensors(
    cfg: EffectiveConfig, *, batch_size: int, seq_len: int, ext_facts: int,
    gen: torch.Generator, valid_min: int | None = None, pin: bool = False,
) -> dict[str, torch.Tensor]:
    c_byte, d_c, n_cands = int(cfg.structure.max_oov_bytes), int(cfg.preset.concept_vec_dim), MAX_LATTICE_CANDIDATES
    surf_bytes = torch.zeros((batch_size, seq_len, c_byte), dtype=torch.int16)
    surf_mask = torch.zeros((batch_size, seq_len), dtype=torch.bool)
    lo = max(1, min(seq_len, valid_min if valid_min is not None else max(4, seq_len // 2)))
    body = max(0, min(8, c_byte - 2))
    for b in range(batch_size):
        vlen = seq_len if lo >= seq_len else int(torch.randint(lo, seq_len + 1, (1,), generator=gen).item())
        surf_mask[b, :vlen] = True
        if c_byte >= 1:
            surf_bytes[b, :vlen, 0] = BOS_ID
        if body > 0:
            surf_bytes[b, :vlen, 1 : 1 + body] = torch.randint(65, 123, (vlen, body), generator=gen, dtype=torch.int16)
        if c_byte >= 2:
            surf_bytes[b, :vlen, min(1 + body, c_byte - 1)] = EOS_ID

    cc = torch.zeros((batch_size, seq_len, 4), dtype=torch.int32)
    cc[..., 0] = torch.randint(0, max(1, int(closed_vocab_sizes()["Lang"])), (batch_size, seq_len), generator=gen, dtype=torch.int32)
    cc[..., 1] = torch.randint(1, max(2, len(PosTag)), (batch_size, seq_len), generator=gen, dtype=torch.int32)
    cc[..., 2] = torch.randint(1, max(2, len(ParticleHint)), (batch_size, seq_len), generator=gen, dtype=torch.int32)
    cc[..., 3] = torch.randint(0, 2, (batch_size, seq_len), generator=gen, dtype=torch.int32)
    cc[~surf_mask] = 0
    tensors = {
        "surf_bytes": surf_bytes, "surf_mask": surf_mask, "cand_closed_ids": cc,
        "cand_concept_vecs": torch.randn((batch_size, seq_len, n_cands, d_c), generator=gen) * 0.25,
        "cand_mask": surf_mask.unsqueeze(-1).expand(batch_size, seq_len, n_cands).clone(),
        "fact_src": torch.randn((batch_size, ext_facts, d_c), generator=gen) * 0.25,
        "fact_dst": torch.randn((batch_size, ext_facts, d_c), generator=gen) * 0.25,
        "fact_rel": torch.randint(1, max(2, len(EdgeType)), (batch_size, ext_facts), generator=gen, dtype=torch.long),
        "fact_pol": torch.where(torch.randint(0, 5, (batch_size, ext_facts), generator=gen) == 0, -1, 1).to(torch.long),
        "fact_mask": torch.ones((batch_size, ext_facts), dtype=torch.bool),
    }
    if pin:
        with contextlib.suppress(RuntimeError):
            tensors = {k: v.pin_memory() for k, v in tensors.items()}
    return tensors


def _autocast_ctx(eff: EffectiveConfig, compute_dtype: torch.dtype) -> Any:
    return torch.amp.autocast("cuda", dtype=compute_dtype) if (eff.device_type == "cuda" and eff.use_autocast) else contextlib.nullcontext()


def _release_memory(device: torch.device) -> None:
    gc.collect()
    if device.type == "cuda":
        torch.cuda.synchronize(device)
        torch.cuda.empty_cache()


def _ro(val: float | None, digits: int = 2) -> float | None:
    return None if val is None else round(float(val), digits)


def _gib(mib: float | None) -> float | None:
    return None if mib is None else round(float(mib) / 1024.0, 4)


@contextlib.contextmanager
def _scoped_tracemalloc(enabled: bool):
    if not enabled:
        yield False
        return
    was = tracemalloc.is_tracing()
    tracemalloc.reset_peak() if was else tracemalloc.start()
    try:
        yield True
    finally:
        if not was:
            tracemalloc.stop()


def benchmark_inference_horizons(
    model: BinCoreModel, eff: EffectiveConfig, *, turns: Sequence[int], seq_len: int,
    warmup_turns: int, seed: int, device: torch.device, compute_dtype: torch.dtype,
) -> dict[str, Any]:
    """Run continuous sequential conversation turns and snapshot memory/latency at each horizon."""
    is_cuda = device.type == "cuda"
    ext_facts, local_win = int(eff.memory.retrieval.max_total_facts), int(eff.memory.local_window_turns)
    max_turn, horizon_set = max(turns), set(turns)
    use_pin = bool(is_cuda and eff.hardware.pin_memory)
    non_blocking = bool(use_pin and eff.runtime.non_blocking_transfer)

    gen = torch.Generator(device="cpu").manual_seed(seed + 101)
    cpu_pool = [
        _make_surface_tensors(
            eff, batch_size=1, seq_len=seq_len, ext_facts=ext_facts,
            gen=gen, valid_min=max(2, min(seq_len, 8)), pin=use_pin,
        )
        for _ in range(_TURN_POOL_SIZE)
    ]
    vocab = model.coda.vocab
    dec_ids = torch.tensor([[vocab.bos_id, vocab.copy_slot_marker_id]], device=device, dtype=torch.long)
    grammar_phases = [default_graph_phases(1)[0], "PTR_SLOT"]
    wm = WorkingMemoryBuffer.from_config(eff, batch_size=1)
    model.eval()

    def _run_turn(idx: int) -> tuple[int, bool]:
        inp = move_batch_to_device(cpu_pool[idx % len(cpu_pool)], device, non_blocking=non_blocking)
        with torch.inference_mode(), _autocast_ctx(eff, compute_dtype):
            p_out = model.prelude(inp["surf_bytes"], inp["surf_mask"], inp["cand_closed_ids"], inp["cand_concept_vecs"], cand_mask=inp["cand_mask"])
            nd = p_out.x_node.dtype
            m_ext = model.fact_encoder(inp["fact_src"], inp["fact_rel"], inp["fact_dst"], polarity=inp["fact_pol"], mask=inp["fact_mask"]).to(dtype=nd)
            m_loc, loc_mask = wm.get_local_window(device=device, dtype=nd)
            out = model(
                inp["surf_bytes"], inp["surf_mask"], inp["cand_closed_ids"], inp["cand_concept_vecs"],
                cand_mask=inp["cand_mask"], m_local=m_loc, local_mask=loc_mask, m_ext=m_ext,
                ext_mask=inp["fact_mask"], delta_state=wm.delta_state, dec_input_ids=dec_ids,
                grammar_phases=grammar_phases, enable_delta_update=True, prelude_out=p_out,
            )
            tv = masked_mean_pool(out.y_final, out.node_mask)
            surp = float(out.surprise_delta[0].item()) if out.surprise_delta is not None else None
            wm.push_turn(tv, surprise=surp, delta_state=out.delta_state)
            res = (int(out.steps_run), bool(torch.isfinite(out.y_final).all().item()))
        del out, tv, m_loc, loc_mask, m_ext, p_out, inp
        return res

    for w_idx in range(warmup_turns):
        _run_turn(w_idx)
    wm.reset()
    gc.collect()

    base_alloc = base_res = None
    cum_alloc = cum_res = cum_cpu = 0.0
    lat_ms: list[float] = []
    steps_hist: list[int] = []
    all_fin, prev_h = True, 0
    horizons: list[dict[str, Any]] = []

    with _scoped_tracemalloc(not is_cuda):
        if is_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
            base_alloc, base_res = torch.cuda.memory_allocated(device) / _MIB, torch.cuda.memory_reserved(device) / _MIB
            cum_alloc, cum_res = base_alloc, base_res
        else:
            tracemalloc.reset_peak()
            cum_cpu = max(tracemalloc.get_traced_memory()) / _MIB

        for t_idx in range(1, max_turn + 1):
            if is_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            steps_run, out_fin = _run_turn(t_idx - 1)
            if is_cuda:
                torch.cuda.synchronize(device)
            lat_ms.append((time.perf_counter() - t0) * 1000.0)
            steps_hist.append(steps_run)
            all_fin = all_fin and out_fin
            if t_idx not in horizon_set:
                continue

            st_fin = wm.delta_state is None or bool(torch.isfinite(wm.delta_state).all().item())
            all_fin = all_fin and st_fin
            arr = np.asarray(lat_ms, dtype=np.float64)
            tot = float(arr.sum())
            mean_ms = tot / float(t_idx)
            win_mean = float(arr[prev_h:].mean()) if arr[prev_h:].size else mean_ms
            if is_cuda:
                wa, wr = torch.cuda.max_memory_allocated(device) / _MIB, torch.cuda.max_memory_reserved(device) / _MIB
                sa, sr = torch.cuda.memory_allocated(device) / _MIB, torch.cuda.memory_reserved(device) / _MIB
                cum_alloc, cum_res = max(cum_alloc, wa), max(cum_res, wr)
                torch.cuda.reset_peak_memory_stats(device)
                cc_m = cw_m = cp_m = None
            else:
                cb, pb = tracemalloc.get_traced_memory()
                cc_m, cw_m = cb / _MIB, pb / _MIB
                cum_cpu = max(cum_cpu, cw_m)
                cp_m = cum_cpu
                tracemalloc.reset_peak()
                wa = wr = sa = sr = None

            horizons.append({
                "turns": int(t_idx), "window_turns": int(t_idx - prev_h),
                "local_window_len": int(len(wm)), "local_window_cap": local_win, "ext_facts_buffered": ext_facts,
                "mean_steps_run": round(float(np.mean(steps_hist)), 3),
                "delta_state_norm": round(wm.delta_state_norm(), 4), "state_finite": bool(st_fin),
                "total_ms": round(tot, 2), "mean_ms_per_turn": round(mean_ms, 3),
                "window_mean_ms_per_turn": round(win_mean, 3),
                "p50_ms": round(float(np.percentile(arr, 50.0)), 3), "p95_ms": round(float(np.percentile(arr, 95.0)), 3),
                "turns_per_sec": round(float(t_idx) / (tot / 1000.0), 2) if tot > 0.0 else 0.0,
                "steady_allocated_mib": _ro(sa), "steady_allocated_gib": _gib(sa),
                "steady_reserved_mib": _ro(sr), "steady_reserved_gib": _gib(sr),
                "window_peak_allocated_mib": _ro(wa), "window_peak_allocated_gib": _gib(wa),
                "window_peak_reserved_mib": _ro(wr), "window_peak_reserved_gib": _gib(wr),
                "cumulative_peak_allocated_mib": _ro(cum_alloc if is_cuda else None),
                "cumulative_peak_allocated_gib": _gib(cum_alloc if is_cuda else None),
                "cumulative_peak_reserved_mib": _ro(cum_res if is_cuda else None),
                "cumulative_peak_reserved_gib": _gib(cum_res if is_cuda else None),
                "cpu_tracemalloc_current_mib": _ro(cc_m, 3),
                "cpu_tracemalloc_window_peak_mib": _ro(cw_m, 3),
                "cpu_tracemalloc_cumulative_peak_mib": _ro(cp_m, 3),
            })
            prev_h = t_idx

    f_r, l_r = horizons[0], horizons[-1]
    single_horizon = len(horizons) < 2
    if is_cuda:
        mp = float(l_r["cumulative_peak_allocated_mib"])
        mg = mp / 1024.0
        ideal_ok, hard_ok = mg <= INFERENCE_IDEAL_VRAM_GB, mg <= INFERENCE_HARD_VRAM_GB
        if single_horizon:
            sg = wg = o1_ok = None
            passed = bool(all_fin and hard_ok)
            status = "FAIL" if not passed else ("PASS (ideal <= 2.0 GB; O(1) N/A)" if ideal_ok else "PASS (<= 4.0 GB; O(1) N/A)")
        else:
            sg = round(float(l_r["steady_allocated_mib"] - f_r["steady_allocated_mib"]), 3)
            wg = round(float(l_r["window_peak_allocated_mib"] - f_r["window_peak_allocated_mib"]), 3)
            o1_ok = bool(abs(sg) <= O1_FLAT_TOLERANCE_MIB and abs(wg) <= O1_FLAT_TOLERANCE_MIB)
            passed = bool(all_fin and o1_ok and hard_ok)
            status = "FAIL" if not passed else ("PASS (ideal <= 2.0 GB)" if ideal_ok else "PASS (<= 4.0 GB)")
        verdict: dict[str, Any] = {
            "status": status, "passed": passed, "all_finite": bool(all_fin), "is_o1_flat": o1_ok,
            "o1_flat_label": "N/A (single horizon)" if single_horizon else ("FLAT" if o1_ok else "GROWING"),
            "shortest_horizon": int(f_r["turns"]), "longest_horizon": int(l_r["turns"]),
            "steady_growth_mib": sg, "window_peak_growth_mib": wg,
            "max_cumulative_peak_allocated_mib": round(mp, 2), "max_cumulative_peak_allocated_gib": round(mg, 4),
            "within_ideal_2gb": bool(ideal_ok), "within_hard_4gb": bool(hard_ok),
            "cpu_growth_mib": None, "cpu_max_peak_mib": None,
        }
    else:
        if single_horizon:
            cg = o1_ok = None
            passed = bool(all_fin)
            status = "CPU_FALLBACK_OK (O(1) N/A)" if passed else "FAIL"
        else:
            cg = round(float(l_r["cpu_tracemalloc_current_mib"] - f_r["cpu_tracemalloc_current_mib"]), 3)
            o1_ok = bool(abs(cg) <= O1_FLAT_TOLERANCE_MIB)
            passed = bool(all_fin and o1_ok)
            status = "CPU_FALLBACK_OK" if passed else "FAIL"
        verdict = {
            "status": status, "passed": passed, "all_finite": bool(all_fin), "is_o1_flat": o1_ok,
            "o1_flat_label": "N/A (single horizon)" if single_horizon else ("FLAT" if o1_ok else "GROWING"),
            "shortest_horizon": int(f_r["turns"]), "longest_horizon": int(l_r["turns"]),
            "steady_growth_mib": None, "window_peak_growth_mib": None,
            "max_cumulative_peak_allocated_mib": None, "max_cumulative_peak_allocated_gib": None,
            "within_ideal_2gb": None, "within_hard_4gb": None,
            "cpu_growth_mib": cg, "cpu_max_peak_mib": round(float(l_r["cpu_tracemalloc_cumulative_peak_mib"]), 3),
        }
    return {
        "seq_len": int(seq_len), "local_window_turns": local_win, "ext_facts": ext_facts,
        "r_max_eval": int(eff.hardware.r_max_eval), "warmup_turns": int(warmup_turns),
        "pinned_h2d": use_pin,
        "baseline_allocated_mib": _ro(base_alloc), "baseline_reserved_mib": _ro(base_res),
        "horizons": horizons, "verdict": verdict,
    }


def benchmark_train_step(
    eff: EffectiveConfig, *, match_param_budget: bool, batch_size: int, seq_len: int,
    smoke: bool, seed: int, device: torch.device, param_dtype: torch.dtype, compute_dtype: torch.dtype,
) -> dict[str, Any]:
    """Measure real compute_dtype core forward + backward + AdamW (+ EMA) training-step VRAM & latency."""
    is_cuda = device.type == "cuda"
    _release_memory(device)
    model = build_variant_model(eff, match_param_budget=match_param_budget).to(device=device, dtype=param_dtype).train()
    opt = build_optimizer(model, eff)
    ema = EMAModel(model, cfg=eff, device=device) if eff.training.ema.enabled else None
    scaler = torch.amp.GradScaler("cuda") if (is_cuda and eff.compute_dtype == "float16") else None

    ext_k, win = int(eff.memory.retrieval.initial_topk), int(eff.memory.local_window_turns)
    d_m, m_slots, dec_len = int(eff.preset.d_model), int(eff.structure.max_entity_slots), (4 if smoke else _DEFAULT_TRAIN_DEC_LEN)
    r_tr, tbptt_k, vocab, sizes = int(eff.hardware.r_max_train), int(eff.reasoning.tbptt_steps), model.coda.vocab, closed_vocab_sizes()
    gen = torch.Generator(device="cpu").manual_seed(seed + 777)
    batch = move_batch_to_device(
        _make_surface_tensors(eff, batch_size=batch_size, seq_len=seq_len, ext_facts=ext_k, gen=gen, valid_min=max(2, seq_len - max(1, seq_len // 4))),
        device,
    )
    m_local = torch.randn((batch_size, win, d_m), generator=gen, dtype=param_dtype).to(device) * 0.2
    local_mask = torch.ones((batch_size, win), dtype=torch.bool, device=device)
    dec_ids = torch.randint(0, vocab.vocab_size, (batch_size, dec_len), generator=gen, dtype=torch.long).to(device)
    dec_ids[:, 0] = vocab.bos_id
    w_act = torch.randn((batch_size, d_m), generator=gen, dtype=param_dtype).to(device) * 0.2
    d_state = torch.zeros((batch_size, eff.preset.n_heads, eff.preset.d_head, eff.preset.d_head), device=device, dtype=getattr(torch, eff.state_dtype)) if model.use_delta_state else None
    tgt_i = torch.randint(0, int(sizes["Intent"]), (batch_size,), generator=gen).to(device)
    tgt_v = torch.randint(0, vocab.vocab_size, (batch_size, dec_len), generator=gen).to(device)
    tgt_k = torch.randint(0, int(sizes["NodeKind"]), (batch_size, m_slots), generator=gen).to(device)
    tgt_e = torch.randint(0, len(EdgeType), (batch_size, m_slots, m_slots), generator=gen).to(device)
    tgt_ver = torch.randint(0, 2, (batch_size, 3), generator=gen).to(device=device, dtype=torch.float32)
    tgt_z = torch.randn((batch_size, d_m), generator=gen, dtype=torch.float32).to(device) * 0.2

    warm, meas = (0, 1) if smoke else (1, 2)
    step_ms: list[float] = []
    last_loss, loss_fin = float("nan"), True
    meas_grads_all_fin, meas_clean_steps, last_grad_fin, scaler_skipped = True, 0, True, 0
    warm_pk_a = pk_a = pk_r = st_a = cpu_pk = None

    with _scoped_tracemalloc(not is_cuda):
        if is_cuda:
            torch.cuda.synchronize(device)
            torch.cuda.reset_peak_memory_stats(device)
        else:
            tracemalloc.reset_peak()

        for s_idx in range(warm + meas):
            is_measured = s_idx >= warm
            if is_cuda:
                torch.cuda.synchronize(device)
            t0 = time.perf_counter()
            opt.zero_grad(set_to_none=eff.training.grad_set_to_none)
            with _autocast_ctx(eff, compute_dtype):
                m_ext = model.fact_encoder(batch["fact_src"], batch["fact_rel"], batch["fact_dst"], polarity=batch["fact_pol"], mask=batch["fact_mask"])
                out = model(
                    batch["surf_bytes"], batch["surf_mask"], batch["cand_closed_ids"], batch["cand_concept_vecs"],
                    cand_mask=batch["cand_mask"], m_local=m_local, local_mask=local_mask, m_ext=m_ext,
                    ext_mask=batch["fact_mask"], delta_state=d_state, dec_input_ids=dec_ids,
                    fixed_steps=r_tr if model.use_adaptive_recurrence else None,
                    tbptt_steps_override=tbptt_k if model.use_adaptive_recurrence else None,
                    enable_halting=False, enable_delta_update=model.use_delta_state,
                    world_action_vec=w_act if model.world_model is not None else None,
                )
                loss = (
                    F.cross_entropy(out.intent_logits.float(), tgt_i)
                    + F.cross_entropy(out.logits_vocab.float().reshape(-1, vocab.vocab_size), tgt_v.reshape(-1))
                    + F.cross_entropy(out.node_kind_logits.float().reshape(-1, out.node_kind_logits.shape[-1]), tgt_k.reshape(-1))
                    + 0.5 * F.cross_entropy(out.edge_logits.float().reshape(-1, len(EdgeType)), tgt_e.reshape(-1))
                    + 0.1 * out.logits_ptr.float().pow(2).mean()
                    + 0.1 * out.g_copy.float().pow(2).mean()
                )
                if out.q_logits_seq.numel() > 0:
                    qf = out.q_logits_seq.float()
                    loss = loss + 0.1 * F.binary_cross_entropy_with_logits(qf, torch.zeros_like(qf))
                if out.verifier_logits is not None:
                    loss = loss + 0.2 * F.binary_cross_entropy_with_logits(out.verifier_logits.float(), tgt_ver)
                if out.z_next_pred is not None:
                    loss = loss + 0.1 * F.mse_loss(out.z_next_pred.float(), tgt_z)
                if out.active_ret_outputs:
                    loss = loss + 0.05 * sum(
                        a.gate_logits.float().pow(2).mean() + a.slot_logits.float().pow(2).mean() + a.rel_logits.float().pow(2).mean()
                        for a in out.active_ret_outputs
                    )

            last_loss = float(loss.detach().float().item())
            if is_measured:
                loss_fin = loss_fin and math.isfinite(last_loss)
            if scaler is not None:
                prev_scale = float(scaler.get_scale())
                scaler.scale(loss).backward()
                scaler.unscale_(opt)
                step_g_fin = bool(torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), eff.training.grad_clip_norm)).item())
                scaler.step(opt)
                scaler.update()
                step_skipped = (not step_g_fin) or (float(scaler.get_scale()) < prev_scale)
                if step_skipped:
                    scaler_skipped += 1
            else:
                loss.backward()
                step_g_fin = bool(torch.isfinite(torch.nn.utils.clip_grad_norm_(model.parameters(), eff.training.grad_clip_norm)).item())
                opt.step()
                step_skipped = False

            if ema is not None and not step_skipped:
                ema.update(model, step=s_idx)
            if is_cuda:
                torch.cuda.synchronize(device)
            dt_ms = (time.perf_counter() - t0) * 1000.0
            del out, m_ext, loss

            if is_measured:
                step_ms.append(dt_ms)
                last_grad_fin = step_g_fin
                if step_g_fin:
                    meas_clean_steps += 1
                else:
                    meas_grads_all_fin = False
            elif s_idx == warm - 1:
                # Reset peak memory stats after warmup so measured peak aligns with measured latency.
                if is_cuda:
                    warm_pk_a = torch.cuda.max_memory_allocated(device) / _MIB
                    torch.cuda.reset_peak_memory_stats(device)
                else:
                    tracemalloc.reset_peak()

        opt.zero_grad(set_to_none=eff.training.grad_set_to_none)
        if is_cuda:
            torch.cuda.synchronize(device)
            pk_a, pk_r, st_a = (
                torch.cuda.max_memory_allocated(device) / _MIB,
                torch.cuda.max_memory_reserved(device) / _MIB,
                torch.cuda.memory_allocated(device) / _MIB,
            )
        else:
            cpu_pk = tracemalloc.get_traced_memory()[1] / _MIB

    del model, opt, ema, scaler, batch, m_local, local_mask, dec_ids, w_act, d_state
    _release_memory(device)

    grads_fin = bool((meas_clean_steps > 0 and last_grad_fin) if (is_cuda and eff.compute_dtype == "float16") else meas_grads_all_fin)
    mean_ms = float(np.mean(step_ms))
    target_gb = float(eff.hardware.target_vram_gb) if eff.hardware.target_vram_gb > 0.0 else DEFAULT_TRAIN_TARGET_VRAM_GB
    within_tgt: bool | None = bool((pk_a / 1024.0) <= target_gb) if (is_cuda and pk_a is not None) else None
    passed = bool(loss_fin and grads_fin and (within_tgt if is_cuda else True))
    status = (f"PASS (<= {target_gb:.1f} GB)" if passed else "FAIL") if is_cuda else ("CPU_FALLBACK_OK" if passed else "FAIL")
    return {
        "batch_size": int(batch_size), "seq_len": int(seq_len), "r_max_train": r_tr, "tbptt_steps": tbptt_k,
        "ext_facts": ext_k, "dec_len": dec_len, "compute_dtype": eff.compute_dtype,
        "use_autocast": bool(eff.use_autocast), "use_fused_optimizer": bool(eff.use_fused_optimizer),
        "ema_enabled": bool(eff.training.ema.enabled), "warmup_steps": warm, "measured_steps": meas,
        "scaler_skipped_steps": int(scaler_skipped),
        "loss_value": round(last_loss, 5) if math.isfinite(last_loss) else None,
        "loss_finite": bool(loss_fin), "grads_finite": grads_fin,
        "mean_ms_per_step": round(mean_ms, 2), "min_ms_per_step": round(float(np.min(step_ms)), 2),
        "max_ms_per_step": round(float(np.max(step_ms)), 2),
        "samples_per_sec": round(float(batch_size) / (mean_ms / 1000.0), 1) if mean_ms > 0.0 else 0.0,
        "warmup_peak_allocated_mib": _ro(warm_pk_a), "warmup_peak_allocated_gib": _gib(warm_pk_a),
        "peak_allocated_mib": _ro(pk_a), "peak_allocated_gib": _gib(pk_a),
        "peak_reserved_mib": _ro(pk_r), "peak_reserved_gib": _gib(pk_r),
        "steady_post_step_allocated_mib": _ro(st_a), "steady_post_step_allocated_gib": _gib(st_a),
        "cpu_tracemalloc_peak_mib": _ro(cpu_pk, 3), "target_vram_gb": round(target_gb, 2),
        "within_target_vram": within_tgt, "scope_note": _TRAIN_SCOPE_NOTE,
        "passed": passed, "status": status,
    }


def _fmt(val: float | None, spec: str = ".2f") -> str:
    return "n/a" if val is None else f"{val:{spec}}"


def _render_report(console: Console, report: dict[str, Any]) -> None:
    env = report["environment"]
    is_cuda = env["device_type"] == "cuda"
    lines = [
        f"Model: [bold]{escape(str(report['model_name']))}[/bold] | Preset: [bold]{escape(str(report['preset']))}[/bold] | "
        f"Variants: [bold]{','.join(report['variants'])}[/bold] | Profile: [bold]{escape(str(env['profile_name']))}[/bold]",
        f"Device: [bold]{escape(str(env['effective_device']))}[/bold] (requested={escape(str(env['requested_device']))}) | "
        f"PyTorch: {escape(str(env['torch']))} | param={env['param_dtype']} compute={env['compute_dtype']} "
        f"state={env['state_dtype']} (snap={env['state_snapshot_dtype']}) | autocast={env['use_autocast']} fused={env['use_fused_optimizer']}",
    ]
    if is_cuda and env["gpu_name"]:
        lines.append(
            f"GPU: [bold]{escape(str(env['gpu_name']))}[/bold] (cc={env['gpu_cc']}, "
            f"total={env['gpu_total_vram_mib']:.0f} MiB / {env['gpu_total_vram_gib']:.2f} GiB, bf16={env['bf16_supported']})"
        )
    elif env["fallback_used"]:
        lines.append(
            f"[yellow]CPU fallback active[/yellow] ({escape(str(env['fallback_reason']))}): "
            "CUDA VRAM fields set to null; measuring Python allocations via tracemalloc."
        )
    console.print(Panel("\n".join(lines), title="bin VRAM & O(1) Recurrence Benchmark", box=box.ASCII))

    for vn in report["variants"]:
        vr = report["results"][vn]
        inf, verd = vr["inference"], vr["inference"]["verdict"]
        title = (
            f"Inference O(1) -- {vr['preset']}/{vn} (params={vr['params_total']:,}, d={vr['d_model']}, "
            f"d_ff={vr['d_ff_used']}, L={inf['seq_len']}, W={inf['local_window_turns']}, K={inf['ext_facts']}, "
            f"S_t={vr['delta_state_bytes_f32'] // 1024}KB/{vr['delta_state_bytes_snap'] // 1024}KB)"
        )
        tbl = Table(title=title, box=box.ASCII)
        for col in ("Turns", "E[R]", "||S_t||", "Total ms", "ms/turn", "p50 ms", "p95 ms", "turns/s"):
            tbl.add_column(col, justify="right", style="bold" if col == "Turns" else None)
        for col in (("Steady MiB", "WinPk MiB", "CumPk MiB", "ResPk MiB") if is_cuda else ("CPU Cur MiB", "CPU WinPk MiB", "CPU CumPk MiB")):
            tbl.add_column(col, justify="right")
        for r in inf["horizons"]:
            base = [f"{r['turns']:,}", f"{r['mean_steps_run']:.2f}", f"{r['delta_state_norm']:.3f}", f"{r['total_ms']:.1f}", f"{r['mean_ms_per_turn']:.2f}", f"{r['p50_ms']:.2f}", f"{r['p95_ms']:.2f}", f"{r['turns_per_sec']:.1f}"]
            mc = (
                [_fmt(r["steady_allocated_mib"]), _fmt(r["window_peak_allocated_mib"]), _fmt(r["cumulative_peak_allocated_mib"]), _fmt(r["cumulative_peak_reserved_mib"])]
                if is_cuda else [_fmt(r["cpu_tracemalloc_current_mib"], ".3f"), _fmt(r["cpu_tracemalloc_window_peak_mib"], ".3f"), _fmt(r["cpu_tracemalloc_cumulative_peak_mib"], ".3f")]
            )
            tbl.add_row(*base, *mc)
        console.print(tbl)
        clr = "green" if verd["passed"] else "red"
        if verd["is_o1_flat"] is None:
            o1_txt = f"O(1): {verd['o1_flat_label']} (@ {verd['shortest_horizon']} turns)"
        elif is_cuda:
            o1_txt = f"growth {verd['shortest_horizon']}->{verd['longest_horizon']}: steady={verd['steady_growth_mib']:+.3f} MiB, win_peak={verd['window_peak_growth_mib']:+.3f} MiB"
        else:
            o1_txt = f"tracemalloc growth {verd['shortest_horizon']}->{verd['longest_horizon']}: {verd['cpu_growth_mib']:+.3f} MiB"
        pk_txt = (
            f"max_peak={verd['max_cumulative_peak_allocated_mib']:.2f} MiB ({verd['max_cumulative_peak_allocated_gib']:.4f} GiB)"
            if is_cuda else f"peak={verd['cpu_max_peak_mib']:.3f} MiB"
        )
        console.print(f"  Verdict [{clr}]{escape(str(verd['status']))}[/{clr}] | {o1_txt} | {pk_txt}")

    t_rows = [(vn, report["results"][vn]["train_step"]) for vn in report["variants"] if report["results"][vn]["train_step"] is not None]
    if t_rows:
        tt = Table(title="Training Step Benchmark (Core Forward + Backward + AdamW + EMA)", box=box.ASCII)
        for col, j in (("Var", "left"), ("Batch x L", "right"), ("R/k", "right"), ("dtype", "center"), ("ms/step", "right"), ("samp/s", "right")):
            tt.add_column(col, justify=j, style="bold" if col == "Var" else None)
        for col in (("Peak MiB", "Peak GiB", "Res MiB", "Post MiB", "Target GiB") if is_cuda else ("CPU Peak MiB",)):
            tt.add_column(col, justify="right")
        tt.add_column("Status", justify="left")
        for vn, ts in t_rows:
            sc = "green" if ts["passed"] else "red"
            common = [vn, f"{ts['batch_size']}x{ts['seq_len']}", f"{ts['r_max_train']}/{ts['tbptt_steps']}", ts["compute_dtype"], f"{ts['mean_ms_per_step']:.2f}", f"{ts['samples_per_sec']:.1f}"]
            mc = [_fmt(ts["peak_allocated_mib"]), _fmt(ts["peak_allocated_gib"], ".4f"), _fmt(ts["peak_reserved_mib"]), _fmt(ts["steady_post_step_allocated_mib"]), f"<= {ts['target_vram_gb']:.1f}"] if is_cuda else [_fmt(ts["cpu_tracemalloc_peak_mib"], ".3f")]
            tt.add_row(*common, *mc, f"[{sc}]{escape(str(ts['status']))}[/{sc}]")
        console.print(tt)
        console.print(f"  Note: {_TRAIN_SCOPE_NOTE}.")


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    console = Console(safe_box=True, width=None if sys.stdout.isatty() else 144)

    for flag, val, lo in (("--batch-size", args.batch_size, 1), ("--seq-len", args.seq_len, 1), ("--warmup-turns", args.warmup_turns, 0)):
        if val is not None and val < lo:
            parser.error(f"{flag} must be >= {lo}, got {val}")
    try:
        turns = _parse_turns(args.turns) if args.turns is not None else (SMOKE_TURNS if args.smoke else DEFAULT_TURNS)
        variants = parse_variant_list(args.variant, default=("M1",))
        resolved, env_meta = _resolve_benchmark_config(
            requested_device=args.device, profile_override=args.profile,
            preset_name=args.preset, first_variant=variants[0], seed=args.seed,
        )
    except ValueError as exc:
        parser.error(str(exc))

    paths_cfg, model_cfg, first_eff = resolved.paths, resolved.model_config, resolved.effective
    for vn in variants:
        if vn not in model_cfg.variants:
            parser.error(f"Unknown variant {vn!r} in configs/model.yaml")

    seed = int(first_eff.runtime.seed)
    warmup = int((1 if args.smoke else 2) if args.warmup_turns is None else args.warmup_turns)
    match_budget = not bool(args.no_match_budget)
    train_tgt_gb = float(first_eff.hardware.target_vram_gb) if first_eff.hardware.target_vram_gb > 0.0 else DEFAULT_TRAIN_TARGET_VRAM_GB

    results: dict[str, Any] = {}
    overall_ok = True
    for idx, vn in enumerate(variants):
        eff = first_eff if idx == 0 else dataclasses.replace(first_eff, variant_name=vn, variant=model_cfg.variants[vn])
        rt = configure_torch_runtime(eff)
        dev, p_dt, c_dt = rt["device"], rt["param_dtype"], rt["compute_dtype"]
        seq_len = int((min(int(eff.hardware.max_surface_len), 32) if args.smoke else int(eff.hardware.max_surface_len)) if args.seq_len is None else args.seq_len)
        train_bs = int((min(int(eff.hardware.batch_size), 4) if args.smoke else int(eff.hardware.batch_size)) if args.batch_size is None else args.batch_size)

        _release_memory(dev)
        model = build_variant_model(eff, match_param_budget=match_budget).to(device=dev, dtype=p_dt)
        pc = count_parameters(model)
        s_elems = int(eff.preset.n_heads) * int(eff.preset.d_head) * int(eff.preset.d_head)
        snap_b = 2 if eff.state_snapshot_dtype in ("bfloat16", "float16") else 4
        inf_res = benchmark_inference_horizons(
            model, eff, turns=turns, seq_len=seq_len, warmup_turns=warmup,
            seed=seed, device=dev, compute_dtype=c_dt,
        )
        vmeta: dict[str, Any] = {
            "variant": vn, "preset": eff.preset_name, "params_total": int(pc["total"]), "params_trainable": int(pc["trainable"]),
            "d_model": int(eff.preset.d_model), "d_ff_used": int(model.d_ff_used),
            "use_delta_state": bool(model.use_delta_state), "use_adaptive_recurrence": bool(model.use_adaptive_recurrence),
            "use_verifier_head": bool(model.use_verifier_head),
            "delta_state_bytes_f32": s_elems * 4 if model.use_delta_state else 0,
            "delta_state_bytes_snap": s_elems * snap_b if model.use_delta_state else 0,
            "inference": inf_res, "train_step": None,
        }
        del model
        _release_memory(dev)
        overall_ok = overall_ok and bool(inf_res["verdict"]["passed"])
        if args.train_step:
            ts_res = benchmark_train_step(
                eff, match_param_budget=match_budget, batch_size=train_bs, seq_len=seq_len,
                smoke=bool(args.smoke), seed=seed, device=dev, param_dtype=p_dt, compute_dtype=c_dt,
            )
            vmeta["train_step"] = ts_res
            overall_ok = overall_ok and bool(ts_res["passed"])
        results[vn] = vmeta

    report: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION, "timestamp_utc": dt.datetime.now(dt.UTC).isoformat(timespec="seconds"),
        "model_name": model_cfg.model_name, "preset": args.preset, "variants": list(variants),
        "turns": list(turns), "smoke": bool(args.smoke), "match_param_budget": match_budget, "seed": seed,
        "paths": {"project_root": paths_cfg.project_root, "runs_dir": paths_cfg.storage.get("runs_dir"), "exports_dir": paths_cfg.storage.get("exports_dir")},
        "environment": env_meta,
        "thresholds": {
            "inference_ideal_vram_gb": INFERENCE_IDEAL_VRAM_GB, "inference_hard_vram_gb": INFERENCE_HARD_VRAM_GB,
            "o1_flat_tolerance_mib": O1_FLAT_TOLERANCE_MIB, "train_target_vram_gb": round(train_tgt_gb, 2),
        },
        "notes": {"train_step_scope": _TRAIN_SCOPE_NOTE},
        "results": results, "overall_passed": bool(overall_ok),
    }
    assert_all_finite_json(report)
    _render_report(console, report)
    if args.json_out:
        out_path = pathlib.Path(args.json_out).expanduser()
        atomic_write_text(out_path, json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False) + "\n")
        console.print(f"Saved JSON report: {escape(str(out_path.resolve()))}")
    return 0 if overall_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
