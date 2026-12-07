"""Verify Python, PyTorch (CUDA/CPU), AMP precision, fused AdamW, SQLite WAL & bin configs."""

from __future__ import annotations

import argparse
import importlib.metadata
import math
import os
import pathlib
import sqlite3
import sys
import tempfile

import numpy as np
import torch
import torch.nn.functional as F
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    load_model_config,
    load_paths_config,
    resolve_effective_config,
)
from src.experiment import configure_torch_runtime  # noqa: E402


def assert_on_drive(path_str: str, required_drive: str, label: str) -> None:
    p = pathlib.Path(path_str).resolve()
    drive = p.drive.rstrip(":").upper()
    if drive != required_drive.upper():
        raise RuntimeError(f"{label} ({p}) is on drive {drive}:, expected {required_drive}:")


def _pkg_version(name: str) -> str:
    try:
        return importlib.metadata.version(name)
    except importlib.metadata.PackageNotFoundError:
        return "<not installed>"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify bin environment setup.")
    parser.add_argument("--profile", default=None, help="Override hardware profile name.")
    parser.add_argument("--preset", default=None, help="Override model preset name.")
    parser.add_argument("--variant", default=None, help="Override ablation variant (B0/B1/B2/M1).")
    parser.add_argument("--stage", default=None, help="Override active loss stage.")
    parser.add_argument("--dtype", default=None, help="Override runtime compute_dtype.")
    parser.add_argument("--delta-steps", type=int, default=100, help="Delta-rule stability smoke steps.")
    parser.add_argument("--allow-cpu", action="store_true", help="Exit 0 even if CUDA is unavailable.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths_cfg = load_paths_config(ROOT)
    model_cfg = load_model_config(ROOT)

    req_drive = paths_cfg.guards.require_drive
    if req_drive:
        assert_on_drive(sys.executable, req_drive, "sys.executable")
        assert_on_drive(paths_cfg.cache_root, req_drive, "cache.root")
        for key, path_val in paths_cfg.storage.items():
            assert_on_drive(path_val, req_drive, f"storage.{key}")

    print(f"Model / pkg  : {model_cfg.model_name} (pkg bin=={_pkg_version('bin')})")
    print(f"Repo root    : {paths_cfg.project_root}")
    print(f"Local paths  : {paths_cfg.local_override_used or '<none — portable defaults>'}")
    print(f"Local model  : {model_cfg.local_override_used or '<none — repo defaults>'}")
    print(f"Cache root   : {paths_cfg.cache_root} (require_drive={req_drive or 'any'})")
    print(f"Python       : {sys.version.split()[0]} ({sys.executable})")
    print(f"Core deps    : numpy=={np.__version__} | pyyaml=={yaml.__version__} | sqlite=={sqlite3.sqlite_version}")
    print(f"Dev/CLI deps : pytest=={_pkg_version('pytest')} | rich=={_pkg_version('rich')} | ruff=={_pkg_version('ruff')}")
    print(f"PyTorch      : {torch.__version__} (cuda={torch.version.cuda})")

    cuda_ok = torch.cuda.is_available()
    print(f"CUDA avail   : {cuda_ok}")
    for env_name in (
        "UV_CACHE_DIR",
        "UV_PYTHON_INSTALL_DIR",
        "UV_TOOL_DIR",
        "PIP_CACHE_DIR",
        "TORCH_HOME",
        "TEMP",
    ):
        print(f"  {env_name:22s} = {os.environ.get(env_name, '<unset>')}")

    # Verify SQLite WAL mode & Vietnamese UTF-8 NFC
    tmp_dir = pathlib.Path(paths_cfg.cache["tmp"])
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_dir) as td:
        db_file = pathlib.Path(td) / "wal_check.db"
        conn = sqlite3.connect(db_file)
        try:
            mode = conn.execute("PRAGMA journal_mode=WAL;").fetchone()[0]
            conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, txt TEXT);")
            conn.execute("INSERT INTO t (txt) VALUES (?);", ("con mèo tiếng Việt NFC",))
            val = conn.execute("SELECT txt FROM t;").fetchone()[0]
        finally:
            conn.close()
        if mode.lower() != "wal" or val != "con mèo tiếng Việt NFC":
            raise RuntimeError(f"SQLite WAL/UTF-8 check failed: mode={mode}, val={val!r}")
    print("SQLite WAL   : OK (UTF-8 Vietnamese verified)")

    dev_idx = model_cfg.runtime.device_index
    total_vram_gb: float | None = None
    bf16_ok = False
    if cuda_ok:
        if dev_idx >= torch.cuda.device_count():
            raise RuntimeError(
                f"runtime.device_index={dev_idx} out of range (device_count={torch.cuda.device_count()})"
            )
        props = torch.cuda.get_device_properties(dev_idx)
        total_vram_gb = props.total_memory / (1024**3)
        bf16_ok = torch.cuda.is_bf16_supported()
        print(
            f"GPU {dev_idx}        : {props.name} | cc={props.major}.{props.minor} | "
            f"total_vram={props.total_memory / (1024**2):.0f} MiB ({total_vram_gb:.2f} GiB) | bf16={bf16_ok}"
        )

    eff = resolve_effective_config(
        model_cfg,
        cuda_available=cuda_ok,
        total_vram_gb=total_vram_gb,
        bf16_supported=bf16_ok,
        profile_override=args.profile,
        preset_override=args.preset,
        variant_override=args.variant,
        loss_stage_override=args.stage,
        compute_dtype_override=args.dtype,
    )
    hw = eff.hardware
    pr = eff.preset
    print(
        f"HW profile   : {eff.profile_name} ({eff.device}) | batch={hw.batch_size}x{hw.grad_accum} "
        f"(eff={eff.effective_batch_size}) | workers={hw.num_workers} | grad_ckpt={hw.grad_checkpointing} | "
        f"max_surf={hw.max_surface_len} | R={hw.r_max_train}/{hw.r_max_eval}"
    )
    print(
        f"Precision    : param={eff.param_dtype} | compute={eff.compute_dtype} | "
        f"state={eff.state_dtype} (snap={eff.state_snapshot_dtype}) | "
        f"autocast={eff.use_autocast} | tf32={eff.runtime.allow_tf32} | fused_adamw={eff.use_fused_optimizer}"
    )
    print(
        f"Model config : preset={eff.preset_name} variant={eff.variant_name} "
        f"d_model={pr.d_model} heads={pr.n_heads}x{pr.d_head} d_ff={pr.d_ff} "
        f"zy={eff.reasoning.dual_state_zy} slots_it={eff.reasoning.slot_attention_iters} "
        f"tbptt={eff.reasoning.tbptt_steps} halting={eff.reasoning.halting.mode}"
    )
    ret = eff.memory.retrieval
    print(
        f"Train / mem  : sched={eff.training.lr_schedule} ema={eff.training.ema.decay if eff.training.ema.enabled else 'off'} "
        f"rlvr={eff.training.rlvr_algorithm} pref={eff.training.preference_algorithm} "
        f"conformal_a={eff.training.conformal_alpha} ret=vec({ret.vector_weight})+ppr({ret.ppr_weight}) "
        f"emb={ret.embed_storage_dtype} k={ret.initial_topk}->{ret.max_total_facts} "
        f"stage={eff.loss_stage_name} sleep={eff.sleep_schedule_name}"
    )

    requested_profile = args.profile or model_cfg.active.hardware_profile
    explicit_cpu = (
        requested_profile != "auto"
        and requested_profile in model_cfg.hardware_profiles
        and model_cfg.hardware_profiles[requested_profile].device == "cpu"
    )
    if eff.device_type != "cuda":
        if args.allow_cpu or explicit_cpu:
            print("CPU mode     : OK (skipping CUDA smoke test)")
            return 0
        print("ERROR: CUDA unavailable! Pass --allow-cpu for CPU-only check.", file=sys.stderr)
        return 1

    rt_torch = configure_torch_runtime(eff)
    dev = rt_torch["device"]
    param_dtype = rt_torch["param_dtype"]
    compute_dtype = rt_torch["compute_dtype"]
    state_dtype = rt_torch["state_dtype"]

    torch.cuda.reset_peak_memory_stats(dev)

    # AMP smoke test: FP32 master weights + BF16/FP16 autocast + fused AdamW + SDPA
    d_m, nh, dh = pr.d_model, pr.n_heads, pr.d_head
    lin = torch.nn.Linear(d_m, d_m, bias=False, device=dev, dtype=param_dtype)
    opt = torch.optim.AdamW(
        lin.parameters(),
        lr=eff.training.lr,
        betas=eff.training.betas,
        eps=eff.training.eps,
        weight_decay=eff.training.weight_decay,
        fused=eff.use_fused_optimizer,
    )
    x = torch.randn(hw.batch_size, eff.structure.max_entity_slots, d_m, device=dev, dtype=param_dtype)
    with torch.amp.autocast(device_type="cuda", dtype=compute_dtype, enabled=eff.use_autocast):
        y = lin(x)
        q = y.view(hw.batch_size, eff.structure.max_entity_slots, nh, dh).transpose(1, 2)
        attn = F.scaled_dot_product_attention(q, q, q)
        loss = attn.float().pow(2).mean()
    opt.zero_grad(set_to_none=eff.training.grad_set_to_none)
    loss.backward()
    if not (torch.isfinite(loss) and lin.weight.grad is not None and torch.isfinite(lin.weight.grad).all()):
        raise RuntimeError("Non-finite loss or gradient in AMP CUDA smoke test")
    opt.step()

    # Contraction sanity check for symmetric Gated Delta-Rule (incl. negative eigenvalues when scale == 2.0)
    mem = eff.memory
    alpha_val = 1.0 / (1.0 + math.exp(-mem.delta_alpha_init_bias))
    beta_init = mem.delta_beta_scale / (1.0 + math.exp(-mem.delta_beta_init_bias))
    beta_hi = max(beta_init, mem.delta_beta_scale - 0.02)
    with torch.no_grad():
        state = torch.zeros(nh, dh, dh, device=dev, dtype=state_dtype)
        alpha = torch.full((nh, 1, 1), alpha_val, device=dev, dtype=state_dtype)
        for step in range(args.delta_steps):
            k = torch.randn(nh, dh, device=dev, dtype=state_dtype)
            k = k / (k.norm(dim=-1, keepdim=True) + mem.delta_rule_eps)
            v = torch.randn(nh, dh, device=dev, dtype=state_dtype)
            beta_cur = beta_init if step < args.delta_steps // 2 else beta_hi
            beta = torch.full((nh, 1, 1), beta_cur, device=dev, dtype=state_dtype)
            s_dec = alpha * state
            sk = torch.einsum("hij,hj->hi", s_dec, k)
            state = s_dec + beta * torch.einsum("hi,hj->hij", v - sk, k)
        max_norm = float(state.norm(dim=(-2, -1)).max().item())
        if not np.isfinite(max_norm):
            raise RuntimeError("Delta-rule state became non-finite")

    torch.cuda.synchronize(dev)
    peak_mb = torch.cuda.max_memory_allocated(dev) / (1024**2)
    print(
        f"CUDA smoke   : OK (param={eff.param_dtype}, amp={eff.compute_dtype}, fused={eff.use_fused_optimizer}) | "
        f"Delta {args.delta_steps}-step (a={alpha_val:.2f}, b0={beta_init:.2f}, b_max={beta_hi:.2f}) "
        f"max_norm={max_norm:.3f} | peak_alloc={peak_mb:.2f} MiB"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
