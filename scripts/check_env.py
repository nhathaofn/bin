"""Verify Python, PyTorch (CUDA/CPU), dtype, hardware profile, SQLite WAL & portable paths."""

from __future__ import annotations

import argparse
import os
import pathlib
import sqlite3
import sys
import tempfile

import numpy as np
import torch
import yaml

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.config import (  # noqa: E402
    auto_select_hardware_profile,
    load_model_config,
    load_paths_config,
    resolve_runtime_dtype,
)


def assert_on_drive(path_str: str, required_drive: str, label: str) -> None:
    p = pathlib.Path(path_str).resolve()
    drive = p.drive.rstrip(":").upper()
    if drive != required_drive.upper():
        raise RuntimeError(f"{label} ({p}) is on drive {drive}:, expected {required_drive}:")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Verify daudau environment setup.")
    parser.add_argument("--profile", default=None, help="Override hardware profile name.")
    parser.add_argument("--preset", default=None, help="Override model preset name.")
    parser.add_argument("--allow-cpu", action="store_true", help="Exit 0 even if CUDA is unavailable.")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    paths_cfg = load_paths_config(ROOT)
    model_cfg = load_model_config(ROOT)

    req_drive = paths_cfg["guards"].get("require_drive")
    if req_drive:
        assert_on_drive(sys.executable, req_drive, "sys.executable")
        assert_on_drive(paths_cfg["cache"]["root"], req_drive, "cache.root")
        assert_on_drive(paths_cfg["storage"]["memory_db"], req_drive, "storage.memory_db")
        assert_on_drive(paths_cfg["storage"]["checkpoints_dir"], req_drive, "storage.checkpoints_dir")

    local_override = ROOT / "configs" / "paths.local.yaml"
    print(f"Repo root    : {paths_cfg['project_root']}")
    print(f"Local paths  : {local_override if local_override.is_file() else '<none — using portable defaults>'}")
    print(f"Cache root   : {paths_cfg['cache']['root']} (require_drive={req_drive or 'any'})")
    print(f"Python       : {sys.version.split()[0]} ({sys.executable})")
    print(f"NumPy        : {np.__version__}")
    print(f"PyYAML       : {yaml.__version__}")
    print(f"SQLite       : {sqlite3.sqlite_version}")
    print(f"PyTorch      : {torch.__version__}")
    print(f"Torch CUDA   : {torch.version.cuda}")
    cuda_ok = torch.cuda.is_available()
    print(f"CUDA avail   : {cuda_ok}")

    for env_name in ("UV_CACHE_DIR", "PIP_CACHE_DIR", "TORCH_HOME", "HF_HOME", "TEMP"):
        print(f"  {env_name:14s} = {os.environ.get(env_name, '<unset>')}")

    # Verify SQLite WAL mode & Vietnamese UTF-8 NFC
    tmp_dir = pathlib.Path(paths_cfg["cache"]["tmp"])
    tmp_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=tmp_dir) as td:
        db_file = pathlib.Path(td) / "wal_check.db"
        conn = sqlite3.connect(db_file)
        mode = conn.execute("PRAGMA journal_mode=WAL;").fetchone()[0]
        conn.execute("CREATE TABLE t (id INTEGER PRIMARY KEY, txt TEXT);")
        conn.execute("INSERT INTO t (txt) VALUES (?);", ("con mèo tiếng Việt NFC",))
        val = conn.execute("SELECT txt FROM t;").fetchone()[0]
        conn.close()
        if mode.lower() != "wal" or val != "con mèo tiếng Việt NFC":
            raise RuntimeError(f"SQLite WAL/UTF-8 check failed: mode={mode}, val={val!r}")
    print("SQLite WAL   : OK (UTF-8 Vietnamese verified)")

    total_vram_gb: float | None = None
    bf16_ok = False
    if cuda_ok:
        props = torch.cuda.get_device_properties(0)
        total_vram_gb = props.total_memory / (1024**3)
        bf16_ok = torch.cuda.is_bf16_supported()
        print(
            f"GPU 0        : {props.name} | cc={props.major}.{props.minor} | "
            f"total_vram={props.total_memory / (1024**2):.0f} MiB ({total_vram_gb:.2f} GiB) | bf16={bf16_ok}"
        )

    profile_name = args.profile or model_cfg["active_hardware_profile"]
    if profile_name == "auto":
        profile_name = auto_select_hardware_profile(cuda_ok, total_vram_gb)
    hw_profile = model_cfg["hardware_profiles"][profile_name]

    preset_name = args.preset or model_cfg["active_preset"]
    preset = model_cfg["presets"][preset_name]
    if preset["n_heads"] * preset["d_head"] != preset["d_model"]:
        raise RuntimeError(f"Invalid preset {preset_name}: n_heads * d_head != d_model")

    eff_batch = hw_profile["batch_size"] * hw_profile["grad_accum"]
    dtype_str = resolve_runtime_dtype(hw_profile["dtype"], cuda_ok, bf16_ok)
    print(
        f"HW profile   : {profile_name} | batch={hw_profile['batch_size']}x{hw_profile['grad_accum']} "
        f"(eff={eff_batch}) | grad_ckpt={hw_profile['grad_checkpointing']} | dtype={dtype_str} | "
        f"max_seq={hw_profile['max_seq_len']} | R={hw_profile['r_max_train']}/{hw_profile['r_max_eval']}"
    )
    print(
        f"Model config : preset={preset_name} variant={model_cfg['active_variant']} "
        f"d_model={preset['d_model']} heads={preset['n_heads']} d_ff={preset['d_ff']} "
        f"sleep={model_cfg['active_sleep_schedule']}"
    )

    if not cuda_ok:
        if args.allow_cpu:
            print("CPU mode     : OK (--allow-cpu set; skipping CUDA smoke test)")
            return 0
        print("ERROR: torch.cuda.is_available() is False! Pass --allow-cpu for CPU-only check.", file=sys.stderr)
        return 1

    dev = torch.device("cuda:0")
    torch_dtype = getattr(torch, dtype_str)
    torch.cuda.reset_peak_memory_stats(dev)
    torch.manual_seed(model_cfg["runtime"]["seed"])

    d_m = preset["d_model"]
    a = torch.randn(hw_profile["batch_size"], d_m, device=dev, dtype=torch_dtype, requires_grad=True)
    b = torch.randn(d_m, d_m, device=dev, dtype=torch_dtype, requires_grad=True)
    out = (a @ b).sum()
    out.backward()
    if not (torch.isfinite(out) and torch.isfinite(a.grad).all() and torch.isfinite(b.grad).all()):
        raise RuntimeError(f"Non-finite output or gradient in {dtype_str} smoke test")

    # Quick contraction sanity check for Gated Delta-Rule update on CUDA
    with torch.no_grad():
        nh, dh = preset["n_heads"], preset["d_head"]
        state = torch.zeros(nh, dh, dh, device=dev, dtype=torch.float32)
        for _ in range(100):
            k = torch.randn(nh, dh, device=dev, dtype=torch.float32)
            k = k / (k.norm(dim=-1, keepdim=True) + 1e-6)
            v = torch.randn(nh, dh, device=dev, dtype=torch.float32)
            alpha = torch.full((nh, 1, 1), 0.95, device=dev)
            beta = torch.full((nh, 1, 1), 0.25, device=dev)
            s_dec = alpha * state
            sk = torch.einsum("hij,hj->hi", s_dec, k)
            err = v - sk
            state = s_dec + beta * torch.einsum("hi,hj->hij", err, k)
        max_norm = float(state.norm(dim=(-2, -1)).max().item())
        if not np.isfinite(max_norm):
            raise RuntimeError("Delta-rule state became non-finite")

    torch.cuda.synchronize(dev)
    peak_mb = torch.cuda.max_memory_allocated(dev) / (1024**2)
    print(f"CUDA smoke   : OK ({dtype_str}) | Delta 100-step max Frobenius norm={max_norm:.3f} | peak_alloc={peak_mb:.2f} MiB")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
