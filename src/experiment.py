"""Reproducible experiment run directory, atomic checkpoints & PyTorch runtime setup for bin."""

from __future__ import annotations

import datetime as dt
import json
import os
import pathlib
import random
import subprocess
import threading
import uuid
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import numpy as np
import yaml

from src.config import EffectiveConfig


@dataclass(frozen=True)
class RunPaths:
    run_id: str
    run_dir: pathlib.Path
    config_file: pathlib.Path
    git_rev_file: pathlib.Path
    metrics_file: pathlib.Path
    best_ckpt: pathlib.Path
    last_ckpt: pathlib.Path


def _unique_tmp_path(target: pathlib.Path) -> pathlib.Path:
    tid = threading.get_ident()
    token = uuid.uuid4().hex[:12]
    return target.with_name(f"{target.name}.tmp.{os.getpid()}.{tid}.{token}")


def _cleanup_tmp(tmp: pathlib.Path) -> None:
    try:
        if tmp.exists():
            tmp.unlink()
    except OSError:
        pass


def get_git_revision(repo_root: pathlib.Path) -> str:
    try:
        sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        dirty = subprocess.check_output(
            ["git", "status", "--porcelain"],
            cwd=repo_root,
            stderr=subprocess.DEVNULL,
            text=True,
            timeout=5,
        ).strip()
        return f"{sha} ({'dirty' if dirty else 'clean'})"
    except (OSError, subprocess.SubprocessError):
        return "unknown"


def atomic_write_text(path: pathlib.Path, content: str, encoding: str = "utf-8") -> None:
    """Write text atomically using a unique temp file, flush+fsync, and ``os.replace``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(path)
    try:
        with tmp.open("w", encoding=encoding, newline="\n") as fh:
            fh.write(content)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        _cleanup_tmp(tmp)
        raise


def append_jsonl(path: pathlib.Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8", newline="\n") as fh:
        fh.write(json.dumps(dict(record), ensure_ascii=False) + "\n")


def create_run_dir(
    runs_root: str | pathlib.Path,
    effective_cfg: EffectiveConfig,
    *,
    tag: str | None = None,
    repo_root: pathlib.Path | None = None,
) -> RunPaths:
    """Create runs/<timestamp>_<preset>_<variant>[_<tag>]/ with config & git snapshot."""
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M%S")
    parts = [ts, effective_cfg.preset_name, effective_cfg.variant_name]
    if tag:
        clean_tag = "".join(ch if (ch.isalnum() or ch in "-_") else "-" for ch in tag.strip())
        if clean_tag:
            parts.append(clean_tag)
    base_id = "_".join(parts)

    root = pathlib.Path(runs_root)
    root.mkdir(parents=True, exist_ok=True)
    suffix = 0
    while True:
        run_id = base_id if suffix == 0 else f"{base_id}_{suffix}"
        run_dir = root / run_id
        try:
            run_dir.mkdir(parents=False, exist_ok=False)
            break
        except FileExistsError:
            suffix += 1

    paths = RunPaths(
        run_id=run_id,
        run_dir=run_dir,
        config_file=run_dir / "config_resolved.yaml",
        git_rev_file=run_dir / "git_rev.txt",
        metrics_file=run_dir / "metrics.jsonl",
        best_ckpt=run_dir / "best.pt",
        last_ckpt=run_dir / "last.pt",
    )

    if effective_cfg.checkpoint.save_resolved_config:
        dumped = yaml.safe_dump(effective_cfg.to_dict(), sort_keys=False, allow_unicode=True)
        atomic_write_text(paths.config_file, dumped)
    if effective_cfg.checkpoint.save_git_rev:
        rev = get_git_revision(repo_root or root.parent)
        atomic_write_text(paths.git_rev_file, rev + "\n")

    return paths


def configure_torch_runtime(effective_cfg: EffectiveConfig) -> dict[str, Any]:
    """Apply seed, TF32, matmul precision & return resolved torch device/dtypes."""
    import torch

    rt = effective_cfg.runtime
    random.seed(rt.seed)
    np.random.seed(rt.seed)
    torch.manual_seed(rt.seed)
    if effective_cfg.device_type == "cuda" and torch.cuda.is_available():
        torch.cuda.manual_seed_all(rt.seed)
        torch.backends.cuda.matmul.allow_tf32 = rt.allow_tf32
        torch.backends.cudnn.allow_tf32 = rt.allow_tf32
        torch.set_float32_matmul_precision(rt.matmul_precision)
    if rt.deterministic:
        torch.use_deterministic_algorithms(True, warn_only=True)

    return {
        "device": torch.device(effective_cfg.device),
        "param_dtype": getattr(torch, effective_cfg.param_dtype),
        "compute_dtype": getattr(torch, effective_cfg.compute_dtype),
        "state_dtype": getattr(torch, effective_cfg.state_dtype),
        "state_snapshot_dtype": getattr(torch, effective_cfg.state_snapshot_dtype),
    }


def save_checkpoint_atomic(path: pathlib.Path, payload: Mapping[str, Any]) -> None:
    """Write a PyTorch checkpoint via unique temp file, flush+fsync, and ``os.replace``."""
    import torch

    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(path)
    try:
        with tmp.open("wb") as fh:
            torch.save(dict(payload), fh)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        _cleanup_tmp(tmp)
        raise
