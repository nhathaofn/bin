"""Portable configuration loader supporting machine-local overrides."""

from __future__ import annotations

import copy
import pathlib
from typing import Any

import yaml

CACHE_SUBDIRS = ("uv", "uv_python", "uv_tools", "pip", "torch", "huggingface", "tmp")


def find_repo_root(start: pathlib.Path | None = None) -> pathlib.Path:
    cur = (start or pathlib.Path(__file__)).resolve()
    if cur.is_file():
        cur = cur.parent
    for parent in (cur, *cur.parents):
        if (parent / "pyproject.toml").is_file() and (parent / "configs").is_dir():
            return parent
    raise FileNotFoundError(f"Could not locate repository root from {cur}")


def deep_merge(base: dict[str, Any], override: dict[str, Any]) -> dict[str, Any]:
    merged = copy.deepcopy(base)
    for key, val in override.items():
        if isinstance(val, dict) and isinstance(merged.get(key), dict):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _resolve_path(raw: str, root: pathlib.Path) -> str:
    p = pathlib.Path(raw).expanduser()
    if not p.is_absolute():
        p = root / p
    return str(p.resolve())


def load_paths_config(
    repo_root: pathlib.Path | None = None,
    local_override: pathlib.Path | None = None,
    use_local_override: bool = True,
) -> dict[str, Any]:
    root = (repo_root or find_repo_root()).resolve()
    base_file = root / "configs" / "paths.yaml"
    cfg: dict[str, Any] = yaml.safe_load(base_file.read_text(encoding="utf-8")) or {}

    override_file = local_override or (root / "configs" / "paths.local.yaml")
    if use_local_override and override_file.is_file():
        override_data = yaml.safe_load(override_file.read_text(encoding="utf-8")) or {}
        if isinstance(override_data, dict):
            cfg = deep_merge(cfg, override_data)

    cfg["project_root"] = str(root)
    cfg["venv_dir"] = _resolve_path(cfg.get("venv_dir", ".venv"), root)

    cache_cfg = dict(cfg.get("cache") or {})
    cache_root = _resolve_path(cache_cfg.get("root", ".cache"), root)
    cache_cfg["root"] = cache_root
    cache_root_path = pathlib.Path(cache_root)
    for sub in CACHE_SUBDIRS:
        if sub in cache_cfg and cache_cfg[sub]:
            cache_cfg[sub] = _resolve_path(cache_cfg[sub], root)
        else:
            cache_cfg[sub] = str((cache_root_path / sub).resolve())
    cfg["cache"] = cache_cfg

    storage_cfg = dict(cfg.get("storage") or {})
    for key, val in list(storage_cfg.items()):
        storage_cfg[key] = _resolve_path(val, root)
    cfg["storage"] = storage_cfg

    guards = dict(cfg.get("guards") or {})
    guards.setdefault("require_drive", None)
    guards.setdefault("min_free_gb", 15.0)
    guards.setdefault("min_recommended_pagefile_gb", 24.0)
    cfg["guards"] = guards
    return cfg


def load_model_config(
    repo_root: pathlib.Path | None = None,
    local_override: pathlib.Path | None = None,
    use_local_override: bool = True,
) -> dict[str, Any]:
    root = (repo_root or find_repo_root()).resolve()
    base_file = root / "configs" / "model_v1.yaml"
    cfg: dict[str, Any] = yaml.safe_load(base_file.read_text(encoding="utf-8")) or {}

    override_file = local_override or (root / "configs" / "model.local.yaml")
    if use_local_override and override_file.is_file():
        override_data = yaml.safe_load(override_file.read_text(encoding="utf-8")) or {}
        if isinstance(override_data, dict):
            cfg = deep_merge(cfg, override_data)
    return cfg


def auto_select_hardware_profile(
    cuda_available: bool,
    total_vram_gb: float | None = None,
) -> str:
    if not cuda_available or total_vram_gb is None or total_vram_gb <= 0:
        return "cpu-debug"
    if total_vram_gb >= 18.0:
        return "cloud-24gb"
    if total_vram_gb >= 9.0:
        return "rtx3060-12gb"
    if total_vram_gb >= 5.0:
        return "rtx3050-6gb"
    return "low-vram-4gb"


def resolve_runtime_dtype(
    requested: str,
    cuda_available: bool,
    bf16_supported: bool,
) -> str:
    req = requested.lower()
    if not cuda_available:
        return "float32"
    if req == "auto":
        return "bfloat16" if bf16_supported else "float16"
    if req == "bfloat16" and not bf16_supported:
        return "float16"
    return req
