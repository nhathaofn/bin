"""Shared CLI helpers for config/ablations, MemoryStore lifecycle, checkpoints & real collation."""

from __future__ import annotations

import contextlib
import dataclasses
import math
import pathlib
import sys
import tempfile
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn


def ensure_repo_root(start: str | pathlib.Path | None = None) -> pathlib.Path:
    """Locate repository root (``pyproject.toml`` + ``configs/``) and prepend to ``sys.path``."""
    cur = pathlib.Path(start if start is not None else __file__).resolve()
    cur = cur.parent if cur.is_file() else cur
    for parent in (cur, *cur.parents):
        if (parent / "pyproject.toml").is_file() and (parent / "configs").is_dir():
            if (rs := str(parent)) not in sys.path:
                sys.path.insert(0, rs)
            return parent
    raise FileNotFoundError(f"Could not locate repository root from {cur}")


REPO_ROOT: pathlib.Path = ensure_repo_root()

from scripts.export_bundle import (  # noqa: E402
    is_tensor_dict,
    load_safetensors_dict,
    propagate_tied_ema,
    read_verified_binpkg_weights,
    tensor_storage_sig,
)
from src.config import (  # noqa: E402
    VALID_HALTING_MODES,
    VALID_RLVR_ALGORITHMS,
    DerPpConfig,
    EffectiveConfig,
    ModelConfig,
    PathsConfig,
    auto_select_hardware_profile,
    load_model_config,
    load_paths_config,
    resolve_effective_config,
    validate_model_config,
)
from src.core.baselines import VARIANT_NAMES  # noqa: E402
from src.core.brain import _validate_verifier_temperature as normalize_verifier_temperature  # noqa: E402
from src.core.coda import ClosedOutputVocab, ConstructionScorer  # noqa: E402
from src.core.dynamic_embed import mup_width_mult, stable_onto_bucket  # noqa: E402
from src.env.world.models import compute_entity_embed  # noqa: E402
from src.experiment import get_git_revision, save_checkpoint_atomic  # noqa: E402
from src.learning.sleep_trainer import (  # noqa: E402
    _capture_rng_state,
    _restore_rng_state,
)
from src.memory.store import MemoryStore  # noqa: E402
from src.representation.en_surface import EnglishSurfaceFrontend  # noqa: E402
from src.representation.graph import BinGraph, EdgeType, Intent, Lang, ModifierFlag, NodeKind  # noqa: E402
from src.representation.oov import MAX_LATTICE_CANDIDATES, PAD_ID, SurfaceAnalysis  # noqa: E402
from src.representation.surface_common import (  # noqa: E402
    clear_store_cache,
    scoped_store_cache,
    select_construction_parsed,
)
from src.representation.vi_surface import VietnameseSurfaceFrontend  # noqa: E402
from src.utils import require_finite_float, require_strict_int  # noqa: E402

if TYPE_CHECKING:
    from src.core.brain import BinCoreModel
    from src.env.curriculum.g3_eval import AssociativeRecallEpisode, VerifierExample
    from src.env.curriculum.models import CurriculumExample
    from src.env.curriculum_gen import CurriculumGenerator
    from src.representation.frames import SemanticFrame

DEFAULT_NUM_WORKERS: int = 0
DEFAULT_INCLUDE_WORLD_SNAPSHOTS: bool = False
SUPPORTED_ABLATIONS: tuple[str, ...] = ("beta_scale=<float>", "halting=convergence|ponder_kl", "rlvr=dr_grpo|grpo", "no_ema", "no_der_pp")
_DEFAULT_CKPT_ORDER: tuple[str, ...] = ("stable.pt", "best.pt", "last.pt")
_STRUCT_KEYS = frozenset({"model", "model_state_dict", "ema", "ema_state_dict", "optimizer", "optimizer_state_dict", "scheduler", "scheduler_state_dict", "step", "global_step", "stage", "loss_stage", "config_resolved", "resolved_config"})


@dataclass(frozen=True)
class ResolvedCliConfig:
    """Bundled repository paths, validated ``ModelConfig``, ``EffectiveConfig``, and ablations."""

    repo_root: pathlib.Path
    paths: PathsConfig
    model_config: ModelConfig
    effective: EffectiveConfig
    ablations_applied: dict[str, Any]


@dataclass(frozen=True)
class LoadedCheckpoint:
    """Normalized representation of a trainer checkpoint, raw weight file, or ``.binpkg``."""

    path: str
    model_state_dict: dict[str, torch.Tensor]
    ema_state_dict: dict[str, torch.Tensor] | None = None
    ema_meta: dict[str, Any] | None = None
    selected_state_dict: dict[str, torch.Tensor] = dataclasses.field(default_factory=dict)
    weights_source: str = "model"
    optimizer_state_dict: dict[str, Any] | None = None
    scheduler_state_dict: dict[str, Any] | None = None
    scaler_state_dict: dict[str, Any] | None = None
    cbp_state_dict: dict[str, Any] | None = None
    step: int = 0
    stage: str = ""
    loss_stage: str = ""
    best_score: float | None = None
    metrics: dict[str, Any] = dataclasses.field(default_factory=dict)
    config_resolved: dict[str, Any] | None = None
    conformal_q_hat: float | None = None
    intent_q_hat: float | None = None
    verifier_temperature: tuple[float, float, float] | None = None
    rng_state: dict[str, Any] | None = None
    git_rev: str = "unknown"
    metadata: dict[str, Any] = dataclasses.field(default_factory=dict)


def probe_cuda_capabilities(device_index: int = 0) -> tuple[bool, float | None, bool]:
    """Return ``(cuda_available, total_vram_gb, bf16_supported)`` for *device_index*."""
    idx = require_strict_int(device_index, "device_index", minimum=0)
    if not torch.cuda.is_available():
        return False, None, False
    if idx >= (cnt := int(torch.cuda.device_count())):
        raise ValueError(f"CUDA device_index={idx} out of range (device_count={cnt})")
    return True, float(torch.cuda.get_device_properties(idx).total_memory) / float(1024**3), bool(torch.cuda.is_bf16_supported())


def parse_ablation_flags(raw: Sequence[str] | str | None) -> list[str]:
    """Normalize repeatable and/or comma-separated ``--ablation`` tokens into a flat list."""
    items = [] if raw is None else ([raw] if isinstance(raw, str) else list(raw))
    return [tok for it in items for part in str(it).split(",") if (tok := part.strip())]


def parse_variant_list(raw: Sequence[str] | str | None, *, default: Sequence[str] = VARIANT_NAMES) -> list[str]:
    """Parse repeatable/comma-separated variant names into deduplicated uppercase tokens."""
    if raw is None:
        return [str(v).strip().upper() for v in default]
    out: list[str] = []
    for it in ([raw] if isinstance(raw, str) else list(raw)):
        for part in str(it).split(","):
            if not (tok := part.strip().upper()):
                continue
            if tok not in VARIANT_NAMES:
                raise ValueError(f"Unknown variant {tok!r}; expected one of {list(VARIANT_NAMES)}")
            if tok not in out:
                out.append(tok)
    if not out:
        raise ValueError(f"At least one variant must be selected from {list(VARIANT_NAMES)}")
    return out


def is_der_pp_enabled(cfg: EffectiveConfig | ModelConfig | DerPpConfig) -> bool:
    """Return True if either DER++ loss weight (``logit_mse`` or ``label_ce``) is positive."""
    if not isinstance(cfg, (DerPpConfig, EffectiveConfig, ModelConfig)):
        raise TypeError(f"Expected EffectiveConfig, ModelConfig, or DerPpConfig; got {type(cfg).__name__}")
    der = cfg if isinstance(cfg, DerPpConfig) else cfg.memory.der_pp
    return bool(float(der.logit_mse_weight) > 0.0 or float(der.label_ce_weight) > 0.0)


def assert_all_finite_json(obj: Any, path: str = "root") -> None:
    """Recursively raise ``ValueError`` if any float or NumPy scalar/array is NaN or Inf."""
    if obj is None or isinstance(obj, (bool, str, int, bytes)):
        return
    if isinstance(obj, (float, np.floating)):
        if not math.isfinite(float(obj)):
            raise ValueError(f"Non-finite float at {path}: {float(obj)!r}")
    elif isinstance(obj, np.ndarray):
        if np.issubdtype(obj.dtype, np.floating) and not bool(np.all(np.isfinite(obj))):
            raise ValueError(f"Non-finite array values at {path}")
    elif isinstance(obj, Mapping):
        for k, v in obj.items():
            assert_all_finite_json(v, f"{path}.{k}")
    elif isinstance(obj, (list, tuple)):
        for i, v in enumerate(obj):
            assert_all_finite_json(v, f"{path}[{i}]")


def apply_mup_logit_scale(model: nn.Module, *, use_mup: bool, d_base: int = 128, d_model: int | None = None) -> float:
    """Set ``mup_logit_scale`` & attention scale buffers across *model* and persist ``use_mup``/``d_base``."""
    if not isinstance(use_mup, bool):
        raise TypeError(f"use_mup must be a bool, got {type(use_mup).__name__}")
    db = require_strict_int(d_base, "d_base", minimum=1)
    dm_raw = d_model if d_model is not None else getattr(getattr(getattr(model, "cfg", None), "preset", None), "d_model", getattr(model, "d_model", None))
    if dm_raw is None:
        raise ValueError("Cannot infer d_model from model; pass d_model explicitly")
    scale = (1.0 / mup_width_mult(require_strict_int(dm_raw, "d_model", minimum=1), d_base=db)) if use_mup else 1.0
    scale_f = float(scale)
    for mod in model.modules():
        if hasattr(mod, "mup_logit_scale"):
            cur = mod.mup_logit_scale
            if isinstance(cur, torch.Tensor):
                buffers = mod.__dict__.get("_buffers")
                if cur.is_inference() and not torch.is_inference_mode_enabled() and isinstance(buffers, dict) and "mup_logit_scale" in buffers:
                    buffers["mup_logit_scale"] = torch.tensor(scale_f, device=cur.device, dtype=cur.dtype)
                else:
                    with torch.no_grad():
                        cur.fill_(scale_f)
            else:
                mod.mup_logit_scale = scale_f  # type: ignore[assignment]
        set_attn = getattr(mod, "set_mup_attention_scale", None)
        if callable(set_attn):
            set_attn(bool(use_mup), d_base=float(db))
    model.use_mup, model.d_base = bool(use_mup), db  # type: ignore[assignment]
    return scale_f


def extract_mup_settings(ckpt: LoadedCheckpoint) -> tuple[bool | None, int | None]:
    """Extract persisted ``(use_mup, d_base)`` metadata from a :class:`LoadedCheckpoint`."""
    found_mup: bool | None = None
    found_db: int | None = None
    for src in (ckpt.metadata, ckpt.metadata.get("manifest"), ckpt.config_resolved):
        if isinstance(src, Mapping):
            if found_mup is None and isinstance(src.get("use_mup"), bool):
                found_mup = bool(src["use_mup"])
            if found_db is None and (db_raw := src.get("d_base")) is not None:
                found_db = require_strict_int(db_raw, "d_base", minimum=1)
    return found_mup, found_db


def extract_verifier_sizes(ckpt: LoadedCheckpoint) -> tuple[int, int] | None:
    """Extract optional persisted ``(ver_n, ver_cal_n)`` per-class sizes from *ckpt* metadata."""
    found_vn: int | None = None
    found_vcn: int | None = None
    for src in (ckpt.metadata, ckpt.metadata.get("manifest"), ckpt.config_resolved):
        if isinstance(src, Mapping):
            if found_vn is None and isinstance((rv := src.get("ver_n")), int) and not isinstance(rv, bool) and rv >= 1:
                found_vn = int(rv)
            if found_vcn is None and isinstance((rvc := src.get("ver_cal_n")), int) and not isinstance(rvc, bool) and rvc >= 1:
                found_vcn = int(rvc)
    if found_vn is None and found_vcn is None:
        return None
    return (found_vn if found_vn is not None else 80, found_vcn if found_vcn is not None else 80)


def check_checkpoint_config_compat(
    ckpt_cfg: Mapping[str, Any] | None,
    eff: EffectiveConfig,
    *,
    context: str = "Checkpoint",
) -> tuple[list[str], list[str]]:
    """Compare *ckpt_cfg* against *eff*, returning ``(model_mismatches, training_mismatches)``."""
    if not isinstance(ckpt_cfg, Mapping):
        return [], []
    model_err: list[str] = []
    train_err: list[str] = []
    if (cp := ckpt_cfg.get("preset_name")) is not None and str(cp) != eff.preset_name:
        model_err.append(f"{context} preset mismatch: checkpoint has {cp!r}, CLI resolved {eff.preset_name!r}")
    if (cv := ckpt_cfg.get("variant_name")) is not None and str(cv) != eff.variant_name:
        model_err.append(f"{context} variant mismatch: checkpoint has {cv!r}, CLI resolved {eff.variant_name!r}")
    cmem = ckpt_cfg.get("memory") if isinstance(ckpt_cfg.get("memory"), Mapping) else {}
    if (cb := cmem.get("delta_beta_scale")) is not None and not isinstance(cb, bool):
        with contextlib.suppress(TypeError, ValueError):
            if not math.isclose(float(cb), float(eff.memory.delta_beta_scale), rel_tol=1e-6, abs_tol=1e-9):
                model_err.append(f"{context} ablation mismatch for beta_scale: checkpoint has {cb}, CLI has {eff.memory.delta_beta_scale} (pass --ablation beta_scale={cb})")
    crea = ckpt_cfg.get("reasoning") if isinstance(ckpt_cfg.get("reasoning"), Mapping) else {}
    chalt = crea.get("halting") if isinstance(crea.get("halting"), Mapping) else {}
    if (chm := chalt.get("mode")) is not None and str(chm) != eff.reasoning.halting.mode:
        model_err.append(f"{context} ablation mismatch for halting: checkpoint has {chm!r}, CLI has {eff.reasoning.halting.mode!r} (pass --ablation halting={chm})")
    ctr = ckpt_cfg.get("training") if isinstance(ckpt_cfg.get("training"), Mapping) else {}
    if (crl := ctr.get("rlvr_algorithm")) is not None and str(crl) != eff.training.rlvr_algorithm:
        train_err.append(f"{context} ablation mismatch for rlvr: checkpoint has {crl!r}, CLI has {eff.training.rlvr_algorithm!r} (pass --ablation rlvr={crl})")
    cema = ctr.get("ema") if isinstance(ctr.get("ema"), Mapping) else {}
    if isinstance(cema.get("enabled"), bool) and bool(cema["enabled"]) != bool(eff.training.ema.enabled):
        hint = " (pass --ablation no_ema)" if not cema["enabled"] else " (remove --ablation no_ema)"
        train_err.append(f"{context} ablation mismatch for ema.enabled: checkpoint has {cema['enabled']}, CLI has {eff.training.ema.enabled}{hint}")
    cder = cmem.get("der_pp") if isinstance(cmem.get("der_pp"), Mapping) else {}
    if "logit_mse_weight" in cder and "label_ce_weight" in cder:
        with contextlib.suppress(TypeError, ValueError):
            ckpt_der = bool(float(cder["logit_mse_weight"]) > 0.0 or float(cder["label_ce_weight"]) > 0.0)
            if ckpt_der != is_der_pp_enabled(eff):
                hint = " (pass --ablation no_der_pp)" if not ckpt_der else " (remove --ablation no_der_pp)"
                train_err.append(f"{context} ablation mismatch for der_pp: checkpoint enabled={ckpt_der}, CLI enabled={is_der_pp_enabled(eff)}{hint}")
    return model_err, train_err


class _AbortStoreOverlay(BaseException):
    """Internal control-flow sentinel forcing rollback of :func:`temporary_store_overlay`."""


@contextlib.contextmanager
def temporary_store_overlay(store: MemoryStore) -> Iterator[MemoryStore]:
    """Execute ephemeral writes against *store* inside a transaction/savepoint and always roll back."""
    try:
        with store.transaction():
            yield store
            raise _AbortStoreOverlay()
    except _AbortStoreOverlay:
        pass
    finally:
        if not getattr(store, "_closed", False):
            store.invalidate_graph_cache()
            bump_k = getattr(store, "_bump_knowledge_version", None)
            if callable(bump_k):
                bump_k()
            clear_store_cache(store)


def apply_ablations(model_cfg: ModelConfig, ablations: Sequence[str] | str | None) -> tuple[ModelConfig, dict[str, Any]]:
    """Apply supported ablation tokens onto *model_cfg* and strictly validate (``no_der_pp`` zeroes both DER++ weights)."""
    cfg, applied = model_cfg, {}
    for tok in parse_ablation_flags(ablations):
        low = tok.lower()
        if low == "no_ema":
            cfg = dataclasses.replace(cfg, training=dataclasses.replace(cfg.training, ema=dataclasses.replace(cfg.training.ema, enabled=False, eval_use_ema=False)))
            applied["no_ema"] = True
            continue
        if low == "no_der_pp":
            cfg = dataclasses.replace(cfg, memory=dataclasses.replace(cfg.memory, der_pp=dataclasses.replace(cfg.memory.der_pp, logit_mse_weight=0.0, label_ce_weight=0.0)))
            applied["no_der_pp"] = True
            continue
        if "=" not in tok:
            raise ValueError(f"Unknown ablation flag {tok!r}; supported: {list(SUPPORTED_ABLATIONS)}")
        k_raw, v_raw = tok.split("=", 1)
        key, val = k_raw.strip().lower(), v_raw.strip()
        if key == "beta_scale":
            try:
                bv = require_finite_float(float(val), "beta_scale", minimum=0.0, maximum=2.0, exclusive_min=True)
            except ValueError as exc:
                raise ValueError(f"Invalid beta_scale ablation {val!r}: {exc}") from exc
            cfg = dataclasses.replace(cfg, memory=dataclasses.replace(cfg.memory, delta_beta_scale=bv))
            applied["beta_scale"] = bv
        elif key == "halting":
            if (mode := val.lower()) not in VALID_HALTING_MODES:
                raise ValueError(f"Invalid halting ablation {val!r}; expected {sorted(VALID_HALTING_MODES)}")
            cfg = dataclasses.replace(cfg, reasoning=dataclasses.replace(cfg.reasoning, halting=dataclasses.replace(cfg.reasoning.halting, mode=mode)))
            applied["halting"] = mode
        elif key == "rlvr":
            if (algo := val.lower()) not in VALID_RLVR_ALGORITHMS:
                raise ValueError(f"Invalid rlvr ablation {val!r}; expected {sorted(VALID_RLVR_ALGORITHMS)}")
            cfg = dataclasses.replace(cfg, training=dataclasses.replace(cfg.training, rlvr_algorithm=algo))
            applied["rlvr"] = algo
        else:
            raise ValueError(f"Unknown ablation flag {tok!r}; supported: {list(SUPPORTED_ABLATIONS)}")
    validate_model_config(cfg)
    return cfg, applied


def resolve_cli_config(*, preset: str | None = None, variant: str | None = None, profile: str | None = None, device: str | None = None, seed: int | None = None, loss_stage: str | None = None, sleep_schedule: str | None = None, ablations: Sequence[str] | str | None = None, compute_dtype: str | None = None, use_local_override: bool = True, repo_root: pathlib.Path | None = None) -> ResolvedCliConfig:
    """Load, override seed/device/ablations, validate & resolve ``EffectiveConfig`` (forces ``num_workers=0``)."""
    root = ensure_repo_root(repo_root)
    paths = load_paths_config(root, use_local_override=use_local_override)
    raw = load_model_config(root, use_local_override=use_local_override)
    cfg = dataclasses.replace(raw, hardware_profiles={k: dataclasses.replace(v, num_workers=DEFAULT_NUM_WORKERS) for k, v in raw.hardware_profiles.items()})
    if seed is not None:
        cfg = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, seed=require_strict_int(seed, "seed")))
    dev_req = "auto" if device is None else str(device).strip().lower()
    if dev_req in ("", "auto"):
        cuda_ok, vram_gb, bf16_ok = probe_cuda_capabilities(cfg.runtime.device_index)
        eff_profile = profile
    elif dev_req == "cpu":
        cuda_ok, vram_gb, bf16_ok = False, None, False
        eff_profile = profile if profile is not None else auto_select_hardware_profile(cfg.hardware_profiles, cuda_available=False)
    elif dev_req == "cuda" or dev_req.startswith("cuda:"):
        didx = cfg.runtime.device_index
        if ":" in dev_req:
            ri = dev_req.split(":", 1)[1]
            if not ri.isdigit():
                raise ValueError(f"Invalid CUDA device specifier: {device!r}")
            didx = int(ri)
            cfg = dataclasses.replace(cfg, runtime=dataclasses.replace(cfg.runtime, device_index=didx))
        cuda_ok, vram_gb, bf16_ok = probe_cuda_capabilities(didx)
        if not cuda_ok:
            raise RuntimeError(f"Requested --device {device!r}, but CUDA is unavailable")
        ap = cfg.active.hardware_profile
        eff_profile = profile if profile is not None else (auto_select_hardware_profile(cfg.hardware_profiles, cuda_available=True, total_vram_gb=vram_gb) if (ap != "auto" and cfg.hardware_profiles[ap].device == "cpu") else None)
    else:
        raise ValueError(f"Unsupported device {device!r}; expected 'auto', 'cpu', 'cuda', or 'cuda:<index>'")
    cfg, applied = apply_ablations(cfg, ablations)
    eff = resolve_effective_config(cfg, cuda_available=cuda_ok, total_vram_gb=vram_gb, bf16_supported=bf16_ok, profile_override=eff_profile, preset_override=preset, variant_override=variant, sleep_schedule_override=sleep_schedule, loss_stage_override=loss_stage, compute_dtype_override=compute_dtype)
    hw = eff.hardware
    if hw.num_workers != DEFAULT_NUM_WORKERS or (eff.device_type == "cpu" and hw.pin_memory):
        eff = dataclasses.replace(eff, hardware=dataclasses.replace(hw, num_workers=DEFAULT_NUM_WORKERS, pin_memory=(False if eff.device_type == "cpu" else hw.pin_memory)))
    return ResolvedCliConfig(root, paths, cfg, eff, applied)


def parse_pack_args(raw: Sequence[str | pathlib.Path] | str | None) -> list[pathlib.Path]:
    """Normalize repeatable and/or comma-separated ``--pack`` paths."""
    items = [] if raw is None else ([raw] if isinstance(raw, (str, pathlib.Path)) else list(raw))
    out: list[pathlib.Path] = []
    for it in items:
        out.append(it) if isinstance(it, pathlib.Path) else out.extend(pathlib.Path(s) for p in str(it).split(",") if (s := p.strip()))
    return out


@contextlib.contextmanager
def open_memory_store(*, db_dir: str | pathlib.Path | None = None, base_db_path: str | pathlib.Path | None = None, user_db_path: str | pathlib.Path | None = None, model_config: ModelConfig | None = None, paths_config: PathsConfig | None = None, preset_name: str | None = None, seed_dir: str | pathlib.Path | None = None, auto_seed: bool = False, packs: Mapping[str, str | pathlib.Path] | Sequence[str | pathlib.Path | tuple[str, str | pathlib.Path]] = (), repo_root: pathlib.Path | None = None) -> Iterator[MemoryStore]:
    """Open a dual-SQLite :class:`MemoryStore` using ``load_paths_config()`` and always close it."""
    root = ensure_repo_root(repo_root)
    p_cfg = paths_config if paths_config is not None else load_paths_config(root)
    m_cfg = model_config if model_config is not None else load_model_config(root)
    if db_dir is not None:
        dp = pathlib.Path(db_dir).expanduser().resolve()
        dp.mkdir(parents=True, exist_ok=True)
        rb, ru = (dp / "base_knowledge.db" if base_db_path is None else base_db_path), (dp / "user_memory.db" if user_db_path is None else user_db_path)
    else:
        rb, ru = (p_cfg.storage["base_knowledge_db"] if base_db_path is None else base_db_path), (p_cfg.storage["user_memory_db"] if user_db_path is None else user_db_path)
    store = MemoryStore(base_db_path=rb, user_db_path=ru, model_config=m_cfg, paths_config=p_cfg, preset_name=preset_name, read_only_packs=packs)
    try:
        if seed_dir is not None:
            store.load_seed_dir(pathlib.Path(seed_dir).expanduser().resolve())
        elif auto_seed and store.table_counts()["concepts"] == 0:
            store.load_seed_dir(pathlib.Path(p_cfg.storage["seed_dir"]))
        yield store
    finally:
        store.close()


@contextlib.contextmanager
def temporary_memory_store(*, model_config: ModelConfig | None = None, paths_config: PathsConfig | None = None, preset_name: str | None = None, seed_dir: str | pathlib.Path | None = None, load_seed: bool = True, packs: Mapping[str, str | pathlib.Path] | Sequence[str | pathlib.Path | tuple[str, str | pathlib.Path]] = (), repo_root: pathlib.Path | None = None, prefix: str = "bin_store_") -> Iterator[tuple[MemoryStore, pathlib.Path]]:
    """Create an ephemeral isolated :class:`MemoryStore`, releasing handles before temp dir removal."""
    root = ensure_repo_root(repo_root)
    p_cfg = paths_config if paths_config is not None else load_paths_config(root)
    tmp_root = pathlib.Path(p_cfg.cache["tmp"])
    tmp_root.mkdir(parents=True, exist_ok=True)
    eff_seed = seed_dir if seed_dir is not None else (p_cfg.storage["seed_dir"] if load_seed else None)
    with tempfile.TemporaryDirectory(prefix=prefix, dir=tmp_root) as td:
        tp = pathlib.Path(td)
        with open_memory_store(db_dir=tp, model_config=model_config, paths_config=p_cfg, preset_name=preset_name, seed_dir=eff_seed, packs=packs, repo_root=root) as store:
            yield store, tp


def capture_rng_state() -> dict[str, Any]:
    """Capture Python, NumPy (weights_only-safe primitives), Torch CPU, and Torch CUDA RNG states."""
    return _capture_rng_state()


def restore_rng_state(state: Mapping[str, Any]) -> None:
    """Restore Python, NumPy (primitive or legacy ndarray), Torch CPU, and Torch CUDA RNG states."""
    _restore_rng_state(state)


def resolve_checkpoint_path(path: str | pathlib.Path, *, dir_order: Sequence[str] = _DEFAULT_CKPT_ORDER) -> pathlib.Path:
    """Resolve a checkpoint file or run directory (checking *dir_order*) into a concrete file."""
    src = pathlib.Path(path).expanduser().resolve()
    if src.is_file():
        return src
    if src.is_dir():
        for name in dir_order:
            if (cand := src / name).is_file():
                return cand
        raise FileNotFoundError(f"No checkpoint found in {src} (checked {list(dir_order)})")
    raise FileNotFoundError(f"Checkpoint path does not exist: {src}")


def _opt_finite_float(val: Any, name: str) -> float | None:
    if val is None:
        return None
    if isinstance(val, bool) or not isinstance(val, (int, float)):
        raise ValueError(f"Checkpoint field {name!r} must be a finite float or None, got {val!r}")
    return require_finite_float(val, name)


def _opt_mapping(val: Any, name: str) -> dict[str, Any] | None:
    if val is None:
        return None
    if not isinstance(val, Mapping):
        raise ValueError(f"Checkpoint field {name!r} must be a mapping, got {type(val).__name__}")
    return dict(val)


def _clone_sd_preserving_ties(sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    memo: dict[tuple[Any, ...], torch.Tensor] = {}
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        sig = tensor_storage_sig(v)
        if sig is None:
            out[str(k)] = v.detach().cpu().clone()
            continue
        if sig not in memo:
            memo[sig] = v.detach().cpu().clone()
        out[str(k)] = memo[sig]
    return out


def extract_state_dict(payload: Mapping[str, Any], *, prefer_ema: bool = True) -> tuple[dict[str, torch.Tensor], dict[str, torch.Tensor] | None, dict[str, Any] | None, dict[str, torch.Tensor], str]:
    """Extract ``(model_sd, ema_sd, ema_meta, selected_sd, weights_source)`` from *payload*.

    Delegates tied-EMA propagation to :func:`scripts.export_bundle.propagate_tied_ema`.
    """
    raw_m = payload.get("model_state_dict") if payload.get("model_state_dict") is not None else payload.get("model")
    if raw_m is None and is_tensor_dict(payload) and not (set(payload.keys()) & _STRUCT_KEYS):
        pure = {str(k): v for k, v in payload.items()}
        return pure, None, None, dict(pure), "model"
    if not is_tensor_dict(raw_m):
        raise ValueError("Checkpoint does not contain a valid non-empty model state_dict mapping")
    model_sd = {str(k): v for k, v in raw_m.items()}
    ema_meta: dict[str, Any] | None = None
    ema_sd: dict[str, torch.Tensor] | None = None
    for cand in (payload.get("ema"), payload.get("ema_state_dict")):
        if isinstance(cand, Mapping) and is_tensor_dict(cand.get("shadow")):
            ema_meta, ema_sd = ema_meta or dict(cand), {str(k): v for k, v in cand["shadow"].items()}
            break
        if is_tensor_dict(cand):
            ema_sd = {str(k): v for k, v in cand.items()}
            break
    if prefer_ema and ema_sd:
        return model_sd, ema_sd, ema_meta, propagate_tied_ema(model_sd, ema_sd), "ema"
    return model_sd, ema_sd, ema_meta, dict(model_sd), "model"


def extract_verifier_temperature(ckpt: LoadedCheckpoint) -> tuple[float, float, float] | None:
    """Extract optional validated 3-head ``verifier_temperature`` from *ckpt*."""
    if ckpt.verifier_temperature is not None:
        return normalize_verifier_temperature(ckpt.verifier_temperature)
    for src in (ckpt.metadata, ckpt.metadata.get("manifest"), ckpt.config_resolved):
        if isinstance(src, Mapping) and (raw := src.get("verifier_temperature")) is not None:
            return normalize_verifier_temperature(raw)
    return None


def save_unified_checkpoint(path: str | pathlib.Path, *, model: nn.Module, ema: Any | None = None, optimizer: torch.optim.Optimizer | None = None, scheduler: Any | None = None, scaler: Any | None = None, cbp: Any | None = None, step: int = 0, stage: str = "", loss_stage: str = "", best_score: float | None = None, metrics: Mapping[str, Any] | None = None, config_resolved: Mapping[str, Any] | EffectiveConfig | None = None, conformal_q_hat: float | None = None, intent_q_hat: float | None = None, verifier_temperature: Sequence[float] | None = None, use_mup: bool | None = None, d_base: int | None = None, save_optimizer: bool = True, save_rng_state: bool = True, git_rev: str | None = None, repo_root: pathlib.Path | None = None, metadata: Mapping[str, Any] | None = None) -> pathlib.Path:
    """Atomically save a ``weights_only=True``-loadable checkpoint (binary ``conformal_q_hat``, ``intent_q_hat``, ``verifier_temperature``)."""
    target, step_i = pathlib.Path(path).expanduser(), require_strict_int(step, "step", minimum=0)
    model_sd = _clone_sd_preserving_ties(model.state_dict())
    ema_meta = ema_sd = None
    if ema is not None:
        es = ema.state_dict() if hasattr(ema, "state_dict") else dict(ema)
        if isinstance(es, Mapping) and isinstance(es.get("shadow"), Mapping):
            ema_sd = {str(k): v.detach().cpu().clone() for k, v in es["shadow"].items() if isinstance(v, torch.Tensor)}
            ema_meta = {**es, "shadow": ema_sd}
        elif is_tensor_dict(es):
            ema_sd = {str(k): v.detach().cpu().clone() for k, v in es.items()}
    opt_sd = optimizer.state_dict() if (optimizer is not None and save_optimizer) else None
    sched_sd = scheduler.state_dict() if scheduler is not None else None
    cfg_d = config_resolved.to_dict() if isinstance(config_resolved, EffectiveConfig) else _opt_mapping(config_resolved, "config_resolved")
    q_val, iq_val, bs_val = _opt_finite_float(conformal_q_hat, "conformal_q_hat"), _opt_finite_float(intent_q_hat, "intent_q_hat"), _opt_finite_float(best_score, "best_score")
    vt_t = normalize_verifier_temperature(verifier_temperature)
    vt_list = list(vt_t) if vt_t is not None else None
    metrics_d, meta = (_opt_mapping(metrics, "metrics") or {}), (_opt_mapping(metadata, "metadata") or {})
    eff_mup = use_mup if use_mup is not None else (mu_attr if isinstance((mu_attr := getattr(model, "use_mup", None)), bool) else None)
    if eff_mup is not None and not isinstance(eff_mup, bool):
        raise TypeError(f"use_mup must be bool or None, got {type(eff_mup).__name__}")
    db_attr = getattr(model, "d_base", None)
    eff_db = require_strict_int(d_base, "d_base", minimum=1) if d_base is not None else (int(db_attr) if (isinstance(db_attr, int) and not isinstance(db_attr, bool) and db_attr >= 1) else None)
    if stage:
        meta.setdefault("stage", str(stage))
    if q_val is not None:
        meta["conformal_q_hat"] = q_val
    if iq_val is not None:
        meta["intent_q_hat"] = iq_val
    if vt_list is not None:
        meta["verifier_temperature"] = list(vt_list)
        if cfg_d is not None:
            cfg_d["verifier_temperature"] = list(vt_list)
    if eff_mup is not None:
        meta["use_mup"] = bool(eff_mup)
        if cfg_d is not None:
            cfg_d["use_mup"] = bool(eff_mup)
    if eff_db is not None:
        meta["d_base"] = eff_db
        if cfg_d is not None:
            cfg_d["d_base"] = eff_db
    payload: dict[str, Any] = {
        "model_state_dict": model_sd, "model": model_sd, "ema_state_dict": ema_sd, "ema": ema_meta,
        "optimizer_state_dict": opt_sd, "optimizer": opt_sd, "scheduler_state_dict": sched_sd, "scheduler": sched_sd,
        "scaler": scaler.state_dict() if scaler is not None else None, "cbp": cbp.state_dict() if cbp is not None else None,
        "step": step_i, "global_step": step_i, "stage": str(stage or loss_stage), "loss_stage": str(loss_stage or stage),
        "best_score": bs_val, "metrics": metrics_d, "config_resolved": cfg_d, "resolved_config": cfg_d,
        "conformal_q_hat": q_val, "intent_q_hat": iq_val, "verifier_temperature": vt_list,
        "rng_state": capture_rng_state() if save_rng_state else None,
        "git_rev": str(git_rev if git_rev is not None else get_git_revision(repo_root or REPO_ROOT)), "metadata": meta,
    }
    save_checkpoint_atomic(target, payload)
    return target


def load_unified_checkpoint(path: str | pathlib.Path, *, prefer_ema: bool = True, map_location: str | torch.device = "cpu", dir_order: Sequence[str] = _DEFAULT_CKPT_ORDER, allow_unsafe_pickle: bool = False) -> LoadedCheckpoint:
    """Load a trainer ``.pt``, raw weights ``.pt``/``.safetensors``, ``.binpkg``, or run dir.

    Defaults to ``weights_only=True`` (fail-closed, no silent fallback). Pass
    ``allow_unsafe_pickle=True`` only for trusted legacy ``.pt`` checkpoints.
    """
    if not isinstance(allow_unsafe_pickle, bool):
        raise TypeError(f"allow_unsafe_pickle must be a bool, got {type(allow_unsafe_pickle).__name__}")
    src = resolve_checkpoint_path(path, dir_order=dir_order)
    sfx = src.suffix.lower()
    if sfx == ".binpkg":
        sd, manifest = read_verified_binpkg_weights(src, map_location=map_location, repo_root=REPO_ROOT)
        sk = str(manifest.get("weights_source", "bundle_weights"))
        st_raw = manifest.get("step", 0)
        return LoadedCheckpoint(
            str(src), sd, (sd if sk == "ema" else None), None, dict(sd), sk,
            step=require_strict_int(0 if st_raw is None else st_raw, "step", minimum=0),
            stage=str(manifest.get("stage", "")), loss_stage=str(manifest.get("loss_stage", "")),
            best_score=_opt_finite_float(manifest.get("best_score"), "best_score"),
            metrics=_opt_mapping(manifest.get("metrics"), "metrics") or {},
            config_resolved=_opt_mapping(manifest.get("config_resolved"), "config_resolved"),
            conformal_q_hat=_opt_finite_float(manifest.get("conformal_q_hat"), "conformal_q_hat"),
            intent_q_hat=_opt_finite_float(manifest.get("intent_q_hat"), "intent_q_hat"),
            verifier_temperature=normalize_verifier_temperature(manifest.get("verifier_temperature")),
            git_rev=str(manifest.get("git_rev", "unknown")), metadata={"manifest": dict(manifest)},
        )
    if sfx == ".safetensors":
        sd = load_safetensors_dict(src, map_location=map_location)
        return LoadedCheckpoint(str(src), sd, selected_state_dict=dict(sd))
    try:
        payload = torch.load(src, map_location=map_location, weights_only=(not allow_unsafe_pickle))
    except Exception as exc:
        if not allow_unsafe_pickle:
            raise ValueError(f"Failed to load checkpoint {src} safely with weights_only=True (pass allow_unsafe_pickle=True only for trusted legacy checkpoints): {exc}") from exc
        raise
    if not isinstance(payload, Mapping):
        raise ValueError(f"Unsupported checkpoint payload in {src}: {type(payload).__name__}")
    msd, esd, emeta, sel, wsrc = extract_state_dict(payload, prefer_ema=prefer_ema)
    meta = _opt_mapping(payload.get("metadata"), "metadata") or {}
    step_raw = payload.get("step", payload.get("global_step", 0))
    ls = str(payload.get("loss_stage", ""))
    cfg_r = payload.get("config_resolved") if payload.get("config_resolved") is not None else payload.get("resolved_config")
    qr = payload.get("conformal_q_hat") if payload.get("conformal_q_hat") is not None else meta.get("conformal_q_hat")
    iqr = payload.get("intent_q_hat") if payload.get("intent_q_hat") is not None else meta.get("intent_q_hat")
    cfg_m = _opt_mapping(cfg_r, "config_resolved")
    vtr = next((v for v in (payload.get("verifier_temperature"), meta.get("verifier_temperature"), cfg_m.get("verifier_temperature") if cfg_m else None) if v is not None), None)
    opt = payload.get("optimizer_state_dict") if payload.get("optimizer_state_dict") is not None else payload.get("optimizer")
    sch = payload.get("scheduler_state_dict") if payload.get("scheduler_state_dict") is not None else payload.get("scheduler")
    return LoadedCheckpoint(
        str(src), msd, esd, emeta, sel, wsrc,
        _opt_mapping(opt, "optimizer"), _opt_mapping(sch, "scheduler"),
        _opt_mapping(payload.get("scaler"), "scaler"), _opt_mapping(payload.get("cbp"), "cbp"),
        require_strict_int(0 if step_raw is None else step_raw, "step", minimum=0),
        str(payload.get("stage", meta.get("stage", ls))), ls,
        _opt_finite_float(payload.get("best_score"), "best_score"),
        _opt_mapping(payload.get("metrics"), "metrics") or {},
        cfg_m, _opt_finite_float(qr, "conformal_q_hat"), _opt_finite_float(iqr, "intent_q_hat"),
        normalize_verifier_temperature(vtr),
        _opt_mapping(payload.get("rng_state"), "rng_state"), str(payload.get("git_rev", "unknown")), meta,
    )


def apply_checkpoint_to_model(model: nn.Module, path: str | pathlib.Path, *, prefer_ema: bool = True, strict: bool = True, device: torch.device | str | None = None, dir_order: Sequence[str] = _DEFAULT_CKPT_ORDER, allow_unsafe_pickle: bool = False, use_mup: bool | None = None, d_base: int | None = None) -> LoadedCheckpoint:
    """Load checkpoint weights (preferring EMA when enabled) into *model* and restore ``mup_logit_scale``."""
    ckpt = load_unified_checkpoint(path, prefer_ema=prefer_ema, map_location="cpu", dir_order=dir_order, allow_unsafe_pickle=allow_unsafe_pickle)
    model.load_state_dict(ckpt.selected_state_dict, strict=strict)
    ckpt_mup, ckpt_db = extract_mup_settings(ckpt)
    eff_mup = ckpt_mup if use_mup is None else use_mup
    if eff_mup is not None:
        eff_db = (ckpt_db if ckpt_db is not None else 128) if d_base is None else d_base
        apply_mup_logit_scale(model, use_mup=eff_mup, d_base=eff_db)
    if device is not None:
        model.to(device)
    return ckpt


def edge_type_id(rel_name: str) -> int:
    """Map relation name to ``int(EdgeType)`` (falling back to ``NO_EDGE``)."""
    try:
        return int(EdgeType[str(rel_name).strip().upper()])
    except KeyError:
        return int(EdgeType.NO_EDGE)


def make_curriculum_generator(store: MemoryStore, cfg: EffectiveConfig, *, model_config: ModelConfig | None = None, seed: int | None = None, distractor_count: int = 0, natural_variation_rate: float | None = None, unknown_rate: float | None = None) -> CurriculumGenerator:
    """Construct :class:`CurriculumGenerator` with ``include_world_snapshots=False`` enforced."""
    from src.env.curriculum_gen import (
        DEFAULT_NATURAL_VARIATION_RATE,
        DEFAULT_UNKNOWN_RATE,
        CurriculumGenerator,
    )

    return CurriculumGenerator(
        store, seed=cfg.runtime.seed if seed is None else int(seed),
        model_config=model_config or getattr(store, "model_config", None), hardware_profile=cfg.profile_name,
        natural_variation_rate=DEFAULT_NATURAL_VARIATION_RATE if natural_variation_rate is None else float(natural_variation_rate),
        unknown_rate=DEFAULT_UNKNOWN_RATE if unknown_rate is None else float(unknown_rate),
        distractor_count=require_strict_int(distractor_count, "distractor_count", minimum=0),
        include_world_snapshots=DEFAULT_INCLUDE_WORLD_SNAPSHOTS,
    )


def align_graph_slots_to_tokens(graph: BinGraph, analysis: SurfaceAnalysis, *, max_entity_slots: int, seq_len: int) -> tuple[np.ndarray, np.ndarray]:
    """Match active ``graph`` node concepts to unambiguous token indices ``[M]`` and hit mask ``[L]``."""
    tgt = np.full((max_entity_slots,), -100, dtype=np.int64)
    matched = np.zeros((seq_len,), dtype=np.bool_)
    n_tok = min(seq_len, len(analysis.tokens), len(analysis.cand_concept_ids))
    if n_tok == 0:
        return tgt, matched
    tok_cands = [list(dict.fromkeys(c for c in analysis.cand_concept_ids[i] if c is not None)) for i in range(n_tok)]
    span_cands: list[set[str]] = [set() for _ in range(n_tok)]
    for sp in analysis.spans:
        sc = {c.concept_id for c in sp.candidates if c.concept_id}
        for i in range(max(0, int(sp.start)), min(n_tok, int(sp.end))):
            span_cands[i].update(sc)
    used: set[int] = set()
    for n in sorted((nd for nd in graph.nodes if nd.kind != NodeKind.PAD), key=lambda nd: int(nd.slot_id)):
        sid, cid = int(n.slot_id), n.concept_id
        if not (0 <= sid < max_entity_slots) or not cid:
            continue
        hits = [i for i in range(n_tok) if (cid in tok_cands[i] or cid in span_cands[i])]
        if not hits:
            stem = cid.split(":", 1)[-1].lower()
            hits = [i for i in range(n_tok) if (analysis.tokens[i].is_oov or analysis.tokens[i].normalized.isdigit()) and analysis.tokens[i].normalized == stem]
        if not hits:
            continue
        for i in hits:
            matched[i] = True
        best = min(hits, key=lambda i: (0 if cid in tok_cands[i] else 1, max(1, len(tok_cands[i])), 0 if (tok_cands[i] and tok_cands[i][0] == cid) else 1, 1 if i in used else 0, i))
        tgt[sid] = best
        used.add(best)
    return tgt, matched


_INACTIVE_CONCEPT_STATUSES = frozenset({"REJECTED", "ARCHIVED", "DEPRECATED"})


def extract_surface_concepts(analysis: SurfaceAnalysis) -> set[str]:
    """Return unique rank-0 ``CONCEPT:*`` candidates across unpadded tokens of *analysis*."""
    cands = getattr(analysis, "cand_concept_ids", ())
    tokens = getattr(analysis, "tokens", None)
    if tokens is not None:
        real_len = len(tokens)
    else:
        sm = getattr(analysis, "surf_mask", None)
        real_len = int(sm.sum()) if sm is not None else len(cands)
    out: set[str] = set()
    for t in range(min(real_len, len(cands))):
        row = cands[t]
        if row and isinstance((c0 := row[0]), str) and c0.startswith("CONCEPT:") and len(c0) > 8:
            out.add(c0)
    return out


def _parse_context_turn(turn: Any, default_lang: Lang) -> tuple[str, Lang]:
    """Normalize a ``ContextTurn``, ``RecallTurn``, ``(text, lang)`` tuple, or ``str``."""
    if isinstance(turn, str):
        txt = turn.strip()
        if txt.startswith("[VI]"):
            return txt[4:].strip(), Lang.VI
        if txt.startswith("[EN]"):
            return txt[4:].strip(), Lang.EN
        return txt, default_lang
    if isinstance(turn, tuple) and len(turn) == 2:
        a, b = turn
        if isinstance(a, Lang):
            return str(b), a
        if isinstance(b, Lang):
            return str(a), b
        return str(a), default_lang
    lg = getattr(turn, "lang", default_lang)
    return str(getattr(turn, "text", "")), (lg if isinstance(lg, Lang) else default_lang)


def encode_target_graph_sequence(
    graph: BinGraph,
    vocab: ClosedOutputVocab,
    *,
    max_entity_slots: int,
    input_graph: BinGraph | None = None,
    fact_records: Sequence[Mapping[str, Any]] | None = None,
    ep_concepts: Sequence[str] | None = None,
    fact_cap: int | None = None,
) -> tuple[list[int], list[int], list[str]]:
    """Build teacher-forced ``(dec_input_ids, pointer_targets, grammar_phases)`` aligned with ``BinBrain``."""
    it, lt, vs = vocab.encode_enum(graph.intent), vocab.encode_enum(graph.target_lang or Lang.UNKNOWN), vocab.vocab_size
    in_by_sid = {int(n.slot_id): n.concept_id for n in input_graph.nodes if n.kind != NodeKind.PAD and 0 <= int(n.slot_id) < max_entity_slots} if input_graph is not None else {}
    in_by_cid: dict[str, int] = {}
    for s_k in sorted(in_by_sid):
        if (cv := in_by_sid[s_k]) is not None and cv not in in_by_cid:
            in_by_cid[cv] = s_k
    fact_dst_exact: dict[str, int] = {}
    fact_dst_concept: dict[str, int] = {}
    recs = fact_records or ()
    for fk, r in enumerate(recs):
        if (dv := str(r.get("dst_id") or "")) and dv not in fact_dst_exact:
            fact_dst_exact[dv] = fk
    for fk, r in enumerate(recs):
        if dc := str(r.get("dst_concept_id") or ""):
            fact_dst_concept[dc] = fk
    ep_map: dict[str, int] = {}
    for ek, ec in enumerate(ep_concepts or ()):
        if ec and ec not in ep_map:
            ep_map[ec] = ek
    k_width = len(recs) if fact_cap is None else int(fact_cap)
    di, tg, ph = [vocab.bos_id, it, lt], [it, lt], ["INTENT", "TARGET_LANG"]
    for n in sorted((nd for nd in graph.nodes if nd.kind != NodeKind.PAD), key=lambda nd: int(nd.slot_id)):
        nk, sid, cid = vocab.encode_enum(n.kind), int(n.slot_id), n.concept_id
        meta_eid = next((mv for mk, mv in getattr(n, "metadata", ()) if mk == "entity_id" and mv), None)
        if cid is None and meta_eid is None:
            pt = vocab.copy_slot_marker_id
        elif input_graph is not None:
            if cid is not None and in_by_sid.get(sid) == cid:
                pt = vs + sid
            elif cid is not None and cid in in_by_cid:
                pt = vs + in_by_cid[cid]
            elif meta_eid is not None and meta_eid in fact_dst_exact:
                pt = vs + max_entity_slots + fact_dst_exact[meta_eid]
            elif cid is not None and cid in fact_dst_exact:
                pt = vs + max_entity_slots + fact_dst_exact[cid]
            elif cid is not None and cid in fact_dst_concept:
                pt = vs + max_entity_slots + fact_dst_concept[cid]
            elif cid is not None and cid in ep_map:
                pt = vs + max_entity_slots + k_width + ep_map[cid]
            else:
                pt = vs + sid if 0 <= sid < max_entity_slots else vocab.copy_slot_marker_id
        elif not (0 <= sid < max_entity_slots) and meta_eid is not None and meta_eid in fact_dst_exact:
            pt = vs + max_entity_slots + fact_dst_exact[meta_eid]
        elif not (0 <= sid < max_entity_slots) and cid is not None and cid in fact_dst_exact:
            pt = vs + max_entity_slots + fact_dst_exact[cid]
        elif not (0 <= sid < max_entity_slots) and cid is not None and cid in fact_dst_concept:
            pt = vs + max_entity_slots + fact_dst_concept[cid]
        else:
            pt = vs + sid if 0 <= sid < max_entity_slots else vocab.copy_slot_marker_id
        di.extend([nk, vocab.copy_slot_marker_id])
        tg.extend([nk, pt])
        ph.extend(["NODE_KIND_OR_EOS", "PTR_SLOT"])
    di.append(vocab.sep_id)
    tg.append(vocab.sep_id)
    ph.append("NODE_KIND_OR_EOS")
    for e in graph.edges:
        if e.edge_type != EdgeType.NO_EDGE:
            et, s, d = vocab.encode_enum(e.edge_type), int(e.src), int(e.dst)
            di.extend([et, vocab.copy_slot_marker_id, vocab.copy_slot_marker_id])
            tg.extend([et, vs + s if 0 <= s < max_entity_slots else vocab.copy_slot_marker_id, vs + d if 0 <= d < max_entity_slots else vocab.copy_slot_marker_id])
            ph.extend(["EDGE_TYPE_OR_EOS", "PTR_SRC", "PTR_DST"])
    tg.append(vocab.eos_id)
    ph.append("EDGE_TYPE_OR_EOS")
    return di, tg, ph


class SurfaceBatchCollator:
    """Real Soft Surface Lattice + OOV byte + ``BinGraph`` + SQLite fact/construction collator."""

    def __init__(self, store: MemoryStore, cfg: EffectiveConfig, *, model: BinCoreModel | None = None, vocab: ClosedOutputVocab | None = None, max_candidates: int = MAX_LATTICE_CANDIDATES) -> None:
        self.store, self.cfg, self.model = store, cfg, model
        self.vocab = vocab if vocab is not None else (model.coda.vocab if model is not None else ClosedOutputVocab())
        self.max_candidates = require_strict_int(max_candidates, "max_candidates", minimum=1)
        mc = getattr(store, "model_config", None)
        self.en_frontend, self.vi_frontend = EnglishSurfaceFrontend(store, model_config=mc), VietnameseSurfaceFrontend(store, model_config=mc)
        self.d_c, self.max_surface_len = int(cfg.preset.concept_vec_dim), int(cfg.hardware.max_surface_len)
        self.max_oov_bytes, self.max_entity_slots = int(cfg.structure.max_oov_bytes), int(cfg.structure.max_entity_slots)
        self.max_facts_default, self.initial_topk = int(cfg.memory.retrieval.max_total_facts), int(cfg.memory.retrieval.initial_topk)

    def _proto(self, cache: dict[Any, np.ndarray], cid: str) -> np.ndarray:
        if (hit := cache.get(cid)) is not None:
            return hit
        if self.model is not None:
            try:
                vec: np.ndarray | None = self.model.concept_encoder.concept_prototype_d_c(self.store, cid)
            except ValueError:
                vec = None
            if vec is None or not bool(np.any(vec)):
                ce = self.model.concept_encoder
                vec = ce.onto_embed.weight[stable_onto_bucket(cid, ce.num_onto_buckets)].detach().to("cpu", torch.float32).numpy().copy()
        else:
            row = self.store.get_concept(cid)
            blob = row.get("embed") if row is not None else None
            raw_v = self.store.unpack_embed(blob, dim=self.d_c) if (blob is not None and int(getattr(self.store, "concept_vec_dim", -1)) == self.d_c) else None
            vec = raw_v if (raw_v is not None and bool(np.any(raw_v))) else compute_entity_embed(cid, concept_id=cid, dim=self.d_c)
        arr = np.asarray(vec, dtype=np.float32)
        cache[cid] = arr if (arr.shape == (self.d_c,) and bool(np.any(arr))) else compute_entity_embed(cid, concept_id=cid, dim=self.d_c)
        return cache[cid]

    def _proto_with_meta(
        self,
        cache: dict[Any, np.ndarray],
        cid: str,
        *,
        concept_id: str | None = None,
        props: Sequence[str] = (),
    ) -> np.ndarray:
        """Resolve *cid* from store first; compose from ``concept_id`` + ``props`` only when absent/zero."""
        prop_t = tuple(str(p) for p in props if p)
        ckey = (cid, concept_id or "", prop_t)
        if (hit := cache.get(ckey)) is not None:
            return hit
        row = self.store.get_concept(cid, include_rejected=True)
        if row is not None and str(row.get("status", "")).strip().upper() in _INACTIVE_CONCEPT_STATUSES:
            z = np.zeros((self.d_c,), dtype=np.float32)
            cache[ckey] = z
            return z
        store_vec: np.ndarray | None = None
        if self.model is not None:
            try:
                raw = self.model.concept_encoder.concept_prototype_d_c(self.store, cid)
            except ValueError:
                raw = None
            if raw is not None and bool(np.any(raw)):
                store_vec = np.asarray(raw, dtype=np.float32)
        else:
            blob = row.get("embed") if row is not None else None
            raw_v = self.store.unpack_embed(blob, dim=self.d_c) if (blob is not None and int(getattr(self.store, "concept_vec_dim", -1)) == self.d_c) else None
            if raw_v is not None and bool(np.any(raw_v)):
                store_vec = np.asarray(raw_v, dtype=np.float32)
        if store_vec is not None and store_vec.shape == (self.d_c,):
            cache[ckey] = store_vec
            return store_vec
        if concept_id:
            onto_v = self._proto(cache, concept_id)
            prop_vs = [self._proto(cache, p) for p in prop_t]
            if prop_vs:
                prop_mean = np.mean(np.stack(prop_vs), axis=0, dtype=np.float32)
                comp_v = (0.5 * (onto_v + prop_mean)).astype(np.float32)
            else:
                comp_v = onto_v
            cache[ckey] = comp_v
            return comp_v
        fallback = self._proto(cache, cid)
        cache[ckey] = fallback
        return fallback

    def _entity_parent_concept(self, cid: str) -> str | None:
        if not cid.startswith("ENTITY:"):
            return None
        row = self.store.get_concept(cid)
        if row is not None and str(row.get("status", "")).strip().upper() not in _INACTIVE_CONCEPT_STATUSES:
            if pid := row.get("parent_id"):
                return str(pid)
        return None

    def analyze_text(self, text: str, lang: Lang) -> SurfaceAnalysis:
        """Analyze *text* via EN or VI soft lexicon lattice frontend."""
        return (self.vi_frontend if lang == Lang.VI else self.en_frontend).analyze(text, max_candidates=self.max_candidates, max_surface_len=self.max_surface_len, max_oov_bytes=self.max_oov_bytes)

    def _pad_surfaces(self, analyses: Sequence[SurfaceAnalysis], pcache: dict[Any, np.ndarray]) -> dict[str, Any]:
        bsz, max_l = len(analyses), max(1, max((int(a.surf_bytes.shape[0]) for a in analyses), default=1))
        sb, sm = np.full((bsz, max_l, self.max_oov_bytes), PAD_ID, dtype=np.int16), np.zeros((bsz, max_l), dtype=np.bool_)
        cc = np.zeros((bsz, max_l, 4), dtype=np.int32)
        cv, cm = np.zeros((bsz, max_l, self.max_candidates, self.d_c), dtype=np.float32), np.zeros((bsz, max_l, self.max_candidates), dtype=np.bool_)
        for b, an in enumerate(analyses):
            if (sl := int(an.surf_bytes.shape[0])) == 0:
                continue
            cb = min(self.max_oov_bytes, int(an.surf_bytes.shape[1]))
            sb[b, :sl, :cb], sm[b, :sl], cc[b, :sl] = an.surf_bytes[:, :cb], an.surf_mask, an.cand_closed_ids
            cv[b, :sl], cm[b, :sl] = an.build_cand_concept_vecs(lambda cid: self._proto(pcache, cid), concept_vec_dim=self.d_c, max_candidates=self.max_candidates, return_mask=True)
        return {
            "surf_bytes": torch.from_numpy(sb),
            "surf_mask": torch.from_numpy(sm),
            "cand_closed_ids": torch.from_numpy(cc),
            "cand_concept_vecs": torch.from_numpy(cv),
            "cand_mask": torch.from_numpy(cm),
            "turn_concepts": [frozenset(extract_surface_concepts(an)) for an in analyses],
        }

    def pack_facts(self, fact_lists: Sequence[Sequence[Mapping[str, Any]]], pcache: dict[Any, np.ndarray] | None = None, *, max_facts: int | None = None) -> dict[str, torch.Tensor]:
        """Pack per-example fact triple mappings into padded tensors with live entity prototypes."""
        fcap = self.max_facts_default if max_facts is None else require_strict_int(max_facts, "max_facts", minimum=0)
        cache: dict[Any, np.ndarray] = {} if pcache is None else pcache
        bsz, cap = len(fact_lists), max(0, min(fcap, max((len(fl) for fl in fact_lists), default=0)))
        src, dst = np.zeros((bsz, cap, self.d_c), dtype=np.float32), np.zeros((bsz, cap, self.d_c), dtype=np.float32)
        rel, pol, fm = np.zeros((bsz, cap), dtype=np.int64), np.ones((bsz, cap), dtype=np.int64), np.zeros((bsz, cap), dtype=np.bool_)
        for b, fl in enumerate(fact_lists):
            isa_map: dict[str, str] = {}
            prop_map: dict[str, list[str]] = {}
            for r in fl:
                if int(r.get("polarity", 1)) <= 0:
                    continue
                rt, s_id, d_id = str(r.get("rel_type", "")).upper(), str(r["src_id"]), str(r["dst_id"])
                if rt == "IS_A" and d_id.startswith("CONCEPT:") and s_id not in isa_map:
                    isa_map[s_id] = d_id
                elif rt == "HAS_PROP" and d_id.startswith("CONCEPT:"):
                    plist = prop_map.setdefault(s_id, [])
                    if d_id not in plist:
                        plist.append(d_id)
            for k, r in enumerate(fl[:cap]):
                s_id, d_id = str(r["src_id"]), str(r["dst_id"])
                s_cid = r.get("src_concept_id") or isa_map.get(s_id)
                d_cid = r.get("dst_concept_id") or isa_map.get(d_id)
                s_props = tuple(r.get("src_props") or ()) or tuple(prop_map.get(s_id, ()))
                d_props = tuple(r.get("dst_props") or ()) or tuple(prop_map.get(d_id, ()))
                src[b, k] = self._proto_with_meta(cache, s_id, concept_id=(str(s_cid) if s_cid else None), props=s_props)
                dst[b, k] = self._proto_with_meta(cache, d_id, concept_id=(str(d_cid) if d_cid else None), props=d_props)
                rel[b, k], pol[b, k], fm[b, k] = edge_type_id(str(r["rel_type"])), int(r.get("polarity", 1)), True
        return {"fact_src_vecs": torch.from_numpy(src), "fact_dst_vecs": torch.from_numpy(dst), "fact_rel_ids": torch.from_numpy(rel), "fact_polarity": torch.from_numpy(pol), "fact_mask": torch.from_numpy(fm)}

    def pack_ep_concepts(self, ep_lists: Sequence[Sequence[str]], pcache: dict[Any, np.ndarray] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Pack per-example episodic context ``CONCEPT:*`` lists -> ``(vecs [B, U, d_c], mask [B, U])``."""
        cache: dict[Any, np.ndarray] = {} if pcache is None else pcache
        bsz = len(ep_lists)
        max_u = max((len(el) for el in ep_lists), default=0)
        vecs = np.zeros((bsz, max_u, self.d_c), dtype=np.float32)
        mask = np.zeros((bsz, max_u), dtype=np.bool_)
        for b, el in enumerate(ep_lists):
            for u, cid in enumerate(el):
                vecs[b, u] = self._proto(cache, cid)
                mask[b, u] = True
        return torch.from_numpy(vecs), torch.from_numpy(mask)

    def _pack_constructions(
        self,
        langs: Sequence[Lang],
        intents: Sequence[Any],
        cx_ids: Sequence[str | None],
        *,
        target_frames: Sequence[SemanticFrame | None] | None = None,
    ) -> dict[str, torch.Tensor]:
        by_l: dict[str, list[dict[str, Any]]] = {}
        by_l_idx: dict[str, dict[str, int]] = {}
        for lg in langs:
            if (k := "VI" if lg == Lang.VI else "EN") not in by_l:
                rows_k = list(self.store.get_constructions(lang=k, status=("SEED", "VERIFIED")))
                by_l[k] = rows_k
                by_l_idx[k] = {str(r.get("construction_id")): i for i, r in enumerate(rows_k)}
        bsz, mcx = len(langs), max((len(v) for v in by_l.values()), default=0)
        fdim = int(self.model.construction_scorer.feat_dim) if self.model is not None else ConstructionScorer.DEFAULT_FEAT_DIM
        feats, cmask, ctgt = torch.zeros((bsz, mcx, fdim)), torch.zeros((bsz, mcx), dtype=torch.bool), torch.full((bsz,), -100, dtype=torch.long)
        for b, (lg, it, cid) in enumerate(zip(langs, intents, cx_ids, strict=True)):
            k = "VI" if lg == Lang.VI else "EN"
            if not (rows := by_l[k]):
                continue
            tf = target_frames[b] if target_frames is not None else None
            f_roles = {arg.role.name for arg in tf.arguments} if tf is not None else None
            f_pred = tf.predicate if tf is not None else None
            f_neg = bool(int(tf.predicate_modifiers) & int(ModifierFlag.NEG)) if tf is not None else False
            rf = ConstructionScorer.extract_row_features(
                rows,
                target_lang=lg,
                target_intent=it,
                frame_roles=f_roles,
                frame_predicate=f_pred,
                frame_has_neg=f_neg,
                feat_dim=fdim,
            ).squeeze(0)
            feats[b, : len(rows)], cmask[b, : len(rows)] = rf, True
            id_map = by_l_idx[k]
            it_name = (
                (it.name if isinstance(it, Intent) else str(it).upper())
                if it is not None
                else ""
            )
            resolved = id_map.get(cid, -100) if cid is not None else -100
            if resolved >= 0 and tf is not None and it_name:
                row_intent = str(rows[resolved].get("intent", "")).upper()
                if row_intent and row_intent != it_name:
                    resolved = -100
            if resolved < 0 and tf is not None and lg in (Lang.EN, Lang.VI):
                try:
                    pc = select_construction_parsed(self.store, tf, lg)
                    resolved = id_map.get(pc.construction_id, -100)
                except (LookupError, ValueError):
                    resolved = -100
            if resolved < 0 and cid is not None:
                swapped: str | None = None
                if k == "VI" and cid.startswith("en_"):
                    swapped = "vi_" + cid[3:]
                elif k == "EN" and cid.startswith("vi_"):
                    swapped = "en_" + cid[3:]
                if swapped is not None:
                    cand_idx = id_map.get(swapped, -100)
                    if cand_idx >= 0:
                        row_intent = str(rows[cand_idx].get("intent", "")).upper()
                        if not (row_intent and it_name and row_intent != it_name):
                            resolved = cand_idx
            ctgt[b] = resolved
        return {"cx_features": feats, "cx_mask": cmask, "cx_target_idx": ctgt}

    def _pack_graphs(self, graphs: Sequence[BinGraph], prefix: str = "") -> dict[str, torch.Tensor]:
        tds = [g.to_tensors(max_entity_slots=self.max_entity_slots, concept_vec_dim=self.d_c) for g in graphs]
        et = torch.from_numpy(np.stack([td["E_type"] for td in tds]))
        return {
            f"{prefix}intent_targets": torch.tensor([int(g.intent) for g in graphs], dtype=torch.long),
            f"{prefix}node_mask": torch.from_numpy(np.stack([td["node_mask"] for td in tds])),
            f"{prefix}node_kind_targets": torch.from_numpy(np.stack([td["node_kind"] for td in tds])).to(torch.long),
            f"{prefix}node_mod_targets": torch.from_numpy(np.stack([td["node_modifiers"] for td in tds])).to(torch.float32),
            f"{prefix}e_type": et, f"{prefix}edge_targets": et.to(torch.long),
            f"{prefix}query_slot_targets": torch.from_numpy(np.stack([td["query_mask"] for td in tds])).to(torch.float32),
        }

    def _pack_dec(
        self,
        graphs: Sequence[BinGraph],
        *,
        input_graphs: Sequence[BinGraph] | None = None,
        fact_lists: Sequence[Sequence[Mapping[str, Any]]] | None = None,
        ep_concept_lists: Sequence[Sequence[str]] | None = None,
        fact_cap: int | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, list[list[str]]]:
        enc = [
            encode_target_graph_sequence(
                g,
                self.vocab,
                max_entity_slots=self.max_entity_slots,
                input_graph=(None if input_graphs is None else input_graphs[i]),
                fact_records=(None if fact_lists is None else fact_lists[i]),
                ep_concepts=(None if ep_concept_lists is None else ep_concept_lists[i]),
                fact_cap=fact_cap,
            )
            for i, g in enumerate(graphs)
        ]
        bsz, mt = len(graphs), max((len(x[0]) for x in enc), default=1)
        di, pt, pm = torch.full((bsz, mt), self.vocab.pad_id, dtype=torch.long), torch.full((bsz, mt), -100, dtype=torch.long), torch.zeros((bsz, mt), dtype=torch.bool)
        ph_b: list[list[str]] = []
        for b, (d_row, t_row, p_row) in enumerate(enc):
            ln = len(d_row)
            di[b, :ln], pt[b, :ln], pm[b, :ln] = torch.tensor(d_row, dtype=torch.long), torch.tensor(t_row, dtype=torch.long), True
            ph_b.append(p_row + ["EOS"] * (mt - ln))
        return di, pt, pm, ph_b

    def _pack_slot_align(self, graphs: Sequence[BinGraph], analyses: Sequence[SurfaceAnalysis], surf_mask: torch.Tensor, *, fallback_graphs: Sequence[BinGraph] | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        seq_len = int(surf_mask.shape[1])
        tgts, bgs = [], []
        for i, (g, an) in enumerate(zip(graphs, analyses, strict=True)):
            t, hm = align_graph_slots_to_tokens(g, an, max_entity_slots=self.max_entity_slots, seq_len=seq_len)
            if fallback_graphs is not None:
                ft, fhm = align_graph_slots_to_tokens(fallback_graphs[i], an, max_entity_slots=self.max_entity_slots, seq_len=seq_len)
                active_sids = {
                    int(n.slot_id)
                    for n in g.nodes
                    if n.kind != NodeKind.PAD and 0 <= int(n.slot_id) < self.max_entity_slots
                }
                used_toks = {int(t[s]) for s in active_sids if int(t[s]) >= 0}
                for s in sorted(active_sids):
                    if int(t[s]) < 0:
                        tok = int(ft[s])
                        if 0 <= tok < seq_len and tok not in used_toks:
                            t[s] = tok
                            used_toks.add(tok)
                hm = hm | fhm
            tgts.append(t)
            bgs.append(~hm)
        return torch.from_numpy(np.stack(tgts)), (surf_mask & torch.from_numpy(np.stack(bgs)))

    def _retrieve_facts(self, an: SurfaceAnalysis, pcache: dict[Any, np.ndarray], top_k: int, *, include_ontology: bool = True) -> list[dict[str, Any]]:
        seeds = list(dict.fromkeys(c for row in an.cand_concept_ids for c in row if c and not c.startswith("FUNC:")))
        if not seeds or top_k <= 0:
            return []
        q_emb = None
        if int(getattr(self.store, "concept_vec_dim", -1)) == self.d_c:
            mv = np.mean(np.stack([self._proto(pcache, c) for c in seeds]), axis=0, dtype=np.float32)
            q_emb = mv if float(np.linalg.norm(mv)) > 1e-12 else None
        out_recs: list[dict[str, Any]] = []
        for h in self.store.hybrid_retrieve(seed_entities=seeds, query_embed=q_emb, top_k=top_k, active_only=True, include_ontology=include_ontology):
            rec: dict[str, Any] = {"src_id": h.src_id, "rel_type": h.rel_type, "dst_id": h.dst_id, "polarity": int(h.polarity), "confidence": float(h.confidence)}
            if s_cid := self._entity_parent_concept(str(h.src_id)):
                rec["src_concept_id"] = s_cid
            if d_cid := self._entity_parent_concept(str(h.dst_id)):
                rec["dst_concept_id"] = d_cid
            out_recs.append(rec)
        return out_recs

    def collate_curriculum(
        self,
        examples: Sequence[CurriculumExample],
        *,
        retrieve_facts: bool = True,
        include_ontology: bool = True,
        include_constructions: bool = True,
        max_facts: int | None = None,
        stage_multihop: bool = False,
        max_ep_concepts: int = 64,
        device: torch.device | str | None = None,
    ) -> dict[str, Any]:
        """Collate :class:`CurriculumExample` items into model inputs and multi-stage targets."""
        if not examples:
            raise ValueError("collate_curriculum requires at least one CurriculumExample")
        fcap = self.max_facts_default if max_facts is None else require_strict_int(max_facts, "max_facts", minimum=0)
        pcache: dict[Any, np.ndarray] = {}
        with scoped_store_cache(self.store):
            analyses = [self.analyze_text(ex.input_text, ex.input_lang) for ex in examples]
            surf = self._pad_surfaces(analyses, pcache)
            flists: list[list[dict[str, Any]]] = []
            n_gold_hops: list[int] = []
            for ex, an in zip(examples, analyses, strict=True):
                recs, seen = [], set()
                for hop in (ex.hop_chain.hops[:fcap] if ex.hop_chain is not None else ()):
                    if (fk := (hop.src_id, hop.rel_type, hop.dst_id, 1)) not in seen:
                        seen.add(fk)
                        rec: dict[str, Any] = {"src_id": hop.src_id, "rel_type": hop.rel_type, "dst_id": hop.dst_id, "polarity": 1}
                        if s_cid := (getattr(hop, "src_concept_id", None) or self._entity_parent_concept(str(hop.src_id))):
                            rec["src_concept_id"] = str(s_cid)
                        if d_cid := (getattr(hop, "dst_concept_id", None) or self._entity_parent_concept(str(hop.dst_id))):
                            rec["dst_concept_id"] = str(d_cid)
                        if s_props := tuple(getattr(hop, "src_props", ()) or ()):
                            rec["src_props"] = s_props
                        if d_props := tuple(getattr(hop, "dst_props", ()) or ()):
                            rec["dst_props"] = d_props
                        recs.append(rec)
                n_gold_hops.append(len(recs))
                if retrieve_facts and len(recs) < fcap:
                    for r in self._retrieve_facts(an, pcache, min(self.initial_topk, fcap - len(recs)), include_ontology=include_ontology):
                        if (fk := (str(r["src_id"]), str(r["rel_type"]), str(r["dst_id"]), int(r["polarity"]))) not in seen:
                            seen.add(fk)
                            recs.append(r)
                flists.append(recs)
            facts = self.pack_facts(flists, pcache, max_facts=fcap)
            cap = int(facts["fact_src_vecs"].shape[1])
            staged_counts = torch.zeros((len(examples),), dtype=torch.long)
            if stage_multihop:
                for b, ex in enumerate(examples):
                    if ex.hop_chain is not None and ex.hop_chain.depth >= 2:
                        sc = min(n_gold_hops[b], cap)
                        if sc >= 2:
                            staged_counts[b] = sc
                            facts["fact_mask"][b, 1:sc] = False
            ep_lists: list[list[str]] = [[] for _ in examples]
            if max_ep_concepts > 0 and any(getattr(ex, "context_turns", None) for ex in examples):
                ep_lim = int(max_ep_concepts)
                for b, (ex, an) in enumerate(zip(examples, analyses, strict=True)):
                    if not ex.context_turns:
                        continue
                    ctx_cids: set[str] = set()
                    for ct in ex.context_turns:
                        ct_text, ct_lang = _parse_context_turn(ct, ex.input_lang)
                        if ct_text:
                            ctx_cids.update(extract_surface_concepts(self.analyze_text(ct_text, ct_lang)))
                    cur_cids = extract_surface_concepts(an)
                    fact_dst_cids: set[str] = set()
                    for r in flists[b][:cap]:
                        if isinstance((dv := r.get("dst_id")), str) and dv.startswith("CONCEPT:"):
                            fact_dst_cids.add(dv)
                        if isinstance((dc := r.get("dst_concept_id")), str) and dc.startswith("CONCEPT:"):
                            fact_dst_cids.add(dc)
                    ep_lists[b] = sorted(ctx_cids - cur_cids - fact_dst_cids)[:ep_lim]
            max_u = max((len(el) for el in ep_lists), default=0)
            ep_pack = self.pack_ep_concepts(ep_lists, pcache) if max_u > 0 else None
            in_gs, out_gs = [e.input_graph for e in examples], [e.target_graph for e in examples]
            in_t, out_t = self._pack_graphs(in_gs, "parse_"), self._pack_graphs(out_gs)
            di, pt, pm, ph = self._pack_dec(
                out_gs,
                input_graphs=in_gs,
                fact_lists=[fl[:cap] for fl in flists],
                ep_concept_lists=(ep_lists if max_u > 0 else None),
                fact_cap=cap,
            )
            p_stt, p_bg = self._pack_slot_align(in_gs, analyses, surf["surf_mask"], fallback_graphs=out_gs)
            t_stt, t_bg = self._pack_slot_align(out_gs, analyses, surf["surf_mask"])
            cx = self._pack_constructions(
                [e.target_lang for e in examples],
                [e.target_graph.intent for e in examples],
                [e.target_construction_id or e.construction_id for e in examples],
                target_frames=[e.target_frame for e in examples],
            ) if include_constructions else {}
            bsz = len(examples)
            ag, asl, arl = torch.zeros((bsz,)), torch.full((bsz,), -100, dtype=torch.long), torch.full((bsz,), -100, dtype=torch.long)
            arl_rows: list[list[int]] = [[] for _ in range(bsz)]
            acand_rows: list[list[int]] = [[] for _ in range(bsz)]
            pairs: list[tuple[int, int, str]] = []
            for b, ex in enumerate(examples):
                first_sid: int | None = None
                first_ent_sid: int | None = None
                in_cid_to_sid: dict[str, int] = {}
                for n in ex.input_graph.nodes:
                    if 0 <= (sid := int(n.slot_id)) < self.max_entity_slots and n.concept_id:
                        cid_s = str(n.concept_id)
                        pairs.append((b, sid, cid_s))
                        first_sid = sid if first_sid is None else first_sid
                        if n.kind == NodeKind.ENTITY and first_ent_sid is None:
                            first_ent_sid = sid
                        if cid_s not in in_cid_to_sid:
                            in_cid_to_sid[cid_s] = sid
                if (ch := ex.hop_chain) is not None and ch.depth >= 2 and ch.hops:
                    h0 = ch.hops[0]
                    h0_cid = getattr(h0, "src_concept_id", None) or self._entity_parent_concept(str(h0.src_id)) or str(h0.src_id)
                    q_sid = in_cid_to_sid.get(str(h0_cid))
                    if q_sid is None:
                        q_sid = first_ent_sid if first_ent_sid is not None else (0 if first_sid is None else first_sid)
                    ag[b], asl[b] = 1.0, q_sid
                    rel_names = list(ch.bridge_relations) if ch.bridge_relations else [h.rel_type for h in ch.hops]
                    arl_rows[b] = [edge_type_id(rn) for rn in rel_names]
                    arl[b] = arl_rows[b][0]
                    avail_h = min(n_gold_hops[b], cap)
                    acand_rows[b] = [
                        q_sid if s_i == 0 else (self.max_entity_slots + (s_i - 1) if (s_i - 1) < avail_h else -100)
                        for s_i in range(len(arl_rows[b]))
                    ]
        max_ar_len = max((len(r) for r in arl_rows), default=0)
        arl_seq = torch.full((bsz, max_ar_len), -100, dtype=torch.long)
        acand_seq = torch.full((bsz, max_ar_len), -100, dtype=torch.long)
        for b, r_ids in enumerate(arl_rows):
            if r_ids:
                arl_seq[b, : len(r_ids)] = torch.tensor(r_ids, dtype=torch.long)
                acand_seq[b, : len(acand_rows[b])] = torch.tensor(acand_rows[b], dtype=torch.long)
        kf = torch.tensor([0.0 if e.is_unknown else 1.0 for e in examples], dtype=torch.float32)
        batch: dict[str, Any] = {
            **surf, **facts, **in_t, **out_t, **cx,
            "dec_input_ids": di, "pointer_targets": pt, "pointer_mask": pm, "grammar_phases": ph,
            "parse_slot_token_targets": p_stt, "parse_bg_token_mask": p_bg,
            "slot_token_targets": t_stt, "bg_token_mask": t_bg,
            "hop_depths": torch.tensor([max(1, int(e.hop_chain.depth if e.hop_chain is not None else e.hop_depth)) for e in examples], dtype=torch.long),
            "active_gate_targets": ag, "active_slot_targets": asl, "active_rel_targets": arl,
            "active_rel_seq_targets": arl_seq, "active_cand_seq_targets": acand_seq,
            "y_known": kf, "y_consistent": torch.ones((bsz,)), "y_grounded": kf.clone(),
            "is_unknown": torch.tensor([bool(e.is_unknown) for e in examples], dtype=torch.bool),
            "levels": torch.tensor([int(e.level) for e in examples], dtype=torch.long),
            "slot_concept_pairs": pairs, "example_ids": [e.example_id for e in examples], "num_examples": bsz,
        }
        if stage_multihop and bool((staged_counts >= 2).any().item()):
            batch["staged_hop_counts"] = staged_counts
        if ep_pack is not None:
            batch["ep_concept_vecs"], batch["ep_concept_mask"] = ep_pack
        return move_batch_to_device(batch, device) if device is not None else batch

    def collate_verifier(self, examples: Sequence[VerifierExample], *, include_constructions: bool = False, max_facts: int | None = None, device: torch.device | str | None = None) -> dict[str, Any]:
        """Collate :class:`VerifierExample` items into model inputs + ``(y_known, y_cons, y_grnd)``."""
        if not examples:
            raise ValueError("collate_verifier requires at least one VerifierExample")
        fcap = self.max_facts_default if max_facts is None else require_strict_int(max_facts, "max_facts", minimum=0)
        pcache: dict[str, np.ndarray] = {}
        with scoped_store_cache(self.store):
            analyses_v = [self.analyze_text(e.claim_text, e.lang) for e in examples]
            surf = self._pad_surfaces(analyses_v, pcache)
            v_fl = [e.evidence_facts[:fcap] for e in examples]
            facts = self.pack_facts(v_fl, pcache, max_facts=fcap)
            cgs = [e.claim_graph for e in examples]
            gt = self._pack_graphs(cgs)
            di, pt, pm, ph = self._pack_dec(cgs, input_graphs=cgs, fact_lists=v_fl)
            v_stt, v_bg = self._pack_slot_align(cgs, analyses_v, surf["surf_mask"])
            cx = self._pack_constructions([e.lang for e in examples], [e.claim_graph.intent for e in examples], [None] * len(examples)) if include_constructions else {}
        bsz = len(examples)
        pairs = [(b, int(n.slot_id), str(n.concept_id)) for b, e in enumerate(examples) for n in e.claim_graph.nodes if 0 <= int(n.slot_id) < self.max_entity_slots and n.concept_id]
        batch: dict[str, Any] = {
            **surf, **facts, **gt, **cx,
            "parse_node_mask": gt["node_mask"], "parse_node_mod_targets": gt["node_mod_targets"], "parse_edge_targets": gt["edge_targets"],
            "parse_slot_token_targets": v_stt, "parse_bg_token_mask": v_bg, "slot_token_targets": v_stt, "bg_token_mask": v_bg,
            "dec_input_ids": di, "pointer_targets": pt, "pointer_mask": pm, "grammar_phases": ph,
            "active_gate_targets": torch.zeros((bsz,), dtype=torch.float32),
            "active_slot_targets": torch.full((bsz,), -100, dtype=torch.long),
            "active_rel_targets": torch.full((bsz,), -100, dtype=torch.long),
            "y_known": torch.tensor([float(e.y_known) for e in examples]), "y_consistent": torch.tensor([float(e.y_consistent) for e in examples]), "y_grounded": torch.tensor([float(e.y_grounded) for e in examples]),
            "is_unknown": torch.tensor([float(e.y_known) < 0.5 for e in examples], dtype=torch.bool),
            "hop_depths": torch.tensor([max(1, len(e.evidence_facts)) for e in examples], dtype=torch.long),
            "categories": [e.category for e in examples], "slot_concept_pairs": pairs, "example_ids": [e.example_id for e in examples], "num_examples": bsz,
        }
        return move_batch_to_device(batch, device) if device is not None else batch

    def collate_recall_turns(self, turns: Sequence[Any], *, device: torch.device | str | None = None) -> dict[str, Any]:
        """Collate a slice of :class:`RecallTurn` objects freshly with current entity prototypes."""
        pcache: dict[str, np.ndarray] = {}
        with scoped_store_cache(self.store):
            ts = self._pad_surfaces([self.analyze_text(t.text, t.lang) for t in turns], pcache) if turns else {}
        tb: dict[str, Any] = {**ts, "action_cmds": [str(getattr(t, "action_cmd", "")) for t in turns], "ticks": torch.tensor([int(t.tick) for t in turns], dtype=torch.long), "num_turns": len(turns)}
        return move_batch_to_device(tb, device) if device is not None else tb

    def collate_recall_episode(self, episode: AssociativeRecallEpisode, *, max_facts: int | None = None, device: torch.device | str | None = None) -> dict[str, Any]:
        """Collate a sequential :class:`AssociativeRecallEpisode` into turn and query batches."""
        fcap = self.max_facts_default if max_facts is None else require_strict_int(max_facts, "max_facts", minimum=0)
        pcache: dict[str, np.ndarray] = {}
        with scoped_store_cache(self.store):
            ts = self._pad_surfaces([self.analyze_text(t.text, t.lang) for t in episode.turns], pcache) if episode.turns else {}
            tg = self._pack_graphs([t.graph for t in episode.turns]) if episode.turns else {}
            qs = self._pad_surfaces([self.analyze_text(q.text, q.lang) for q in episode.queries], pcache) if episode.queries else {}
            qf = self.pack_facts([[{"src_id": h.src_id, "rel_type": h.rel_type, "dst_id": h.dst_id, "polarity": 1} for h in q.hop_chain.hops] for q in episode.queries], pcache, max_facts=fcap) if episode.queries else {}
            qg = self._pack_graphs([q.expected_graph for q in episode.queries]) if episode.queries else {}
            qdi, qpt, qpm, qph = self._pack_dec([q.expected_graph for q in episode.queries]) if episode.queries else (torch.empty((0, 0), dtype=torch.long), torch.empty((0, 0), dtype=torch.long), torch.empty((0, 0), dtype=torch.bool), [])
        tb = {**ts, **tg, "action_cmds": [str(t.action_cmd) for t in episode.turns], "ticks": torch.tensor([int(t.tick) for t in episode.turns], dtype=torch.long), "num_turns": len(episode.turns)}
        qb = {**qs, **qf, **qg, "dec_input_ids": qdi, "pointer_targets": qpt, "pointer_mask": qpm, "grammar_phases": qph, "hop_depths": torch.tensor([max(1, int(q.hop_chain.depth)) for q in episode.queries], dtype=torch.long), "recall_distances": torch.tensor([int(q.recall_distance) for q in episode.queries], dtype=torch.long), "is_overwritten": torch.tensor([bool(q.is_overwritten) for q in episode.queries], dtype=torch.bool), "expected_answer_concepts": [q.expected_answer_concept for q in episode.queries], "query_ids": [q.query_id for q in episode.queries], "num_queries": len(episode.queries)}
        if device is not None:
            tb, qb = move_batch_to_device(tb, device), move_batch_to_device(qb, device)
        return {"episode_id": episode.episode_id, "seed": int(episode.seed), "num_turns": int(episode.num_turns), "lang": episode.lang.name, "cross_lingual": bool(episode.cross_lingual), "turns": tb, "queries": qb}


def move_batch_to_device(batch: Mapping[str, Any], device: torch.device | str, *, non_blocking: bool = False) -> dict[str, Any]:
    """Return a shallow copy of *batch* with all tensors moved onto *device*."""
    dev = torch.device(device)
    nb = bool(non_blocking and dev.type == "cuda")
    return {k: (v.to(device=dev, non_blocking=nb) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}


def collate_curriculum_examples(examples: Sequence[CurriculumExample], *, store: MemoryStore, cfg: EffectiveConfig, model: BinCoreModel | None = None, vocab: ClosedOutputVocab | None = None, collator: SurfaceBatchCollator | None = None, retrieve_facts: bool = True, include_ontology: bool = True, include_constructions: bool = True, max_facts: int | None = None, stage_multihop: bool = False, max_ep_concepts: int = 64, device: torch.device | str | None = None) -> dict[str, Any]:
    """Convenience wrapper around :meth:`SurfaceBatchCollator.collate_curriculum`."""
    return (collator or SurfaceBatchCollator(store, cfg, model=model, vocab=vocab)).collate_curriculum(examples, retrieve_facts=retrieve_facts, include_ontology=include_ontology, include_constructions=include_constructions, max_facts=max_facts, stage_multihop=stage_multihop, max_ep_concepts=max_ep_concepts, device=device)


def collate_verifier_examples(examples: Sequence[VerifierExample], *, store: MemoryStore, cfg: EffectiveConfig, model: BinCoreModel | None = None, vocab: ClosedOutputVocab | None = None, collator: SurfaceBatchCollator | None = None, include_constructions: bool = False, max_facts: int | None = None, device: torch.device | str | None = None) -> dict[str, Any]:
    """Convenience wrapper around :meth:`SurfaceBatchCollator.collate_verifier`."""
    return (collator or SurfaceBatchCollator(store, cfg, model=model, vocab=vocab)).collate_verifier(examples, include_constructions=include_constructions, max_facts=max_facts, device=device)


def collate_recall_episode(episode: AssociativeRecallEpisode, *, store: MemoryStore, cfg: EffectiveConfig, model: BinCoreModel | None = None, vocab: ClosedOutputVocab | None = None, collator: SurfaceBatchCollator | None = None, max_facts: int | None = None, device: torch.device | str | None = None) -> dict[str, Any]:
    """Convenience wrapper around :meth:`SurfaceBatchCollator.collate_recall_episode`."""
    return (collator or SurfaceBatchCollator(store, cfg, model=model, vocab=vocab)).collate_recall_episode(episode, max_facts=max_facts, device=device)


def encode_batch_facts(model: BinCoreModel, batch: Mapping[str, Any], *, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Encode collated evidence fact triples via ``model.fact_encoder`` -> ``(m_ext, ext_mask)``."""
    src, fm = batch.get("fact_src_vecs"), batch.get("fact_mask")
    if not isinstance(src, torch.Tensor) or src.ndim != 3 or src.shape[1] == 0:
        return None, None
    dev = model.fact_encoder.pair_proj.weight.device if device is None else torch.device(device)
    m_ext = model.fact_encoder(src.to(dev), batch["fact_rel_ids"].to(dev), batch["fact_dst_vecs"].to(dev), polarity=batch["fact_polarity"].to(dev), mask=fm.to(dev) if isinstance(fm, torch.Tensor) else None)
    return (m_ext.to(dtype=dtype) if (dtype is not None and m_ext.dtype != dtype) else m_ext), (fm.to(device=dev, dtype=torch.bool) if isinstance(fm, torch.Tensor) else None)


def encode_batch_concepts(model: BinCoreModel, store: MemoryStore, batch: Mapping[str, Any], *, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Encode unique SQLite concepts in *batch* via ``model.concept_encoder`` + slot binding."""
    pairs: Sequence[tuple[int, int, str]] = batch.get("slot_concept_pairs") or ()
    nmask = batch.get("parse_node_mask", batch.get("node_mask"))
    if not pairs or not isinstance(nmask, torch.Tensor):
        return None, None
    w = model.concept_encoder.w_onto.weight
    dev, dt = (w.device if device is None else torch.device(device)), (w.dtype if dtype is None else dtype)
    uniq = list(dict.fromkeys(c for _, _, c in pairs))
    c2i = {c: i for i, c in enumerate(uniq)}
    enc_u = model.concept_encoder.encode_concepts_from_store(store, uniq, device=dev, dtype=dt)
    bi, si, ci = (torch.tensor(v, device=dev, dtype=torch.long) for v in ([b for b, _, _ in pairs], [s for _, s, _ in pairs], [c2i[c] for _, _, c in pairs]))
    ms = batch.get("parse_node_mod_targets", batch.get("node_mod_targets"))
    bound = model.concept_encoder.bind_slots(enc_u.index_select(0, ci), si, modifiers=(ms.to(dev, dt)[bi, si] if isinstance(ms, torch.Tensor) else None))
    slots = torch.zeros((int(nmask.shape[0]), int(nmask.shape[1]), model.concept_encoder.d_model), device=dev, dtype=bound.dtype)
    smask = torch.zeros((int(nmask.shape[0]), int(nmask.shape[1])), device=dev, dtype=torch.bool)
    slots[bi, si], smask[bi, si] = bound, True
    return slots, smask


def score_batch_constructions(model: BinCoreModel, y_final: torch.Tensor, batch: Mapping[str, Any], *, node_mask: torch.Tensor | None = None) -> tuple[torch.Tensor | None, torch.Tensor | None]:
    """Score collated procedural constructions via ``model.construction_scorer``."""
    cf = batch.get("cx_features")
    if not isinstance(cf, torch.Tensor) or cf.ndim != 3 or cf.shape[1] == 0:
        return None, None
    dev, cm, iids, ctgt = y_final.device, batch.get("cx_mask"), batch.get("intent_targets"), batch.get("cx_target_idx")
    scores = model.construction_scorer(y_final, cf.to(dev), intent_ids=iids.to(dev) if isinstance(iids, torch.Tensor) else None, cand_mask=cm.to(dev) if isinstance(cm, torch.Tensor) else None, node_mask=node_mask)
    return scores, (ctgt.to(dev) if isinstance(ctgt, torch.Tensor) else None)


def is_finite_float(val: Any) -> bool:
    """Return True if *val* is a real finite float/int (not bool)."""
    return isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val))


__all__ = [
    "DEFAULT_INCLUDE_WORLD_SNAPSHOTS", "DEFAULT_NUM_WORKERS", "REPO_ROOT", "SUPPORTED_ABLATIONS",
    "LoadedCheckpoint", "ResolvedCliConfig", "SurfaceBatchCollator",
    "align_graph_slots_to_tokens", "apply_ablations", "apply_checkpoint_to_model", "apply_mup_logit_scale",
    "assert_all_finite_json", "capture_rng_state", "check_checkpoint_config_compat",
    "collate_curriculum_examples", "collate_recall_episode", "collate_verifier_examples",
    "edge_type_id", "encode_batch_concepts", "encode_batch_facts", "encode_target_graph_sequence",
    "ensure_repo_root", "extract_mup_settings", "extract_state_dict", "extract_surface_concepts", "extract_verifier_sizes", "extract_verifier_temperature",
    "is_der_pp_enabled", "is_finite_float", "load_unified_checkpoint",
    "make_curriculum_generator", "move_batch_to_device", "normalize_verifier_temperature", "open_memory_store",
    "parse_ablation_flags", "parse_pack_args", "parse_variant_list", "probe_cuda_capabilities",
    "resolve_checkpoint_path", "resolve_cli_config", "restore_rng_state",
    "save_unified_checkpoint", "score_batch_constructions", "temporary_memory_store", "temporary_store_overlay",
]
