"""Typed configuration loader, strict schema validation & effective config resolver for bin."""

from __future__ import annotations

import copy
import dataclasses
import functools
import math
import pathlib
import types
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any, Union, get_args, get_origin, get_type_hints

import yaml

from src.utils import is_strict_int, is_strict_number

VALID_DTYPES = frozenset({"auto", "float32", "bfloat16", "float16"})
VALID_CONCRETE_DTYPES = frozenset({"float32", "bfloat16", "float16"})
VALID_MATMUL_PRECISIONS = frozenset({"highest", "high", "medium"})
VALID_POSITIONAL_MODES = frozenset({"rope", "none"})
VALID_HALTING_MODES = frozenset({"convergence", "ponder_kl"})
VALID_LR_SCHEDULES = frozenset({"wsd", "constant", "cosine"})
VALID_RLVR_ALGORITHMS = frozenset({"dr_grpo", "grpo"})
VALID_PREFERENCE_ALGORITHMS = frozenset({"simpo", "dpo"})
VALID_SDPA_HEAD_DIMS = frozenset({32, 64, 128})
VALID_NORM_TYPES = frozenset({"rmsnorm", "layernorm"})
VALID_OPTIMIZERS = frozenset({"adamw", "adam", "sgd"})


# ---------------------------------------------------------------------------
# Generic helpers
# ---------------------------------------------------------------------------


def find_repo_root(start: pathlib.Path | None = None) -> pathlib.Path:
    cur = (start or pathlib.Path(__file__)).resolve()
    if cur.is_file():
        cur = cur.parent
    for parent in (cur, *cur.parents):
        if (parent / "pyproject.toml").is_file() and (parent / "configs").is_dir():
            return parent
    raise FileNotFoundError(f"Could not locate repository root from {cur}")


def deep_merge(base: Mapping[str, Any], override: Mapping[str, Any]) -> dict[str, Any]:
    merged: dict[str, Any] = copy.deepcopy(dict(base))
    for key, val in override.items():
        if isinstance(val, Mapping) and isinstance(merged.get(key), Mapping):
            merged[key] = deep_merge(merged[key], val)
        else:
            merged[key] = copy.deepcopy(val)
    return merged


def _resolve_path(raw: str, root: pathlib.Path) -> str:
    p = pathlib.Path(raw).expanduser()
    if not p.is_absolute():
        p = root / p
    return str(p.resolve())


def _load_yaml_mapping(path: pathlib.Path) -> dict[str, Any]:
    raw = yaml.safe_load(path.read_text(encoding="utf-8"))
    if raw is None:
        return {}
    if not isinstance(raw, dict):
        raise ValueError(f"Expected YAML mapping in {path}, got {type(raw).__name__}")
    return raw


def _strict_keys(data: Mapping[str, Any], allowed: set[str], required: set[str], section: str) -> None:
    if not isinstance(data, Mapping):
        raise ValueError(f"Section '{section}' must be a mapping, got {type(data).__name__}")
    keys = set(data.keys())
    unknown = sorted(keys - allowed)
    if unknown:
        raise ValueError(f"Unknown key(s) in '{section}': {unknown}")
    missing = sorted(required - keys)
    if missing:
        raise ValueError(f"Missing required key(s) in '{section}': {missing}")


def _validate_field_type(val: Any, expected: Any, label: str) -> Any:
    """Strictly validate *val* against dataclass annotation *expected* (no bool-as-int)."""
    origin = get_origin(expected)
    if origin in (Union, types.UnionType):
        args = get_args(expected)
        if val is None and type(None) in args:
            return None
        non_none = [a for a in args if a is not type(None)]
        for option in non_none:
            try:
                return _validate_field_type(val, option, label)
            except ValueError:
                continue
        raise ValueError(
            f"Invalid type for '{label}': expected {expected}, got {type(val).__name__} ({val!r})"
        )
    if expected is bool:
        if not isinstance(val, bool):
            raise ValueError(f"Field '{label}' must be bool, got {type(val).__name__} ({val!r})")
        return val
    if expected is int:
        if not is_strict_int(val):
            raise ValueError(f"Field '{label}' must be int, got {type(val).__name__} ({val!r})")
        return val
    if expected is float:
        if not is_strict_number(val) or not math.isfinite(float(val)):
            raise ValueError(
                f"Field '{label}' must be a finite float, got {type(val).__name__} ({val!r})"
            )
        return float(val)
    if expected is str:
        if not isinstance(val, str):
            raise ValueError(f"Field '{label}' must be str, got {type(val).__name__} ({val!r})")
        return val
    if origin is tuple:
        if not isinstance(val, tuple):
            raise ValueError(f"Field '{label}' must be tuple, got {type(val).__name__}")
        t_args = get_args(expected)
        if len(t_args) == 2 and t_args[1] is Ellipsis:
            return tuple(
                _validate_field_type(item, t_args[0], f"{label}[{idx}]")
                for idx, item in enumerate(val)
            )
        if t_args and len(val) != len(t_args):
            raise ValueError(f"Field '{label}' expected {len(t_args)} elements, got {len(val)}")
        return tuple(
            _validate_field_type(item, elem_t, f"{label}[{idx}]")
            for idx, (item, elem_t) in enumerate(zip(val, t_args, strict=True))
        )
    if isinstance(expected, type):
        if not isinstance(val, expected):
            raise ValueError(
                f"Field '{label}' must be {expected.__name__}, got {type(val).__name__}"
            )
        return val
    return val


def _build_dataclass[T](cls: type[T], data: Mapping[str, Any], section: str) -> T:
    fields = dataclasses.fields(cls)  # type: ignore[arg-type]
    allowed = {f.name for f in fields}
    required = {
        f.name
        for f in fields
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
    }
    _strict_keys(data, allowed, required, section)
    hints = get_type_hints(cls)
    coerced: dict[str, Any] = {}
    for key, val in data.items():
        if key in hints:
            coerced[key] = _validate_field_type(val, hints[key], f"{section}.{key}")
        else:
            coerced[key] = val
    return cls(**coerced)


# ---------------------------------------------------------------------------
# Paths config
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GuardsConfig:
    require_drive: str | None = None
    min_free_gb: float = 15.0
    min_recommended_pagefile_gb: float = 24.0


@dataclass(frozen=True)
class PathsConfig:
    project_root: str
    venv_dir: str
    cache_root: str
    cache_subdirs: tuple[str, ...]
    cache: dict[str, str]
    storage: dict[str, str]
    guards: GuardsConfig
    local_override_used: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


def load_paths_config(
    repo_root: pathlib.Path | None = None,
    config_file: pathlib.Path | None = None,
    local_override: pathlib.Path | None = None,
    use_local_override: bool = True,
) -> PathsConfig:
    root = (repo_root or find_repo_root()).resolve()
    base_file = config_file or (root / "configs" / "paths.yaml")
    raw = _load_yaml_mapping(base_file)

    override_used: str | None = None
    override_file = local_override or (base_file.parent / "paths.local.yaml")
    if use_local_override and override_file.is_file():
        raw = deep_merge(raw, _load_yaml_mapping(override_file))
        override_used = str(override_file.resolve())

    _strict_keys(
        raw,
        allowed={"venv_dir", "cache", "storage", "guards"},
        required={"venv_dir", "cache", "storage", "guards"},
        section="paths",
    )

    cache_raw = raw["cache"]
    if not isinstance(cache_raw, Mapping):
        raise ValueError("Section 'paths.cache' must be a mapping")
    subdirs_raw = cache_raw.get("subdirs")
    if not isinstance(subdirs_raw, list) or not subdirs_raw or not all(isinstance(s, str) for s in subdirs_raw):
        raise ValueError("'paths.cache.subdirs' must be a non-empty list of strings")
    subdirs = tuple(subdirs_raw)
    _strict_keys(
        cache_raw,
        allowed={"root", "subdirs", *subdirs},
        required={"root", "subdirs"},
        section="paths.cache",
    )

    cache_root = _resolve_path(str(cache_raw["root"]), root)
    cache_root_path = pathlib.Path(cache_root)
    cache_map: dict[str, str] = {"root": cache_root}
    for sub in subdirs:
        if sub in cache_raw and cache_raw[sub]:
            cache_map[sub] = _resolve_path(str(cache_raw[sub]), root)
        else:
            cache_map[sub] = str((cache_root_path / sub).resolve())

    storage_raw = raw["storage"]
    if not isinstance(storage_raw, Mapping) or not storage_raw:
        raise ValueError("Section 'paths.storage' must be a non-empty mapping")
    storage_map = {str(k): _resolve_path(str(v), root) for k, v in storage_raw.items()}

    guards = _build_dataclass(GuardsConfig, raw["guards"], "paths.guards")
    if guards.require_drive is not None and not guards.require_drive.strip():
        raise ValueError("'paths.guards.require_drive' must be null or a non-empty drive letter")
    if guards.min_free_gb < 0 or guards.min_recommended_pagefile_gb < 0:
        raise ValueError("Guard thresholds in 'paths.guards' must be non-negative")

    return PathsConfig(
        project_root=str(root),
        venv_dir=_resolve_path(str(raw["venv_dir"]), root),
        cache_root=cache_root,
        cache_subdirs=subdirs,
        cache=cache_map,
        storage=storage_map,
        guards=guards,
        local_override_used=override_used,
    )


# ---------------------------------------------------------------------------
# Model config dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ActiveSelection:
    preset: str
    variant: str
    hardware_profile: str
    sleep_schedule: str
    loss_stage: str


@dataclass(frozen=True)
class RuntimeConfig:
    device_index: int
    seed: int
    deterministic: bool
    allow_tf32: bool
    matmul_precision: str
    compile_model: bool
    param_dtype: str
    compute_dtype: str
    state_dtype: str
    state_snapshot_dtype: str
    non_blocking_transfer: bool


@dataclass(frozen=True)
class HardwareProfile:
    description: str
    device: str
    min_vram_gb: float
    target_vram_gb: float
    batch_size: int
    eval_batch_size: int
    grad_accum: int
    grad_checkpointing: bool
    num_workers: int
    pin_memory: bool
    max_surface_len: int
    r_max_train: int
    r_max_eval: int
    recommended_preset: str


@dataclass(frozen=True)
class StructureConfig:
    max_entity_slots: int
    max_oov_bytes: int
    max_frame_depth: int


@dataclass(frozen=True)
class RetrievalConfig:
    use_vector_search: bool
    vector_weight: float
    use_ppr: bool
    ppr_weight: float
    ppr_damping: float
    ppr_iters: int
    embed_storage_dtype: str
    ann_switch_threshold: int
    initial_topk: int
    active_max_hops: int
    active_step_k: int
    active_gate_threshold: float
    max_total_facts: int


@dataclass(frozen=True)
class DerPpConfig:
    logit_mse_weight: float
    label_ce_weight: float


@dataclass(frozen=True)
class ReplayMixConfig:
    new_and_corrections: float
    mini_world_current: float
    older_levels_review: float


@dataclass(frozen=True)
class MemoryConfig:
    local_window_turns: int
    delta_rule_eps: float
    delta_alpha_init_bias: float
    delta_beta_scale: float
    delta_beta_init_bias: float
    surprise_momentum: float
    retrieval: RetrievalConfig
    der_pp: DerPpConfig
    replay_mix: ReplayMixConfig
    replay_priority_alpha: float
    correction_priority_boost: float
    regression_max_drop: float
    formula_induction_min_count: int
    formula_auto_verify_accuracy: float
    formula_auto_verify_samples: int


@dataclass(frozen=True)
class PositionalConfig:
    surface_encoder: str
    surface_rope_base: float
    reasoning_core: str


@dataclass(frozen=True)
class DepthSamplingConfig:
    enabled: bool
    sigma: float


@dataclass(frozen=True)
class HaltingConfig:
    mode: str
    state_delta_tol: float
    stability_steps: int
    warmup_fixed_steps: int
    ponder_lambda_prior: float
    ponder_halt_threshold: float


@dataclass(frozen=True)
class VerifierThresholds:
    p_known_min: float
    p_consistent_min: float
    p_grounded_min: float


@dataclass(frozen=True)
class ReasoningConfig:
    dual_state_zy: bool
    slot_attention_iters: int
    tbptt_steps: int
    depth_sampling: DepthSamplingConfig
    input_injection: bool
    use_step_embeddings: bool
    norm_type: str
    norm_eps: float
    qk_norm: bool
    halting: HaltingConfig
    verifier_thresholds: VerifierThresholds


@dataclass(frozen=True)
class ModelPreset:
    d_model: int
    n_heads: int
    d_head: int
    d_ff: int
    encoder_layers: int
    reason_sublayers: int
    oov_byte_dim: int
    concept_vec_dim: int
    surface_dropout: float
    reasoning_dropout: float


@dataclass(frozen=True)
class AblationVariant:
    description: str
    use_delta_state: bool
    use_adaptive_recurrence: bool
    use_verifier_head: bool


@dataclass(frozen=True)
class LrMultipliers:
    surface_and_embed: float
    recurrent_core: float
    halting_and_verifier: float


@dataclass(frozen=True)
class EmaConfig:
    enabled: bool
    decay: float
    warmup: bool
    eval_use_ema: bool


@dataclass(frozen=True)
class PlasticityConfig:
    continual_backprop_rate: float
    maturity_steps: int
    shrink_perturb_lambda: float
    shrink_perturb_noise: float


@dataclass(frozen=True)
class TrainingConfig:
    optimizer: str
    fused_optimizer: bool
    grad_set_to_none: bool
    lr: float
    min_lr: float
    lr_multipliers: LrMultipliers
    weight_decay: float
    exclude_norm_and_bias_wd: bool
    betas: tuple[float, float]
    eps: float
    grad_clip_norm: float
    lr_schedule: str
    warmup_steps: int
    decay_ratio: float
    label_smoothing: float
    eval_every_steps: int
    ema: EmaConfig
    plasticity: PlasticityConfig
    rlvr_algorithm: str
    rlvr_group_size: int
    preference_algorithm: str
    simpo_beta: float
    simpo_margin: float
    conformal_alpha: float


@dataclass(frozen=True)
class SleepSchedule:
    steps: int
    lr_scale: float
    lr_schedule: str
    apply_shrink_perturb: bool
    run_formula_induction: bool
    run_regression_gate: bool


@dataclass(frozen=True)
class LossWeights:
    parse: float
    reason: float
    depth_sup: float
    active_ret: float
    halting: float
    verifier: float
    world_model: float
    rlvr: float
    collocation: float


@dataclass(frozen=True)
class RewardsConfig:
    correct_answer: float
    wrong_or_contradiction: float
    calibrated_abstain_unknown: float
    unnecessary_abstain_known: float
    extra_step_penalty: float


@dataclass(frozen=True)
class CurriculumGates:
    level_0_concept_and_oov: float
    level_1_meaning: float
    level_1_grammar: float
    level_2_cross_lingual_ood: float
    level_3_multihop: float
    level_3_abstention: float
    level_4_max_regression_drop: float


@dataclass(frozen=True)
class DiagnosticsConfig:
    log_every_steps: int
    profile_vram_every_steps: int
    log_grad_norm: bool
    log_update_ratio: bool
    log_delta_state_norm: bool
    log_step_histogram: bool
    abort_on_non_finite: bool


@dataclass(frozen=True)
class CheckpointConfig:
    save_every_steps: int
    keep_last: int
    save_optimizer: bool
    save_rng_state: bool
    save_resolved_config: bool
    save_git_rev: bool
    atomic_write: bool


@dataclass(frozen=True)
class ModelConfig:
    model_name: str
    config_version: int
    active: ActiveSelection
    runtime: RuntimeConfig
    hardware_profiles: dict[str, HardwareProfile]
    structure: StructureConfig
    memory: MemoryConfig
    positional: PositionalConfig
    reasoning: ReasoningConfig
    presets: dict[str, ModelPreset]
    variants: dict[str, AblationVariant]
    training: TrainingConfig
    sleep_schedules: dict[str, SleepSchedule]
    loss_stages: dict[str, LossWeights]
    rewards: RewardsConfig
    curriculum_gates: CurriculumGates
    diagnostics: DiagnosticsConfig
    checkpoint: CheckpointConfig
    local_override_used: str | None = None


@dataclass(frozen=True)
class EffectiveConfig:
    """Single unambiguous resolved configuration for a training, eval, or chat run."""

    model_name: str
    config_version: int
    profile_name: str
    preset_name: str
    variant_name: str
    sleep_schedule_name: str
    loss_stage_name: str
    device: str
    device_type: str
    param_dtype: str
    compute_dtype: str
    state_dtype: str
    state_snapshot_dtype: str
    use_autocast: bool
    use_fused_optimizer: bool
    effective_batch_size: int
    runtime: RuntimeConfig
    hardware: HardwareProfile
    preset: ModelPreset
    variant: AblationVariant
    structure: StructureConfig
    memory: MemoryConfig
    positional: PositionalConfig
    reasoning: ReasoningConfig
    training: TrainingConfig
    sleep_schedule: SleepSchedule
    loss_weights: LossWeights
    rewards: RewardsConfig
    curriculum_gates: CurriculumGates
    diagnostics: DiagnosticsConfig
    checkpoint: CheckpointConfig
    local_override_used: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return _normalize_for_yaml(asdict(self))


def _normalize_for_yaml(obj: Any) -> Any:
    if isinstance(obj, tuple):
        return [_normalize_for_yaml(x) for x in obj]
    if isinstance(obj, list):
        return [_normalize_for_yaml(x) for x in obj]
    if isinstance(obj, dict):
        return {k: _normalize_for_yaml(v) for k, v in obj.items()}
    return obj


# ---------------------------------------------------------------------------
# Loading, validation & resolution
# ---------------------------------------------------------------------------


def _require_finite(val: Any, label: str) -> float:
    if not is_strict_number(val) or not math.isfinite(float(val)):
        raise ValueError(f"{label} must be a finite number, got {val!r}")
    return float(val)


def _require_int_ge(val: Any, minimum: int, label: str) -> int:
    if not is_strict_int(val) or val < minimum:
        raise ValueError(f"{label} must be an int >= {minimum}, got {val!r}")
    return val


def _require_bool(val: Any, label: str) -> None:
    if not isinstance(val, bool):
        raise ValueError(f"{label} must be bool, got {val!r}")


def validate_model_config(cfg: ModelConfig) -> None:
    if not isinstance(cfg.model_name, str) or not cfg.model_name.strip():
        raise ValueError("'model_name' must be non-empty")
    _require_int_ge(cfg.config_version, 1, "config_version")

    if cfg.active.preset not in cfg.presets:
        raise ValueError(f"Unknown active.preset: {cfg.active.preset!r}")
    if cfg.active.variant not in cfg.variants:
        raise ValueError(f"Unknown active.variant: {cfg.active.variant!r}")
    if cfg.active.hardware_profile != "auto" and cfg.active.hardware_profile not in cfg.hardware_profiles:
        raise ValueError(f"Unknown active.hardware_profile: {cfg.active.hardware_profile!r}")
    if cfg.active.sleep_schedule not in cfg.sleep_schedules:
        raise ValueError(f"Unknown active.sleep_schedule: {cfg.active.sleep_schedule!r}")
    if cfg.active.loss_stage not in cfg.loss_stages:
        raise ValueError(f"Unknown active.loss_stage: {cfg.active.loss_stage!r}")

    rt = cfg.runtime
    _require_int_ge(rt.device_index, 0, "runtime.device_index")
    if not is_strict_int(rt.seed) or not (0 <= rt.seed <= 0xFFFFFFFF):
        raise ValueError(f"runtime.seed must be an int in [0, 4294967295], got {rt.seed!r}")
    for bname in ("deterministic", "allow_tf32", "compile_model", "non_blocking_transfer"):
        _require_bool(getattr(rt, bname), f"runtime.{bname}")
    if rt.matmul_precision not in VALID_MATMUL_PRECISIONS:
        raise ValueError(f"Invalid runtime.matmul_precision: {rt.matmul_precision!r}")
    if rt.param_dtype not in VALID_CONCRETE_DTYPES:
        raise ValueError(f"Invalid runtime.param_dtype: {rt.param_dtype!r}")
    if rt.compute_dtype not in VALID_DTYPES:
        raise ValueError(f"Invalid runtime.compute_dtype: {rt.compute_dtype!r}")
    if rt.state_dtype not in VALID_CONCRETE_DTYPES:
        raise ValueError(f"Invalid runtime.state_dtype: {rt.state_dtype!r}")
    if rt.state_snapshot_dtype not in VALID_CONCRETE_DTYPES:
        raise ValueError(f"Invalid runtime.state_snapshot_dtype: {rt.state_snapshot_dtype!r}")

    if not any(p.device == "cpu" for p in cfg.hardware_profiles.values()):
        raise ValueError("At least one CPU hardware profile must be defined")
    for name, prof in cfg.hardware_profiles.items():
        if not isinstance(prof.description, str) or not prof.description.strip():
            raise ValueError(f"Profile '{name}': description must be non-empty")
        if prof.device not in {"cpu", "cuda"}:
            raise ValueError(f"Profile '{name}': device must be 'cpu' or 'cuda'")
        if _require_finite(prof.min_vram_gb, f"hardware_profiles.{name}.min_vram_gb") < 0 or (
            _require_finite(prof.target_vram_gb, f"hardware_profiles.{name}.target_vram_gb") < 0
        ):
            raise ValueError(f"Profile '{name}': VRAM bounds must be >= 0")
        _require_int_ge(prof.batch_size, 1, f"hardware_profiles.{name}.batch_size")
        _require_int_ge(prof.eval_batch_size, 1, f"hardware_profiles.{name}.eval_batch_size")
        _require_int_ge(prof.grad_accum, 1, f"hardware_profiles.{name}.grad_accum")
        _require_bool(prof.grad_checkpointing, f"hardware_profiles.{name}.grad_checkpointing")
        _require_int_ge(prof.num_workers, 0, f"hardware_profiles.{name}.num_workers")
        _require_bool(prof.pin_memory, f"hardware_profiles.{name}.pin_memory")
        _require_int_ge(prof.max_surface_len, 16, f"hardware_profiles.{name}.max_surface_len")
        _require_int_ge(prof.r_max_train, 1, f"hardware_profiles.{name}.r_max_train")
        _require_int_ge(prof.r_max_eval, prof.r_max_train, f"hardware_profiles.{name}.r_max_eval")
        if prof.recommended_preset not in cfg.presets:
            raise ValueError(f"Profile '{name}': unknown recommended_preset {prof.recommended_preset!r}")

    st = cfg.structure
    _require_int_ge(st.max_entity_slots, 1, "structure.max_entity_slots")
    _require_int_ge(st.max_oov_bytes, 1, "structure.max_oov_bytes")
    _require_int_ge(st.max_frame_depth, 1, "structure.max_frame_depth")

    for name, preset in cfg.presets.items():
        _require_int_ge(preset.d_model, 16, f"presets.{name}.d_model")
        _require_int_ge(preset.n_heads, 1, f"presets.{name}.n_heads")
        _require_int_ge(preset.d_head, 1, f"presets.{name}.d_head")
        _require_int_ge(preset.d_ff, 16, f"presets.{name}.d_ff")
        if preset.n_heads * preset.d_head != preset.d_model:
            raise ValueError(f"Preset '{name}': n_heads * d_head != d_model")
        if preset.d_model % 16 != 0 or preset.d_ff % 16 != 0:
            raise ValueError(f"Preset '{name}': d_model and d_ff must be multiples of 16")
        if preset.d_head not in VALID_SDPA_HEAD_DIMS:
            raise ValueError(f"Preset '{name}': d_head={preset.d_head} must be in {sorted(VALID_SDPA_HEAD_DIMS)}")
        if preset.d_ff <= preset.d_model:
            raise ValueError(f"Preset '{name}': d_ff must exceed d_model")
        _require_int_ge(preset.encoder_layers, 1, f"presets.{name}.encoder_layers")
        _require_int_ge(preset.reason_sublayers, 1, f"presets.{name}.reason_sublayers")
        _require_int_ge(preset.oov_byte_dim, 1, f"presets.{name}.oov_byte_dim")
        _require_int_ge(preset.concept_vec_dim, 1, f"presets.{name}.concept_vec_dim")
        s_drop = _require_finite(preset.surface_dropout, f"presets.{name}.surface_dropout")
        r_drop = _require_finite(preset.reasoning_dropout, f"presets.{name}.reasoning_dropout")
        if not (0.0 <= s_drop < 0.5 and 0.0 <= r_drop < 0.5):
            raise ValueError(f"Preset '{name}': dropouts must be in [0.0, 0.5)")

    for vname, var in cfg.variants.items():
        if not isinstance(var.description, str) or not var.description.strip():
            raise ValueError(f"variants.{vname}.description must be non-empty")
        for bname in ("use_delta_state", "use_adaptive_recurrence", "use_verifier_head"):
            _require_bool(getattr(var, bname), f"variants.{vname}.{bname}")

    mem = cfg.memory
    _require_int_ge(mem.local_window_turns, 1, "memory.local_window_turns")
    if _require_finite(mem.delta_rule_eps, "memory.delta_rule_eps") <= 0.0:
        raise ValueError("memory.delta_rule_eps must be > 0")
    _require_finite(mem.delta_alpha_init_bias, "memory.delta_alpha_init_bias")
    _require_finite(mem.delta_beta_init_bias, "memory.delta_beta_init_bias")
    beta_scale = _require_finite(mem.delta_beta_scale, "memory.delta_beta_scale")
    if not (0.0 < beta_scale <= 2.0):
        raise ValueError(
            f"memory.delta_beta_scale must be in (0.0, 2.0] for spectral contraction, got {mem.delta_beta_scale}"
        )
    if not (0.0 <= _require_finite(mem.surprise_momentum, "memory.surprise_momentum") < 1.0):
        raise ValueError("memory.surprise_momentum must be in [0.0, 1.0)")
    if _require_finite(mem.replay_priority_alpha, "memory.replay_priority_alpha") < 0.0:
        raise ValueError("memory.replay_priority_alpha must be >= 0")
    if _require_finite(mem.correction_priority_boost, "memory.correction_priority_boost") <= 0.0:
        raise ValueError("memory.correction_priority_boost must be > 0")
    if not (0.0 <= _require_finite(mem.regression_max_drop, "memory.regression_max_drop") <= 1.0):
        raise ValueError("memory.regression_max_drop must be in [0.0, 1.0]")
    _require_int_ge(mem.formula_induction_min_count, 1, "memory.formula_induction_min_count")
    if not (
        0.0
        < _require_finite(mem.formula_auto_verify_accuracy, "memory.formula_auto_verify_accuracy")
        <= 1.0
    ):
        raise ValueError("memory.formula_auto_verify_accuracy must be in (0.0, 1.0]")
    _require_int_ge(mem.formula_auto_verify_samples, 1, "memory.formula_auto_verify_samples")

    ret = mem.retrieval
    _require_bool(ret.use_vector_search, "memory.retrieval.use_vector_search")
    _require_bool(ret.use_ppr, "memory.retrieval.use_ppr")
    vec_w = _require_finite(ret.vector_weight, "memory.retrieval.vector_weight")
    ppr_w = _require_finite(ret.ppr_weight, "memory.retrieval.ppr_weight")
    if vec_w < 0.0 or ppr_w < 0.0:
        raise ValueError("memory.retrieval: vector_weight and ppr_weight must be non-negative")
    if (ret.use_vector_search or ret.use_ppr) and not math.isclose(
        vec_w + ppr_w, 1.0, rel_tol=1e-6
    ):
        raise ValueError(
            f"memory.retrieval: vector_weight + ppr_weight must sum to 1.0, got {vec_w + ppr_w}"
        )
    if ret.embed_storage_dtype not in VALID_CONCRETE_DTYPES:
        raise ValueError(f"Invalid memory.retrieval.embed_storage_dtype: {ret.embed_storage_dtype!r}")
    _require_int_ge(ret.ann_switch_threshold, 1000, "memory.retrieval.ann_switch_threshold")
    if not (0.0 < _require_finite(ret.ppr_damping, "memory.retrieval.ppr_damping") < 1.0):
        raise ValueError("memory.retrieval: require 0 < ppr_damping < 1")
    _require_int_ge(ret.ppr_iters, 1, "memory.retrieval.ppr_iters")
    _require_int_ge(ret.initial_topk, 1, "memory.retrieval.initial_topk")
    _require_int_ge(ret.max_total_facts, ret.initial_topk, "memory.retrieval.max_total_facts")
    _require_int_ge(ret.active_max_hops, 0, "memory.retrieval.active_max_hops")
    _require_int_ge(ret.active_step_k, 1, "memory.retrieval.active_step_k")
    if not (
        0.0
        < _require_finite(ret.active_gate_threshold, "memory.retrieval.active_gate_threshold")
        < 1.0
    ):
        raise ValueError("memory.retrieval.active_gate_threshold must be in (0.0, 1.0)")
    if (
        _require_finite(mem.der_pp.logit_mse_weight, "memory.der_pp.logit_mse_weight") < 0.0
        or _require_finite(mem.der_pp.label_ce_weight, "memory.der_pp.label_ce_weight") < 0.0
    ):
        raise ValueError("memory.der_pp weights must be non-negative")

    mix = mem.replay_mix
    mix_vals = (
        _require_finite(mix.new_and_corrections, "memory.replay_mix.new_and_corrections"),
        _require_finite(mix.mini_world_current, "memory.replay_mix.mini_world_current"),
        _require_finite(mix.older_levels_review, "memory.replay_mix.older_levels_review"),
    )
    if any(v < 0 for v in mix_vals) or not math.isclose(sum(mix_vals), 1.0, rel_tol=1e-6):
        raise ValueError(f"memory.replay_mix must be non-negative and sum to 1.0, got {mix_vals}")

    if cfg.positional.surface_encoder not in VALID_POSITIONAL_MODES:
        raise ValueError(f"Invalid positional.surface_encoder: {cfg.positional.surface_encoder!r}")
    if _require_finite(cfg.positional.surface_rope_base, "positional.surface_rope_base") <= 0.0:
        raise ValueError("positional.surface_rope_base must be > 0")
    if cfg.positional.reasoning_core not in VALID_POSITIONAL_MODES:
        raise ValueError(f"Invalid positional.reasoning_core: {cfg.positional.reasoning_core!r}")

    reas = cfg.reasoning
    for bname in ("dual_state_zy", "input_injection", "use_step_embeddings", "qk_norm"):
        _require_bool(getattr(reas, bname), f"reasoning.{bname}")
    _require_int_ge(reas.slot_attention_iters, 1, "reasoning.slot_attention_iters")
    _require_int_ge(reas.tbptt_steps, 1, "reasoning.tbptt_steps")
    _require_bool(reas.depth_sampling.enabled, "reasoning.depth_sampling.enabled")
    if _require_finite(reas.depth_sampling.sigma, "reasoning.depth_sampling.sigma") <= 0.0:
        raise ValueError("reasoning.depth_sampling.sigma must be > 0")
    if reas.norm_type not in VALID_NORM_TYPES:
        raise ValueError(f"Invalid reasoning.norm_type: {reas.norm_type!r}")
    if _require_finite(reas.norm_eps, "reasoning.norm_eps") <= 0.0:
        raise ValueError("reasoning.norm_eps must be > 0")

    halt = reas.halting
    if halt.mode not in VALID_HALTING_MODES:
        raise ValueError(f"Invalid reasoning.halting.mode: {halt.mode!r}")
    if _require_finite(halt.state_delta_tol, "reasoning.halting.state_delta_tol") <= 0.0:
        raise ValueError("reasoning.halting.state_delta_tol must be > 0")
    _require_int_ge(halt.stability_steps, 1, "reasoning.halting.stability_steps")
    _require_int_ge(halt.warmup_fixed_steps, 0, "reasoning.halting.warmup_fixed_steps")
    if not (
        0.0
        < _require_finite(halt.ponder_lambda_prior, "reasoning.halting.ponder_lambda_prior")
        < 1.0
    ):
        raise ValueError("reasoning.halting.ponder_lambda_prior must be in (0.0, 1.0)")
    if not (
        0.0
        < _require_finite(halt.ponder_halt_threshold, "reasoning.halting.ponder_halt_threshold")
        <= 1.0
    ):
        raise ValueError("reasoning.halting.ponder_halt_threshold must be in (0.0, 1.0]")

    vt = reas.verifier_thresholds
    for tname in ("p_known_min", "p_consistent_min", "p_grounded_min"):
        tval = _require_finite(getattr(vt, tname), f"reasoning.verifier_thresholds.{tname}")
        if not (0.0 <= tval <= 1.0):
            raise ValueError(f"reasoning.verifier_thresholds.{tname} must be in [0.0, 1.0]")

    tr = cfg.training
    if tr.optimizer not in VALID_OPTIMIZERS:
        raise ValueError(f"Invalid training.optimizer: {tr.optimizer!r}")
    for bname in ("fused_optimizer", "grad_set_to_none", "exclude_norm_and_bias_wd"):
        _require_bool(getattr(tr, bname), f"training.{bname}")
    if tr.lr_schedule not in VALID_LR_SCHEDULES:
        raise ValueError(f"Invalid training.lr_schedule: {tr.lr_schedule!r}")
    if len(tr.betas) != 2 or not all(
        0.0 < _require_finite(b, f"training.betas[{i}]") < 1.0 for i, b in enumerate(tr.betas)
    ):
        raise ValueError(f"training.betas must be a pair in (0, 1), got {tr.betas}")
    lr_val = _require_finite(tr.lr, "training.lr")
    min_lr_val = _require_finite(tr.min_lr, "training.min_lr")
    if lr_val <= 0 or min_lr_val < 0 or min_lr_val > lr_val:
        raise ValueError("Require 0 <= training.min_lr <= training.lr and lr > 0")
    for mname in ("surface_and_embed", "recurrent_core", "halting_and_verifier"):
        if _require_finite(getattr(tr.lr_multipliers, mname), f"training.lr_multipliers.{mname}") <= 0.0:
            raise ValueError(f"training.lr_multipliers.{mname} must be > 0")
    if _require_finite(tr.weight_decay, "training.weight_decay") < 0.0:
        raise ValueError("training.weight_decay must be >= 0")
    if _require_finite(tr.eps, "training.eps") <= 0.0:
        raise ValueError("training.eps must be > 0")
    if _require_finite(tr.grad_clip_norm, "training.grad_clip_norm") < 0.0:
        raise ValueError("training.grad_clip_norm must be >= 0")
    _require_int_ge(tr.warmup_steps, 0, "training.warmup_steps")
    if not (0.0 <= _require_finite(tr.decay_ratio, "training.decay_ratio") < 1.0):
        raise ValueError("training.decay_ratio must be in [0.0, 1.0)")
    if not (0.0 <= _require_finite(tr.label_smoothing, "training.label_smoothing") < 1.0):
        raise ValueError("training.label_smoothing must be in [0.0, 1.0)")
    _require_int_ge(tr.eval_every_steps, 1, "training.eval_every_steps")
    for bname in ("enabled", "warmup", "eval_use_ema"):
        _require_bool(getattr(tr.ema, bname), f"training.ema.{bname}")
    if not (0.0 < _require_finite(tr.ema.decay, "training.ema.decay") < 1.0):
        raise ValueError("training.ema.decay must be in (0.0, 1.0)")
    pl = tr.plasticity
    if not (
        0.0
        <= _require_finite(pl.continual_backprop_rate, "training.plasticity.continual_backprop_rate")
        < 0.1
    ):
        raise ValueError("training.plasticity: continual_backprop_rate must be in [0.0, 0.1)")
    _require_int_ge(pl.maturity_steps, 1, "training.plasticity.maturity_steps")
    if not (
        0.0
        < _require_finite(pl.shrink_perturb_lambda, "training.plasticity.shrink_perturb_lambda")
        <= 1.0
    ) or _require_finite(pl.shrink_perturb_noise, "training.plasticity.shrink_perturb_noise") < 0.0:
        raise ValueError("training.plasticity: invalid shrink_perturb parameters")
    if tr.rlvr_algorithm not in VALID_RLVR_ALGORITHMS:
        raise ValueError(f"Invalid training.rlvr_algorithm: {tr.rlvr_algorithm!r}")
    _require_int_ge(tr.rlvr_group_size, 2, "training.rlvr_group_size")
    if tr.preference_algorithm not in VALID_PREFERENCE_ALGORITHMS:
        raise ValueError(f"Invalid training.preference_algorithm: {tr.preference_algorithm!r}")
    if (
        _require_finite(tr.simpo_beta, "training.simpo_beta") <= 0.0
        or _require_finite(tr.simpo_margin, "training.simpo_margin") < 0.0
    ):
        raise ValueError("training: require simpo_beta > 0 and simpo_margin >= 0")
    if not (0.0 < _require_finite(tr.conformal_alpha, "training.conformal_alpha") < 0.5):
        raise ValueError("training.conformal_alpha must be in (0.0, 0.5)")

    for sname, sched in cfg.sleep_schedules.items():
        _require_int_ge(sched.steps, 1, f"sleep_schedules.{sname}.steps")
        if _require_finite(sched.lr_scale, f"sleep_schedules.{sname}.lr_scale") <= 0.0:
            raise ValueError(f"sleep_schedules.{sname}.lr_scale must be > 0")
        if sched.lr_schedule not in VALID_LR_SCHEDULES:
            raise ValueError(f"sleep_schedules.{sname}: invalid lr_schedule {sched.lr_schedule!r}")
        for bname in ("apply_shrink_perturb", "run_formula_induction", "run_regression_gate"):
            _require_bool(getattr(sched, bname), f"sleep_schedules.{sname}.{bname}")

    for stage_name, weights in cfg.loss_stages.items():
        for wfield in dataclasses.fields(LossWeights):
            wval = _require_finite(
                getattr(weights, wfield.name), f"loss_stages.{stage_name}.{wfield.name}"
            )
            if wval < 0.0:
                raise ValueError(
                    f"loss_stages.{stage_name}.{wfield.name} must be >= 0.0, got {wval!r}"
                )

    rew = cfg.rewards
    if _require_finite(rew.correct_answer, "rewards.correct_answer") < 0.0:
        raise ValueError("rewards.correct_answer must be >= 0.0")
    if _require_finite(rew.wrong_or_contradiction, "rewards.wrong_or_contradiction") > 0.0:
        raise ValueError("rewards.wrong_or_contradiction must be <= 0.0")
    _require_finite(rew.calibrated_abstain_unknown, "rewards.calibrated_abstain_unknown")
    _require_finite(rew.unnecessary_abstain_known, "rewards.unnecessary_abstain_known")
    if _require_finite(rew.extra_step_penalty, "rewards.extra_step_penalty") > 0.0:
        raise ValueError("rewards.extra_step_penalty must be <= 0.0")

    for gfield in dataclasses.fields(CurriculumGates):
        gval = _require_finite(getattr(cfg.curriculum_gates, gfield.name), f"curriculum_gates.{gfield.name}")
        if not (0.0 <= gval <= 1.0):
            raise ValueError(
                f"curriculum_gates.{gfield.name} must be in [0.0, 1.0], got {gval!r}"
            )

    diag = cfg.diagnostics
    _require_int_ge(diag.log_every_steps, 1, "diagnostics.log_every_steps")
    _require_int_ge(diag.profile_vram_every_steps, 1, "diagnostics.profile_vram_every_steps")
    for bname in (
        "log_grad_norm",
        "log_update_ratio",
        "log_delta_state_norm",
        "log_step_histogram",
        "abort_on_non_finite",
    ):
        _require_bool(getattr(diag, bname), f"diagnostics.{bname}")

    ckpt = cfg.checkpoint
    _require_int_ge(ckpt.save_every_steps, 1, "checkpoint.save_every_steps")
    _require_int_ge(ckpt.keep_last, 1, "checkpoint.keep_last")
    for bname in (
        "save_optimizer",
        "save_rng_state",
        "save_resolved_config",
        "save_git_rev",
        "atomic_write",
    ):
        _require_bool(getattr(ckpt, bname), f"checkpoint.{bname}")


def load_model_config(
    repo_root: pathlib.Path | None = None,
    config_file: pathlib.Path | None = None,
    local_override: pathlib.Path | None = None,
    use_local_override: bool = True,
) -> ModelConfig:
    root = (repo_root or find_repo_root()).resolve()
    base_file = config_file or (root / "configs" / "model.yaml")
    raw = _load_yaml_mapping(base_file)

    override_used: str | None = None
    override_file = local_override or (base_file.parent / "model.local.yaml")
    if use_local_override and override_file.is_file():
        raw = deep_merge(raw, _load_yaml_mapping(override_file))
        override_used = str(override_file.resolve())

    top_keys = {
        "model_name",
        "config_version",
        "active",
        "runtime",
        "hardware_profiles",
        "structure",
        "memory",
        "positional",
        "reasoning",
        "presets",
        "variants",
        "training",
        "sleep_schedules",
        "loss_stages",
        "rewards",
        "curriculum_gates",
        "diagnostics",
        "checkpoint",
    }
    _strict_keys(raw, allowed=top_keys, required=top_keys, section="model")

    mem_raw = dict(raw["memory"])
    for sub_key in ("retrieval", "der_pp", "replay_mix"):
        if not isinstance(mem_raw.get(sub_key), Mapping):
            raise ValueError(f"'memory.{sub_key}' must be a mapping")
    mem_raw["retrieval"] = _build_dataclass(RetrievalConfig, mem_raw["retrieval"], "memory.retrieval")
    mem_raw["der_pp"] = _build_dataclass(DerPpConfig, mem_raw["der_pp"], "memory.der_pp")
    mem_raw["replay_mix"] = _build_dataclass(ReplayMixConfig, mem_raw["replay_mix"], "memory.replay_mix")

    reas_raw = dict(raw["reasoning"])
    for sub_key in ("depth_sampling", "halting", "verifier_thresholds"):
        if not isinstance(reas_raw.get(sub_key), Mapping):
            raise ValueError(f"'reasoning.{sub_key}' must be a mapping")
    reas_raw["depth_sampling"] = _build_dataclass(
        DepthSamplingConfig, reas_raw["depth_sampling"], "reasoning.depth_sampling"
    )
    reas_raw["halting"] = _build_dataclass(HaltingConfig, reas_raw["halting"], "reasoning.halting")
    reas_raw["verifier_thresholds"] = _build_dataclass(
        VerifierThresholds, reas_raw["verifier_thresholds"], "reasoning.verifier_thresholds"
    )

    tr_raw = dict(raw["training"])
    for sub_key in ("lr_multipliers", "ema", "plasticity"):
        if not isinstance(tr_raw.get(sub_key), Mapping):
            raise ValueError(f"'training.{sub_key}' must be a mapping")
    tr_raw["lr_multipliers"] = _build_dataclass(
        LrMultipliers, tr_raw["lr_multipliers"], "training.lr_multipliers"
    )
    tr_raw["ema"] = _build_dataclass(EmaConfig, tr_raw["ema"], "training.ema")
    tr_raw["plasticity"] = _build_dataclass(PlasticityConfig, tr_raw["plasticity"], "training.plasticity")
    betas_raw = tr_raw.get("betas")
    if not isinstance(betas_raw, (list, tuple)):
        raise ValueError("'training.betas' must be a 2-element sequence")
    if not all(is_strict_number(x) and math.isfinite(float(x)) for x in betas_raw):
        raise ValueError(f"'training.betas' elements must be finite numbers, got {betas_raw!r}")
    tr_raw["betas"] = tuple(float(x) for x in betas_raw)

    if not isinstance(raw["model_name"], str):
        raise ValueError(f"'model_name' must be str, got {type(raw['model_name']).__name__}")
    if not is_strict_int(raw["config_version"]):
        raise ValueError(
            f"'config_version' must be int, got {type(raw['config_version']).__name__}"
        )

    cfg = ModelConfig(
        model_name=raw["model_name"],
        config_version=raw["config_version"],
        active=_build_dataclass(ActiveSelection, raw["active"], "active"),
        runtime=_build_dataclass(RuntimeConfig, raw["runtime"], "runtime"),
        hardware_profiles={
            k: _build_dataclass(HardwareProfile, v, f"hardware_profiles.{k}")
            for k, v in raw["hardware_profiles"].items()
        },
        structure=_build_dataclass(StructureConfig, raw["structure"], "structure"),
        memory=_build_dataclass(MemoryConfig, mem_raw, "memory"),
        positional=_build_dataclass(PositionalConfig, raw["positional"], "positional"),
        reasoning=_build_dataclass(ReasoningConfig, reas_raw, "reasoning"),
        presets={k: _build_dataclass(ModelPreset, v, f"presets.{k}") for k, v in raw["presets"].items()},
        variants={k: _build_dataclass(AblationVariant, v, f"variants.{k}") for k, v in raw["variants"].items()},
        training=_build_dataclass(TrainingConfig, tr_raw, "training"),
        sleep_schedules={
            k: _build_dataclass(SleepSchedule, v, f"sleep_schedules.{k}")
            for k, v in raw["sleep_schedules"].items()
        },
        loss_stages={
            k: _build_dataclass(LossWeights, v, f"loss_stages.{k}")
            for k, v in raw["loss_stages"].items()
        },
        rewards=_build_dataclass(RewardsConfig, raw["rewards"], "rewards"),
        curriculum_gates=_build_dataclass(CurriculumGates, raw["curriculum_gates"], "curriculum_gates"),
        diagnostics=_build_dataclass(DiagnosticsConfig, raw["diagnostics"], "diagnostics"),
        checkpoint=_build_dataclass(CheckpointConfig, raw["checkpoint"], "checkpoint"),
        local_override_used=override_used,
    )
    validate_model_config(cfg)
    return cfg


@functools.lru_cache(maxsize=1)
def get_default_model_config() -> ModelConfig:
    """Return the process-wide cached default :class:`ModelConfig` loaded from ``configs/``."""
    return load_model_config()


def clear_default_model_config_cache() -> None:
    """Invalidate the cached default :class:`ModelConfig` (e.g. after config edits in tests)."""
    get_default_model_config.cache_clear()


def auto_select_hardware_profile(
    profiles: Mapping[str, HardwareProfile],
    cuda_available: bool,
    total_vram_gb: float | None = None,
) -> str:
    """Select the highest-tier profile whose min_vram_gb fits the detected GPU."""
    cpu_profiles = [name for name, p in profiles.items() if p.device == "cpu"]
    if not cuda_available or total_vram_gb is None or total_vram_gb <= 0:
        if not cpu_profiles:
            raise ValueError("No CPU hardware profile available for fallback")
        return cpu_profiles[0]

    cuda_profiles = sorted(
        ((name, p) for name, p in profiles.items() if p.device == "cuda"),
        key=lambda item: item[1].min_vram_gb,
    )
    if not cuda_profiles:
        return cpu_profiles[0]

    eligible = [item for item in cuda_profiles if item[1].min_vram_gb <= total_vram_gb]
    if eligible:
        return eligible[-1][0]
    return cuda_profiles[0][0]


def resolve_runtime_dtype(
    requested: str,
    cuda_available: bool,
    bf16_supported: bool,
) -> str:
    req = requested.lower()
    if req not in VALID_DTYPES:
        raise ValueError(f"Unsupported dtype {requested!r}; expected one of {sorted(VALID_DTYPES)}")
    if not cuda_available:
        return "float32"
    if req == "auto":
        return "bfloat16" if bf16_supported else "float16"
    if req == "bfloat16" and not bf16_supported:
        return "float16"
    return req


def resolve_effective_config(
    cfg: ModelConfig,
    *,
    cuda_available: bool,
    total_vram_gb: float | None = None,
    bf16_supported: bool = False,
    profile_override: str | None = None,
    preset_override: str | None = None,
    variant_override: str | None = None,
    sleep_schedule_override: str | None = None,
    loss_stage_override: str | None = None,
    compute_dtype_override: str | None = None,
) -> EffectiveConfig:
    """Resolve active selections & hardware capabilities into a single unambiguous run config."""
    profile_name = profile_override or cfg.active.hardware_profile
    if profile_name == "auto":
        profile_name = auto_select_hardware_profile(cfg.hardware_profiles, cuda_available, total_vram_gb)
    if profile_name not in cfg.hardware_profiles:
        raise ValueError(f"Unknown hardware profile: {profile_name!r}")
    hw = cfg.hardware_profiles[profile_name]

    use_cuda = hw.device == "cuda" and cuda_available
    device_type = "cuda" if use_cuda else "cpu"
    device = f"cuda:{cfg.runtime.device_index}" if use_cuda else "cpu"

    requested_compute = compute_dtype_override or cfg.runtime.compute_dtype
    compute_dtype = resolve_runtime_dtype(requested_compute, use_cuda, bf16_supported)
    param_dtype = "float32" if not use_cuda else cfg.runtime.param_dtype
    state_dtype = "float32" if not use_cuda else cfg.runtime.state_dtype
    state_snapshot_dtype = (
        "bfloat16"
        if (cfg.runtime.state_snapshot_dtype == "bfloat16" and (not use_cuda or bf16_supported))
        else ("float16" if cfg.runtime.state_snapshot_dtype == "bfloat16" else cfg.runtime.state_snapshot_dtype)
    )

    preset_name = preset_override or cfg.active.preset
    if preset_name not in cfg.presets:
        raise ValueError(f"Unknown preset: {preset_name!r}")
    variant_name = variant_override or cfg.active.variant
    if variant_name not in cfg.variants:
        raise ValueError(f"Unknown variant: {variant_name!r}")
    sleep_name = sleep_schedule_override or cfg.active.sleep_schedule
    if sleep_name not in cfg.sleep_schedules:
        raise ValueError(f"Unknown sleep schedule: {sleep_name!r}")
    stage_name = loss_stage_override or cfg.active.loss_stage
    if stage_name not in cfg.loss_stages:
        raise ValueError(f"Unknown loss stage: {stage_name!r}")

    return EffectiveConfig(
        model_name=cfg.model_name,
        config_version=cfg.config_version,
        profile_name=profile_name,
        preset_name=preset_name,
        variant_name=variant_name,
        sleep_schedule_name=sleep_name,
        loss_stage_name=stage_name,
        device=device,
        device_type=device_type,
        param_dtype=param_dtype,
        compute_dtype=compute_dtype,
        state_dtype=state_dtype,
        state_snapshot_dtype=state_snapshot_dtype,
        use_autocast=(use_cuda and compute_dtype != param_dtype),
        use_fused_optimizer=(use_cuda and cfg.training.fused_optimizer),
        effective_batch_size=hw.batch_size * hw.grad_accum,
        runtime=cfg.runtime,
        hardware=hw,
        preset=cfg.presets[preset_name],
        variant=cfg.variants[variant_name],
        structure=cfg.structure,
        memory=cfg.memory,
        positional=cfg.positional,
        reasoning=cfg.reasoning,
        training=cfg.training,
        sleep_schedule=cfg.sleep_schedules[sleep_name],
        loss_weights=cfg.loss_stages[stage_name],
        rewards=cfg.rewards,
        curriculum_gates=cfg.curriculum_gates,
        diagnostics=cfg.diagnostics,
        checkpoint=cfg.checkpoint,
        local_override_used=cfg.local_override_used,
    )
