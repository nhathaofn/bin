"""Typed configuration loader, strict schema validation & effective config resolver for bin."""

from __future__ import annotations

import copy
import dataclasses
import math
import pathlib
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Any

import yaml

VALID_DTYPES = frozenset({"auto", "float32", "bfloat16", "float16"})
VALID_CONCRETE_DTYPES = frozenset({"float32", "bfloat16", "float16"})
VALID_MATMUL_PRECISIONS = frozenset({"highest", "high", "medium"})
VALID_POSITIONAL_MODES = frozenset({"rope", "none"})
VALID_HALTING_MODES = frozenset({"convergence", "ponder_kl"})
VALID_LR_SCHEDULES = frozenset({"wsd", "constant", "cosine"})
VALID_RLVR_ALGORITHMS = frozenset({"dr_grpo", "grpo"})
VALID_PREFERENCE_ALGORITHMS = frozenset({"simpo", "dpo"})
VALID_SDPA_HEAD_DIMS = frozenset({32, 64, 128})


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


def _build_dataclass[T](cls: type[T], data: Mapping[str, Any], section: str) -> T:
    fields = dataclasses.fields(cls)  # type: ignore[arg-type]
    allowed = {f.name for f in fields}
    required = {
        f.name
        for f in fields
        if f.default is dataclasses.MISSING and f.default_factory is dataclasses.MISSING
    }
    _strict_keys(data, allowed, required, section)
    return cls(**dict(data))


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


def validate_model_config(cfg: ModelConfig) -> None:
    if not cfg.model_name.strip():
        raise ValueError("'model_name' must be non-empty")
    if cfg.config_version < 1:
        raise ValueError("'config_version' must be >= 1")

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
    if rt.device_index < 0:
        raise ValueError("runtime.device_index must be >= 0")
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
        if prof.device not in {"cpu", "cuda"}:
            raise ValueError(f"Profile '{name}': device must be 'cpu' or 'cuda'")
        if prof.min_vram_gb < 0 or prof.target_vram_gb < 0:
            raise ValueError(f"Profile '{name}': VRAM bounds must be >= 0")
        if prof.batch_size < 1 or prof.eval_batch_size < 1 or prof.grad_accum < 1:
            raise ValueError(f"Profile '{name}': batch sizes and grad_accum must be >= 1")
        if prof.num_workers < 0:
            raise ValueError(f"Profile '{name}': num_workers must be >= 0")
        if prof.max_surface_len < 16:
            raise ValueError(f"Profile '{name}': max_surface_len must be >= 16")
        if prof.r_max_train < 1 or prof.r_max_eval < prof.r_max_train:
            raise ValueError(f"Profile '{name}': require 1 <= r_max_train <= r_max_eval")
        if prof.recommended_preset not in cfg.presets:
            raise ValueError(f"Profile '{name}': unknown recommended_preset {prof.recommended_preset!r}")

    for name, preset in cfg.presets.items():
        if preset.n_heads * preset.d_head != preset.d_model:
            raise ValueError(f"Preset '{name}': n_heads * d_head != d_model")
        if preset.d_model % 16 != 0 or preset.d_ff % 16 != 0:
            raise ValueError(f"Preset '{name}': d_model and d_ff must be multiples of 16")
        if preset.d_head not in VALID_SDPA_HEAD_DIMS:
            raise ValueError(f"Preset '{name}': d_head={preset.d_head} must be in {sorted(VALID_SDPA_HEAD_DIMS)}")
        if preset.d_ff <= preset.d_model:
            raise ValueError(f"Preset '{name}': d_ff must exceed d_model")
        if preset.concept_vec_dim <= 0 or preset.oov_byte_dim <= 0:
            raise ValueError(f"Preset '{name}': concept_vec_dim and oov_byte_dim must be > 0")
        if not (0.0 <= preset.surface_dropout < 0.5 and 0.0 <= preset.reasoning_dropout < 0.5):
            raise ValueError(f"Preset '{name}': dropouts must be in [0.0, 0.5)")

    mem = cfg.memory
    if not (0.0 < mem.delta_beta_scale <= 2.0):
        raise ValueError(
            f"memory.delta_beta_scale must be in (0.0, 2.0] for spectral contraction, got {mem.delta_beta_scale}"
        )
    if not (0.0 <= mem.surprise_momentum < 1.0):
        raise ValueError("memory.surprise_momentum must be in [0.0, 1.0)")
    ret = mem.retrieval
    if ret.vector_weight < 0.0 or ret.ppr_weight < 0.0:
        raise ValueError("memory.retrieval: vector_weight and ppr_weight must be non-negative")
    if (ret.use_vector_search or ret.use_ppr) and not math.isclose(
        ret.vector_weight + ret.ppr_weight, 1.0, rel_tol=1e-6
    ):
        raise ValueError(
            f"memory.retrieval: vector_weight + ppr_weight must sum to 1.0, got {ret.vector_weight + ret.ppr_weight}"
        )
    if ret.embed_storage_dtype not in VALID_CONCRETE_DTYPES:
        raise ValueError(f"Invalid memory.retrieval.embed_storage_dtype: {ret.embed_storage_dtype!r}")
    if ret.ann_switch_threshold < 1000:
        raise ValueError("memory.retrieval.ann_switch_threshold must be >= 1000")
    if not (0.0 < ret.ppr_damping < 1.0) or ret.ppr_iters < 1:
        raise ValueError("memory.retrieval: require 0 < ppr_damping < 1 and ppr_iters >= 1")
    if ret.initial_topk < 1 or ret.max_total_facts < ret.initial_topk:
        raise ValueError("memory.retrieval: require 1 <= initial_topk <= max_total_facts")
    if ret.active_max_hops < 0 or ret.active_step_k < 1:
        raise ValueError("memory.retrieval: require active_max_hops >= 0 and active_step_k >= 1")
    if not (0.0 < ret.active_gate_threshold < 1.0):
        raise ValueError("memory.retrieval.active_gate_threshold must be in (0.0, 1.0)")
    if mem.der_pp.logit_mse_weight < 0.0 or mem.der_pp.label_ce_weight < 0.0:
        raise ValueError("memory.der_pp weights must be non-negative")

    mix = mem.replay_mix
    mix_vals = (mix.new_and_corrections, mix.mini_world_current, mix.older_levels_review)
    if any(v < 0 for v in mix_vals) or not math.isclose(sum(mix_vals), 1.0, rel_tol=1e-6):
        raise ValueError(f"memory.replay_mix must be non-negative and sum to 1.0, got {mix_vals}")

    if cfg.positional.surface_encoder not in VALID_POSITIONAL_MODES:
        raise ValueError(f"Invalid positional.surface_encoder: {cfg.positional.surface_encoder!r}")
    if cfg.positional.reasoning_core not in VALID_POSITIONAL_MODES:
        raise ValueError(f"Invalid positional.reasoning_core: {cfg.positional.reasoning_core!r}")

    if cfg.reasoning.slot_attention_iters < 1 or cfg.reasoning.tbptt_steps < 1:
        raise ValueError("reasoning.slot_attention_iters and tbptt_steps must be >= 1")
    if cfg.reasoning.depth_sampling.sigma <= 0.0:
        raise ValueError("reasoning.depth_sampling.sigma must be > 0")
    if cfg.reasoning.halting.mode not in VALID_HALTING_MODES:
        raise ValueError(f"Invalid reasoning.halting.mode: {cfg.reasoning.halting.mode!r}")

    tr = cfg.training
    if tr.lr_schedule not in VALID_LR_SCHEDULES:
        raise ValueError(f"Invalid training.lr_schedule: {tr.lr_schedule!r}")
    if len(tr.betas) != 2 or not all(0.0 < b < 1.0 for b in tr.betas):
        raise ValueError(f"training.betas must be a pair in (0, 1), got {tr.betas}")
    if tr.lr <= 0 or tr.min_lr < 0 or tr.min_lr > tr.lr:
        raise ValueError("Require 0 <= training.min_lr <= training.lr and lr > 0")
    if not (0.0 <= tr.decay_ratio < 1.0):
        raise ValueError("training.decay_ratio must be in [0.0, 1.0)")
    if not (0.0 < tr.ema.decay < 1.0):
        raise ValueError("training.ema.decay must be in (0.0, 1.0)")
    pl = tr.plasticity
    if not (0.0 <= pl.continual_backprop_rate < 0.1) or pl.maturity_steps < 1:
        raise ValueError("training.plasticity: require 0 <= continual_backprop_rate < 0.1 and maturity_steps >= 1")
    if not (0.0 < pl.shrink_perturb_lambda <= 1.0) or pl.shrink_perturb_noise < 0.0:
        raise ValueError("training.plasticity: invalid shrink_perturb parameters")
    if tr.rlvr_algorithm not in VALID_RLVR_ALGORITHMS:
        raise ValueError(f"Invalid training.rlvr_algorithm: {tr.rlvr_algorithm!r}")
    if tr.rlvr_group_size < 2:
        raise ValueError("training.rlvr_group_size must be >= 2")
    if tr.preference_algorithm not in VALID_PREFERENCE_ALGORITHMS:
        raise ValueError(f"Invalid training.preference_algorithm: {tr.preference_algorithm!r}")
    if tr.simpo_beta <= 0.0 or tr.simpo_margin < 0.0:
        raise ValueError("training: require simpo_beta > 0 and simpo_margin >= 0")
    if not (0.0 < tr.conformal_alpha < 0.5):
        raise ValueError("training.conformal_alpha must be in (0.0, 0.5)")

    for sname, sched in cfg.sleep_schedules.items():
        if sched.steps < 1 or sched.lr_scale <= 0:
            raise ValueError(f"sleep_schedules.{sname}: steps >= 1 and lr_scale > 0 required")
        if sched.lr_schedule not in VALID_LR_SCHEDULES:
            raise ValueError(f"sleep_schedules.{sname}: invalid lr_schedule {sched.lr_schedule!r}")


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
    tr_raw["betas"] = tuple(float(x) for x in betas_raw)

    cfg = ModelConfig(
        model_name=str(raw["model_name"]),
        config_version=int(raw["config_version"]),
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
