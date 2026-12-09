"""Reusable numerical primitives, init-role tags, and config resolution for `src/core/`.

Follows `docs/AI_RESEARCH_FOUNDATIONS.md` §4.3(2) & §4.5:
- `RMSNorm` (float32 variance accumulation, preserves input dtype)
- `QKNorm` (independent Q and K per-head norms for recurrent stability)
- `RotaryEmbedding1D` & `apply_rope_1d` (ONLY for Prelude 1D surface text, NEVER core)
- `SwiGLU` (bias-free gated FFN with residual projection tagging on `w_down`)
- `masked_mean_pool` (NaN-safe pooling for all-False padding rows)
- Init-role & Delta-bias tagging helpers consumed by `init_weights` / `build_mup_lr_multipliers`
- `ensure_effective_config` (safe CPU/CUDA resolver around `src.config`)
"""

from __future__ import annotations

import dataclasses
import math
from typing import Any, overload

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import (
    EffectiveConfig,
    ModelConfig,
    get_default_model_config,
    resolve_effective_config,
)

INIT_ROLE_ATTR = "_bin_init_role"
DELTA_BIAS_ATTR = "_bin_delta_bias_kind"
SKIP_INIT_ATTR = "_bin_skip_init"
VALID_INIT_ROLES = frozenset({"residual_proj", "readout_head", "input_proj", "hidden_linear"})
VALID_DELTA_BIAS_KINDS = frozenset({"alpha", "beta"})


# ---------------------------------------------------------------------------
# Init-role & Delta-bias tagging helpers
# ---------------------------------------------------------------------------


def mark_residual_proj[M: nn.Module](m: M) -> M:
    """Tag a residual output projection (e.g., `W_o`, `w_down`) for depth-scaled init."""
    setattr(m, INIT_ROLE_ATTR, "residual_proj")
    return m


def mark_readout_head[M: nn.Module](m: M) -> M:
    """Tag an output/readout projection head for muP logit scaling & readout init."""
    setattr(m, INIT_ROLE_ATTR, "readout_head")
    return m


def mark_input_proj[M: nn.Module](m: M) -> M:
    """Tag an input projection or embedding-like entry linear for Theta(1) muP init/LR."""
    setattr(m, INIT_ROLE_ATTR, "input_proj")
    return m


def mark_hidden_linear[M: nn.Module](m: M) -> M:
    """Tag a hidden 2D linear transformation for fan-in init and 1/m muP LR scaling."""
    setattr(m, INIT_ROLE_ATTR, "hidden_linear")
    return m


def get_init_role(m: nn.Module) -> str | None:
    """Return the tagged `_bin_init_role` string for *m*, or `None` if untagged."""
    role = getattr(m, INIT_ROLE_ATTR, None)
    return str(role) if isinstance(role, str) else None


def mark_delta_bias[M: nn.Module](m: M, kind: str) -> M:
    """Tag a Delta-Rule gate linear/module with `_bin_delta_bias_kind` ('alpha' or 'beta')."""
    if kind not in VALID_DELTA_BIAS_KINDS:
        raise ValueError(
            f"Unsupported delta bias kind {kind!r}; expected one of {sorted(VALID_DELTA_BIAS_KINDS)}"
        )
    setattr(m, DELTA_BIAS_ATTR, kind)
    return m


def get_delta_bias_kind(m: nn.Module) -> str | None:
    """Return `_bin_delta_bias_kind` ('alpha' or 'beta') for *m*, or `None` if untagged."""
    kind = getattr(m, DELTA_BIAS_ATTR, None)
    return str(kind) if isinstance(kind, str) else None


def mark_skip_init[M: nn.Module](module: M) -> M:
    """Tag *module* with `_bin_skip_init = True` so `init_weights` preserves its custom init."""
    setattr(module, SKIP_INIT_ATTR, True)
    return module


def should_skip_init(module: object) -> bool:
    """Return True when *module* (or parameter) was tagged via :func:`mark_skip_init`."""
    return bool(getattr(module, SKIP_INIT_ATTR, False))


def mup_dot_scale(dim: int, base_dim: float, use_mup: bool) -> float:
    """Return base-width-anchored dot-product scale: ``sqrt(base_dim) / dim`` under muP, else ``1 / sqrt(dim)``."""
    return (math.sqrt(float(base_dim)) / float(dim)) if use_mup else (1.0 / math.sqrt(float(dim)))


class MupScaleBufferMixin:
    """Register a persistent float32 ``mup_logit_scale`` buffer with float-assignment compatibility."""

    mup_logit_scale: torch.Tensor

    def _init_mup_logit_scale(self, value: float = 1.0) -> None:
        self.register_buffer("mup_logit_scale", torch.tensor(float(value), dtype=torch.float32), persistent=True)  # type: ignore[attr-defined]

    def __setattr__(self, name: str, value: Any) -> None:
        if name == "mup_logit_scale" and not isinstance(value, torch.Tensor):
            buffers = self.__dict__.get("_buffers")
            if isinstance(buffers, dict):
                buf = buffers.get("mup_logit_scale")
                if isinstance(buf, torch.Tensor):
                    val_f = float(value)
                    if buf.is_inference() and not torch.is_inference_mode_enabled():
                        buffers["mup_logit_scale"] = torch.tensor(val_f, device=buf.device, dtype=buf.dtype)
                    else:
                        with torch.no_grad():
                            buf.fill_(val_f)
                    return
        super().__setattr__(name, value)


# ---------------------------------------------------------------------------
# Shared mask, dtype, and float32 linear helpers
# ---------------------------------------------------------------------------


@overload
def as_bool_mask(
    mask: None,
    expected_shape: tuple[int, ...],
    device: torch.device,
    name: str = "mask",
    *,
    allow_int: bool = False,
) -> None: ...


@overload
def as_bool_mask(
    mask: torch.Tensor,
    expected_shape: tuple[int, ...],
    device: torch.device,
    name: str = "mask",
    *,
    allow_int: bool = False,
) -> torch.Tensor: ...


def as_bool_mask(
    mask: torch.Tensor | None,
    expected_shape: tuple[int, ...],
    device: torch.device,
    name: str = "mask",
    *,
    allow_int: bool = False,
) -> torch.Tensor | None:
    """Validate exact shape and strict `torch.bool` dtype (unless `allow_int=True`), moving to *device*."""
    if mask is None:
        return None
    if tuple(mask.shape) != tuple(expected_shape):
        raise ValueError(f"{name} expected shape {tuple(expected_shape)}, got {tuple(mask.shape)}")
    if mask.dtype != torch.bool:
        if allow_int and not (mask.dtype.is_floating_point or mask.dtype.is_complex):
            return mask.to(device=device, dtype=torch.bool)
        raise ValueError(f"{name} must have dtype torch.bool, got {mask.dtype}")
    return mask if mask.device == device else mask.to(device=device)


def zero_masked(x: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Zero out masked positions via `torch.where` so literal `NaN` values in pads never leak."""
    if mask is None:
        return x
    m = mask if (mask.device == x.device and mask.dtype == torch.bool) else mask.to(device=x.device, dtype=torch.bool)
    if m.ndim == x.ndim - 1:
        m = m.unsqueeze(-1)
    return torch.where(m, x, torch.zeros_like(x))


def active_compute_dtype(fallback: torch.dtype, device: torch.device) -> torch.dtype:
    """Return active AMP autocast dtype for *device*, or *fallback* when autocast is disabled."""
    return torch.get_autocast_dtype(device.type) if torch.is_autocast_enabled(device.type) else fallback


def linear_f32(layer: nn.Linear, x: torch.Tensor, *, scale: float | torch.Tensor = 1.0) -> torch.Tensor:
    """Evaluate `nn.Linear` strictly in `float32`, applying *scale* to ``x @ W.T`` before bias."""
    with torch.amp.autocast(device_type=x.device.type, enabled=False):
        out = F.linear(x.float(), layer.weight.float(), None)
        if isinstance(scale, torch.Tensor):
            out = out * scale.to(device=out.device, dtype=torch.float32)
        elif scale != 1.0:
            out = out * scale
        if layer.bias is not None:
            out = out + layer.bias.float()
        return out


# ---------------------------------------------------------------------------
# Normalization blocks
# ---------------------------------------------------------------------------


class RMSNorm(nn.Module):
    """Root Mean Square Layer Normalization computing variance in `float32`."""

    def __init__(self, dim: int, eps: float = 1e-6) -> None:
        super().__init__()
        if dim < 1:
            raise ValueError(f"RMSNorm dim must be >= 1, got {dim}")
        if eps <= 0.0:
            raise ValueError(f"RMSNorm eps must be > 0, got {eps}")
        self.dim = int(dim)
        self.eps = float(eps)
        self.weight = nn.Parameter(torch.ones(self.dim))

    def reset_parameters(self) -> None:
        nn.init.ones_(self.weight)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        in_dtype = x.dtype
        work_dtype = torch.float64 if in_dtype == torch.float64 else torch.float32
        x_work = x.to(work_dtype)
        inv_rms = torch.rsqrt(x_work.pow(2).mean(dim=-1, keepdim=True) + self.eps)
        out = x_work * inv_rms * self.weight.to(work_dtype)
        return out.to(in_dtype)

    def extra_repr(self) -> str:
        return f"dim={self.dim}, eps={self.eps}"


def build_norm(norm_type: str, dim: int, eps: float = 1e-6) -> nn.Module:
    """Build either `RMSNorm` (`'rmsnorm'`) or `nn.LayerNorm` (`'layernorm'`)."""
    key = norm_type.strip().lower()
    if key == "rmsnorm":
        return RMSNorm(dim, eps=eps)
    if key == "layernorm":
        return nn.LayerNorm(dim, eps=eps)
    raise ValueError(f"Unsupported norm_type {norm_type!r}; expected 'rmsnorm' or 'layernorm'")


class QKNorm(nn.Module):
    """Independent per-head normalization for attention queries and keys."""

    def __init__(
        self,
        head_dim: int,
        eps: float = 1e-6,
        norm_type: str = "rmsnorm",
    ) -> None:
        super().__init__()
        self.head_dim = int(head_dim)
        self.q_norm = build_norm(norm_type, head_dim, eps=eps)
        self.k_norm = build_norm(norm_type, head_dim, eps=eps)

    def forward(self, q: torch.Tensor, k: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.q_norm(q), self.k_norm(k)


# ---------------------------------------------------------------------------
# 1D Rotary Position Embeddings (Prelude ONLY — NEVER core)
# ---------------------------------------------------------------------------


class RotaryEmbedding1D(nn.Module):
    """1D RoPE table returning `(cos, sin)` of shape `[1, 1, seq_len, head_dim // 2]`.

    Intended EXCLUSIVELY for the 1D ordered surface sequence in Prelude.
    Do NOT apply to the permutation-equivariant `SharedReasonBlock` core.
    """

    inv_freq: torch.Tensor
    _cos_cached: torch.Tensor
    _sin_cached: torch.Tensor

    def __init__(
        self,
        head_dim: int,
        base: float = 10000.0,
        max_seq_len: int = 512,
    ) -> None:
        super().__init__()
        if head_dim < 2 or head_dim % 2 != 0:
            raise ValueError(f"RotaryEmbedding1D head_dim must be even and >= 2, got {head_dim}")
        if base <= 0.0:
            raise ValueError(f"RotaryEmbedding1D base must be > 0, got {base}")
        if max_seq_len < 1:
            raise ValueError(f"RotaryEmbedding1D max_seq_len must be >= 1, got {max_seq_len}")
        self.head_dim = int(head_dim)
        self.base = float(base)
        self.max_seq_len = int(max_seq_len)

        inv_freq = 1.0 / (
            self.base ** (torch.arange(0, self.head_dim, 2, dtype=torch.float32) / self.head_dim)
        )
        self.register_buffer("inv_freq", inv_freq, persistent=False)
        cos, sin = self._build_tables(self.max_seq_len, inv_freq.device)
        self.register_buffer("_cos_cached", cos, persistent=False)
        self.register_buffer("_sin_cached", sin, persistent=False)

    def _build_tables(
        self,
        seq_len: int,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        inv_freq = self.inv_freq.to(device=device, dtype=torch.float32)
        positions = torch.arange(seq_len, device=device, dtype=torch.float32)
        freqs = torch.outer(positions, inv_freq)  # [seq_len, head_dim // 2]
        cos = freqs.cos().unsqueeze(0).unsqueeze(0)  # [1, 1, seq_len, head_dim // 2]
        sin = freqs.sin().unsqueeze(0).unsqueeze(0)
        return cos, sin

    def forward(
        self,
        seq_len: int,
        device: torch.device | str | None = None,
        dtype: torch.dtype | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if seq_len < 0:
            raise ValueError(f"seq_len must be >= 0, got {seq_len}")
        target_device = (
            self.inv_freq.device if device is None else torch.device(device)
        )
        target_dtype = torch.float32 if dtype is None else dtype
        if seq_len == 0:
            empty = torch.empty(
                (1, 1, 0, self.head_dim // 2),
                device=target_device,
                dtype=target_dtype,
            )
            return empty, empty.clone()

        if (
            self._cos_cached.shape[2] < seq_len
            or self._cos_cached.device != target_device
        ):
            new_len = max(seq_len, self._cos_cached.shape[2])
            cos, sin = self._build_tables(new_len, target_device)
            if self.inv_freq.device == target_device:
                self._cos_cached = cos
                self._sin_cached = sin
            return (
                cos[:, :, :seq_len, :].to(dtype=target_dtype),
                sin[:, :, :seq_len, :].to(dtype=target_dtype),
            )

        return (
            self._cos_cached[:, :, :seq_len, :].to(dtype=target_dtype),
            self._sin_cached[:, :, :seq_len, :].to(dtype=target_dtype),
        )


def apply_rope_1d(
    x: torch.Tensor,
    cos: torch.Tensor,
    sin: torch.Tensor,
) -> torch.Tensor:
    """Rotate adjacent `(2j, 2j+1)` pairs on `x: [B, H, L, d_h]` in float32, returning `x.dtype`."""
    d_h = x.shape[-1]
    if d_h % 2 != 0:
        raise ValueError(f"apply_rope_1d requires even head dim, got {d_h}")
    half = d_h // 2
    if cos.shape != sin.shape:
        raise ValueError(f"cos and sin shapes must match, got {tuple(cos.shape)} vs {tuple(sin.shape)}")
    if cos.shape[-1] != half:
        raise ValueError(f"Expected cos/sin trailing dim {half}, got {cos.shape[-1]}")
    if cos.ndim >= 2 and cos.shape[-2] not in (1, x.shape[-2]):
        raise ValueError(
            f"Expected cos/sin sequence dim {x.shape[-2]} (or 1), got {cos.shape[-2]}"
        )

    in_dtype = x.dtype
    work_dtype = torch.float64 if in_dtype == torch.float64 else torch.float32
    x_w = x.to(work_dtype)
    cos_w = cos.to(device=x.device, dtype=work_dtype)
    sin_w = sin.to(device=x.device, dtype=work_dtype)

    x_even = x_w[..., 0::2]
    x_odd = x_w[..., 1::2]
    rot_even = x_even * cos_w - x_odd * sin_w
    rot_odd = x_even * sin_w + x_odd * cos_w
    out = torch.stack((rot_even, rot_odd), dim=-1).flatten(-2)
    return out.to(in_dtype)


# ---------------------------------------------------------------------------
# Feed-forward & pooling blocks
# ---------------------------------------------------------------------------


class SwiGLU(nn.Module):
    """Bias-free SwiGLU feed-forward block with residual scaling tag on `w_down`."""

    def __init__(
        self,
        d_model: int,
        d_ff: int,
        dropout: float = 0.0,
        bias: bool = False,
    ) -> None:
        super().__init__()
        if d_model < 1 or d_ff < 1:
            raise ValueError(f"SwiGLU requires d_model >= 1 and d_ff >= 1, got ({d_model}, {d_ff})")
        if not (0.0 <= dropout < 1.0):
            raise ValueError(f"SwiGLU dropout must be in [0.0, 1.0), got {dropout}")
        self.d_model = int(d_model)
        self.d_ff = int(d_ff)
        self.w_gate = mark_hidden_linear(nn.Linear(self.d_model, self.d_ff, bias=bias))
        self.w_up = mark_hidden_linear(nn.Linear(self.d_model, self.d_ff, bias=bias))
        self.w_down = mark_residual_proj(nn.Linear(self.d_ff, self.d_model, bias=bias))
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        gated = F.silu(self.w_gate(x)) * self.w_up(x)
        return self.w_down(self.dropout(gated))


def masked_mean_pool(
    x: torch.Tensor,
    mask: torch.Tensor | None,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Mean-pool `x: [..., N, D]` over dim `-2` respecting `mask: [..., N] bool`.

    Returns zeros (with zero gradient on masked elements) for empty or all-False rows.
    """
    if x.ndim < 2:
        raise ValueError(f"masked_mean_pool expects tensor with ndim >= 2, got shape {tuple(x.shape)}")
    if eps <= 0.0:
        raise ValueError(f"masked_mean_pool eps must be > 0, got {eps}")

    in_dtype = x.dtype
    if x.shape[-2] == 0:
        return x.new_zeros((*x.shape[:-2], x.shape[-1]))

    work_dtype = torch.float64 if in_dtype == torch.float64 else torch.float32
    x_w = x.to(work_dtype)
    if mask is None:
        return x_w.mean(dim=-2).to(in_dtype)

    if mask.shape != x.shape[:-1]:
        raise ValueError(
            f"mask shape {tuple(mask.shape)} must match x leading dims {tuple(x.shape[:-1])}"
        )
    mask_bool = mask.to(device=x.device, dtype=torch.bool).unsqueeze(-1)
    safe_x = torch.where(mask_bool, x_w, torch.zeros_like(x_w))
    count = mask_bool.to(work_dtype).sum(dim=-2)
    pooled = safe_x.sum(dim=-2) / count.clamp_min(eps)
    return pooled.to(in_dtype)


# ---------------------------------------------------------------------------
# EffectiveConfig helper
# ---------------------------------------------------------------------------


def _probe_cuda(device_index: int) -> tuple[bool, float | None, bool]:
    if not torch.cuda.is_available():
        return False, None, False
    try:
        count = torch.cuda.device_count()
        idx = device_index if 0 <= device_index < count else 0
        props = torch.cuda.get_device_properties(idx)
        vram_gb = float(props.total_memory) / (1024.0**3)
        bf16_ok = bool(torch.cuda.is_bf16_supported())
        return True, vram_gb, bf16_ok
    except RuntimeError:
        return False, None, False


def ensure_effective_config(
    cfg: EffectiveConfig | ModelConfig | None = None,
    *,
    preset: str | None = None,
    variant: str | None = None,
    profile: str | None = None,
) -> EffectiveConfig:
    """Resolve `cfg` (or default config) to an `EffectiveConfig` safely on CPU or CUDA."""
    sleep_override: str | None = None
    loss_override: str | None = None

    orig_eff: EffectiveConfig | None = None
    override_preset = False
    override_variant = False
    override_profile = False

    if isinstance(cfg, EffectiveConfig):
        override_preset = preset is not None and preset != cfg.preset_name
        override_variant = variant is not None and variant != cfg.variant_name
        override_profile = profile is not None and profile != cfg.profile_name
        if not (override_preset or override_variant or override_profile):
            return cfg
        orig_eff = cfg
        base = dataclasses.replace(
            get_default_model_config(),
            runtime=cfg.runtime,
            structure=cfg.structure,
            memory=cfg.memory,
            positional=cfg.positional,
            reasoning=cfg.reasoning,
            training=cfg.training,
            rewards=cfg.rewards,
            curriculum_gates=cfg.curriculum_gates,
            diagnostics=cfg.diagnostics,
            checkpoint=cfg.checkpoint,
        )
        preset = preset or cfg.preset_name
        variant = variant or cfg.variant_name
        profile = profile or cfg.profile_name
        sleep_override = cfg.sleep_schedule_name
        loss_override = cfg.loss_stage_name
    elif cfg is None:
        base = get_default_model_config()
    elif isinstance(cfg, ModelConfig):
        base = cfg
    else:
        raise TypeError(
            f"Expected EffectiveConfig, ModelConfig, or None, got {type(cfg).__name__}"
        )

    requested_profile = profile or base.active.hardware_profile
    profile_spec = base.hardware_profiles.get(requested_profile)
    if profile_spec is not None and profile_spec.device == "cpu":
        cuda_ok, vram_gb, bf16_ok = False, None, False
    else:
        cuda_ok, vram_gb, bf16_ok = _probe_cuda(base.runtime.device_index)

    resolved = resolve_effective_config(
        base,
        cuda_available=cuda_ok,
        total_vram_gb=vram_gb,
        bf16_supported=bf16_ok,
        profile_override=profile,
        preset_override=preset,
        variant_override=variant,
        sleep_schedule_override=sleep_override,
        loss_stage_override=loss_override,
    )
    if orig_eff is None:
        return resolved
    updates: dict[str, object] = {}
    if override_preset:
        updates["preset_name"] = resolved.preset_name
        updates["preset"] = resolved.preset
    if override_variant:
        updates["variant_name"] = resolved.variant_name
        updates["variant"] = resolved.variant
    if override_profile:
        for fld in (
            "profile_name",
            "hardware",
            "device",
            "param_dtype",
            "compute_dtype",
            "state_dtype",
            "state_snapshot_dtype",
            "use_autocast",
            "use_fused_optimizer",
        ):
            updates[fld] = getattr(resolved, fld)
    return dataclasses.replace(orig_eff, **updates)  # type: ignore[arg-type]


__all__ = [
    "DELTA_BIAS_ATTR",
    "INIT_ROLE_ATTR",
    "MupScaleBufferMixin",
    "QKNorm",
    "RMSNorm",
    "RotaryEmbedding1D",
    "SKIP_INIT_ATTR",
    "SwiGLU",
    "VALID_DELTA_BIAS_KINDS",
    "VALID_INIT_ROLES",
    "active_compute_dtype",
    "apply_rope_1d",
    "as_bool_mask",
    "build_norm",
    "ensure_effective_config",
    "get_delta_bias_kind",
    "get_init_role",
    "linear_f32",
    "mark_delta_bias",
    "mark_hidden_linear",
    "mark_input_proj",
    "mark_readout_head",
    "mark_residual_proj",
    "mark_skip_init",
    "masked_mean_pool",
    "mup_dot_scale",
    "should_skip_init",
    "zero_masked",
]
