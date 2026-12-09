"""Working memory: O(1) symmetric Gated Delta-Rule, local & external cross-attention."""

from __future__ import annotations

import math
from collections import deque
from collections.abc import Iterable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import VALID_CONCRETE_DTYPES, EffectiveConfig, ModelConfig
from src.core.layers import (
    QKNorm,
    active_compute_dtype,
    as_bool_mask,
    build_norm,
    ensure_effective_config,
    mark_delta_bias,
    mark_hidden_linear,
    mark_residual_proj,
    zero_masked,
)
from src.utils import require_finite_float, require_strict_int

__all__ = [
    "DeltaSequenceOutput",
    "DeltaStepOutput",
    "ExternalFactCrossAttention",
    "GatedDeltaMemory",
    "LocalWindowCrossAttention",
    "WorkingMemoryBuffer",
    "chunked_symmetric_delta_update",
    "pack_state_snapshot",
    "symmetric_delta_update",
    "transition_matrix",
    "unpack_state_snapshot",
]
_TORCH_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
_NP_SPEC: dict[str, tuple[str, type[np.generic]]] = {
    "bfloat16": ("<u2", np.uint16),
    "float16": ("<f2", np.float16),
    "float32": ("<f4", np.float32),
}
_DEFAULT_CHUNK_SIZE = 32


@dataclass(frozen=True)
class DeltaStepOutput:
    """Single-turn output of :class:`GatedDeltaMemory`."""

    readout: torch.Tensor  # [B, d]
    state: torch.Tensor  # [B, H, d_h, d_h] float32
    alpha: torch.Tensor  # [B, H] float32 in (0, 1)
    beta: torch.Tensor  # [B, H] float32 in (0, beta_scale)
    k_norm: torch.Tensor  # [B, H] float32 (normalized key L2 norm)
    q_norm: torch.Tensor  # [B, H] float32 (normalized query L2 norm)
    surprise_delta: torch.Tensor  # [B] float32 Titans delta surprise


@dataclass(frozen=True)
class DeltaSequenceOutput(DeltaStepOutput):
    """Single-turn (2D) or multi-turn (3D, axis-1 time) output of :class:`GatedDeltaMemory`."""


def _resolve_head_dim(d_model: int, n_heads: int, d_head: int | None) -> int:
    require_strict_int(d_model, "d_model", minimum=1)
    require_strict_int(n_heads, "n_heads", minimum=1)
    resolved = d_model // n_heads if d_head is None else require_strict_int(d_head, "d_head", minimum=1)
    if n_heads * resolved != d_model:
        raise ValueError(f"Require n_heads * d_head == d_model, got {(n_heads, resolved, d_model)}")
    return resolved


def _chk_dtype(dtype: str, name: str) -> str:
    if dtype not in VALID_CONCRETE_DTYPES:
        raise ValueError(f"Unsupported {name} {dtype!r}; expected {sorted(VALID_CONCRETE_DTYPES)}")
    return dtype


def _bcast_gate(gate: torch.Tensor | float, ndim: int, device: torch.device) -> torch.Tensor:
    if isinstance(gate, torch.Tensor):
        g = gate if (gate.device == device and gate.dtype == torch.float32) else gate.to(device=device, dtype=torch.float32)
    else:
        g = torch.tensor(require_finite_float(gate, "gate"), device=device, dtype=torch.float32)
    if g.ndim > ndim:
        raise ValueError(f"Gate rank {g.ndim} exceeds target rank {ndim}")
    return g if g.ndim == ndim else g.reshape(*g.shape, *([1] * (ndim - g.ndim)))


def _bcast_seq_gate(gate: torch.Tensor | float, shape: tuple[int, ...], device: torch.device, name: str) -> torch.Tensor:
    if isinstance(gate, torch.Tensor):
        g = gate if (gate.device == device and gate.dtype == torch.float32) else gate.to(device=device, dtype=torch.float32)
        if g.ndim == len(shape) + 1 and g.shape[-1] == 1:
            g = g.squeeze(-1)
        try:
            return torch.broadcast_to(g, shape)
        except RuntimeError as exc:
            raise ValueError(f"{name} shape {tuple(gate.shape)} not broadcastable to {shape}") from exc
    return torch.full(shape, require_finite_float(gate, name), device=device, dtype=torch.float32)


def _l2_norm_with_len(x: torch.Tensor, eps: float) -> tuple[torch.Tensor, torch.Tensor]:
    raw_norm = x.norm(dim=-1, keepdim=True)
    denom = raw_norm + eps
    return x / denom, (raw_norm / denom).squeeze(-1)


def _l2_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)


def _zero_out(x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    dt = active_compute_dtype(x.dtype, x.device)
    if not x.requires_grad:
        return torch.zeros(x.shape, device=x.device, dtype=dt)
    safe = zero_masked(x, mask)
    return (safe if safe.dtype == dt else safe.to(dtype=dt)) * 0.0


def _cast_dtype(x: torch.Tensor, dtype: torch.dtype) -> torch.Tensor:
    return x if x.dtype == dtype else x.to(dtype=dtype)


def transition_matrix(k: torch.Tensor, alpha: torch.Tensor | float, beta: torch.Tensor | float, *, eps: float = 1e-6, normalize_key: bool = True) -> torch.Tensor:
    """Return symmetric float32 operator ``M_t = alpha * (I - beta * k k^T)`` (§4.3(4))."""
    require_finite_float(eps, "eps", minimum=0.0, exclusive_min=True)
    with torch.amp.autocast(device_type=k.device.type, enabled=False):
        k_hat = _l2_norm(k.float(), eps) if normalize_key else k.float()
        eye = torch.eye(k_hat.shape[-1], device=k_hat.device, dtype=torch.float32)
        outer = k_hat.unsqueeze(-1) * k_hat.unsqueeze(-2)
        return _bcast_gate(alpha, k_hat.ndim + 1, k_hat.device) * (eye - _bcast_gate(beta, k_hat.ndim + 1, k_hat.device) * outer)


def symmetric_delta_update(state: torch.Tensor, k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor | float, beta: torch.Tensor | float, eps: float = 1e-6, *, normalize_key: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric ``float32`` Gated Delta-Rule update (§4.3(4)); returns ``(next_state, delta)``."""
    require_finite_float(eps, "eps", minimum=0.0, exclusive_min=True)
    if state.ndim < 2 or state.shape[-1] != state.shape[-2]:
        raise ValueError(f"state must have shape [..., d_h, d_h], got {tuple(state.shape)}")
    with torch.amp.autocast(device_type=state.device.type, enabled=False):
        s_f32 = state.float()
        dev = s_f32.device
        k_f32 = k if (k.device == dev and k.dtype == torch.float32) else k.to(device=dev, dtype=torch.float32)
        v_f32 = v if (v.device == dev and v.dtype == torch.float32) else v.to(device=dev, dtype=torch.float32)
        k_hat = _l2_norm(k_f32, eps) if normalize_key else k_f32
        s_dec = _bcast_gate(alpha, s_f32.ndim, dev) * s_f32
        delta = v_f32 - torch.matmul(s_dec, k_hat.unsqueeze(-1)).squeeze(-1)
        return s_dec + _bcast_gate(beta, s_f32.ndim, dev) * (delta.unsqueeze(-1) * k_hat.unsqueeze(-2)), delta


def _chunked_delta_scan(
    s_init: torch.Tensor,
    k_hat: torch.Tensor,
    v_f32: torch.Tensor,
    alpha: torch.Tensor,
    beta: torch.Tensor,
    *,
    q_hat: torch.Tensor | None = None,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor | None]:
    """Division-free Extended WY chunked parallel scan strictly in ``float32``.

    Solves the unit lower-triangular system ``(I + L) Delta = V - g (K S^T)`` where
    ``L[t, j] = G[t, j] (k_t^T k_j) beta_j`` for ``j < t`` and ``G[t, j] = prod_{m=j+1}^t alpha_m``
    is computed directly with ``cumprod`` (no ``log/exp`` loss, safe even at ``alpha = 0``).
    Supports negative eigenvalues (``beta in (0, 2)``) and masked no-op steps (``alpha=1, beta=0``).
    """
    seq_len = k_hat.shape[-2]
    if seq_len == 0:
        return s_init, torch.empty_like(v_f32), (torch.empty_like(q_hat) if q_hat is not None else None)
    dev = s_init.device
    max_c = min(chunk_size, seq_len)
    ones = torch.ones((max_c, max_c), device=dev, dtype=torch.bool)
    tri_lo_full = torch.tril(ones)
    strict_lo_full = torch.tril(ones, diagonal=-1)
    eye_full = torch.eye(max_c, device=dev, dtype=torch.float32)

    cur = s_init
    deltas_out: list[torch.Tensor] = []
    reads_out: list[torch.Tensor] = []
    for start in range(0, seq_len, chunk_size):
        end = min(start + chunk_size, seq_len)
        c = end - start
        k_c, v_c = k_hat[..., start:end, :], v_f32[..., start:end, :]
        a_c, b_c = alpha[..., start:end], beta[..., start:end]
        tri_lo = tri_lo_full if c == max_c else tri_lo_full[:c, :c]
        strict_lo = strict_lo_full if c == max_c else strict_lo_full[:c, :c]
        eye_c = eye_full if c == max_c else eye_full[:c, :c]

        a_mat = torch.where(strict_lo, a_c.unsqueeze(-1).expand(*a_c.shape, c), 1.0)
        g_causal = a_mat.cumprod(dim=-2).masked_fill(~tri_lo, 0.0)
        g_start = a_c[..., :1] * g_causal[..., :, 0]  # [..., c]

        kk = torch.matmul(k_c, k_c.transpose(-1, -2))
        l_unit = torch.where(strict_lo, g_causal * kk * b_c.unsqueeze(-2), eye_c)
        cur_t = cur.transpose(-1, -2)
        rhs = v_c - g_start.unsqueeze(-1) * torch.matmul(k_c, cur_t)
        delta_c = torch.linalg.solve_triangular(l_unit, rhs, upper=False, unitriangular=True)
        u_c = b_c.unsqueeze(-1) * delta_c

        if q_hat is not None:
            q_c = q_hat[..., start:end, :]
            qk = torch.matmul(q_c, k_c.transpose(-1, -2))
            r_c = g_start.unsqueeze(-1) * torch.matmul(q_c, cur_t) + torch.matmul(g_causal * qk, u_c)
            reads_out.append(r_c)

        decay_last = g_causal[..., -1, :].unsqueeze(-1)
        cur = g_start[..., -1, None, None] * cur + torch.matmul((decay_last * u_c).transpose(-1, -2), k_c)
        deltas_out.append(delta_c)

    if len(deltas_out) == 1:
        return cur, deltas_out[0], (reads_out[0] if q_hat is not None else None)
    return cur, torch.cat(deltas_out, dim=-2), (torch.cat(reads_out, dim=-2) if q_hat is not None else None)


def chunked_symmetric_delta_update(
    state: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    alpha: torch.Tensor | float,
    beta: torch.Tensor | float,
    *,
    chunk_size: int = _DEFAULT_CHUNK_SIZE,
    eps: float = 1e-6,
    normalize_key: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Chunked Extended WY parallel scan matching sequential ``symmetric_delta_update`` in ``float32``.

    Expects ``state: [..., d_h, d_h]``, ``k, v: [..., T, d_h]``, and ``alpha, beta`` broadcastable
    to ``[..., T]`` (or finite scalars). Returns ``(final_state, deltas)``.
    """
    cs = require_strict_int(chunk_size, "chunk_size", minimum=1)
    eps_f = require_finite_float(eps, "eps", minimum=0.0, exclusive_min=True)
    if state.ndim < 2 or state.shape[-1] != state.shape[-2]:
        raise ValueError(f"state must have shape [..., d_h, d_h], got {tuple(state.shape)}")
    lead, d_h = state.shape[:-2], state.shape[-1]
    if k.ndim != state.ndim or v.ndim != state.ndim or k.shape != v.shape or k.shape[:-2] != lead or k.shape[-1] != d_h:
        raise ValueError(f"k and v must have shape {(*lead, 'T', d_h)}, got k={tuple(k.shape)}, v={tuple(v.shape)}")
    seq_shape = (*lead, k.shape[-2])
    with torch.amp.autocast(device_type=state.device.type, enabled=False):
        s_f32 = state.float()
        dev = s_f32.device
        k_f32 = k if (k.device == dev and k.dtype == torch.float32) else k.to(device=dev, dtype=torch.float32)
        v_f32 = v if (v.device == dev and v.dtype == torch.float32) else v.to(device=dev, dtype=torch.float32)
        k_hat = _l2_norm(k_f32, eps_f) if normalize_key else k_f32
        a_f32 = _bcast_seq_gate(alpha, seq_shape, dev, "alpha")
        b_f32 = _bcast_seq_gate(beta, seq_shape, dev, "beta")
        final_state, deltas, _ = _chunked_delta_scan(s_f32, k_hat, v_f32, a_f32, b_f32, chunk_size=cs)
        return final_state, deltas


def pack_state_snapshot(state: torch.Tensor, dtype: str = "bfloat16") -> bytes:
    """Pack ``[H, d_h, d_h]`` or ``[B, H, d_h, d_h]`` state into compact bytes (32 KB bf16 for bin-base)."""
    _chk_dtype(dtype, "snapshot dtype")
    if state.ndim not in (3, 4) or state.shape[-1] != state.shape[-2]:
        raise ValueError(f"state must be [H, d_h, d_h] or [B, H, d_h, d_h], got {tuple(state.shape)}")
    raw = state.detach()
    if not bool(torch.isfinite(raw).all()):
        raise ValueError("Cannot pack non-finite delta state snapshot")
    casted = raw.to(dtype=_TORCH_DTYPES[dtype]).contiguous()
    if not bool(torch.isfinite(casted).all()):
        raise ValueError(f"Delta state overflows snapshot dtype={dtype!r}")
    le_fmt, _ = _NP_SPEC[dtype]
    return (casted.view(torch.uint16) if dtype == "bfloat16" else casted).cpu().numpy().astype(le_fmt, copy=False).tobytes()


def unpack_state_snapshot(blob: bytes | bytearray | memoryview, n_heads: int, d_head: int, *, dtype: str = "bfloat16", state_dtype: str = "float32", device: torch.device | str | None = None, batch_size: int | None = None) -> torch.Tensor:
    """Unpack compact snapshot bytes into a finite ``state_dtype`` tensor."""
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError(f"blob must be bytes-like, got {type(blob).__name__}")
    _chk_dtype(dtype, "snapshot dtype")
    _chk_dtype(state_dtype, "state_dtype")
    require_strict_int(n_heads, "n_heads", minimum=1)
    require_strict_int(d_head, "d_head", minimum=1)
    unit = n_heads * d_head * d_head * (4 if dtype == "float32" else 2)
    view = memoryview(blob)
    if batch_size is not None:
        bsz = require_strict_int(batch_size, "batch_size", minimum=1)
        if view.nbytes != bsz * unit:
            raise ValueError(f"Expected {bsz * unit} bytes, got {view.nbytes}")
        shape: tuple[int, ...] = (bsz, n_heads, d_head, d_head)
    elif view.nbytes == unit:
        shape = (n_heads, d_head, d_head)
    elif view.nbytes > 0 and view.nbytes % unit == 0:
        shape = (view.nbytes // unit, n_heads, d_head, d_head)
    else:
        raise ValueError(f"Snapshot size {view.nbytes} incompatible with {unit} B/session")
    le_fmt, np_type = _NP_SPEC[dtype]
    arr = np.frombuffer(view, dtype=le_fmt).astype(np_type, copy=True).reshape(shape)
    t = torch.from_numpy(arr).view(torch.bfloat16) if dtype == "bfloat16" else torch.from_numpy(arr)
    out = t.to(device=device, dtype=_TORCH_DTYPES[state_dtype])
    if not bool(torch.isfinite(out).all()):
        raise ValueError("Unpacked delta state snapshot contains NaN or Inf values")
    return out


class GatedDeltaMemory(nn.Module):
    """Symmetric Gated Delta-Rule associative memory with negative eigenvalues (§4.3(4))."""

    symmetric_delta_update = staticmethod(symmetric_delta_update)
    chunked_symmetric_delta_update = staticmethod(chunked_symmetric_delta_update)
    transition_matrix = staticmethod(transition_matrix)
    pack_state_snapshot = staticmethod(pack_state_snapshot)
    unpack_state_snapshot = staticmethod(unpack_state_snapshot)

    def __init__(self, d_model: int, n_heads: int, *, d_head: int | None = None, eps: float = 1e-6, alpha_init_bias: float = 2.2, beta_scale: float = 2.0, beta_init_bias: float = -1.9459, norm_type: str = "rmsnorm", norm_eps: float = 1e-6, chunk_size: int = _DEFAULT_CHUNK_SIZE) -> None:
        super().__init__()
        self.d_model, self.n_heads = d_model, n_heads
        self.d_head = _resolve_head_dim(d_model, n_heads, d_head)
        self.eps = require_finite_float(eps, "eps", minimum=0.0, exclusive_min=True)
        self.beta_scale = require_finite_float(beta_scale, "beta_scale", minimum=0.0, maximum=2.0, exclusive_min=True)
        self.alpha_init_bias = require_finite_float(alpha_init_bias, "alpha_init_bias")
        self.beta_init_bias = require_finite_float(beta_init_bias, "beta_init_bias")
        self.chunk_size = require_strict_int(chunk_size, "chunk_size", minimum=1)
        self.norm = build_norm(norm_type, d_model, norm_eps)
        self.w_q, self.w_k, self.w_v = (mark_hidden_linear(nn.Linear(d_model, d_model, bias=False)) for _ in range(3))
        self.w_o = mark_residual_proj(nn.Linear(d_model, d_model, bias=False))
        self.w_alpha = mark_delta_bias(mark_hidden_linear(nn.Linear(d_model, n_heads, bias=True)), "alpha")
        self.w_beta = mark_delta_bias(mark_hidden_linear(nn.Linear(d_model, n_heads, bias=True)), "beta")
        nn.init.constant_(self.w_alpha.bias, self.alpha_init_bias)
        nn.init.constant_(self.w_beta.bias, self.beta_init_bias)

    @classmethod
    def from_config(cls, cfg: EffectiveConfig | ModelConfig | None = None, *, beta_scale: float | None = None) -> GatedDeltaMemory:
        e = ensure_effective_config(cfg)
        return cls(e.preset.d_model, e.preset.n_heads, d_head=e.preset.d_head, eps=e.memory.delta_rule_eps, alpha_init_bias=e.memory.delta_alpha_init_bias, beta_scale=e.memory.delta_beta_scale if beta_scale is None else beta_scale, beta_init_bias=e.memory.delta_beta_init_bias, norm_type=e.reasoning.norm_type, norm_eps=e.reasoning.norm_eps)

    def init_state(self, batch_size: int, device: torch.device | str | None = None) -> torch.Tensor:
        bsz = require_strict_int(batch_size, "batch_size", minimum=0)
        return torch.zeros((bsz, self.n_heads, self.d_head, self.d_head), device=self.w_q.weight.device if device is None else device, dtype=torch.float32)

    def _prepare_state(self, state: torch.Tensor | None, bsz: int, device: torch.device) -> torch.Tensor:
        if state is None:
            return torch.zeros((bsz, self.n_heads, self.d_head, self.d_head), device=device, dtype=torch.float32)
        expected = (bsz, self.n_heads, self.d_head, self.d_head)
        if tuple(state.shape) != expected:
            raise ValueError(f"state expected shape {expected}, got {tuple(state.shape)}")
        if state.device == device and state.dtype == torch.float32:
            return state
        return state.to(device=device, dtype=torch.float32)

    def step(self, x_t: torch.Tensor, state: torch.Tensor | None = None, *, update: bool = True, update_mask: torch.Tensor | None = None) -> DeltaStepOutput:
        """Process one turn ``[B, d]``; always updates ``state`` in ``float32``.

        When ``update=False`` and ``update_mask`` is supplied, only ``surprise_delta`` is masked
        so finite read-only queries preserve their readout (while non-finite masked pads stay safe).
        """
        if x_t.ndim != 2 or x_t.shape[-1] != self.d_model:
            raise ValueError(f"x_t expected [B, {self.d_model}], got {tuple(x_t.shape)}")
        bsz, dev = x_t.shape[0], x_t.device
        m = as_bool_mask(update_mask, (bsz,), dev, "update_mask")
        if m is None:
            x_in = x_t
        elif update:
            x_in = zero_masked(x_t, m)
        else:
            x_in = torch.where(m.unsqueeze(-1) | torch.isfinite(x_t), x_t, 0.0)
        xn = self.norm(x_in)
        q_raw = self.w_q(xn).view(bsz, self.n_heads, self.d_head)
        k_raw = self.w_k(xn).view(bsz, self.n_heads, self.d_head)
        v_raw = self.w_v(xn).view(bsz, self.n_heads, self.d_head)
        a_log, b_log = self.w_alpha(xn), self.w_beta(xn)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            s_prev = self._prepare_state(state, bsz, dev)
            q_hat, q_norm = _l2_norm_with_len(q_raw.float(), self.eps)
            k_hat, k_norm = _l2_norm_with_len(k_raw.float(), self.eps)
            v_f32 = v_raw.float()
            alpha = torch.sigmoid(a_log.float())
            beta = self.beta_scale * torch.sigmoid(b_log.float())
            if update:
                s_dec = alpha[:, :, None, None] * s_prev
                delta = v_f32 - torch.matmul(s_dec, k_hat.unsqueeze(-1)).squeeze(-1)
                s_cand = s_dec + beta[:, :, None, None] * (delta.unsqueeze(-1) * k_hat.unsqueeze(-2))
                s_next = torch.where(m[:, None, None, None], s_cand, s_prev) if m is not None else s_cand
            else:
                pred = alpha.unsqueeze(-1) * torch.matmul(s_prev, k_hat.unsqueeze(-1)).squeeze(-1)
                delta = v_f32 - pred
                s_next = s_prev
            surprise = (delta.norm(dim=-1) / (v_f32.norm(dim=-1) + self.eps)).mean(dim=-1)
            if m is not None:
                surprise = zero_masked(surprise, m)
            r_t = torch.matmul(s_next, q_hat.unsqueeze(-1)).squeeze(-1)
        readout = self.w_o(_cast_dtype(r_t.reshape(bsz, self.d_model), x_t.dtype))
        return DeltaStepOutput(readout, s_next, alpha, beta, k_norm, q_norm, surprise)

    def forward(self, x: torch.Tensor, state: torch.Tensor | None = None, *, mask: torch.Tensor | None = None, update: bool = True) -> DeltaSequenceOutput:
        """Process a single turn ``[B, d]`` or multi-turn sequence ``[B, T, d]``."""
        if x.ndim == 2:
            m2 = as_bool_mask(mask, (x.shape[0],), x.device, "mask")
            x_safe = zero_masked(x, m2)
            so = self.step(x_safe, state, update=update, update_mask=m2)
            ro = zero_masked(so.readout, m2)
            return DeltaSequenceOutput(ro, so.state, so.alpha, so.beta, so.k_norm, so.q_norm, so.surprise_delta)
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"x expected [B, d] or [B, T, d] with d={self.d_model}, got {tuple(x.shape)}")
        bsz, seq_len, _ = x.shape
        dev = x.device
        m3 = as_bool_mask(mask, (bsz, seq_len), dev, "mask")
        cur = self._prepare_state(state, bsz, dev)
        if seq_len == 0:
            eh = torch.empty((bsz, 0, self.n_heads), device=dev, dtype=torch.float32)
            dt = active_compute_dtype(x.dtype, dev)
            return DeltaSequenceOutput(torch.empty((bsz, 0, self.d_model), device=dev, dtype=dt), cur, eh, eh.clone(), eh.clone(), eh.clone(), torch.empty((bsz, 0), device=dev, dtype=torch.float32))

        xn = self.norm(zero_masked(x, m3))
        q_raw = self.w_q(xn).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        k_raw = self.w_k(xn).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        v_raw = self.w_v(xn).view(bsz, seq_len, self.n_heads, self.d_head).transpose(1, 2)
        a_log = self.w_alpha(xn).transpose(1, 2)  # [B, H, T]
        b_log = self.w_beta(xn).transpose(1, 2)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            q_hat, q_norm_h = _l2_norm_with_len(q_raw.float(), self.eps)
            k_hat, k_norm_h = _l2_norm_with_len(k_raw.float(), self.eps)
            v_f32 = v_raw.float()
            alpha_h = torch.sigmoid(a_log.float())
            beta_h = self.beta_scale * torch.sigmoid(b_log.float())
            if not update:
                cur_t = cur.transpose(-1, -2)
                deltas_h = v_f32 - alpha_h.unsqueeze(-1) * torch.matmul(k_hat, cur_t)
                reads_h = torch.matmul(q_hat, cur_t)
                s_final = cur
            elif seq_len >= 4:
                if m3 is not None:
                    mh = m3.unsqueeze(1)
                    a_eff = torch.where(mh, alpha_h, 1.0)
                    b_eff = torch.where(mh, beta_h, 0.0)
                else:
                    a_eff, b_eff = alpha_h, beta_h
                s_final, deltas_h, r_opt = _chunked_delta_scan(cur, k_hat, v_f32, a_eff, b_eff, q_hat=q_hat, chunk_size=self.chunk_size)
                assert r_opt is not None
                reads_h = r_opt
            else:
                d_list, r_list = [], []
                s_run = cur
                for t in range(seq_len):
                    a_t, b_t = alpha_h[:, :, t], beta_h[:, :, t]
                    k_t, v_t, q_t = k_hat[:, :, t], v_f32[:, :, t], q_hat[:, :, t]
                    s_dec = a_t[:, :, None, None] * s_run
                    d_t = v_t - torch.matmul(s_dec, k_t.unsqueeze(-1)).squeeze(-1)
                    s_cand = s_dec + b_t[:, :, None, None] * (d_t.unsqueeze(-1) * k_t.unsqueeze(-2))
                    s_run = torch.where(m3[:, t, None, None, None], s_cand, s_run) if m3 is not None else s_cand
                    d_list.append(d_t)
                    r_list.append(torch.matmul(s_run, q_t.unsqueeze(-1)).squeeze(-1))
                s_final = s_run
                deltas_h = torch.stack(d_list, dim=2)
                reads_h = torch.stack(r_list, dim=2)
            surprise = (deltas_h.norm(dim=-1) / (v_f32.norm(dim=-1) + self.eps)).mean(dim=1)  # [B, T]
            if m3 is not None:
                surprise = zero_masked(surprise, m3)
            alpha_t, beta_t = alpha_h.transpose(1, 2), beta_h.transpose(1, 2)
            k_norm_t, q_norm_t = k_norm_h.transpose(1, 2), q_norm_h.transpose(1, 2)
        flat_r = reads_h.transpose(1, 2).reshape(bsz, seq_len, self.d_model)
        readouts = zero_masked(self.w_o(_cast_dtype(flat_r, x.dtype)), m3)
        return DeltaSequenceOutput(readouts, s_final, alpha_t, beta_t, k_norm_t, q_norm_t, surprise)

    def read_only(self, queries: torch.Tensor, state: torch.Tensor | None) -> torch.Tensor:
        """Query ``state`` for ``M`` graph nodes ``[B, M, d]`` in parallel without mutating it."""
        sq = queries.ndim == 2
        q_3d = queries.unsqueeze(1) if sq else queries
        if q_3d.ndim != 3 or q_3d.shape[-1] != self.d_model:
            raise ValueError(f"queries expected [B, M, {self.d_model}], got {tuple(queries.shape)}")
        bsz, num_q, _ = q_3d.shape
        if state is None or num_q == 0:
            z = _zero_out(q_3d)
            return z.squeeze(1) if sq else z
        dev = q_3d.device
        q_raw = self.w_q(self.norm(q_3d)).view(bsz, num_q, self.n_heads, self.d_head).transpose(1, 2)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            s_f32 = self._prepare_state(state, bsz, dev)
            read = torch.matmul(_l2_norm(q_raw.float(), self.eps), s_f32.transpose(-1, -2))
        flat = read.transpose(1, 2).reshape(bsz, num_q, self.d_model)
        out = self.w_o(_cast_dtype(flat, q_3d.dtype))
        return out.squeeze(1) if sq else out


class _MaskedCrossAttention(nn.Module):
    """NO-RoPE multi-head cross-attention with NaN-free empty and all-False mask handling."""

    attn_scale: torch.Tensor

    def __init__(self, d_model: int, n_heads: int, *, d_head: int | None = None, qk_norm: bool = True, pre_norm: bool = False, kv_norm: bool = False, norm_type: str = "rmsnorm", norm_eps: float = 1e-6, dropout: float = 0.0, use_mup: bool = False, d_head_base: float = 32.0) -> None:
        super().__init__()
        self.d_model, self.n_heads = d_model, n_heads
        self.d_head = _resolve_head_dim(d_model, n_heads, d_head)
        init_sc = (math.sqrt(float(d_head_base)) / float(self.d_head)) if use_mup else (1.0 / math.sqrt(self.d_head))
        self.register_buffer("attn_scale", torch.tensor(init_sc, dtype=torch.float32), persistent=True)
        self.dropout = require_finite_float(dropout, "dropout", minimum=0.0, maximum=1.0, exclusive_max=True)
        self.q_norm = build_norm(norm_type, d_model, norm_eps) if pre_norm else None
        self.kv_norm = build_norm(norm_type, d_model, norm_eps) if kv_norm else None
        self.w_q, self.w_k, self.w_v = (mark_hidden_linear(nn.Linear(d_model, d_model, bias=False)) for _ in range(3))
        self.w_o = mark_residual_proj(nn.Linear(d_model, d_model, bias=False))
        self.qk_norm = QKNorm(self.d_head, eps=norm_eps, norm_type=norm_type) if qk_norm else None

    @property
    def scale(self) -> float:
        return float(self.attn_scale.item())

    def set_mup_attention_scale(self, use_mup: bool, *, d_base: float = 128.0, d_head_base: float = 32.0) -> None:
        _ = d_base
        val = (math.sqrt(float(d_head_base)) / float(self.d_head)) if use_mup else (1.0 / math.sqrt(self.d_head))
        with torch.no_grad():
            self.attn_scale.fill_(val)

    def _attend(self, queries: torch.Tensor, memory: torch.Tensor | None, memory_mask: torch.Tensor | None, query_mask: torch.Tensor | None, mask_name: str) -> torch.Tensor:
        if queries.ndim != 3 or queries.shape[-1] != self.d_model:
            raise ValueError(f"queries expected [B, M, {self.d_model}], got {tuple(queries.shape)}")
        bsz, num_q, _ = queries.shape
        dev = queries.device
        qm = as_bool_mask(query_mask, (bsz, num_q), dev, "query_mask")
        km: torch.Tensor | None = None
        if memory is not None:
            if memory.ndim != 3 or memory.shape[0] != bsz or memory.shape[-1] != self.d_model:
                raise ValueError(f"memory expected [{bsz}, K, {self.d_model}], got {tuple(memory.shape)}")
            km = as_bool_mask(memory_mask, (bsz, memory.shape[1]), dev, mask_name)
        if memory is None or memory.shape[1] == 0 or num_q == 0:
            return _zero_out(queries, qm)
        num_k = memory.shape[1]
        q_c = zero_masked(queries, qm)
        mem_c = zero_masked(memory, km)
        q_in = self.q_norm(q_c) if self.q_norm is not None else q_c
        kv_in = self.kv_norm(mem_c) if self.kv_norm is not None else mem_c
        q = self.w_q(q_in).view(bsz, num_q, self.n_heads, self.d_head).transpose(1, 2)
        k = self.w_k(kv_in).view(bsz, num_k, self.n_heads, self.d_head).transpose(1, 2)
        v = self.w_v(kv_in).view(bsz, num_k, self.n_heads, self.d_head).transpose(1, 2)
        if self.qk_norm is not None:
            q, k = self.qk_norm(q, k)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.attn_scale.to(device=dev, dtype=torch.float32)
            if km is not None:
                has_valid = km.any(dim=-1, keepdim=True)
                safe_km = km.clone()
                safe_km[:, 0] = safe_km[:, 0] | ~has_valid[:, 0]
                scores = scores.masked_fill(~safe_km[:, None, None, :], float("-inf"))
                weights = torch.softmax(scores, dim=-1) * has_valid[:, None, None, :].float()
            else:
                weights = torch.softmax(scores, dim=-1)
            if self.dropout > 0.0 and self.training:
                weights = F.dropout(weights, p=self.dropout, training=True)
            ctx = torch.matmul(weights, v.float())
        out = self.w_o(_cast_dtype(ctx.transpose(1, 2).reshape(bsz, num_q, self.d_model), queries.dtype))
        return zero_masked(out, qm)


class LocalWindowCrossAttention(_MaskedCrossAttention):
    """NO-RoPE cross-attention over local conversation window ``M_local: [B, W, d]``."""

    def __init__(self, d_model: int, n_heads: int, *, d_head: int | None = None, window_size: int = 8, qk_norm: bool = True, pre_norm: bool = True, kv_norm: bool = False, norm_type: str = "rmsnorm", norm_eps: float = 1e-6, dropout: float = 0.0, use_mup: bool = False) -> None:
        self.window_size = require_strict_int(window_size, "window_size", minimum=0)
        super().__init__(d_model, n_heads, d_head=d_head, qk_norm=qk_norm, pre_norm=pre_norm, kv_norm=kv_norm, norm_type=norm_type, norm_eps=norm_eps, dropout=dropout, use_mup=use_mup)

    @classmethod
    def from_config(cls, cfg: EffectiveConfig | ModelConfig | None = None, *, pre_norm: bool = True, kv_norm: bool = False, use_mup: bool = False) -> LocalWindowCrossAttention:
        e = ensure_effective_config(cfg)
        return cls(e.preset.d_model, e.preset.n_heads, d_head=e.preset.d_head, window_size=e.memory.local_window_turns, qk_norm=e.reasoning.qk_norm, pre_norm=pre_norm, kv_norm=kv_norm, norm_type=e.reasoning.norm_type, norm_eps=e.reasoning.norm_eps, dropout=e.preset.reasoning_dropout, use_mup=use_mup)

    def forward(self, queries: torch.Tensor, m_local: torch.Tensor | None, local_mask: torch.Tensor | None = None, *, query_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._attend(queries, m_local, local_mask, query_mask, "local_mask")


class ExternalFactCrossAttention(_MaskedCrossAttention):
    """Exact permutation-equivariant/invariant cross-attention over ``M_ext: [B, K, d]``."""

    def __init__(self, d_model: int, n_heads: int, *, d_head: int | None = None, max_facts: int | None = 24, qk_norm: bool = True, pre_norm: bool = False, kv_norm: bool = False, norm_type: str = "rmsnorm", norm_eps: float = 1e-6, dropout: float = 0.0, use_mup: bool = False) -> None:
        self.max_facts = None if max_facts is None else require_strict_int(max_facts, "max_facts", minimum=0)
        super().__init__(d_model, n_heads, d_head=d_head, qk_norm=qk_norm, pre_norm=pre_norm, kv_norm=kv_norm, norm_type=norm_type, norm_eps=norm_eps, dropout=dropout, use_mup=use_mup)

    @classmethod
    def from_config(cls, cfg: EffectiveConfig | ModelConfig | None = None, *, pre_norm: bool = False, kv_norm: bool = False, use_mup: bool = False) -> ExternalFactCrossAttention:
        e = ensure_effective_config(cfg)
        return cls(e.preset.d_model, e.preset.n_heads, d_head=e.preset.d_head, max_facts=e.memory.retrieval.max_total_facts, qk_norm=e.reasoning.qk_norm, pre_norm=pre_norm, kv_norm=kv_norm, norm_type=e.reasoning.norm_type, norm_eps=e.reasoning.norm_eps, dropout=e.preset.reasoning_dropout, use_mup=use_mup)

    def forward(self, queries: torch.Tensor, m_ext: torch.Tensor | None, ext_mask: torch.Tensor | None = None, *, query_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._attend(queries, m_ext, ext_mask, query_mask, "ext_mask")


class WorkingMemoryBuffer:
    """Lightweight per-session state holder for ``S_t``, rolling ``M_local``, and surprise EMA."""

    def __init__(self, d_model: int, n_heads: int, *, d_head: int | None = None, local_window_turns: int = 8, surprise_momentum: float = 0.5, batch_size: int = 1, state_dtype: str = "float32", snapshot_dtype: str = "bfloat16") -> None:
        self.d_model, self.n_heads = d_model, n_heads
        self.d_head = _resolve_head_dim(d_model, n_heads, d_head)
        self.local_window_turns = require_strict_int(local_window_turns, "local_window_turns", minimum=1)
        self.surprise_momentum = require_finite_float(surprise_momentum, "surprise_momentum", minimum=0.0, maximum=1.0, exclusive_max=True)
        self.batch_size = require_strict_int(batch_size, "batch_size", minimum=1)
        self.state_dtype = _chk_dtype(state_dtype, "state_dtype")
        self.snapshot_dtype = _chk_dtype(snapshot_dtype, "snapshot_dtype")
        self._turns: deque[torch.Tensor] = deque(maxlen=local_window_turns)
        self._seen_concepts: set[str] = set()
        self.delta_state: torch.Tensor | None = None
        self.reset()

    @classmethod
    def from_config(cls, cfg: EffectiveConfig | ModelConfig | None = None, *, batch_size: int = 1) -> WorkingMemoryBuffer:
        e = ensure_effective_config(cfg)
        return cls(e.preset.d_model, e.preset.n_heads, d_head=e.preset.d_head, local_window_turns=e.memory.local_window_turns, surprise_momentum=e.memory.surprise_momentum, batch_size=batch_size, state_dtype=e.state_dtype, snapshot_dtype=e.state_snapshot_dtype)

    def __len__(self) -> int:
        return len(self._turns)

    def _make_local_mask(self, valid: int) -> torch.Tensor:
        m = torch.zeros((self.batch_size, self.local_window_turns), dtype=torch.bool)
        m[:, :valid] = True
        return m

    def reset(self) -> None:
        self.delta_state, self.surprise_ema, self.turn_count = None, 0.0, 0
        self._turns.clear()
        self._seen_concepts.clear()
        self.local_mask = self._make_local_mask(0)

    def add_seen_concepts(self, cids: Iterable[str]) -> None:
        """Record unordered unique ``CONCEPT:*`` identifiers observed during the episode."""
        for cid in cids:
            if isinstance(cid, str) and cid.startswith("CONCEPT:") and len(cid) > 8:
                self._seen_concepts.add(cid)

    def seen_concepts(self) -> tuple[str, ...]:
        """Return lexicographically sorted unique ``CONCEPT:*`` IDs (destroying order/recency)."""
        return tuple(sorted(self._seen_concepts))

    def _validate_delta_state(self, state: torch.Tensor) -> torch.Tensor:
        if not isinstance(state, torch.Tensor):
            raise TypeError(f"delta_state must be a Tensor, got {type(state).__name__}")
        if not state.is_floating_point():
            raise ValueError(f"delta_state must have floating-point dtype, got {state.dtype}")
        raw = state.detach()
        t = raw.unsqueeze(0) if (raw.ndim == 3 and self.batch_size == 1) else raw
        expected = (self.batch_size, self.n_heads, self.d_head, self.d_head)
        if tuple(t.shape) != expected:
            raise ValueError(f"delta_state expected shape {expected}, got {tuple(t.shape)}")
        if not bool(torch.isfinite(t).all()):
            raise ValueError("delta_state contains NaN or Inf values")
        casted = t.to(dtype=_TORCH_DTYPES[self.state_dtype])
        if not bool(torch.isfinite(casted).all()):
            raise ValueError(f"delta_state overflows state_dtype={self.state_dtype!r}")
        return casted

    def set_delta_state(self, state: torch.Tensor | None) -> None:
        self.delta_state = None if state is None else self._validate_delta_state(state)

    def push_turn(self, turn_vec: torch.Tensor, surprise: float | torch.Tensor | None = None, *, delta_state: torch.Tensor | None = None) -> None:
        """Atomically validate all inputs before mutating buffer turns, surprise EMA, or state."""
        if not isinstance(turn_vec, torch.Tensor):
            raise TypeError(f"turn_vec must be a Tensor, got {type(turn_vec).__name__}")
        if not turn_vec.is_floating_point():
            raise ValueError(f"turn_vec must have floating-point dtype, got {turn_vec.dtype}")
        raw_vec = turn_vec.detach()
        vec = raw_vec.unsqueeze(0) if (raw_vec.ndim == 1 and self.batch_size == 1) else raw_vec
        if vec.ndim != 2 or tuple(vec.shape) != (self.batch_size, self.d_model):
            raise ValueError(f"turn_vec expected ({self.batch_size}, {self.d_model}), got {tuple(vec.shape)}")
        if not bool(torch.isfinite(vec).all()):
            raise ValueError("turn_vec contains NaN or Inf values")

        next_ema = self.surprise_ema
        if surprise is not None:
            if isinstance(surprise, torch.Tensor):
                if surprise.dtype == torch.bool or surprise.is_complex() or surprise.numel() == 0:
                    raise ValueError(f"surprise tensor must be non-empty real numeric, got {surprise.dtype} {tuple(surprise.shape)}")
                sd = surprise.detach()
                if not bool(torch.isfinite(sd).all()):
                    raise ValueError("surprise tensor contains NaN or Inf values")
                surp_f = require_finite_float(float(sd.float().mean().item()), "surprise")
            else:
                surp_f = require_finite_float(surprise, "surprise")
            next_ema = self.surprise_momentum * self.surprise_ema + (1.0 - self.surprise_momentum) * surp_f

        next_state = self._validate_delta_state(delta_state) if delta_state is not None else self.delta_state
        vec_copy = vec.clone()
        next_valid = min(len(self._turns) + 1, self.local_window_turns)
        next_mask = self._make_local_mask(next_valid)

        self._turns.append(vec_copy)
        self.local_mask = next_mask
        self.surprise_ema = next_ema
        self.delta_state = next_state
        self.turn_count += 1

    def get_local_window(self, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        t_dtype = torch.float32 if dtype is None else dtype
        dev: torch.device | str = (self._turns[-1].device if self._turns else torch.device("cpu")) if device is None else device
        m_local = torch.zeros((self.batch_size, self.local_window_turns, self.d_model), device=dev, dtype=t_dtype)
        if self._turns:
            m_local[:, : len(self._turns)] = torch.stack([t.to(device=dev, dtype=t_dtype) for t in self._turns], dim=1)
        return m_local, self.local_mask.to(device=dev)

    def delta_state_norm(self) -> float:
        return 0.0 if self.delta_state is None else float(self.delta_state.float().norm().item())

    def to_snapshot_bytes(self, *, dtype: str | None = None) -> bytes:
        snap = self.snapshot_dtype if dtype is None else dtype
        if self.delta_state is None:
            shape = (self.n_heads, self.d_head, self.d_head) if self.batch_size == 1 else (self.batch_size, self.n_heads, self.d_head, self.d_head)
            return pack_state_snapshot(torch.zeros(shape, dtype=torch.float32), dtype=snap)
        return pack_state_snapshot(self.delta_state.squeeze(0) if self.batch_size == 1 else self.delta_state, dtype=snap)

    def load_snapshot_bytes(self, blob: bytes | bytearray | memoryview, *, dtype: str | None = None, device: torch.device | str | None = None) -> torch.Tensor:
        self.delta_state = unpack_state_snapshot(blob, self.n_heads, self.d_head, dtype=self.snapshot_dtype if dtype is None else dtype, state_dtype=self.state_dtype, device=device, batch_size=self.batch_size)
        return self.delta_state
