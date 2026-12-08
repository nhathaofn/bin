"""Working memory: O(1) symmetric Gated Delta-Rule, local & external cross-attention."""

from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import VALID_CONCRETE_DTYPES, EffectiveConfig, ModelConfig
from src.core.layers import (
    QKNorm,
    build_norm,
    ensure_effective_config,
    mark_delta_bias,
    mark_hidden_linear,
    mark_residual_proj,
)
from src.utils import is_strict_int, is_strict_number

__all__ = [
    "DeltaSequenceOutput", "DeltaStepOutput", "ExternalFactCrossAttention",
    "GatedDeltaMemory", "LocalWindowCrossAttention", "WorkingMemoryBuffer",
    "pack_state_snapshot", "symmetric_delta_update", "transition_matrix", "unpack_state_snapshot",
]
_TORCH_DTYPES = {"float32": torch.float32, "float16": torch.float16, "bfloat16": torch.bfloat16}
_NP_SPEC: dict[str, tuple[str, type[np.generic]]] = {"bfloat16": ("<u2", np.uint16), "float16": ("<f2", np.float16), "float32": ("<f4", np.float32)}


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


def _chk_int(val: int, lo: int, name: str) -> int:
    if not is_strict_int(val) or val < lo:
        raise ValueError(f"{name} must be an int >= {lo}, got {val!r}")
    return val


def _chk_float(val: float, name: str, *, lo: float | None = None, hi: float | None = None, strict_lo: bool = False, strict_hi: bool = False) -> float:
    if not is_strict_number(val) or not math.isfinite(float(val)):
        raise ValueError(f"{name} must be finite, got {val!r}")
    x = float(val)
    if lo is not None and (x <= lo if strict_lo else x < lo):
        raise ValueError(f"{name} must be {'>' if strict_lo else '>='} {lo}, got {val!r}")
    if hi is not None and (x >= hi if strict_hi else x > hi):
        raise ValueError(f"{name} must be {'<' if strict_hi else '<='} {hi}, got {val!r}")
    return x


def _resolve_head_dim(d_model: int, n_heads: int, d_head: int | None) -> int:
    _chk_int(d_model, 1, "d_model")
    _chk_int(n_heads, 1, "n_heads")
    resolved = d_model // n_heads if d_head is None else _chk_int(d_head, 1, "d_head")
    if n_heads * resolved != d_model:
        raise ValueError(f"Require n_heads * d_head == d_model, got {(n_heads, resolved, d_model)}")
    return resolved


def _chk_dtype(dtype: str, name: str) -> str:
    if dtype not in VALID_CONCRETE_DTYPES:
        raise ValueError(f"Unsupported {name} {dtype!r}; expected {sorted(VALID_CONCRETE_DTYPES)}")
    return dtype


def _chk_mask(mask: torch.Tensor, expected: tuple[int, ...], name: str) -> torch.Tensor:
    if mask.dtype != torch.bool or tuple(mask.shape) != expected:
        raise ValueError(f"{name} must be bool with shape {expected}, got {mask.dtype} {tuple(mask.shape)}")
    return mask


def _bcast_gate(gate: torch.Tensor | float, ndim: int, device: torch.device) -> torch.Tensor:
    g = gate.to(device=device, dtype=torch.float32) if isinstance(gate, torch.Tensor) else torch.tensor(_chk_float(gate, "gate"), device=device, dtype=torch.float32)
    if g.ndim > ndim:
        raise ValueError(f"Gate rank {g.ndim} exceeds target rank {ndim}")
    return g.reshape(*g.shape, *([1] * (ndim - g.ndim)))


def _l2_norm(x: torch.Tensor, eps: float) -> torch.Tensor:
    return x / (x.norm(dim=-1, keepdim=True) + eps)


def _out_dtype(x: torch.Tensor) -> torch.dtype:
    return torch.get_autocast_dtype(x.device.type) if torch.is_autocast_enabled(x.device.type) else x.dtype


def _zero_out(x: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
    dt = _out_dtype(x)
    if not x.requires_grad:
        return torch.zeros(x.shape, device=x.device, dtype=dt)
    safe = torch.where(mask.to(device=x.device).unsqueeze(-1), x, 0.0) if mask is not None else x
    return safe.to(dtype=dt) * 0.0


def transition_matrix(k: torch.Tensor, alpha: torch.Tensor | float, beta: torch.Tensor | float, *, eps: float = 1e-6, normalize_key: bool = True) -> torch.Tensor:
    """Return symmetric float32 operator ``M_t = alpha * (I - beta * k k^T)`` (§4.3(4))."""
    _chk_float(eps, "eps", lo=0.0, strict_lo=True)
    with torch.amp.autocast(device_type=k.device.type, enabled=False):
        k_hat = _l2_norm(k.float(), eps) if normalize_key else k.float()
        eye = torch.eye(k_hat.shape[-1], device=k_hat.device, dtype=torch.float32)
        outer = k_hat.unsqueeze(-1) * k_hat.unsqueeze(-2)
        return _bcast_gate(alpha, k_hat.ndim + 1, k_hat.device) * (eye - _bcast_gate(beta, k_hat.ndim + 1, k_hat.device) * outer)


def symmetric_delta_update(state: torch.Tensor, k: torch.Tensor, v: torch.Tensor, alpha: torch.Tensor | float, beta: torch.Tensor | float, eps: float = 1e-6, *, normalize_key: bool = True) -> tuple[torch.Tensor, torch.Tensor]:
    """Symmetric ``float32`` Gated Delta-Rule update (§4.3(4)); returns ``(next_state, delta)``."""
    _chk_float(eps, "eps", lo=0.0, strict_lo=True)
    if state.ndim < 2 or state.shape[-1] != state.shape[-2]:
        raise ValueError(f"state must have shape [..., d_h, d_h], got {tuple(state.shape)}")
    with torch.amp.autocast(device_type=state.device.type, enabled=False):
        s_f32 = state.float()
        k_f32, v_f32 = k.to(device=s_f32.device, dtype=torch.float32), v.to(device=s_f32.device, dtype=torch.float32)
        k_hat = _l2_norm(k_f32, eps) if normalize_key else k_f32
        s_dec = _bcast_gate(alpha, s_f32.ndim, s_f32.device) * s_f32
        delta = v_f32 - torch.matmul(s_dec, k_hat.unsqueeze(-1)).squeeze(-1)
        return s_dec + _bcast_gate(beta, s_f32.ndim, s_f32.device) * (delta.unsqueeze(-1) * k_hat.unsqueeze(-2)), delta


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
    _chk_int(n_heads, 1, "n_heads")
    _chk_int(d_head, 1, "d_head")
    unit = n_heads * d_head * d_head * (4 if dtype == "float32" else 2)
    view = memoryview(blob)
    if batch_size is not None:
        if view.nbytes != _chk_int(batch_size, 1, "batch_size") * unit:
            raise ValueError(f"Expected {batch_size * unit} bytes, got {view.nbytes}")
        shape: tuple[int, ...] = (batch_size, n_heads, d_head, d_head)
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
    transition_matrix = staticmethod(transition_matrix)
    pack_state_snapshot = staticmethod(pack_state_snapshot)
    unpack_state_snapshot = staticmethod(unpack_state_snapshot)

    def __init__(self, d_model: int, n_heads: int, *, d_head: int | None = None, eps: float = 1e-6, alpha_init_bias: float = 2.2, beta_scale: float = 2.0, beta_init_bias: float = -1.9459, norm_type: str = "rmsnorm", norm_eps: float = 1e-6) -> None:
        super().__init__()
        self.d_model, self.n_heads = d_model, n_heads
        self.d_head = _resolve_head_dim(d_model, n_heads, d_head)
        self.eps = _chk_float(eps, "eps", lo=0.0, strict_lo=True)
        self.beta_scale = _chk_float(beta_scale, "beta_scale", lo=0.0, hi=2.0, strict_lo=True)
        self.alpha_init_bias = _chk_float(alpha_init_bias, "alpha_init_bias")
        self.beta_init_bias = _chk_float(beta_init_bias, "beta_init_bias")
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
        return torch.zeros((_chk_int(batch_size, 0, "batch_size"), self.n_heads, self.d_head, self.d_head), device=self.w_q.weight.device if device is None else device, dtype=torch.float32)

    def _prepare_state(self, state: torch.Tensor | None, bsz: int, device: torch.device) -> torch.Tensor:
        if state is None:
            return self.init_state(bsz, device=device)
        expected = (bsz, self.n_heads, self.d_head, self.d_head)
        if tuple(state.shape) != expected:
            raise ValueError(f"state expected shape {expected}, got {tuple(state.shape)}")
        return state.to(device=device, dtype=torch.float32)

    def step(self, x_t: torch.Tensor, state: torch.Tensor | None = None, *, update: bool = True, update_mask: torch.Tensor | None = None) -> DeltaStepOutput:
        """Process one turn ``[B, d]``; always updates ``state`` in ``float32``."""
        if x_t.ndim != 2 or x_t.shape[-1] != self.d_model:
            raise ValueError(f"x_t expected [B, {self.d_model}], got {tuple(x_t.shape)}")
        bsz = x_t.shape[0]
        m = _chk_mask(update_mask, (bsz,), "update_mask").to(device=x_t.device) if update_mask is not None else None
        xn = self.norm(torch.where(m.unsqueeze(-1), x_t, 0.0) if m is not None else x_t)
        q_raw, k_raw, v_raw = (proj(xn).view(bsz, self.n_heads, self.d_head) for proj in (self.w_q, self.w_k, self.w_v))
        a_log, b_log = self.w_alpha(xn), self.w_beta(xn)
        with torch.amp.autocast(device_type=x_t.device.type, enabled=False):
            s_prev = self._prepare_state(state, bsz, x_t.device)
            q_hat, k_hat, v_f32 = _l2_norm(q_raw.float(), self.eps), _l2_norm(k_raw.float(), self.eps), v_raw.float()
            alpha, beta = torch.sigmoid(a_log.float()), self.beta_scale * torch.sigmoid(b_log.float())
            s_cand, delta = symmetric_delta_update(s_prev, k_hat, v_f32, alpha, beta, self.eps, normalize_key=False)
            surprise = (delta.norm(dim=-1) / (v_f32.norm(dim=-1) + self.eps)).mean(dim=-1)
            s_next = s_prev if not update else (torch.where(m[:, None, None, None], s_cand, s_prev) if m is not None else s_cand)
            if m is not None:
                surprise = torch.where(m, surprise, 0.0)
            r_t = torch.matmul(s_next, q_hat.unsqueeze(-1)).squeeze(-1)
            k_norm, q_norm = k_hat.norm(dim=-1), q_hat.norm(dim=-1)
        return DeltaStepOutput(self.w_o(r_t.reshape(bsz, self.d_model).to(dtype=x_t.dtype)), s_next, alpha, beta, k_norm, q_norm, surprise)

    def forward(self, x: torch.Tensor, state: torch.Tensor | None = None, *, mask: torch.Tensor | None = None, update: bool = True) -> DeltaSequenceOutput:
        """Process a single turn ``[B, d]`` or multi-turn sequence ``[B, T, d]``."""
        if x.ndim == 2:
            m2 = _chk_mask(mask, (x.shape[0],), "mask").to(device=x.device) if mask is not None else None
            so = self.step(x, state, update=update, update_mask=m2)
            ro = torch.where(m2.unsqueeze(-1), so.readout, 0.0) if m2 is not None else so.readout
            return DeltaSequenceOutput(ro, so.state, so.alpha, so.beta, so.k_norm, so.q_norm, so.surprise_delta)
        if x.ndim != 3 or x.shape[-1] != self.d_model:
            raise ValueError(f"x expected [B, d] or [B, T, d] with d={self.d_model}, got {tuple(x.shape)}")
        bsz, seq_len, _ = x.shape
        m3 = _chk_mask(mask, (bsz, seq_len), "mask").to(device=x.device) if mask is not None else None
        cur = self._prepare_state(state, bsz, x.device)
        if seq_len == 0:
            eh = torch.empty((bsz, 0, self.n_heads), device=x.device, dtype=torch.float32)
            return DeltaSequenceOutput(torch.empty((bsz, 0, self.d_model), device=x.device, dtype=_out_dtype(x)), cur, eh, eh.clone(), eh.clone(), eh.clone(), torch.empty((bsz, 0), device=x.device, dtype=torch.float32))
        steps, readouts = [], []
        for t in range(seq_len):
            sm = m3[:, t] if m3 is not None else None
            so = self.step(x[:, t], cur, update=update, update_mask=sm)
            cur = so.state
            readouts.append(torch.where(sm.unsqueeze(-1), so.readout, 0.0) if sm is not None else so.readout)
            steps.append(so)
        return DeltaSequenceOutput(torch.stack(readouts, dim=1), cur, *(torch.stack([getattr(s, f) for s in steps], dim=1) for f in ("alpha", "beta", "k_norm", "q_norm", "surprise_delta")))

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
        q_raw = self.w_q(self.norm(q_3d)).view(bsz, num_q, self.n_heads, self.d_head).transpose(1, 2)
        with torch.amp.autocast(device_type=q_3d.device.type, enabled=False):
            read = torch.matmul(_l2_norm(q_raw.float(), self.eps), self._prepare_state(state, bsz, q_3d.device).transpose(-1, -2))
        out = self.w_o(read.transpose(1, 2).reshape(bsz, num_q, self.d_model).to(dtype=q_3d.dtype))
        return out.squeeze(1) if sq else out


class _MaskedCrossAttention(nn.Module):
    """NO-RoPE multi-head cross-attention with NaN-free empty and all-False mask handling."""

    def __init__(self, d_model: int, n_heads: int, *, d_head: int | None = None, qk_norm: bool = True, pre_norm: bool = False, kv_norm: bool = False, norm_type: str = "rmsnorm", norm_eps: float = 1e-6, dropout: float = 0.0) -> None:
        super().__init__()
        self.d_model, self.n_heads = d_model, n_heads
        self.d_head = _resolve_head_dim(d_model, n_heads, d_head)
        self.scale = 1.0 / math.sqrt(self.d_head)
        self.dropout = _chk_float(dropout, "dropout", lo=0.0, hi=1.0, strict_hi=True)
        self.q_norm = build_norm(norm_type, d_model, norm_eps) if pre_norm else None
        self.kv_norm = build_norm(norm_type, d_model, norm_eps) if kv_norm else None
        self.w_q, self.w_k, self.w_v = (mark_hidden_linear(nn.Linear(d_model, d_model, bias=False)) for _ in range(3))
        self.w_o = mark_residual_proj(nn.Linear(d_model, d_model, bias=False))
        self.qk_norm = QKNorm(self.d_head, eps=norm_eps, norm_type=norm_type) if qk_norm else None

    def _attend(self, queries: torch.Tensor, memory: torch.Tensor | None, memory_mask: torch.Tensor | None, query_mask: torch.Tensor | None, mask_name: str) -> torch.Tensor:
        if queries.ndim != 3 or queries.shape[-1] != self.d_model:
            raise ValueError(f"queries expected [B, M, {self.d_model}], got {tuple(queries.shape)}")
        bsz, num_q, _ = queries.shape
        qm = _chk_mask(query_mask, (bsz, num_q), "query_mask").to(device=queries.device) if query_mask is not None else None
        if memory is not None:
            if memory.ndim != 3 or memory.shape[0] != bsz or memory.shape[-1] != self.d_model:
                raise ValueError(f"memory expected [{bsz}, K, {self.d_model}], got {tuple(memory.shape)}")
            if memory_mask is not None:
                _chk_mask(memory_mask, (bsz, memory.shape[1]), mask_name)
        if memory is None or memory.shape[1] == 0 or num_q == 0:
            return _zero_out(queries, qm)
        num_k = memory.shape[1]
        km = memory_mask.to(device=queries.device) if memory_mask is not None else None
        q_c = torch.where(qm.unsqueeze(-1), queries, 0.0) if qm is not None else queries
        mem_c = torch.where(km.unsqueeze(-1), memory, 0.0) if km is not None else memory
        q_in = self.q_norm(q_c) if self.q_norm is not None else q_c
        kv_in = self.kv_norm(mem_c) if self.kv_norm is not None else mem_c
        q = self.w_q(q_in).view(bsz, num_q, self.n_heads, self.d_head).transpose(1, 2)
        k, v = (p(kv_in).view(bsz, num_k, self.n_heads, self.d_head).transpose(1, 2) for p in (self.w_k, self.w_v))
        if self.qk_norm is not None:
            q, k = self.qk_norm(q, k)
        with torch.amp.autocast(device_type=queries.device.type, enabled=False):
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.scale
            if km is not None:
                has_valid = km.any(dim=-1, keepdim=True)
                col0 = torch.zeros_like(km)
                col0[:, 0] = True
                scores = scores.masked_fill(~(km | (~has_valid & col0))[:, None, None, :], float("-inf"))
                weights = torch.softmax(scores, dim=-1) * has_valid[:, None, None, :].float()
            else:
                weights = torch.softmax(scores, dim=-1)
            if self.dropout > 0.0 and self.training:
                weights = F.dropout(weights, p=self.dropout, training=True)
            ctx = torch.matmul(weights, v.float())
        out = self.w_o(ctx.transpose(1, 2).reshape(bsz, num_q, self.d_model).to(dtype=queries.dtype))
        return torch.where(qm.unsqueeze(-1), out, 0.0) if qm is not None else out


class LocalWindowCrossAttention(_MaskedCrossAttention):
    """NO-RoPE cross-attention over local conversation window ``M_local: [B, W, d]``."""

    def __init__(self, d_model: int, n_heads: int, *, d_head: int | None = None, window_size: int = 8, qk_norm: bool = True, pre_norm: bool = True, kv_norm: bool = False, norm_type: str = "rmsnorm", norm_eps: float = 1e-6, dropout: float = 0.0) -> None:
        self.window_size = _chk_int(window_size, 0, "window_size")
        super().__init__(d_model, n_heads, d_head=d_head, qk_norm=qk_norm, pre_norm=pre_norm, kv_norm=kv_norm, norm_type=norm_type, norm_eps=norm_eps, dropout=dropout)

    @classmethod
    def from_config(cls, cfg: EffectiveConfig | ModelConfig | None = None, *, pre_norm: bool = True, kv_norm: bool = False) -> LocalWindowCrossAttention:
        e = ensure_effective_config(cfg)
        return cls(e.preset.d_model, e.preset.n_heads, d_head=e.preset.d_head, window_size=e.memory.local_window_turns, qk_norm=e.reasoning.qk_norm, pre_norm=pre_norm, kv_norm=kv_norm, norm_type=e.reasoning.norm_type, norm_eps=e.reasoning.norm_eps, dropout=e.preset.reasoning_dropout)

    def forward(self, queries: torch.Tensor, m_local: torch.Tensor | None, local_mask: torch.Tensor | None = None, *, query_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._attend(queries, m_local, local_mask, query_mask, "local_mask")


class ExternalFactCrossAttention(_MaskedCrossAttention):
    """Exact permutation-equivariant/invariant cross-attention over ``M_ext: [B, K, d]``."""

    def __init__(self, d_model: int, n_heads: int, *, d_head: int | None = None, max_facts: int | None = 24, qk_norm: bool = True, pre_norm: bool = False, kv_norm: bool = False, norm_type: str = "rmsnorm", norm_eps: float = 1e-6, dropout: float = 0.0) -> None:
        self.max_facts = None if max_facts is None else _chk_int(max_facts, 0, "max_facts")
        super().__init__(d_model, n_heads, d_head=d_head, qk_norm=qk_norm, pre_norm=pre_norm, kv_norm=kv_norm, norm_type=norm_type, norm_eps=norm_eps, dropout=dropout)

    @classmethod
    def from_config(cls, cfg: EffectiveConfig | ModelConfig | None = None, *, pre_norm: bool = False, kv_norm: bool = False) -> ExternalFactCrossAttention:
        e = ensure_effective_config(cfg)
        return cls(e.preset.d_model, e.preset.n_heads, d_head=e.preset.d_head, max_facts=e.memory.retrieval.max_total_facts, qk_norm=e.reasoning.qk_norm, pre_norm=pre_norm, kv_norm=kv_norm, norm_type=e.reasoning.norm_type, norm_eps=e.reasoning.norm_eps, dropout=e.preset.reasoning_dropout)

    def forward(self, queries: torch.Tensor, m_ext: torch.Tensor | None, ext_mask: torch.Tensor | None = None, *, query_mask: torch.Tensor | None = None) -> torch.Tensor:
        return self._attend(queries, m_ext, ext_mask, query_mask, "ext_mask")


class WorkingMemoryBuffer:
    """Lightweight per-session state holder for ``S_t``, rolling ``M_local``, and surprise EMA."""

    def __init__(self, d_model: int, n_heads: int, *, d_head: int | None = None, local_window_turns: int = 8, surprise_momentum: float = 0.5, batch_size: int = 1, state_dtype: str = "float32", snapshot_dtype: str = "bfloat16") -> None:
        self.d_model, self.n_heads = d_model, n_heads
        self.d_head = _resolve_head_dim(d_model, n_heads, d_head)
        self.local_window_turns = _chk_int(local_window_turns, 1, "local_window_turns")
        self.surprise_momentum = _chk_float(surprise_momentum, "surprise_momentum", lo=0.0, hi=1.0, strict_hi=True)
        self.batch_size = _chk_int(batch_size, 1, "batch_size")
        self.state_dtype, self.snapshot_dtype = _chk_dtype(state_dtype, "state_dtype"), _chk_dtype(snapshot_dtype, "snapshot_dtype")
        self._turns: deque[torch.Tensor] = deque(maxlen=local_window_turns)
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
        self.local_mask = self._make_local_mask(0)

    def set_delta_state(self, state: torch.Tensor | None) -> None:
        if state is None:
            self.delta_state = None
            return
        t = state.detach().unsqueeze(0) if (state.ndim == 3 and self.batch_size == 1) else state.detach()
        expected = (self.batch_size, self.n_heads, self.d_head, self.d_head)
        if tuple(t.shape) != expected:
            raise ValueError(f"delta_state expected shape {expected}, got {tuple(t.shape)}")
        self.delta_state = t.to(dtype=_TORCH_DTYPES[self.state_dtype])

    def push_turn(self, turn_vec: torch.Tensor, surprise: float | torch.Tensor | None = None, *, delta_state: torch.Tensor | None = None) -> None:
        vec = turn_vec.detach().unsqueeze(0) if (turn_vec.ndim == 1 and self.batch_size == 1) else turn_vec.detach()
        if vec.ndim != 2 or tuple(vec.shape) != (self.batch_size, self.d_model):
            raise ValueError(f"turn_vec expected ({self.batch_size}, {self.d_model}), got {tuple(vec.shape)}")
        self._turns.append(vec.clone())
        self.local_mask = self._make_local_mask(len(self._turns))
        if surprise is not None:
            raw = surprise.detach().float().mean().item() if isinstance(surprise, torch.Tensor) else surprise
            self.surprise_ema = self.surprise_momentum * self.surprise_ema + (1.0 - self.surprise_momentum) * _chk_float(raw, "surprise")
        if delta_state is not None:
            self.set_delta_state(delta_state)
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
