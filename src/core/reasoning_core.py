"""Recurrent reasoning core: permutation-equivariant graph attention, dual-state TRM/Huginn loop,
active retrieval head, JEPA latent world model, and adaptive halting gate.

Implements `docs/AI_RESEARCH_FOUNDATIONS.md` §3.2, §4.2, §4.3(3, 6, 8), and §4.6.
Strictly NO positional embeddings (no RoPE) are applied to graph slots or external facts.
"""

from __future__ import annotations

import copy
import math
from collections.abc import Callable
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import EffectiveConfig, HaltingConfig, ModelConfig
from src.core.layers import (
    MupScaleBufferMixin,
    QKNorm,
    SwiGLU,
    as_bool_mask,
    build_norm,
    ensure_effective_config,
    linear_f32,
    mark_hidden_linear,
    mark_readout_head,
    mark_residual_proj,
    mark_skip_init,
    masked_mean_pool,
    mup_dot_scale,
    zero_masked,
)
from src.core.working_memory import ExternalFactCrossAttention
from src.representation.graph import EdgeType, closed_vocab_sizes
from src.utils import require_finite_float, require_strict_int

if TYPE_CHECKING:
    from src.core.working_memory import GatedDeltaMemory, LocalWindowCrossAttention

ActiveRetrievalCallback = Callable[
    [int, "ActiveRetrievalOutput", torch.Tensor, torch.Tensor | None, torch.Tensor | None],
    tuple[torch.Tensor | None, torch.Tensor | None, int, dict[str, Any]],
]

__all__ = [
    "ActiveRetrievalCallback", "ActiveRetrievalHead", "ActiveRetrievalOutput",
    "EdgeBiasedGraphAttention", "HaltingGate", "LatentWorldModel", "ReasonSublayer",
    "ReasoningOutput", "RecurrentReasoningCore", "SharedReasonBlock", "sample_recurrent_depth",
]


@dataclass(frozen=True)
class ActiveRetrievalOutput:
    """Outputs of :class:`ActiveRetrievalHead` at one recurrent step (§3.2 & §4.2)."""

    g_ret: torch.Tensor  # [B, 1] float32 in (0, 1)
    gate_logits: torch.Tensor  # [B, 1] float32
    pi_slot: torch.Tensor  # [B, M] float32
    slot_logits: torch.Tensor  # [B, M] float32 (-inf on padded slots)
    pi_rel: torch.Tensor  # [B, N_E] float32
    rel_logits: torch.Tensor  # [B, N_E] float32
    pi_cand: torch.Tensor | None = None  # [B, M+K] float32 (None when m_ext is omitted)
    cand_logits: torch.Tensor | None = None  # [B, M+K] float32 (-inf on padded candidates)


@dataclass(frozen=True)
class ReasoningOutput:
    """Full trajectory & final state returned by :class:`RecurrentReasoningCore`."""

    z_final: torch.Tensor  # [B, M, d]
    y_final: torch.Tensor  # [B, M, d]
    steps_run: int
    no_grad_steps: int
    grad_steps: int
    state_deltas: torch.Tensor  # [B, R_run] float32
    q_logits_seq: torch.Tensor  # [B, R_run, 1] float32
    q_probs_seq: torch.Tensor  # [B, R_run, 1] float32
    ponder_lambdas_seq: torch.Tensor  # [B, R_run, 1] float32
    p_halt: torch.Tensor  # [B, 1] float32
    halted_at: torch.Tensor  # [B] int64 (1-based step index)
    active_ret_outputs: tuple[ActiveRetrievalOutput, ...]
    retrieval_hops: int
    retrieval_trace: tuple[dict[str, Any], ...]
    m_ext_final: torch.Tensor | None
    ext_mask_final: torch.Tensor | None

    @property
    def no_grad_steps_executed(self) -> int:
        return self.no_grad_steps

    @property
    def grad_steps_executed(self) -> int:
        return self.grad_steps


def sample_recurrent_depth(
    r_bar: float, sigma: float, r_max: int, *, r_min: int = 1, generator: torch.Generator | None = None
) -> int:
    """Huginn Log-Normal Poisson depth sampler (§4.3(6)): ``Poisson(exp(tau)) + 1`` clamped."""
    r_min_i = require_strict_int(r_min, "r_min", minimum=1)
    r_max_i = require_strict_int(r_max, "r_max", minimum=r_min_i)
    r_bar_f = require_finite_float(r_bar, "r_bar", minimum=0.0, exclusive_min=True)
    sigma_f = require_finite_float(sigma, "sigma", minimum=0.0)
    mu = math.log(r_bar_f) - 0.5 * (sigma_f ** 2)
    if sigma_f == 0.0:
        rate = torch.tensor(math.exp(mu), dtype=torch.float32)
    else:
        tau = mu + sigma_f * torch.randn((), dtype=torch.float32, generator=generator)
        rate = torch.exp(tau.clamp(min=-20.0, max=13.8))
    return max(r_min_i, min(r_max_i, int(torch.poisson(rate, generator=generator).item()) + 1))


class EdgeBiasedGraphAttention(nn.Module):
    """Exact permutation-equivariant relational graph self-attention (NO RoPE, §4.3(3))."""

    attn_scale: torch.Tensor

    def __init__(
        self, d_model: int, n_heads: int, *, num_edge_types: int | None = None,
        qk_norm: bool = True, norm_type: str = "rmsnorm", norm_eps: float = 1e-6, dropout: float = 0.0,
        use_mup: bool = False, d_head_base: float = 32.0,
    ) -> None:
        super().__init__()
        if d_model < 1 or n_heads < 1 or d_model % n_heads != 0 or not (0.0 <= dropout < 1.0):
            raise ValueError(f"Invalid d_model={d_model}, n_heads={n_heads}, dropout={dropout}")
        n_edges = closed_vocab_sizes()["EdgeType"] if num_edge_types is None else int(num_edge_types)
        if n_edges < 1:
            raise ValueError(f"num_edge_types must be >= 1, got {n_edges}")
        self.d_model, self.n_heads, self.d_head = int(d_model), int(n_heads), int(d_model) // int(n_heads)
        self.num_edge_types, self.no_edge_id = n_edges, int(EdgeType.NO_EDGE)
        init_sc = mup_dot_scale(self.d_head, d_head_base, use_mup)
        self.register_buffer("attn_scale", torch.tensor(init_sc, dtype=torch.float32), persistent=True)
        self.dropout = float(dropout)

        self.w_q = mark_hidden_linear(nn.Linear(self.d_model, self.d_model, bias=False))
        self.w_k = mark_hidden_linear(nn.Linear(self.d_model, self.d_model, bias=False))
        self.w_v = mark_hidden_linear(nn.Linear(self.d_model, self.d_model, bias=False))
        self.w_o = mark_residual_proj(nn.Linear(self.d_model, self.d_model, bias=False))
        self.qk_norm = QKNorm(self.d_head, eps=norm_eps, norm_type=norm_type) if qk_norm else None
        self.edge_bias = mark_skip_init(nn.Embedding(self.num_edge_types, self.n_heads))
        self.edge_val_embed = nn.Embedding(self.num_edge_types, self.d_head, padding_idx=self.no_edge_id)
        nn.init.zeros_(self.edge_bias.weight)
        nn.init.normal_(self.edge_val_embed.weight, mean=0.0, std=0.02)
        with torch.no_grad():
            self.edge_val_embed.weight[self.no_edge_id].zero_()

    @property
    def scale(self) -> float:
        return float(self.attn_scale.item())

    def set_mup_attention_scale(self, use_mup: bool, *, d_base: float = 128.0, d_head_base: float = 32.0) -> None:
        _ = d_base
        with torch.no_grad():
            self.attn_scale.fill_(mup_dot_scale(self.d_head, d_head_base, use_mup))

    def forward(
        self, u: torch.Tensor, e_type: torch.Tensor | None = None, node_mask: torch.Tensor | None = None
    ) -> torch.Tensor:
        if u.ndim != 3 or u.shape[-1] != self.d_model:
            raise ValueError(f"u expected [B, M, {self.d_model}], got {tuple(u.shape)}")
        bsz, m_nodes, _ = u.shape
        mask_b = as_bool_mask(node_mask, (bsz, m_nodes), u.device, "node_mask")
        if m_nodes == 0:
            return u * 0.0 if u.requires_grad else torch.zeros_like(u)
        if e_type is None:
            e_idx = torch.full((bsz, m_nodes, m_nodes), self.no_edge_id, device=u.device, dtype=torch.long)
        else:
            if tuple(e_type.shape) != (bsz, m_nodes, m_nodes):
                raise ValueError(f"e_type expected {(bsz, m_nodes, m_nodes)}, got {tuple(e_type.shape)}")
            e_idx = e_type if (e_type.device == u.device and e_type.dtype == torch.long) else e_type.to(device=u.device, dtype=torch.long)

        u_safe = zero_masked(u, mask_b)
        q = self.w_q(u_safe).view(bsz, m_nodes, self.n_heads, self.d_head).transpose(1, 2)
        k = self.w_k(u_safe).view(bsz, m_nodes, self.n_heads, self.d_head).transpose(1, 2)
        v = self.w_v(u_safe).view(bsz, m_nodes, self.n_heads, self.d_head).transpose(1, 2)
        if self.qk_norm is not None:
            q, k = self.qk_norm(q, k)

        with torch.amp.autocast(device_type=u.device.type, enabled=False):
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.attn_scale.to(device=u.device, dtype=torch.float32)
            scores = scores + self.edge_bias(e_idx).permute(0, 3, 1, 2).float()
            if mask_b is not None:
                key_ok = mask_b[:, None, None, :]
                has_key = mask_b.any(dim=-1)[:, None, None, None]
                safe = torch.where(has_key, scores.masked_fill(~key_ok, float("-inf")), torch.zeros_like(scores))
                alpha = F.softmax(safe, dim=-1) * key_ok.float() * mask_b[:, None, :, None].float()
            else:
                alpha = F.softmax(scores, dim=-1)
            if self.dropout > 0.0 and self.training:
                alpha = F.dropout(alpha, p=self.dropout, training=True)
            r_e = self.edge_val_embed(e_idx).float() * (e_idx != self.no_edge_id).unsqueeze(-1).float()
            merged = (torch.matmul(alpha, v.float()) + torch.einsum("bhij,bijd->bhid", alpha, r_e))
            merged = merged.transpose(1, 2).contiguous().view(bsz, m_nodes, self.d_model)

        return zero_masked(self.w_o(merged.to(dtype=u.dtype)), mask_b)


class ReasonSublayer(nn.Module):
    """Pre-Norm graph reasoning sublayer: EdgeAttn -> ExtFactCrossAttn -> SwiGLU."""

    def __init__(
        self, d_model: int, n_heads: int, d_ff: int, *, d_ff_override: int | None = None,
        num_edge_types: int | None = None, max_facts: int | None = None, qk_norm: bool = True,
        norm_type: str = "rmsnorm", norm_eps: float = 1e-6, dropout: float = 0.0, use_ext_cross_attn: bool = True,
        use_mup: bool = False,
    ) -> None:
        super().__init__()
        self.d_model, self.n_heads = int(d_model), int(n_heads)
        self.d_ff = int(d_ff if d_ff_override is None else d_ff_override)
        self.norm_graph = build_norm(norm_type, self.d_model, eps=norm_eps)
        self.graph_attn = EdgeBiasedGraphAttention(
            self.d_model, self.n_heads, num_edge_types=num_edge_types,
            qk_norm=qk_norm, norm_type=norm_type, norm_eps=norm_eps, dropout=dropout, use_mup=use_mup,
        )
        self.use_ext_cross_attn = bool(use_ext_cross_attn)
        self.norm_ext: nn.Module | None = build_norm(norm_type, self.d_model, eps=norm_eps) if use_ext_cross_attn else None
        self.ext_attn: ExternalFactCrossAttention | None = (
            ExternalFactCrossAttention(
                self.d_model, self.n_heads, max_facts=max_facts, qk_norm=qk_norm,
                pre_norm=False, kv_norm=False, norm_type=norm_type, norm_eps=norm_eps, dropout=dropout, use_mup=use_mup,
            ) if use_ext_cross_attn else None
        )
        self.norm_ffn = build_norm(norm_type, self.d_model, eps=norm_eps)
        self.ffn = SwiGLU(self.d_model, self.d_ff, dropout=dropout)

    @classmethod
    def from_config(
        cls, cfg: EffectiveConfig | ModelConfig | None = None, *, d_ff_override: int | None = None,
        use_ext_cross_attn: bool = True, use_mup: bool = False,
    ) -> ReasonSublayer:
        eff = ensure_effective_config(cfg)
        if eff.positional.reasoning_core != "none":
            raise ValueError(f"reasoning_core requires positional='none', got {eff.positional.reasoning_core!r}")
        return cls(
            eff.preset.d_model, eff.preset.n_heads, eff.preset.d_ff, d_ff_override=d_ff_override,
            max_facts=eff.memory.retrieval.max_total_facts, qk_norm=eff.reasoning.qk_norm,
            norm_type=eff.reasoning.norm_type, norm_eps=eff.reasoning.norm_eps,
            dropout=eff.preset.reasoning_dropout, use_ext_cross_attn=use_ext_cross_attn, use_mup=use_mup,
        )

    def forward(
        self, u: torch.Tensor, e_type: torch.Tensor | None = None, node_mask: torch.Tensor | None = None,
        m_ext: torch.Tensor | None = None, ext_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        mask_b = as_bool_mask(node_mask, (u.shape[0], u.shape[1]), u.device, "node_mask")
        u = zero_masked(u, mask_b)
        u = u + self.graph_attn(self.norm_graph(u), e_type, mask_b)
        if self.ext_attn is not None and self.norm_ext is not None and m_ext is not None:
            ext_b = as_bool_mask(ext_mask, (m_ext.shape[0], m_ext.shape[1]), u.device, "ext_mask")
            u = u + self.ext_attn(self.norm_ext(u), zero_masked(m_ext, ext_b), ext_b, query_mask=mask_b)
        return zero_masked(u + self.ffn(self.norm_ffn(u)), mask_b)


class SharedReasonBlock(nn.Module):
    """Weight-shared dual-state ``(Z_r, Y_r)`` reasoning block (§4.3(6), NO RoPE)."""

    _r_max_train: torch.Tensor

    def __init__(
        self, cfg: EffectiveConfig | ModelConfig | None = None, *, d_ff_override: int | None = None,
        num_sublayers: int | None = None, max_steps: int | None = None, r_max_train: int | None = None,
        use_ext_cross_attn: bool = True, use_mup: bool = False,
    ) -> None:
        super().__init__()
        eff = ensure_effective_config(cfg)
        if eff.positional.reasoning_core != "none":
            raise ValueError(f"SharedReasonBlock forbids RoPE; got {eff.positional.reasoning_core!r}")
        d, ntype, neps = eff.preset.d_model, eff.reasoning.norm_type, eff.reasoning.norm_eps
        n_sub = eff.preset.reason_sublayers if num_sublayers is None else int(num_sublayers)
        self.max_steps = max(32, eff.hardware.r_max_eval + 4) if max_steps is None else int(max_steps)
        rmt_raw = int(eff.hardware.r_max_train) if r_max_train is None else int(r_max_train)
        if n_sub < 1 or self.max_steps < 1 or rmt_raw < 1:
            raise ValueError(f"Invalid num_sublayers={n_sub}, max_steps={self.max_steps}, r_max_train={rmt_raw}")
        self._r_max_train_int = min(rmt_raw, self.max_steps)
        self.register_buffer("_r_max_train", torch.tensor(self._r_max_train_int, dtype=torch.long), persistent=True)
        self.d_model = d
        self.dual_state_zy = bool(eff.reasoning.dual_state_zy)
        self.use_input_injection = bool(eff.reasoning.input_injection)
        self.use_step_embeddings = bool(eff.reasoning.use_step_embeddings)
        self.sublayers = nn.ModuleList(
            [ReasonSublayer.from_config(eff, d_ff_override=d_ff_override, use_ext_cross_attn=use_ext_cross_attn, use_mup=use_mup) for _ in range(n_sub)]
        )
        self.w_inj: nn.Linear | None = mark_hidden_linear(nn.Linear(d, d, bias=False)) if self.use_input_injection else None
        self.w_y: nn.Linear | None = mark_hidden_linear(nn.Linear(d, d, bias=False)) if self.dual_state_zy else None
        self.step_embed: nn.Embedding | None = nn.Embedding(self.max_steps, d) if self.use_step_embeddings else None
        self.norm_u = build_norm(ntype, d, eps=neps)
        self.norm_y0 = build_norm(ntype, d, eps=neps)
        self.norm_y: nn.Module | None = build_norm(ntype, d, eps=neps) if self.dual_state_zy else None

    @property
    def r_max_train(self) -> int:
        """Trained recurrent step ceiling used to clamp ``step_embed`` indices during eval extrapolation."""
        return self._r_max_train_int

    @r_max_train.setter
    def r_max_train(self, value: int) -> None:
        val = min(require_strict_int(value, "r_max_train", minimum=1), self.max_steps)
        self._r_max_train_int = val
        with torch.no_grad():
            self._r_max_train.fill_(val)

    def _load_from_state_dict(
        self, state_dict: dict[str, Any], prefix: str, local_metadata: dict[str, Any],
        strict: bool, missing_keys: list[str], unexpected_keys: list[str], error_msgs: list[str],
    ) -> None:
        super()._load_from_state_dict(state_dict, prefix, local_metadata, strict, missing_keys, unexpected_keys, error_msgs)
        self._r_max_train_int = min(self.max_steps, max(1, int(self._r_max_train.item())))

    def init_states(self, x_node: torch.Tensor, node_mask: torch.Tensor | None = None) -> tuple[torch.Tensor, torch.Tensor]:
        """Initialize ``Z_0 = 0`` and ``Y_0 = Norm(X_node)`` (§4.3(6))."""
        mask_b = as_bool_mask(node_mask, (x_node.shape[0], x_node.shape[1]), x_node.device, "node_mask")
        x_safe = zero_masked(x_node, mask_b)
        return torch.zeros_like(x_safe), zero_masked(self.norm_y0(x_safe), mask_b)

    def apply_sublayers(
        self, u: torch.Tensor, e_type: torch.Tensor | None = None, node_mask: torch.Tensor | None = None,
        m_ext: torch.Tensor | None = None, ext_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        h = u
        for layer in self.sublayers:
            h = layer(h, e_type, node_mask, m_ext, ext_mask)
        return h

    def forward(
        self, x_node: torch.Tensor, z_prev: torch.Tensor, y_prev: torch.Tensor, step_idx: int,
        e_type: torch.Tensor | None = None, *, node_mask: torch.Tensor | None = None,
        m_ext: torch.Tensor | None = None, ext_mask: torch.Tensor | None = None,
        wm_ctx: torch.Tensor | None = None, x_inj_cached: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """Run one dual-state (or single-state fallback) refinement step (1-based ``step_idx``).

        Working-memory readout ``wm_ctx`` feeds ``U_r`` only (not directly into ``Y_r``): ``U_r``
        immediately produces ``Z_r``, which enters ``Y_r = apply_sublayers(norm_y(Y_{r-1} + Z_r))``
        within the same step, matching §4.3(6) without double-injecting the same readout.
        """
        mask_b = as_bool_mask(node_mask, (x_node.shape[0], x_node.shape[1]), x_node.device, "node_mask")
        z_s, y_s = zero_masked(z_prev, mask_b), zero_masked(y_prev, mask_b)
        acc = z_s
        if self.w_inj is not None:
            acc = acc + (x_inj_cached if x_inj_cached is not None else self.w_inj(zero_masked(x_node, mask_b)))
        elif step_idx == 1 and not self.dual_state_zy:
            acc = acc + zero_masked(x_node, mask_b)
        if self.dual_state_zy and self.w_y is not None:
            acc = acc + self.w_y(y_s)
        if self.step_embed is not None:
            max_idx = (self.max_steps - 1) if self.training else (self._r_max_train_int - 1)
            idx = min(max(int(step_idx) - 1, 0), max_idx)
            sw = self.step_embed.weight[idx]
            acc = acc + (sw if sw.dtype == acc.dtype else sw.to(dtype=acc.dtype)).view(1, 1, -1)
        if wm_ctx is not None:
            wm_t = wm_ctx if (wm_ctx.device == acc.device and wm_ctx.dtype == acc.dtype) else wm_ctx.to(device=acc.device, dtype=acc.dtype)
            acc = acc + zero_masked(wm_t, mask_b)

        z_r = self.apply_sublayers(zero_masked(self.norm_u(acc), mask_b), e_type, mask_b, m_ext, ext_mask)
        if self.dual_state_zy and self.norm_y is not None:
            y_r = self.apply_sublayers(zero_masked(self.norm_y(y_s + z_r), mask_b), e_type, mask_b, m_ext, ext_mask)
        else:
            y_r = z_r
        return z_r, y_r


class ActiveRetrievalHead(MupScaleBufferMixin, nn.Module):
    """Mid-loop gate + bridge-slot pointer + relation query head (§3.2; ``81,665`` params on ``bin-base``)."""

    slot_scale: torch.Tensor

    def __init__(self, d_model: int, *, num_edge_types: int | None = None, scale_slot_logits: bool = True, use_mup: bool = False, d_base: float = 128.0) -> None:
        super().__init__()
        n_edges = closed_vocab_sizes()["EdgeType"] if num_edge_types is None else int(num_edge_types)
        if d_model < 1 or n_edges < 1:
            raise ValueError(f"Invalid d_model={d_model}, num_edge_types={n_edges}")
        self.d_model, self.num_edge_types = int(d_model), n_edges
        self.scale_slot_logits = bool(scale_slot_logits)
        init_ss = mup_dot_scale(self.d_model, d_base, use_mup) if self.scale_slot_logits else 1.0
        self.register_buffer("slot_scale", torch.tensor(init_ss, dtype=torch.float32), persistent=True)
        self._init_mup_logit_scale(1.0)
        self.gate_proj = mark_readout_head(nn.Linear(self.d_model, 1, bias=True))
        self.bridge_proj = mark_hidden_linear(nn.Linear(self.d_model, self.d_model, bias=False))
        self.rel_proj = mark_readout_head(nn.Linear(self.d_model, self.num_edge_types, bias=False))

    def set_mup_attention_scale(self, use_mup: bool, *, d_base: float = 128.0, d_head_base: float = 32.0) -> None:
        _ = d_head_base
        val = mup_dot_scale(self.d_model, d_base, use_mup) if self.scale_slot_logits else 1.0
        with torch.no_grad():
            self.slot_scale.fill_(val)

    def forward(
        self,
        z_r: torch.Tensor,
        node_mask: torch.Tensor | None = None,
        *,
        m_ext: torch.Tensor | None = None,
        ext_mask: torch.Tensor | None = None,
    ) -> ActiveRetrievalOutput:
        if z_r.ndim != 3 or z_r.shape[-1] != self.d_model:
            raise ValueError(f"z_r expected [B, M, {self.d_model}], got {tuple(z_r.shape)}")
        bsz, m_nodes, _ = z_r.shape
        mask_b = as_bool_mask(node_mask, (bsz, m_nodes), z_r.device, "node_mask")
        ext_b: torch.Tensor | None = None
        k_ext = 0
        if m_ext is not None:
            if m_ext.ndim != 3 or m_ext.shape[0] != bsz or m_ext.shape[-1] != self.d_model:
                raise ValueError(f"m_ext expected [{bsz}, K, {self.d_model}], got {tuple(m_ext.shape)}")
            k_ext = int(m_ext.shape[1])
            ext_b = as_bool_mask(ext_mask, (bsz, k_ext), z_r.device, "ext_mask")
        with torch.amp.autocast(device_type=z_r.device.type, enabled=False):
            z_f = zero_masked(z_r.float(), mask_b)
            pooled = masked_mean_pool(z_f, mask_b)
            scale = self.mup_logit_scale
            gate_logits = linear_f32(self.gate_proj, pooled, scale=scale)
            need_q = m_nodes > 0 or k_ext > 0
            q_b = linear_f32(self.bridge_proj, pooled) if need_q else None
            ss = self.slot_scale.to(device=z_r.device, dtype=torch.float32)
            if m_nodes == 0:
                slot_logits = torch.empty((bsz, 0), device=z_r.device, dtype=torch.float32)
                pi_slot = slot_logits.clone()
            else:
                assert q_b is not None
                raw = torch.bmm(z_f, q_b.unsqueeze(-1)).squeeze(-1) * ss
                if mask_b is not None:
                    slot_logits = raw.masked_fill(~mask_b, float("-inf"))
                    safe = torch.where(mask_b.any(dim=-1, keepdim=True), slot_logits, torch.zeros_like(raw))
                    pi_slot = F.softmax(safe, dim=-1) * mask_b.float()
                else:
                    slot_logits, pi_slot = raw, F.softmax(raw, dim=-1)
            pi_cand: torch.Tensor | None = None
            cand_logits: torch.Tensor | None = None
            if m_ext is not None:
                if k_ext == 0:
                    cand_logits, pi_cand = slot_logits, pi_slot
                else:
                    assert q_b is not None
                    m_f = zero_masked(m_ext.to(device=z_r.device, dtype=torch.float32), ext_b)
                    ext_raw = torch.bmm(m_f, q_b.unsqueeze(-1)).squeeze(-1) * ss
                    ext_logits = ext_raw.masked_fill(~ext_b, float("-inf")) if ext_b is not None else ext_raw
                    cand_logits = torch.cat([slot_logits, ext_logits], dim=-1)
                    if mask_b is not None or ext_b is not None:
                        nm_f = torch.ones((bsz, m_nodes), device=z_r.device, dtype=torch.bool) if mask_b is None else mask_b
                        em_f = torch.ones((bsz, k_ext), device=z_r.device, dtype=torch.bool) if ext_b is None else ext_b
                        cmask = torch.cat([nm_f, em_f], dim=-1)
                        cand_logits = cand_logits.masked_fill(~cmask, float("-inf"))
                        safe_c = torch.where(cmask.any(dim=-1, keepdim=True), cand_logits, torch.zeros_like(cand_logits))
                        pi_cand = F.softmax(safe_c, dim=-1) * cmask.float()
                    else:
                        pi_cand = F.softmax(cand_logits, dim=-1)
            rel_logits = linear_f32(self.rel_proj, pooled, scale=scale)
        return ActiveRetrievalOutput(
            torch.sigmoid(gate_logits), gate_logits, pi_slot, slot_logits, F.softmax(rel_logits, dim=-1), rel_logits,
            pi_cand=pi_cand, cand_logits=cand_logits,
        )


class LatentWorldModel(nn.Module):
    """JEPA latent transition predictor with stop-grad L2 loss (§4.3(8); ``528,896`` params on ``bin-base``)."""

    def __init__(
        self, d_model: int, d_ff: int, *, norm_type: str = "rmsnorm", norm_eps: float = 1e-6, ema_decay: float = 0.999
    ) -> None:
        super().__init__()
        if d_model < 1 or d_ff < 1 or not (0.0 < ema_decay < 1.0):
            raise ValueError(f"Invalid d_model={d_model}, d_ff={d_ff}, ema_decay={ema_decay}")
        self.d_model, self.d_ff, self.ema_decay = int(d_model), int(d_ff), float(ema_decay)
        self.norm_in = build_norm(norm_type, self.d_model, eps=norm_eps)
        self.w1 = mark_hidden_linear(nn.Linear(2 * self.d_model, self.d_ff, bias=False))
        self.w2 = mark_residual_proj(nn.Linear(self.d_ff, self.d_model, bias=False))
        self.norm_out = build_norm(norm_type, self.d_model, eps=norm_eps)

    @classmethod
    def from_config(cls, cfg: EffectiveConfig | ModelConfig | None = None, *, d_ff_override: int | None = None) -> LatentWorldModel:
        eff = ensure_effective_config(cfg)
        return cls(
            eff.preset.d_model, eff.preset.d_ff if d_ff_override is None else int(d_ff_override),
            norm_type=eff.reasoning.norm_type, norm_eps=eff.reasoning.norm_eps, ema_decay=eff.training.ema.decay,
        )

    def forward(self, z_t: torch.Tensor, a_t: torch.Tensor) -> torch.Tensor:
        if z_t.shape != a_t.shape or z_t.shape[-1] != self.d_model:
            raise ValueError(f"z_t and a_t must match [..., {self.d_model}], got {tuple(z_t.shape)} vs {tuple(a_t.shape)}")
        z_in = self.norm_in(z_t)
        return self.norm_out(z_t + self.w2(F.silu(self.w1(torch.cat([z_in, a_t.to(device=z_t.device, dtype=z_in.dtype)], dim=-1)))))

    @staticmethod
    def compute_jepa_loss(
        z_pred: torch.Tensor, z_target_ema: torch.Tensor, *, mask: torch.Tensor | None = None, eps: float = 1e-6
    ) -> torch.Tensor:
        """``||L2Norm(z_pred) - sg(L2Norm(z_target_ema))||_2^2`` in ``float32`` with explicit ``.detach()``."""
        if z_pred.shape != z_target_ema.shape:
            raise ValueError(f"z_pred {tuple(z_pred.shape)} != z_target_ema {tuple(z_target_ema.shape)}")
        eps_f = require_finite_float(eps, "eps", minimum=0.0, exclusive_min=True)
        with torch.amp.autocast(device_type=z_pred.device.type, enabled=False):
            mb = as_bool_mask(mask, tuple(z_pred.shape[:-1]), z_pred.device, "mask")
            pred_n = F.normalize(zero_masked(z_pred.float(), mb), p=2, dim=-1, eps=eps_f)
            tgt_n = F.normalize(zero_masked(z_target_ema.detach().float(), mb), p=2, dim=-1, eps=eps_f)
            sq = (pred_n - tgt_n).pow(2).sum(dim=-1)
            if mb is None:
                return sq.mean()
            return torch.where(mb, sq, torch.zeros_like(sq)).sum() / mb.float().sum().clamp_min(eps_f)

    def ema_target_copy(self) -> LatentWorldModel:
        target = copy.deepcopy(self).eval()
        for p in target.parameters():
            p.requires_grad_(False)
        return target

    @torch.no_grad()
    def update_ema_target(
        self, target: nn.Module, *, decay: float | None = None, step: int | None = None, warmup: bool = True
    ) -> float:
        mu = self.ema_decay if decay is None else float(decay)
        if warmup and step is not None:
            mu = min(mu, (1.0 + float(step)) / (10.0 + float(step)))
        for p_src, p_tgt in zip(self.parameters(), target.parameters(), strict=True):
            p_tgt.lerp_(p_src.detach().to(device=p_tgt.device, dtype=p_tgt.dtype), 1.0 - mu)
        return mu


class HaltingGate(MupScaleBufferMixin, nn.Module):
    """Dual-mode halting gate supporting ``convergence`` (default) and ``ponder_kl`` (ablation, §4.3(6))."""

    def __init__(self, d_model: int, halting_cfg: HaltingConfig) -> None:
        super().__init__()
        if d_model < 1:
            raise ValueError(f"d_model must be >= 1, got {d_model}")
        if halting_cfg.mode not in {"convergence", "ponder_kl"}:
            raise ValueError(f"Unsupported halting mode: {halting_cfg.mode!r}")
        self.d_model, self.halting_cfg, self.mode = int(d_model), halting_cfg, halting_cfg.mode
        self._init_mup_logit_scale(1.0)
        self.q_head: nn.Linear | None = mark_readout_head(nn.Linear(self.d_model, 1, bias=True)) if self.mode == "convergence" else None
        self.ponder_head: nn.Linear | None = mark_readout_head(nn.Linear(self.d_model, 1, bias=True)) if self.mode == "ponder_kl" else None

    def forward(
        self, z_r: torch.Tensor, y_r: torch.Tensor, node_mask: torch.Tensor | None = None
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask_b = as_bool_mask(node_mask, (z_r.shape[0], z_r.shape[1]), z_r.device, "node_mask")
        bsz = int(z_r.shape[0])
        with torch.amp.autocast(device_type=z_r.device.type, enabled=False):
            scale = self.mup_logit_scale
            if self.mode == "convergence":
                if self.q_head is None:
                    raise RuntimeError("HaltingGate.q_head is unavailable when mode='convergence'")
                q_logit = linear_f32(self.q_head, masked_mean_pool(y_r.float(), mask_b), scale=scale)
                return q_logit, torch.sigmoid(q_logit), torch.zeros((bsz, 1), device=z_r.device, dtype=torch.float32)
            if self.mode == "ponder_kl":
                if self.ponder_head is None:
                    raise RuntimeError("HaltingGate.ponder_head is unavailable when mode='ponder_kl'")
                ponder_lam = torch.sigmoid(linear_f32(self.ponder_head, masked_mean_pool(z_r.float(), mask_b), scale=scale))
                zeros = torch.zeros((bsz, 1), device=z_r.device, dtype=torch.float32)
                return zeros, zeros.clone(), ponder_lam
            raise ValueError(f"Unsupported halting mode: {self.mode!r}")

    @staticmethod
    def compute_state_delta(
        z_curr: torch.Tensor, z_prev: torch.Tensor, node_mask: torch.Tensor | None = None, eps: float = 1e-6
    ) -> torch.Tensor:
        """Relative Frobenius delta ``||Z_r - Z_{r-1}||_F / (||Z_r||_F + eps)`` in ``float32``."""
        if z_curr.shape != z_prev.shape:
            raise ValueError(f"z_curr {tuple(z_curr.shape)} != z_prev {tuple(z_prev.shape)}")
        eps_f = require_finite_float(eps, "eps", minimum=0.0, exclusive_min=True)
        with torch.amp.autocast(device_type=z_curr.device.type, enabled=False):
            mb = as_bool_mask(node_mask, tuple(z_curr.shape[:-1]), z_curr.device, "node_mask")
            curr, prev = zero_masked(z_curr.float(), mb), zero_masked(z_prev.float(), mb)
            return torch.linalg.vector_norm((curr - prev).flatten(1), ord=2, dim=-1) / (
                torch.linalg.vector_norm(curr.flatten(1), ord=2, dim=-1) + eps_f
            )

    @staticmethod
    def compute_ponder_distribution(lambdas: torch.Tensor, *, add_remainder_to_last: bool = True) -> torch.Tensor:
        if lambdas.ndim != 2:
            raise ValueError(f"lambdas expected [B, R], got {tuple(lambdas.shape)}")
        bsz, steps = lambdas.shape
        if steps == 0:
            return torch.empty((bsz, 0), device=lambdas.device, dtype=torch.float32)
        lam = lambdas.float().clamp(0.0, 1.0)
        surv = (
            torch.ones_like(lam) if steps == 1
            else torch.cat([torch.ones((bsz, 1), device=lam.device), torch.cumprod(1.0 - lam[:, :-1], dim=-1)], dim=-1)
        )
        p = lam * surv
        if add_remainder_to_last:
            rem = (1.0 - p.sum(dim=-1, keepdim=True)).clamp(min=0.0)
            p = (p + rem) if steps == 1 else torch.cat([p[:, :-1], p[:, -1:] + rem], dim=-1)
        return p

    @staticmethod
    def ponder_kl_loss(lambdas: torch.Tensor, prior_lambda: float, *, eps: float = 1e-8) -> torch.Tensor:
        prior_f = require_finite_float(prior_lambda, "prior_lambda", minimum=0.0, maximum=1.0, exclusive_min=True, exclusive_max=True)
        eps_f = require_finite_float(eps, "eps", minimum=0.0, exclusive_min=True)
        p = HaltingGate.compute_ponder_distribution(lambdas, add_remainder_to_last=True)
        q = HaltingGate.compute_ponder_distribution(torch.full_like(p, prior_f), add_remainder_to_last=True)
        return (p * (torch.log(p.clamp(min=eps_f)) - torch.log(q.clamp(min=eps_f)))).sum(dim=-1).mean()

    def update_eval_halting(
        self, step_idx: int, delta_r: torch.Tensor, q_prob: torch.Tensor, ponder_lambda: torch.Tensor, *,
        halted: torch.Tensor, halted_at: torch.Tensor, stable_counts: torch.Tensor,
        surv_prob: torch.Tensor, cum_halt_prob: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        if self.mode == "convergence":
            if step_idx >= 2:
                cond = (delta_r < self.halting_cfg.state_delta_tol) & (q_prob.squeeze(-1) >= 0.5)
                next_stable = torch.where(cond, stable_counts + 1, torch.zeros_like(stable_counts))
            else:
                next_stable = stable_counts
            newly = (~halted) & (next_stable >= self.halting_cfg.stability_steps)
            next_surv, next_cum = surv_prob, cum_halt_prob
        elif self.mode == "ponder_kl":
            lam = ponder_lambda.squeeze(-1)
            next_cum, next_surv, next_stable = cum_halt_prob + lam * surv_prob, surv_prob * (1.0 - lam), stable_counts
            newly = (~halted) & (next_cum >= self.halting_cfg.ponder_halt_threshold)
        else:
            raise ValueError(f"Unsupported halting mode: {self.mode!r}")
        return newly, halted | newly, torch.where(newly, torch.full_like(halted_at, int(step_idx)), halted_at), next_stable, next_surv, next_cum


class RecurrentReasoningCore(nn.Module):
    """Weight-shared recurrent loop with TBPTT, depth sampling, halting, and active retrieval."""

    def __init__(
        self, cfg: EffectiveConfig | ModelConfig | None = None, *, d_ff_override: int | None = None,
        world_model_d_ff_override: int | None = None,
        use_active_retrieval: bool = True, use_world_model: bool = True, use_ext_cross_attn: bool = True,
        use_mup: bool = False, d_base: float = 128.0,
    ) -> None:
        super().__init__()
        eff = ensure_effective_config(cfg)
        self.cfg, d = eff, eff.preset.d_model
        self.shared_block = SharedReasonBlock(eff, d_ff_override=d_ff_override, use_ext_cross_attn=use_ext_cross_attn, use_mup=use_mup)
        self.halting_gate = HaltingGate(d, eff.reasoning.halting)
        self.active_retrieval_head: ActiveRetrievalHead | None = ActiveRetrievalHead(d, use_mup=use_mup, d_base=d_base) if use_active_retrieval else None
        self.world_model: LatentWorldModel | None = (
            LatentWorldModel.from_config(eff, d_ff_override=world_model_d_ff_override) if use_world_model else None
        )
        ret = eff.memory.retrieval
        self.active_max_hops, self.active_step_k = int(ret.active_max_hops), int(ret.active_step_k)
        self.active_gate_threshold, self.max_total_facts = float(ret.active_gate_threshold), int(ret.max_total_facts)

    def _resolve_steps(self, fixed_steps: int | None, mean_depth: float | None, gen: torch.Generator | None) -> int:
        if fixed_steps is not None:
            return require_strict_int(fixed_steps, "fixed_steps", minimum=1)
        if self.training:
            r_max = self.cfg.hardware.r_max_train
            if self.cfg.reasoning.depth_sampling.enabled:
                r_bar = max(1.0, float(r_max) / 2.0) if mean_depth is None else require_finite_float(mean_depth, "mean_depth", minimum=0.0, exclusive_min=True)
                return sample_recurrent_depth(r_bar, self.cfg.reasoning.depth_sampling.sigma, r_max, generator=gen)
            return r_max
        return self.cfg.hardware.r_max_eval

    def _cap_ext(
        self, m_ext: torch.Tensor | None, ext_mask: torch.Tensor | None, bsz: int, device: torch.device
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        k_max = self.max_total_facts
        if m_ext is not None and m_ext.shape[1] > k_max:
            m_ext = m_ext[:, :k_max]
        if ext_mask is not None and ext_mask.shape[1] > k_max:
            ext_mask = ext_mask[:, :k_max]
        if ext_mask is not None and m_ext is not None:
            ext_mask = as_bool_mask(ext_mask, (bsz, m_ext.shape[1]), device, "ext_mask")
        return m_ext, ext_mask

    def _can_add_facts(self, m_ext: torch.Tensor | None, ext_mask: torch.Tensor | None) -> bool:
        if m_ext is None:
            return self.max_total_facts > 0
        if m_ext.shape[1] < self.max_total_facts:
            return True
        return ext_mask is not None and bool((ext_mask.to(torch.bool).sum(dim=1) < self.max_total_facts).any().item())

    def forward(
        self, x_node: torch.Tensor, e_type: torch.Tensor | None = None, *,
        node_mask: torch.Tensor | None = None, m_ext: torch.Tensor | None = None, ext_mask: torch.Tensor | None = None,
        fixed_steps: int | None = None, tbptt_steps_override: int | None = None, enable_halting: bool | None = None,
        enable_active_retrieval: bool = True, active_retrieval_fn: ActiveRetrievalCallback | None = None,
        local_window_attn: LocalWindowCrossAttention | None = None, m_local: torch.Tensor | None = None,
        local_mask: torch.Tensor | None = None, delta_memory: GatedDeltaMemory | None = None,
        delta_state: torch.Tensor | None = None, mean_depth: float | None = None,
        depth_generator: torch.Generator | None = None,
        force_active_retrieval_cb: bool = False,
    ) -> ReasoningOutput:
        if x_node.ndim != 3 or x_node.shape[-1] != self.cfg.preset.d_model:
            raise ValueError(f"x_node expected [B, M, {self.cfg.preset.d_model}], got {tuple(x_node.shape)}")
        bsz, m_nodes, _ = x_node.shape
        dev = x_node.device
        mask_b = as_bool_mask(node_mask, (bsz, m_nodes), dev, "node_mask")
        has_local = local_window_attn is not None and m_local is not None
        has_delta = delta_memory is not None and delta_state is not None
        loc_b = as_bool_mask(local_mask, (m_local.shape[0], m_local.shape[1]), dev, "local_mask") if (has_local and m_local is not None and local_mask is not None) else None
        m_local_safe = zero_masked(m_local, loc_b) if (has_local and m_local is not None) else None
        cur_m_ext, cur_ext_mask = self._cap_ext(m_ext, ext_mask, bsz, dev)
        if e_type is None:
            e_idx = torch.full((bsz, m_nodes, m_nodes), int(EdgeType.NO_EDGE), device=dev, dtype=torch.long) if m_nodes > 0 else None
        else:
            if tuple(e_type.shape) != (bsz, m_nodes, m_nodes):
                raise ValueError(f"e_type expected {(bsz, m_nodes, m_nodes)}, got {tuple(e_type.shape)}")
            e_idx = e_type if (e_type.device == dev and e_type.dtype == torch.long) else e_type.to(device=dev, dtype=torch.long)

        r_step = self._resolve_steps(fixed_steps, mean_depth, depth_generator)
        tbptt_k = self.cfg.reasoning.tbptt_steps if tbptt_steps_override is None else require_strict_int(tbptt_steps_override, "tbptt_steps_override", minimum=0)
        do_halt = (not self.training) and (fixed_steps is None) and self.cfg.variant.use_adaptive_recurrence if enable_halting is None else bool(enable_halting)
        want_ret = self.active_retrieval_head is not None and enable_active_retrieval
        can_halt_from = 2 if self.halting_gate.mode == "convergence" else 1

        outer_grad = torch.is_grad_enabled()
        n_no_grad = (r_step - tbptt_k) if (self.training and outer_grad and r_step > tbptt_k) else 0
        x_safe = zero_masked(x_node, mask_b)
        with torch.set_grad_enabled(outer_grad and n_no_grad == 0):
            z, y = self.shared_block.init_states(x_safe, mask_b)
            x_inj = self.shared_block.w_inj(x_safe) if self.shared_block.w_inj is not None else None

        deltas, q_logits_seq, q_probs_seq, ponder_seq = [], [], [], []
        ret_outputs: list[ActiveRetrievalOutput] = []
        ret_trace: list[dict[str, Any]] = []
        retrieval_hops = no_grad_exec = grad_exec = steps_run = 0

        if do_halt:
            halted = torch.zeros((bsz,), device=dev, dtype=torch.bool)
            halted_at = torch.full((bsz,), r_step, device=dev, dtype=torch.long)
            stable_counts = torch.zeros((bsz,), device=dev, dtype=torch.long)
            surv_prob = torch.ones((bsz,), device=dev, dtype=torch.float32)
            cum_halt = torch.zeros((bsz,), device=dev, dtype=torch.float32)
            frozen_z, frozen_y = z, y
            frozen_p_halt = torch.zeros((bsz, 1), device=dev, dtype=torch.float32)

        for r in range(1, r_step + 1):
            in_no_grad = r <= n_no_grad
            step_grad = outer_grad and not in_no_grad
            enter_grad = r == n_no_grad + 1 and n_no_grad > 0
            if enter_grad:
                z, y = z.detach(), y.detach()
            z_prev = z
            with torch.set_grad_enabled(step_grad):
                if enter_grad and self.shared_block.w_inj is not None:
                    x_inj = self.shared_block.w_inj(x_safe)
                wm_ctx: torch.Tensor | None = None
                if has_local or has_delta:
                    # Include draft state y so r=1 (where Z_0=0, Y_0=norm_y0(X_node)) issues informative queries.
                    wm_q = zero_masked(z_prev + y, mask_b)
                    if has_local and local_window_attn is not None and m_local_safe is not None:
                        wm_ctx = local_window_attn(wm_q, m_local_safe, loc_b, query_mask=mask_b)
                    if has_delta and delta_memory is not None and delta_state is not None:
                        wm_d = zero_masked(delta_memory.read_only(wm_q, delta_state), mask_b)
                        wm_ctx = wm_d if wm_ctx is None else (wm_ctx + wm_d)
                z, y = self.shared_block(
                    x_safe, z_prev, y, r, e_idx,
                    node_mask=mask_b, m_ext=cur_m_ext, ext_mask=cur_ext_mask, wm_ctx=wm_ctx, x_inj_cached=x_inj,
                )
                delta_r = self.halting_gate.compute_state_delta(z, z_prev, mask_b)
                q_logit, q_prob, ponder_lam = self.halting_gate(z, y, mask_b)
                if want_ret and self.active_retrieval_head is not None:
                    if in_no_grad and self.training and outer_grad:
                        with torch.enable_grad():
                            ret_out = self.active_retrieval_head(
                                z.detach(),
                                mask_b,
                                m_ext=None if cur_m_ext is None else cur_m_ext.detach(),
                                ext_mask=cur_ext_mask,
                            )
                    else:
                        ret_out = self.active_retrieval_head(z, mask_b, m_ext=cur_m_ext, ext_mask=cur_ext_mask)
                else:
                    ret_out = None

            grad_exec += int(step_grad)
            no_grad_exec += int(not step_grad)
            steps_run = r
            deltas.append(delta_r.detach() if in_no_grad else delta_r)
            q_logits_seq.append(q_logit)
            q_probs_seq.append(q_prob)
            ponder_seq.append(ponder_lam)
            if ret_out is not None:
                ret_outputs.append(ret_out)

            if do_halt:
                if bsz == 0:
                    break
                if r >= can_halt_from:
                    newly, halted, halted_at, stable_counts, surv_prob, cum_halt = self.halting_gate.update_eval_halting(
                        r, delta_r.detach(), q_prob.detach(), ponder_lam.detach(),
                        halted=halted, halted_at=halted_at, stable_counts=stable_counts, surv_prob=surv_prob, cum_halt_prob=cum_halt,
                    )
                    if bool(newly.any().item()):
                        step_p = q_prob if self.halting_gate.mode == "convergence" else cum_halt.clamp(max=1.0).unsqueeze(-1)
                        frozen_z = torch.where(newly[:, None, None], z, frozen_z)
                        frozen_y = torch.where(newly[:, None, None], y, frozen_y)
                        frozen_p_halt = torch.where(newly[:, None], step_p, frozen_p_halt)
                        if bool(halted.all().item()):
                            break

            if (
                ret_out is not None and active_retrieval_fn is not None and r < r_step
                and (force_active_retrieval_cb or (retrieval_hops < self.active_max_hops and self._can_add_facts(cur_m_ext, cur_ext_mask)))
            ):
                gates_1d = ret_out.g_ret.squeeze(-1)
                if force_active_retrieval_cb:
                    should_call = (not bool(halted.all().item())) if do_halt else True
                else:
                    gate_hit = (gates_1d > self.active_gate_threshold) & (~halted) if do_halt else (gates_1d > self.active_gate_threshold)
                    should_call = bool(gate_hit.any().item())
                if should_call:
                    new_m, new_mask, num_added, hop_info = active_retrieval_fn(r, ret_out, z.detach(), cur_m_ext, cur_ext_mask)
                    cur_m_ext, cur_ext_mask = self._cap_ext(new_m, new_mask, bsz, dev)
                    retrieval_hops += 1
                    active_gates = gates_1d[~halted] if do_halt else gates_1d
                    info = dict(hop_info) if hop_info else {}
                    info.setdefault("step", r)
                    info.setdefault("num_added", int(num_added))
                    info.setdefault("max_gate", float(active_gates.max().item()) if active_gates.numel() > 0 else 0.0)
                    ret_trace.append(info)

        if do_halt:
            z_final, y_final = torch.where(halted[:, None, None], frozen_z, z), torch.where(halted[:, None, None], frozen_y, y)
            last_p = q_probs_seq[-1] if self.halting_gate.mode == "convergence" else cum_halt.clamp(max=1.0).unsqueeze(-1)
            p_halt = torch.where(halted[:, None], frozen_p_halt, last_p)
            halted_at = torch.where(halted, halted_at, torch.full_like(halted_at, steps_run))
        else:
            z_final, y_final = z, y
            p_halt = (
                q_probs_seq[-1] if self.halting_gate.mode == "convergence"
                else self.halting_gate.compute_ponder_distribution(torch.cat(ponder_seq, dim=-1), add_remainder_to_last=False).sum(dim=-1, keepdim=True).clamp(max=1.0)
            )
            halted_at = torch.full((bsz,), steps_run, device=dev, dtype=torch.long)

        return ReasoningOutput(
            z_final, y_final, steps_run, no_grad_exec, grad_exec,
            torch.stack(deltas, dim=1), torch.stack(q_logits_seq, dim=1),
            torch.stack(q_probs_seq, dim=1), torch.stack(ponder_seq, dim=1),
            p_halt.float(), halted_at, tuple(ret_outputs), retrieval_hops,
            tuple(ret_trace), cur_m_ext, cur_ext_mask,
        )
