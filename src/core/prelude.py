"""Neural-first Soft Surface Prelude: 1D RoPE encoder & competitive Slot Attention extractor.

Implements ``docs/AI_RESEARCH_FOUNDATIONS.md`` §4.2 (Tensor Contract), §4.3(2)
(RMSNorm, QK-Norm, SwiGLU, 1D RoPE), and §4.3(2b) (Locatello et al., NeurIPS 2020
competitive Slot Attention along the slot axis ``M``).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import EffectiveConfig, ModelConfig
from src.core.layers import (
    MupScaleBufferMixin,
    QKNorm,
    RotaryEmbedding1D,
    SwiGLU,
    active_compute_dtype,
    apply_rope_1d,
    as_bool_mask,
    build_norm,
    ensure_effective_config,
    linear_f32,
    mark_hidden_linear,
    mark_input_proj,
    mark_readout_head,
    mark_residual_proj,
    masked_mean_pool,
    mup_dot_scale,
    zero_masked,
)
from src.representation.graph import closed_vocab_sizes

if TYPE_CHECKING:
    from src.core.dynamic_embed import ByteOOVEncoder, ClosedClassEmbeddings


@dataclass
class SlotAttentionOutput:
    """Outputs of :class:`SlotAttentionExtractor` (§4.3(2b))."""

    slots: torch.Tensor  # [B, M, d], compute dtype
    attn: torch.Tensor  # [B, L, M], float32 competitive softmax over M (sum_j == 1 on valid tokens)
    attn_norm: torch.Tensor  # [B, L, M], float32 slot-normalized weights A_tilde
    node_mask: torch.Tensor  # [B, M], bool active slot mask
    slot_presence_logits: torch.Tensor  # [B, M], float32 differentiable presence logits
    attn_logits: torch.Tensor | None = None  # [B, L, M], float32 raw pre-softmax logits


@dataclass
class PreludeOutput:
    """Outputs of :class:`SoftSurfacePrelude` conforming to §4.2 Tensor Contract."""

    h_surf: torch.Tensor  # [B, L, d], compute dtype, strictly zero on padded tokens
    x_node: torch.Tensor  # [B, M, d], compute dtype, strictly zero on inactive slots
    slot_attn: torch.Tensor  # [B, L, M], float32
    slot_attn_norm: torch.Tensor  # [B, L, M], float32
    node_mask: torch.Tensor  # [B, M], bool
    slot_presence_logits: torch.Tensor  # [B, M], float32
    edge_logits: torch.Tensor | None = None  # [B, M, M, N_E], float32
    slot_attn_logits: torch.Tensor | None = None  # [B, L, M], float32 raw pre-softmax logits


def _safe_nonempty_mask(mask: torch.Tensor) -> torch.Tensor:
    """Guarantee >= 1 True per row along dim -1 without CPU-GPU sync (requires dim[-1] > 0)."""
    first_pos = torch.zeros_like(mask)
    first_pos[..., 0] = True
    return mask | (~mask.any(dim=-1, keepdim=True) & first_pos)


def _check_3d(x: torch.Tensor, dim: int, name: str) -> tuple[int, int]:
    if x.ndim != 3 or x.shape[-1] != dim:
        raise ValueError(f"{name} must have shape [B, *, {dim}], got {tuple(x.shape)}")
    return int(x.shape[0]), int(x.shape[1])


class SurfaceAttention(nn.Module):
    """Multi-head bidirectional self-attention for 1D surface sequences (pre-normed externally)."""

    attn_scale: torch.Tensor

    def __init__(self, d_model: int, n_heads: int, *, dropout: float = 0.0, use_qk_norm: bool = True, norm_type: str = "rmsnorm", norm_eps: float = 1e-6, use_mup: bool = False, d_head_base: float = 32.0) -> None:
        super().__init__()
        if n_heads < 1 or d_model % n_heads != 0 or not (0.0 <= dropout < 1.0):
            raise ValueError(f"Invalid SurfaceAttention config: d_model={d_model}, n_heads={n_heads}, dropout={dropout}")
        self.d_model, self.n_heads, self.head_dim, self.dropout = d_model, n_heads, d_model // n_heads, float(dropout)
        init_sc = mup_dot_scale(self.head_dim, d_head_base, use_mup)
        self.register_buffer("attn_scale", torch.tensor(init_sc, dtype=torch.float32), persistent=True)
        self.w_q = mark_hidden_linear(nn.Linear(d_model, d_model, bias=False))
        self.w_k = mark_hidden_linear(nn.Linear(d_model, d_model, bias=False))
        self.w_v = mark_hidden_linear(nn.Linear(d_model, d_model, bias=False))
        self.w_o = mark_residual_proj(nn.Linear(d_model, d_model, bias=False))
        self.qk_norm = QKNorm(self.head_dim, eps=norm_eps, norm_type=norm_type) if use_qk_norm else None

    @property
    def scale(self) -> float:
        return float(self.attn_scale.item())

    def set_mup_attention_scale(self, use_mup: bool, *, d_base: float = 128.0, d_head_base: float = 32.0) -> None:
        _ = d_base
        with torch.no_grad():
            self.attn_scale.fill_(mup_dot_scale(self.head_dim, d_head_base, use_mup))

    def forward(self, x: torch.Tensor, surf_mask: torch.Tensor | None = None, *, rope_cos: torch.Tensor | None = None, rope_sin: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len = _check_3d(x, self.d_model, "x")
        if seq_len == 0:
            return x.new_zeros(x.shape, dtype=active_compute_dtype(x.dtype, x.device))
        valid = as_bool_mask(surf_mask, (bsz, seq_len), x.device, "surf_mask")
        x_in = zero_masked(x, valid)
        q, k, v = (proj(x_in).view(bsz, seq_len, self.n_heads, self.head_dim).transpose(1, 2) for proj in (self.w_q, self.w_k, self.w_v))
        if self.qk_norm is not None:
            q, k = self.qk_norm(q, k)
        if rope_cos is not None and rope_sin is not None:
            q, k = apply_rope_1d(q, rope_cos, rope_sin), apply_rope_1d(k, rope_cos, rope_sin)
        attn_mask = _safe_nonempty_mask(valid)[:, None, None, :] if valid is not None else None
        q_scaled = q * self.attn_scale.to(device=q.device, dtype=q.dtype)
        out = F.scaled_dot_product_attention(q_scaled, k, v, attn_mask=attn_mask, dropout_p=self.dropout if self.training else 0.0, scale=1.0)
        out = self.w_o(out.transpose(1, 2).contiguous().view(bsz, seq_len, self.d_model))
        return zero_masked(out, valid)


class SurfaceEncoderLayer(nn.Module):
    """Pre-Norm surface transformer block: ``SurfaceAttention`` + ``SwiGLU`` with padding zero-out."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, *, dropout: float = 0.0, use_qk_norm: bool = True, norm_type: str = "rmsnorm", norm_eps: float = 1e-6, use_mup: bool = False) -> None:
        super().__init__()
        self.attn_norm = build_norm(norm_type, d_model, eps=norm_eps)
        self.attn = SurfaceAttention(d_model, n_heads, dropout=dropout, use_qk_norm=use_qk_norm, norm_type=norm_type, norm_eps=norm_eps, use_mup=use_mup)
        self.ffn_norm = build_norm(norm_type, d_model, eps=norm_eps)
        self.ffn = SwiGLU(d_model, d_ff, dropout=dropout)

    def forward(self, x: torch.Tensor, surf_mask: torch.Tensor | None = None, *, rope_cos: torch.Tensor | None = None, rope_sin: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len = _check_3d(x, self.attn.d_model, "x")
        valid = as_bool_mask(surf_mask, (bsz, seq_len), x.device, "surf_mask")
        x_in = zero_masked(x, valid)
        if seq_len == 0:
            return x_in.new_zeros(x_in.shape, dtype=active_compute_dtype(x_in.dtype, x_in.device))
        h = zero_masked(x_in + self.attn(self.attn_norm(x_in), valid, rope_cos=rope_cos, rope_sin=rope_sin), valid)
        h = h + self.ffn(self.ffn_norm(h))
        return zero_masked(h, valid)


class SurfaceComprehensionEncoder(nn.Module):
    """1D RoPE surface comprehension encoder producing padding-zeroed ``H_surf: [B, L, d]``."""

    def __init__(self, d_model: int, n_heads: int, d_ff: int, num_layers: int, *, dropout: float = 0.0, use_qk_norm: bool = True, use_rope: bool = True, rope_base: float = 10000.0, max_seq_len: int = 512, norm_type: str = "rmsnorm", norm_eps: float = 1e-6, use_mup: bool = False) -> None:
        super().__init__()
        if num_layers < 1 or n_heads < 1 or d_model % n_heads != 0:
            raise ValueError(f"Invalid encoder config: d_model={d_model}, n_heads={n_heads}, num_layers={num_layers}")
        self.d_model, self.use_rope = d_model, bool(use_rope)
        self.layers = nn.ModuleList([SurfaceEncoderLayer(d_model, n_heads, d_ff, dropout=dropout, use_qk_norm=use_qk_norm, norm_type=norm_type, norm_eps=norm_eps, use_mup=use_mup) for _ in range(num_layers)])
        self.rope = RotaryEmbedding1D(d_model // n_heads, base=rope_base, max_seq_len=max_seq_len) if self.use_rope else None
        self.final_norm = build_norm(norm_type, d_model, eps=norm_eps)

    @classmethod
    def from_config(cls, cfg: EffectiveConfig | ModelConfig | None = None, *, d_ff_override: int | None = None, encoder_layers_override: int | None = None, use_mup: bool = False) -> SurfaceComprehensionEncoder:
        eff = ensure_effective_config(cfg)
        p, r, pos = eff.preset, eff.reasoning, eff.positional
        return cls(
            p.d_model, p.n_heads, p.d_ff if d_ff_override is None else d_ff_override,
            p.encoder_layers if encoder_layers_override is None else encoder_layers_override,
            dropout=p.surface_dropout, use_qk_norm=r.qk_norm, use_rope=(pos.surface_encoder == "rope"),
            rope_base=pos.surface_rope_base, max_seq_len=max(512, eff.hardware.max_surface_len), norm_type=r.norm_type, norm_eps=r.norm_eps, use_mup=use_mup,
        )

    def forward(self, x_surf: torch.Tensor, surf_mask: torch.Tensor | None = None) -> torch.Tensor:
        bsz, seq_len = _check_3d(x_surf, self.d_model, "x_surf")
        out_dtype = active_compute_dtype(x_surf.dtype, x_surf.device)
        if seq_len == 0:
            return x_surf.new_zeros(x_surf.shape, dtype=out_dtype)
        valid = as_bool_mask(surf_mask, (bsz, seq_len), x_surf.device, "surf_mask")
        h = zero_masked(x_surf.to(out_dtype), valid)
        cos, sin = self.rope(seq_len, h.device, torch.float32) if self.rope is not None else (None, None)
        for layer in self.layers:
            h = layer(h, valid, rope_cos=cos, rope_sin=sin)
        h = self.final_norm(h).to(out_dtype)
        return zero_masked(h, valid)


class SlotAttentionExtractor(MupScaleBufferMixin, nn.Module):
    """Competitive Slot Attention extractor (Locatello et al., NeurIPS 2020 — §4.3(2b)).

    Computes ``softmax`` along the slot axis ``M`` in ``float32`` so every valid surface token
    distributes ``1.0`` mass across active slots (``0.0`` for padded tokens).
    """

    attn_scale: torch.Tensor

    def __init__(self, d_model: int, num_slots: int, *, num_iters: int = 3, d_slot_ff: int | None = None, norm_type: str = "rmsnorm", norm_eps: float = 1e-6, eps: float = 1e-6, stochastic_init: bool = False, init_noise_std: float = 0.05, active_mass_threshold: float | None = None, use_mup: bool = False, d_base: float = 128.0) -> None:
        super().__init__()
        if d_model < 1 or num_slots < 1 or num_iters < 1 or eps <= 0.0 or init_noise_std < 0.0:
            raise ValueError("Invalid SlotAttentionExtractor hyperparameters")
        self.d_model, self.num_slots, self.num_iters = d_model, num_slots, num_iters
        self.d_slot_ff = d_model if d_slot_ff is None else d_slot_ff
        self.eps = float(eps)
        init_sc = mup_dot_scale(d_model, d_base, use_mup)
        self.register_buffer("attn_scale", torch.tensor(init_sc, dtype=torch.float32), persistent=True)
        self._init_mup_logit_scale(1.0)
        self.stochastic_init, self.init_noise_std = bool(stochastic_init), float(init_noise_std)
        self.active_mass_threshold = active_mass_threshold
        self.slot_init = nn.Parameter(torch.empty(1, num_slots, d_model))
        self.norm_inputs = build_norm(norm_type, d_model, eps=norm_eps)
        self.norm_slots = build_norm(norm_type, d_model, eps=norm_eps)
        self.norm_mlp = build_norm(norm_type, d_model, eps=norm_eps)
        self.w_q = mark_hidden_linear(nn.Linear(d_model, d_model, bias=False))
        self.w_k = mark_hidden_linear(nn.Linear(d_model, d_model, bias=False))
        self.w_v = mark_hidden_linear(nn.Linear(d_model, d_model, bias=False))
        self.gru = nn.GRUCell(d_model, d_model)
        self.mlp_in = mark_hidden_linear(nn.Linear(d_model, self.d_slot_ff, bias=False))
        self.mlp_out = mark_residual_proj(nn.Linear(self.d_slot_ff, d_model, bias=False))
        self.presence_head = mark_readout_head(nn.Linear(d_model, 1, bias=True))
        self.reset_parameters()

    @property
    def scale(self) -> float:
        return float(self.attn_scale.item())

    def set_mup_attention_scale(self, use_mup: bool, *, d_base: float = 128.0, d_head_base: float = 32.0) -> None:
        _ = d_head_base
        with torch.no_grad():
            self.attn_scale.fill_(mup_dot_scale(self.d_model, d_base, use_mup))

    def reset_parameters(self) -> None:
        """Initialize pairwise-orthogonal distinct slot queries to prevent early slot collapse."""
        with torch.no_grad():
            nn.init.orthogonal_(self.slot_init[0])
            if self.presence_head.bias is not None:
                self.presence_head.bias.zero_()

    @classmethod
    def from_config(cls, cfg: EffectiveConfig | ModelConfig | None = None, *, d_ff_override: int | None = None, d_slot_ff_override: int | None = None, num_iters_override: int | None = None, stochastic_init: bool = False, active_mass_threshold: float | None = None, use_mup: bool = False, d_base: float = 128.0) -> SlotAttentionExtractor:
        eff = ensure_effective_config(cfg)
        p, r = eff.preset, eff.reasoning
        d_ff_eff = p.d_ff if d_ff_override is None else d_ff_override
        slot_ff = max(16, ((d_ff_eff // 2 + 15) // 16) * 16) if d_slot_ff_override is None else d_slot_ff_override
        return cls(
            p.d_model, eff.structure.max_entity_slots,
            num_iters=r.slot_attention_iters if num_iters_override is None else num_iters_override,
            d_slot_ff=slot_ff, norm_type=r.norm_type, norm_eps=r.norm_eps, eps=r.norm_eps,
            stochastic_init=stochastic_init, active_mass_threshold=active_mass_threshold, use_mup=use_mup, d_base=d_base,
        )

    def _presence_logits_f32(self, slots: torch.Tensor) -> torch.Tensor:
        with torch.amp.autocast(device_type=slots.device.type, enabled=False):
            return linear_f32(self.presence_head, slots, scale=self.mup_logit_scale).squeeze(-1)

    def forward(self, h_surf: torch.Tensor, surf_mask: torch.Tensor | None = None, *, num_iters: int | None = None, stochastic_init: bool | None = None, node_mask: torch.Tensor | None = None, active_mass_threshold: float | None = None, init_slots: torch.Tensor | None = None) -> SlotAttentionOutput:
        bsz, seq_len = _check_3d(h_surf, self.d_model, "h_surf")
        device, out_dtype = h_surf.device, active_compute_dtype(h_surf.dtype, h_surf.device)
        iters = self.num_iters if num_iters is None else num_iters
        if iters < 1:
            raise ValueError(f"num_iters must be >= 1, got {iters}")
        valid = as_bool_mask(surf_mask, (bsz, seq_len), device, "surf_mask")
        explicit = as_bool_mask(node_mask, (bsz, self.num_slots), device, "node_mask")
        base_slots: torch.Tensor | None = None
        init_mask: torch.Tensor | None = None
        if init_slots is not None:
            if tuple(init_slots.shape) != (bsz, self.num_slots, self.d_model):
                raise ValueError(f"init_slots expected shape ({bsz}, {self.num_slots}, {self.d_model}), got {tuple(init_slots.shape)}")
            init_mask = explicit if explicit is not None else torch.ones((bsz, self.num_slots), device=device, dtype=torch.bool)
            base_slots = zero_masked(init_slots.to(device=device, dtype=out_dtype), init_mask)
        if seq_len == 0:
            ea = torch.zeros((bsz, 0, self.num_slots), device=device, dtype=torch.float32)
            if base_slots is not None and init_mask is not None:
                return SlotAttentionOutput(base_slots, ea, ea.clone(), init_mask.clone(), self._presence_logits_f32(base_slots), ea.clone())
            zs = h_surf.new_zeros((bsz, self.num_slots, self.d_model), dtype=out_dtype)
            return SlotAttentionOutput(zs, ea, ea.clone(), torch.zeros((bsz, self.num_slots), device=device, dtype=torch.bool), self._presence_logits_f32(zs), ea.clone())

        has_any = valid.any(dim=-1) if valid is not None else torch.ones((bsz,), device=device, dtype=torch.bool)
        h_norm = self.norm_inputs(zero_masked(h_surf, valid))
        k_f32, v_f32 = self.w_k(h_norm).float(), self.w_v(h_norm).float()
        use_noise = self.stochastic_init if stochastic_init is None else stochastic_init
        slots = base_slots if base_slots is not None else self.slot_init.to(device=device, dtype=out_dtype).expand(bsz, -1, -1)
        slots = slots + torch.randn_like(slots) * self.init_noise_std if (use_noise and self.init_noise_std > 0.0) else slots.clone()
        safe_slot = _safe_nonempty_mask(explicit) if explicit is not None else None
        valid_f32 = valid.unsqueeze(-1).float() if valid is not None else None
        explicit_f32 = explicit.unsqueeze(1).float() if explicit is not None else None
        in_ac, gru_dt = torch.is_autocast_enabled(device.type), self.gru.weight_ih.dtype
        attn = attn_norm = logits = torch.empty((bsz, seq_len, self.num_slots), device=device, dtype=torch.float32)
        slot_mass = torch.empty((bsz, 1, self.num_slots), device=device, dtype=torch.float32)
        for _ in range(iters):
            q = self.w_q(self.norm_slots(slots))
            with torch.amp.autocast(device_type=device.type, enabled=False):
                logits = torch.bmm(k_f32, q.float().transpose(1, 2)) * self.attn_scale.to(device=device, dtype=torch.float32)
                if safe_slot is not None:
                    logits = logits.masked_fill(~safe_slot.unsqueeze(1), float("-inf"))
                attn = F.softmax(logits, dim=-1)
                if valid_f32 is not None:
                    attn = attn * valid_f32
                if explicit_f32 is not None:
                    attn = attn * explicit_f32
                slot_mass = attn.sum(dim=1, keepdim=True)
                attn_norm = attn / (slot_mass + self.eps)
                upd_f32 = torch.bmm(attn_norm.transpose(1, 2), v_f32)
            tdt = slots.dtype if in_ac else gru_dt
            s_gru = self.gru(upd_f32.to(tdt).reshape(bsz * self.num_slots, self.d_model), slots.to(tdt).reshape(bsz * self.num_slots, self.d_model)).view(bsz, self.num_slots, self.d_model).to(out_dtype)
            slots = s_gru + self.mlp_out(F.silu(self.mlp_in(self.norm_mlp(s_gru))))

        thr = self.active_mass_threshold if active_mass_threshold is None else active_mass_threshold
        if explicit is not None:
            out_mask = explicit & has_any.unsqueeze(-1)
        elif thr is None:
            out_mask = has_any.unsqueeze(-1).expand(bsz, self.num_slots).clone()
        else:
            mass = slot_mass.squeeze(1)
            derived = (mass > thr) & has_any.unsqueeze(-1)
            top_oh = torch.zeros_like(derived).scatter_(1, mass.argmax(dim=-1, keepdim=True), True)
            out_mask = derived | (top_oh & (has_any & ~derived.any(dim=-1)).unsqueeze(-1))
        slots = zero_masked(slots.to(out_dtype), out_mask)
        if base_slots is not None and init_mask is not None:
            slots = torch.where(has_any[:, None, None], slots, base_slots)
            out_mask = torch.where(has_any[:, None], out_mask, init_mask)
        return SlotAttentionOutput(slots, attn, attn_norm, out_mask, self._presence_logits_f32(slots), logits)


class SoftSurfacePrelude(MupScaleBufferMixin, nn.Module):
    """End-to-end Soft Surface Prelude fusing bytes, closed hints & candidate lattice concepts.

    Pass shared ``closed_embed`` / ``byte_encoder`` from ``BinCoreModel`` (PyTorch deduplicates
    shared parameters in ``model.parameters()``) or set ``create_embedders=False`` with precomputed
    ``byte_embeds`` / ``hint_embeds``. Call :meth:`parameter_breakdown` for non-overlapping counts.
    """

    cand_attn_scale: torch.Tensor

    def __init__(self, cfg: EffectiveConfig | ModelConfig | None = None, *, closed_embed: ClosedClassEmbeddings | None = None, byte_encoder: ByteOOVEncoder | None = None, create_embedders: bool = True, d_ff_override: int | None = None, encoder_layers_override: int | None = None, num_slot_iters: int | None = None, d_slot_ff_override: int | None = None, edge_rank: int | None = None, stochastic_slot_init: bool = False, active_mass_threshold: float | None = None, cand_pool: str = "mean", use_mup: bool = False, d_base: float = 128.0, preset: str | None = None, variant: str | None = None, profile: str | None = None) -> None:
        super().__init__()
        if cand_pool not in {"mean", "attn"}:
            raise ValueError(f"cand_pool must be 'mean' or 'attn', got {cand_pool!r}")
        eff = ensure_effective_config(cfg, preset=preset, variant=variant, profile=profile)
        p, r = eff.preset, eff.reasoning
        self.cfg, self.d_model, self.concept_vec_dim = eff, p.d_model, p.concept_vec_dim
        self.num_slots, self.num_edge_types, self.cand_pool = eff.structure.max_entity_slots, closed_vocab_sizes()["EdgeType"], cand_pool
        self._fixed_edge_rank = edge_rank is not None
        self.edge_rank = min(64, max(16, p.d_model // 4)) if edge_rank is None else edge_rank
        if self.edge_rank < 1:
            raise ValueError(f"edge_rank must be >= 1, got {self.edge_rank}")
        self._init_mup_logit_scale(1.0)
        cand_sc = mup_dot_scale(p.d_model, d_base, use_mup)
        self.register_buffer("cand_attn_scale", torch.tensor(cand_sc, dtype=torch.float32), persistent=True)
        if create_embedders and (closed_embed is None or byte_encoder is None):
            from src.core.dynamic_embed import ByteOOVEncoder as _ByteOOV
            from src.core.dynamic_embed import ClosedClassEmbeddings as _ClosedEmb
            closed_embed = _ClosedEmb(p.d_model, self.num_slots) if closed_embed is None else closed_embed
            byte_encoder = _ByteOOV(p.d_model, p.oov_byte_dim, norm_type=r.norm_type, norm_eps=r.norm_eps) if byte_encoder is None else byte_encoder
        self.closed_embed, self.byte_encoder = closed_embed, byte_encoder
        self.cand_proj = mark_input_proj(nn.Linear(p.concept_vec_dim, p.d_model, bias=False))
        self.input_norm = build_norm(r.norm_type, p.d_model, eps=r.norm_eps)
        self.surface_encoder = SurfaceComprehensionEncoder.from_config(eff, d_ff_override=d_ff_override, encoder_layers_override=encoder_layers_override, use_mup=use_mup)
        self.slot_extractor = SlotAttentionExtractor.from_config(eff, d_ff_override=d_ff_override, d_slot_ff_override=d_slot_ff_override, num_iters_override=num_slot_iters, stochastic_init=stochastic_slot_init, active_mass_threshold=active_mass_threshold, use_mup=use_mup, d_base=d_base)
        self.edge_src_proj = mark_hidden_linear(nn.Linear(p.d_model, self.edge_rank, bias=False))
        self.edge_dst_proj = mark_hidden_linear(nn.Linear(p.d_model, self.edge_rank, bias=False))
        self.edge_cls = mark_readout_head(nn.Linear(self.edge_rank, self.num_edge_types, bias=False))

    def set_mup_attention_scale(self, use_mup: bool, *, d_base: float = 128.0, d_head_base: float = 32.0) -> None:
        _ = d_head_base
        with torch.no_grad():
            self.cand_attn_scale.fill_(mup_dot_scale(self.d_model, d_base, use_mup))

    def encode_candidates(self, cand_concept_vecs: torch.Tensor, cand_mask: torch.Tensor | None = None, *, context: torch.Tensor | None = None) -> torch.Tensor:
        """Project and pool ``[B, L, A, d_c]`` soft lexicon lattice candidates into ``[B, L, d]``."""
        if cand_concept_vecs.ndim != 4 or cand_concept_vecs.shape[-1] != self.concept_vec_dim:
            raise ValueError(f"cand_concept_vecs must have shape [B, L, A, {self.concept_vec_dim}], got {tuple(cand_concept_vecs.shape)}")
        bsz, seq_len, num_cands, _ = cand_concept_vecs.shape
        device, proj_dt = cand_concept_vecs.device, self.cand_proj.weight.dtype
        if seq_len == 0 or num_cands == 0:
            return torch.zeros((bsz, seq_len, self.d_model), device=device, dtype=active_compute_dtype(context.dtype, device) if context is not None else active_compute_dtype(proj_dt, device))
        c_mask = as_bool_mask(cand_mask, (bsz, seq_len, num_cands), device, "cand_mask") if cand_mask is not None else (cand_concept_vecs.abs().sum(dim=-1) > 0)
        assert c_mask is not None
        if self.cand_pool == "attn" and context is not None:
            cand_in = zero_masked(cand_concept_vecs, c_mask)
            cand_h = self.cand_proj(cand_in if torch.is_autocast_enabled(device.type) else cand_in.to(proj_dt))
            with torch.amp.autocast(device_type=device.type, enabled=False):
                scores = (cand_h.float() * context.float().unsqueeze(2)).sum(dim=-1) * self.cand_attn_scale.to(device=device, dtype=torch.float32)
                weights = F.softmax(scores.masked_fill(~_safe_nonempty_mask(c_mask), float("-inf")), dim=-1) * c_mask.float()
                pooled_h = (cand_h.float() * weights.unsqueeze(-1)).sum(dim=2)
            return pooled_h.to(cand_h.dtype)
        pooled = masked_mean_pool(cand_concept_vecs.float(), c_mask)
        return self.cand_proj(pooled if torch.is_autocast_enabled(device.type) else pooled.to(proj_dt))

    def predict_edge_logits(self, x_node: torch.Tensor, node_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Predict low-rank directed edge logits ``[B, M, M, N_E]`` in ``float32``."""
        bsz, m_slots = _check_3d(x_node, self.d_model, "x_node")
        valid = as_bool_mask(node_mask, (bsz, m_slots), x_node.device, "node_mask")
        x_in = zero_masked(x_node, valid)
        pair = F.silu(self.edge_src_proj(x_in).unsqueeze(2) + self.edge_dst_proj(x_in).unsqueeze(1))
        with torch.amp.autocast(device_type=x_node.device.type, enabled=False):
            if self._fixed_edge_rank:
                edge_scale: float | torch.Tensor = 1.0
            else:
                d_base_eff = self.mup_logit_scale.to(device=pair.device, dtype=torch.float32) * float(self.d_model)
                edge_scale = d_base_eff.mul(0.25).clamp(min=16.0, max=64.0) / float(self.edge_rank)
            logits = linear_f32(self.edge_cls, pair, scale=edge_scale)
        pair_mask = (valid.unsqueeze(2) & valid.unsqueeze(1)) if valid is not None else None
        return zero_masked(logits, pair_mask)

    def parameter_breakdown(self) -> dict[str, int]:
        """Return non-overlapping parameter counts excluding shared embedders."""
        n_enc = sum(p.numel() for p in self.surface_encoder.parameters())
        n_slot = sum(p.numel() for p in self.slot_extractor.parameters())
        n_fuse = sum(p.numel() for m in (self.cand_proj, self.input_norm) for p in m.parameters())
        n_edge = sum(p.numel() for m in (self.edge_src_proj, self.edge_dst_proj, self.edge_cls) for p in m.parameters())
        return {"prelude_surface_encoder": n_enc, "slot_attention_extractor": n_slot, "edge_predictor": n_edge, "slot_graph_extractor_total": n_slot + n_edge, "cand_proj_and_input_norm": n_fuse, "prelude_owned_total": n_enc + n_slot + n_edge + n_fuse}

    def forward(self, surf_bytes: torch.Tensor | None = None, surf_mask: torch.Tensor | None = None, cand_closed_ids: torch.Tensor | None = None, cand_concept_vecs: torch.Tensor | None = None, *, cand_mask: torch.Tensor | None = None, node_mask: torch.Tensor | None = None, x_surf: torch.Tensor | None = None, byte_embeds: torch.Tensor | None = None, hint_embeds: torch.Tensor | None = None, init_slots: torch.Tensor | None = None, num_slot_iters: int | None = None, compute_edge_logits: bool = True, stochastic_slots: bool | None = None, active_mass_threshold: float | None = None) -> PreludeOutput:
        if x_surf is not None:
            fused, valid = x_surf, as_bool_mask(surf_mask, (int(x_surf.shape[0]), int(x_surf.shape[1])), x_surf.device, "surf_mask")
        else:
            ref = next((t for t in (byte_embeds, hint_embeds, surf_bytes, cand_closed_ids, cand_concept_vecs) if t is not None), None)
            if ref is None:
                if init_slots is None:
                    raise ValueError("Provide x_surf, init_slots, or at least one surface input tensor")
                bsz_g = int(init_slots.shape[0])
                h_surf = init_slots.new_zeros((bsz_g, 0, self.d_model), dtype=active_compute_dtype(init_slots.dtype, init_slots.device))
                valid = as_bool_mask(surf_mask, (bsz_g, 0), init_slots.device, "surf_mask")
                slot_out = self.slot_extractor(h_surf, valid, num_iters=num_slot_iters, stochastic_init=stochastic_slots, node_mask=node_mask, active_mass_threshold=active_mass_threshold, init_slots=init_slots)
                edge_logits = self.predict_edge_logits(slot_out.slots, slot_out.node_mask) if compute_edge_logits else None
                return PreludeOutput(h_surf, slot_out.slots, slot_out.attn, slot_out.attn_norm, slot_out.node_mask, slot_out.slot_presence_logits, edge_logits, slot_out.attn_logits)
            valid = as_bool_mask(surf_mask, (int(ref.shape[0]), int(ref.shape[1])), ref.device, "surf_mask")
            parts: list[torch.Tensor] = []
            if byte_embeds is not None:
                parts.append(byte_embeds)
            elif surf_bytes is not None:
                if self.byte_encoder is None:
                    raise RuntimeError("byte_encoder is None; pass byte_embeds or byte_encoder")
                parts.append(self.byte_encoder(surf_bytes, valid))
            if hint_embeds is not None:
                parts.append(hint_embeds)
            elif cand_closed_ids is not None:
                if self.closed_embed is None:
                    raise RuntimeError("closed_embed is None; pass hint_embeds or closed_embed")
                parts.append(self.closed_embed.embed_surface_hints(cand_closed_ids, surf_mask=valid))
            ctx = zero_masked(sum(parts[1:], parts[0]), valid) if parts else None
            if cand_concept_vecs is not None:
                cand_emb = self.encode_candidates(cand_concept_vecs, cand_mask, context=ctx)
                fused = cand_emb if ctx is None else ctx + cand_emb
            elif ctx is not None:
                fused = ctx
            else:
                raise ValueError("No active surface embedding branch resolved")
        fused = zero_masked(self.input_norm(zero_masked(fused, valid)), valid)
        h_surf = self.surface_encoder(fused, valid)
        slot_out = self.slot_extractor(h_surf, valid, num_iters=num_slot_iters, stochastic_init=stochastic_slots, node_mask=node_mask, active_mass_threshold=active_mass_threshold, init_slots=init_slots)
        edge_logits = self.predict_edge_logits(slot_out.slots, slot_out.node_mask) if compute_edge_logits else None
        return PreludeOutput(h_surf, slot_out.slots, slot_out.attn, slot_out.attn_norm, slot_out.node_mask, slot_out.slot_presence_logits, edge_logits, slot_out.attn_logits)


__all__ = ["PreludeOutput", "SlotAttentionExtractor", "SlotAttentionOutput", "SoftSurfacePrelude", "SurfaceAttention", "SurfaceComprehensionEncoder", "SurfaceEncoderLayer"]
