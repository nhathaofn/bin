"""End-to-end differentiable ``BinCoreModel`` and Neural-First ``BinBrain(BrainInterface)``.

Implements ``docs/AI_RESEARCH_FOUNDATIONS.md`` §3.1 (Neural-First boundary), §3.2 (2-tier
retrieval: PPR + mid-loop ``ActiveRetrievalHead``), §4.2 Tensor Contract, and §4.6 budget.
"""

from __future__ import annotations

import contextlib
import dataclasses
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn

from src.config import AblationVariant, EffectiveConfig, ModelConfig, get_default_model_config
from src.core import coda as _C
from src.core import dynamic_embed as _D
from src.core import layers as _L
from src.core import prelude as _P
from src.core import reasoning_core as _R
from src.core import working_memory as _W
from src.env.interface import Action, BrainInterface, Feedback, Observation
from src.env.world.ontology import _NUMERAL_CONCEPT_TO_INT
from src.learning.calibration import apply_temperature_scaling
from src.representation import graph as _G
from src.representation import oov as _O
from src.representation.en_surface import EnglishSurfaceFrontend
from src.representation.frames import SemanticFrame
from src.representation.realizer import SurfaceRealizer
from src.representation.surface_common import (
    ParticleHint,
    is_punct_token,
    is_query_entity,
    parse_construction_row,
    scoped_store_cache,
    score_parsed_construction,
)
from src.representation.vi_surface import VietnameseSurfaceFrontend

if TYPE_CHECKING:
    from src.memory.store import MemoryStore

__all__ = ["BinBrain", "BinCoreModel", "BinForwardOutput", "FactEncoder"]

_VI_CHARS = frozenset(
    "ăâđêôơưĂÂĐÊÔƠƯàáảãạằắẳẵặầấẩẫậèéẻẽẹềếểễệìíỉĩịòóỏõọồốổỗộờớởỡợùúủũụừứửữựỳýỷỹỵ"
    "ÀÁẢÃẠẰẮẲẴẶẦẤẨẪẬÈÉẺẼẸỀẾỂỄỆÌÍỈĨỊÒÓỎÕỌỒỐỔỖỘỜỚỞỠỢÙÚỦŨỤỪỨỬỮỰỲÝỶỸỴ"
)
_NL_EDGE_MASK_IDS: list[int] = [int(e) for e in _G.CODE_EDGE_TYPES]
_NL_CODE_INTENT_IDS: list[int] = [int(i) for i in _G.CODE_INTENTS]
_KIND_ONTO_ALLOW: dict[_G.NodeKind, frozenset[str]] = {
    _G.NodeKind.PROPERTY: frozenset({"PROPERTY", "COLOR", "SIZE", "STATE"}),
    _G.NodeKind.EVENT_PRED: frozenset({"EVENT", "RELATION", "STATE"}),
    _G.NodeKind.QUANTITY: frozenset({"QUANTITY"}),
}
_NON_ENTITY_ONTO: frozenset[str] = frozenset({"FUNCTION", "PROPERTY", "COLOR", "SIZE", "EVENT", "RELATION", "QUANTITY"})
_NUM_LITERAL_RE = re.compile(r"-?\d+(?:\.\d+)?")


def _validate_verifier_temperature(temp: Sequence[float] | None) -> tuple[float, float, float] | None:
    """Validate optional 3-element ``(T_known, T_consistent, T_grounded)`` strictly in ``(0, 100]``."""
    if temp is None:
        return None
    if isinstance(temp, (str, bytes)) or not isinstance(temp, (list, tuple)) or len(temp) != 3:
        raise ValueError(f"verifier_temperature must be a 3-element list/tuple or None, got {temp!r}")
    out: list[float] = []
    for i, raw in enumerate(temp):
        if isinstance(raw, bool) or not isinstance(raw, (int, float)):
            raise ValueError(f"verifier_temperature[{i}] must be a real float, got {raw!r}")
        fv = float(raw)
        if not math.isfinite(fv) or fv <= 0.0 or fv > 100.0:
            raise ValueError(f"verifier_temperature[{i}] must be finite in (0.0, 100.0], got {raw!r}")
        out.append(fv)
    return (out[0], out[1], out[2])


def _detect_surface_lang(obs: Observation) -> _G.Lang:
    """Resolve EN/VI purely from ``obs.lang`` or UTF-8 Vietnamese diacritics (default EN)."""
    if obs.lang in (_G.Lang.EN, _G.Lang.VI):
        return obs.lang
    return _G.Lang.VI if (obs.text and any(c in _VI_CHARS for c in _O.normalize_nfc(obs.text))) else _G.Lang.EN


def _to_additive_mask(mask: torch.Tensor | None, name: str) -> torch.Tensor | None:
    """Convert ``torch.bool`` grammar mask to additive ``float32`` (``0.0`` / ``-inf``)."""
    if mask is None:
        return None
    if mask.dtype == torch.bool:
        return torch.where(mask, 0.0, float("-inf")).to(dtype=torch.float32)
    if not mask.is_floating_point():
        raise ValueError(f"{name} must be torch.bool or floating-point additive mask, got {mask.dtype}")
    return mask

def _pad_ptr_mask(pm: torch.Tensor, m_slots: int, total: int, ext_mask: torch.Tensor | None) -> torch.Tensor:
    """Extend a caller-supplied ``ptr_mask`` (bool or additive float) after active retrieval.

    When ``cur > m_slots``, newly appended external indices inherit allow-state strictly from
    ``pm[..., m_slots:]`` so slot-only phases (``PTR_SRC``/``PTR_DST``/``PTR_NODE``) stay masked.
    Pass ``grammar_phases`` explicitly when active retrieval grows ``M_ext`` from ``k_init == 0``
    or all-masked initial external facts.
    """
    cur = int(pm.shape[-1])
    if cur >= total:
        return pm if cur == total else pm[..., :total]
    extra, dev = total - cur, pm.device
    tail = ext_mask[:, cur - m_slots : total - m_slots].to(device=dev, dtype=torch.bool).unsqueeze(1) if (ext_mask is not None and cur >= m_slots) else None
    valid_fn = (lambda t: t) if pm.dtype == torch.bool else torch.isfinite
    if cur > m_slots:
        has_ext = valid_fn(pm[..., m_slots:]).any(dim=-1, keepdim=True)
        allow = has_ext.expand(*pm.shape[:-1], extra)
    else:
        has_slot = valid_fn(pm[..., :m_slots]).any(dim=-1, keepdim=True) if m_slots > 0 else torch.zeros((*pm.shape[:-1], 1), device=dev, dtype=torch.bool)
        allow = has_slot.expand(*pm.shape[:-1], extra)
    if pm.dtype == torch.bool:
        return torch.cat([pm, allow & tail if tail is not None else allow], dim=-1)
    pad = torch.where(allow, 0.0, float("-inf")).to(dtype=pm.dtype)
    return torch.cat([pm, pad.masked_fill(~tail, float("-inf")) if tail is not None else pad], dim=-1)

def _edge_id(rel_name: str) -> int:
    try:
        return int(_G.EdgeType[str(rel_name).strip().upper()])
    except KeyError:
        return int(_G.EdgeType.NO_EDGE)

def _records(payload: Mapping[str, Any], *keys: str) -> list[Mapping[str, Any]]:
    out: list[Mapping[str, Any]] = []
    for k in keys:
        v = payload.get(k)
        if isinstance(v, Mapping):
            out.append(v)
        elif isinstance(v, Sequence) and not isinstance(v, (str, bytes)):
            out.extend(x for x in v if isinstance(x, Mapping))
    return out


class FactEncoder(nn.Module):
    """Compact projection from retrieved ``(src_vec, rel_id, dst_vec)`` into ``d_model``."""

    def __init__(self, concept_vec_dim: int, d_model: int, *, edge_type_embed: nn.Embedding, norm_type: str = "rmsnorm", norm_eps: float = 1e-6) -> None:
        super().__init__()
        if concept_vec_dim < 1 or d_model < 1 or edge_type_embed.embedding_dim != d_model:
            raise ValueError(f"Invalid FactEncoder dims: ({concept_vec_dim}, {d_model}, {edge_type_embed.embedding_dim})")
        self.concept_vec_dim, self.d_model = int(concept_vec_dim), int(d_model)
        self.pair_proj = _L.mark_input_proj(nn.Linear(2 * self.concept_vec_dim, self.d_model, bias=False))
        self.edge_type_embed = edge_type_embed  # shared with ClosedClassEmbeddings
        self.norm = _L.build_norm(norm_type, self.d_model, eps=norm_eps)

    def forward(self, src_vecs: torch.Tensor, rel_ids: torch.Tensor, dst_vecs: torch.Tensor, *, polarity: torch.Tensor | None = None, mask: torch.Tensor | None = None) -> torch.Tensor:
        if src_vecs.shape != dst_vecs.shape or src_vecs.shape[-1] != self.concept_vec_dim:
            raise ValueError(f"Expected [..., {self.concept_vec_dim}], got {tuple(src_vecs.shape)} vs {tuple(dst_vecs.shape)}")
        if tuple(rel_ids.shape) != tuple(src_vecs.shape[:-1]):
            raise ValueError(f"rel_ids shape {tuple(rel_ids.shape)} != {tuple(src_vecs.shape[:-1])}")
        w = self.pair_proj.weight
        dev = w.device
        if src_vecs.numel() == 0:
            return torch.empty((*src_vecs.shape[:-1], self.d_model), device=dev, dtype=_L.active_compute_dtype(w.dtype, dev))
        mb = _L.as_bool_mask(mask, tuple(src_vecs.shape[:-1]), dev, "mask")
        pair = torch.cat([_L.zero_masked(src_vecs.to(dev), mb), _L.zero_masked(dst_vecs.to(dev), mb)], dim=-1)
        proj = self.pair_proj(pair if torch.is_autocast_enabled(dev.type) else pair.to(dtype=w.dtype))
        h = proj + self.edge_type_embed(rel_ids.to(device=dev, dtype=torch.long)).to(dtype=proj.dtype)
        if polarity is not None:
            h = h * torch.where(polarity.to(dev) < 0, -1.0, 1.0).to(dtype=h.dtype).unsqueeze(-1)
        return _L.zero_masked(self.norm(h), mb)


@dataclass(frozen=True)
class BinForwardOutput:
    """Complete differentiable output bundle conforming to §4.2 Tensor Contract."""

    h_surf: torch.Tensor
    x_node: torch.Tensor
    node_mask: torch.Tensor
    e_type: torch.Tensor
    slot_attn: torch.Tensor
    z_final: torch.Tensor
    y_final: torch.Tensor
    delta_state: torch.Tensor | None
    surprise_delta: torch.Tensor | None
    steps_run: int
    no_grad_steps: int
    grad_steps: int
    state_deltas: torch.Tensor
    p_halt: torch.Tensor
    q_logits_seq: torch.Tensor
    ponder_lambdas_seq: torch.Tensor
    p_ver: torch.Tensor | None
    verifier_logits: torch.Tensor | None
    active_ret_outputs: tuple[_R.ActiveRetrievalOutput, ...]
    retrieval_hops: int
    retrieval_trace: tuple[dict[str, Any], ...]
    logits_vocab: torch.Tensor
    logits_ptr: torch.Tensor
    g_copy: torch.Tensor
    probs_combined: torch.Tensor
    intent_logits: torch.Tensor
    node_kind_logits: torch.Tensor
    node_mod_logits: torch.Tensor
    query_slot_logits: torch.Tensor
    edge_logits: torch.Tensor
    z_next_pred: torch.Tensor | None
    coda_out: _C.CodaOutput
    reasoning_out: _R.ReasoningOutput
    prelude_out: _P.PreludeOutput

    @property
    def logits_ver(self) -> torch.Tensor | None:
        """Alias for ``verifier_logits`` (``[B, 3]`` float32 pre-sigmoid verifier logits)."""
        return self.verifier_logits


class BinCoreModel(nn.Module):
    """Unified differentiable ``Prelude -> Core -> Coda`` backbone for ``B0 / B1 / B2 / M1``."""

    def __init__(
        self, cfg: EffectiveConfig | ModelConfig | None = None, *, preset: str | None = None, variant: str | None = None,
        profile: str | None = None, use_delta_state: bool | None = None, use_adaptive_recurrence: bool | None = None,
        use_verifier_head: bool | None = None, d_ff_override: int | None = None, core_d_ff_override: int | None = None,
        unshared_reason_layers: int | None = None, use_active_retrieval: bool | None = None,
        use_world_model: bool = True, use_mup: bool = False, d_base: int = 128,
        beta_scale_override: float | None = None, init_model_weights: bool = True,
    ) -> None:
        super().__init__()
        eff = _L.ensure_effective_config(cfg, preset=preset, variant=variant, profile=profile)
        df = eff.variant.use_delta_state if use_delta_state is None else bool(use_delta_state)
        rf = eff.variant.use_adaptive_recurrence if use_adaptive_recurrence is None else bool(use_adaptive_recurrence)
        vf = eff.variant.use_verifier_head if use_verifier_head is None else bool(use_verifier_head)
        if (df, rf, vf) != (eff.variant.use_delta_state, eff.variant.use_adaptive_recurrence, eff.variant.use_verifier_head):
            eff = dataclasses.replace(eff, variant=AblationVariant(eff.variant.description, df, rf, vf))
        if d_ff_override is not None and int(d_ff_override) < 1:
            raise ValueError(f"d_ff_override must be >= 1, got {d_ff_override!r}")
        if core_d_ff_override is not None and int(core_d_ff_override) < 1:
            raise ValueError(f"core_d_ff_override must be >= 1, got {core_d_ff_override!r}")
        self.cfg, p, r, st = eff, eff.preset, eff.reasoning, eff.structure
        self.use_delta_state, self.use_adaptive_recurrence, self.use_verifier_head = df, rf, vf
        self.use_active_retrieval = rf if use_active_retrieval is None else bool(use_active_retrieval)
        self.use_world_model, self.use_mup, self.d_base = bool(use_world_model), bool(use_mup), int(d_base)
        self.d_ff_override = None if d_ff_override is None else int(d_ff_override)
        self.core_d_ff_override = None if core_d_ff_override is None else int(core_d_ff_override)
        core_dff = self.core_d_ff_override if self.core_d_ff_override is not None else self.d_ff_override
        self.core_d_ff_used = self.d_ff_used = p.d_ff if core_dff is None else core_dff
        self.closed_embed = _D.ClosedClassEmbeddings(p.d_model, st.max_entity_slots)
        self.concept_encoder = _D.DynamicConceptEncoder(p.d_model, p.concept_vec_dim, st.max_entity_slots, norm_type=r.norm_type, norm_eps=r.norm_eps, slot_embed=self.closed_embed.slot_embed, modifier_proj=self.closed_embed.modifier_proj)
        self.byte_encoder = _D.ByteOOVEncoder(p.d_model, p.oov_byte_dim, norm_type=r.norm_type, norm_eps=r.norm_eps)
        self.prelude = _P.SoftSurfacePrelude(eff, closed_embed=self.closed_embed, byte_encoder=self.byte_encoder, d_ff_override=self.d_ff_override, use_mup=self.use_mup, d_base=self.d_base)
        self.local_window_attn = _W.LocalWindowCrossAttention.from_config(eff, use_mup=self.use_mup)
        self.delta_memory: _W.GatedDeltaMemory | None = _W.GatedDeltaMemory.from_config(eff, beta_scale=beta_scale_override) if df else None
        self.fact_encoder = FactEncoder(p.concept_vec_dim, p.d_model, edge_type_embed=self.closed_embed.edge_type_embed, norm_type=r.norm_type, norm_eps=r.norm_eps)
        self.reasoning_core: _R.RecurrentReasoningCore | nn.ModuleList
        self.fixed_norm_in: nn.Module | None = None
        self.fixed_norm_out: nn.Module | None = None
        self._fixed_world_model: _R.LatentWorldModel | None = None
        if rf:
            self.reasoning_core = _R.RecurrentReasoningCore(eff, d_ff_override=core_dff, world_model_d_ff_override=self.d_ff_override, use_active_retrieval=self.use_active_retrieval, use_world_model=self.use_world_model, use_mup=self.use_mup, d_base=self.d_base)
            self.unshared_reason_layers = 0
        else:
            n_sub = p.reason_sublayers if unshared_reason_layers is None else int(unshared_reason_layers)
            if n_sub < 1:
                raise ValueError(f"unshared_reason_layers must be >= 1, got {n_sub}")
            self.unshared_reason_layers = n_sub
            self.reasoning_core = nn.ModuleList([_R.ReasonSublayer.from_config(eff, d_ff_override=core_dff, use_mup=self.use_mup) for _ in range(n_sub)])
            self.fixed_norm_in, self.fixed_norm_out = _L.build_norm(r.norm_type, p.d_model, eps=r.norm_eps), _L.build_norm(r.norm_type, p.d_model, eps=r.norm_eps)
            self._fixed_world_model = _R.LatentWorldModel.from_config(eff, d_ff_override=self.d_ff_override) if self.use_world_model else None
        self.verifier: _C.VerifierHead | None = _C.VerifierHead(p.d_model) if vf else None
        self.coda = _C.PointerGeneratorCoda(eff, d_ff_override=self.d_ff_override, use_mup=self.use_mup, d_base=self.d_base)
        self.construction_scorer = _C.ConstructionScorer(p.d_model)
        self.init_stats: dict[str, float] = _D.init_weights(self, eff, use_mup=self.use_mup, d_base=self.d_base, mean_recurrence=None if rf else self.unshared_reason_layers / max(1, p.reason_sublayers)) if init_model_weights else {}

    @property
    def world_model(self) -> _R.LatentWorldModel | None:
        return self.reasoning_core.world_model if isinstance(self.reasoning_core, _R.RecurrentReasoningCore) else self._fixed_world_model

    def _resolve_e_type(self, e_type: torch.Tensor | None, p_out: _P.PreludeOutput, nm: torch.Tensor) -> torch.Tensor:
        bsz, m = int(nm.shape[0]), int(nm.shape[1])
        if e_type is not None:
            if tuple(e_type.shape) != (bsz, m, m):
                raise ValueError(f"e_type expected {(bsz, m, m)}, got {tuple(e_type.shape)}")
            return e_type.to(device=nm.device, dtype=torch.int16)
        if p_out.edge_logits is not None and m > 0:
            return p_out.edge_logits.detach().argmax(dim=-1).to(torch.int16).masked_fill(~(nm.unsqueeze(2) & nm.unsqueeze(1)), int(_G.EdgeType.NO_EDGE))
        return torch.full((bsz, m, m), int(_G.EdgeType.NO_EDGE), device=nm.device, dtype=torch.int16)

    def _run_fixed_depth(
        self, x_node: torch.Tensor, eff_e: torch.Tensor, nm: torch.Tensor, *,
        m_local: torch.Tensor | None, local_mask: torch.Tensor | None,
        m_ext: torch.Tensor | None, ext_mask: torch.Tensor | None, delta_state: torch.Tensor | None,
    ) -> _R.ReasoningOutput:
        assert isinstance(self.reasoning_core, nn.ModuleList) and self.fixed_norm_in is not None and self.fixed_norm_out is not None
        bsz, dev, k_max = int(x_node.shape[0]), x_node.device, int(self.cfg.memory.retrieval.max_total_facts)
        cm = m_ext[:, :k_max] if (m_ext is not None and m_ext.shape[1] > k_max) else m_ext
        cem = ext_mask[:, :k_max] if (ext_mask is not None and ext_mask.shape[1] > k_max) else ext_mask
        wm_ctx: torch.Tensor | None = None
        if m_local is not None:
            lb = _L.as_bool_mask(local_mask, tuple(m_local.shape[:2]), dev, "local_mask")
            wm_ctx = self.local_window_attn(x_node, _L.zero_masked(m_local.to(dev, x_node.dtype), lb), lb, query_mask=nm)
        if self.delta_memory is not None and delta_state is not None:
            wd = _L.zero_masked(self.delta_memory.read_only(x_node, delta_state), nm)
            wm_ctx = wd if wm_ctx is None else (wm_ctx + wd)
        h = _L.zero_masked(self.fixed_norm_in(_L.zero_masked(x_node if wm_ctx is None else (x_node + wm_ctx), nm)), nm)
        for layer in self.reasoning_core:
            h = layer(h, eff_e, nm, cm, cem)
        h = _L.zero_masked(self.fixed_norm_out(h), nm)
        g_on, ones = torch.is_grad_enabled(), torch.ones((bsz, 1, 1), device=dev, dtype=torch.float32)
        return _R.ReasoningOutput(h, h, 1, 0 if g_on else 1, 1 if g_on else 0, _R.HaltingGate.compute_state_delta(h, x_node, nm).unsqueeze(1), torch.zeros((bsz, 1, 1), device=dev, dtype=torch.float32), ones, ones.clone(), torch.ones((bsz, 1), device=dev, dtype=torch.float32), torch.ones((bsz,), device=dev, dtype=torch.long), (), 0, (), cm, cem)

    def _encode_ep_concepts(
        self,
        ep_concept_vecs: torch.Tensor | None,
        ep_concept_mask: torch.Tensor | None,
        *,
        batch_size: int,
        device: torch.device,
        dtype: torch.dtype,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        """Project optional episode codebook ``[B, U, d_c]`` into ``[B, U, d]`` reusing Prelude weights."""
        if ep_concept_vecs is None:
            return None, None
        d_c = int(self.prelude.concept_vec_dim)
        if ep_concept_vecs.ndim != 3 or ep_concept_vecs.shape[0] != batch_size or ep_concept_vecs.shape[-1] != d_c:
            raise ValueError(f"ep_concept_vecs expected [{batch_size}, U, {d_c}], got {tuple(ep_concept_vecs.shape)}")
        u_ep = int(ep_concept_vecs.shape[1])
        ep_m = _L.as_bool_mask(ep_concept_mask, (batch_size, u_ep), device, "ep_concept_mask")
        if u_ep == 0:
            return torch.empty((batch_size, 0, int(self.prelude.d_model)), device=device, dtype=dtype), ep_m
        proj_w = self.prelude.cand_proj.weight
        ep_in = _L.zero_masked(ep_concept_vecs.to(device=device), ep_m)
        ep_p = self.prelude.cand_proj(ep_in if torch.is_autocast_enabled(device.type) else ep_in.to(dtype=proj_w.dtype))
        return _L.zero_masked(self.prelude.input_norm(ep_p).to(dtype=dtype), ep_m), ep_m

    def forward(
        self, surf_bytes: torch.Tensor, surf_mask: torch.Tensor, cand_closed_ids: torch.Tensor, cand_concept_vecs: torch.Tensor, *,
        cand_mask: torch.Tensor | None = None, e_type: torch.Tensor | None = None, node_mask: torch.Tensor | None = None,
        m_local: torch.Tensor | None = None, local_mask: torch.Tensor | None = None, m_ext: torch.Tensor | None = None,
        ext_mask: torch.Tensor | None = None, delta_state: torch.Tensor | None = None, dec_input_ids: torch.Tensor | None = None,
        grammar_vocab_mask: torch.Tensor | None = None, grammar_ptr_mask: torch.Tensor | None = None,
        grammar_phases: Sequence[str] | Sequence[Sequence[str]] | None = None, fixed_steps: int | None = None,
        tbptt_steps_override: int | None = None, enable_halting: bool | None = None, enable_delta_update: bool = True,
        active_retrieval_fn: _R.ActiveRetrievalCallback | None = None, world_action_vec: torch.Tensor | None = None,
        prelude_out: _P.PreludeOutput | None = None,
        ep_concept_vecs: torch.Tensor | None = None, ep_concept_mask: torch.Tensor | None = None,
        force_active_retrieval_cb: bool = False,
    ) -> BinForwardOutput:
        """Execute full ``Prelude -> WorkingMemory -> Core -> Verifier -> Coda`` forward pass."""
        p_out = self.prelude(surf_bytes, surf_mask, cand_closed_ids, cand_concept_vecs, cand_mask=cand_mask, node_mask=node_mask) if prelude_out is None else prelude_out
        x_node, nm = p_out.x_node, p_out.node_mask
        dev, eff_e = x_node.device, self._resolve_e_type(e_type, p_out, nm)
        em_in = _L.as_bool_mask(ext_mask, tuple(m_ext.shape[:2]), dev, "ext_mask") if (m_ext is not None and ext_mask is not None) else (ext_mask.to(device=dev, dtype=torch.bool) if ext_mask is not None else None)
        me_in = _L.zero_masked(m_ext.to(device=dev, dtype=x_node.dtype), em_in) if m_ext is not None else None
        lm_in = _L.as_bool_mask(local_mask, tuple(m_local.shape[:2]), dev, "local_mask") if (m_local is not None and local_mask is not None) else (local_mask.to(device=dev, dtype=torch.bool) if local_mask is not None else None)
        ml_in = _L.zero_masked(m_local.to(device=dev, dtype=x_node.dtype), lm_in) if m_local is not None else None
        new_delta = surp = None
        if self.delta_memory is not None:
            has_v = nm.any(dim=-1)
            dm = self.delta_memory.step(_L.masked_mean_pool(x_node, nm), state=delta_state, update=enable_delta_update, update_mask=has_v)
            new_delta, surp = dm.state, torch.where(has_v, dm.surprise_delta, torch.zeros_like(dm.surprise_delta))
        if isinstance(self.reasoning_core, _R.RecurrentReasoningCore):
            r_out = self.reasoning_core(x_node, eff_e, node_mask=nm, m_ext=me_in, ext_mask=em_in, fixed_steps=fixed_steps, tbptt_steps_override=tbptt_steps_override, enable_halting=enable_halting, enable_active_retrieval=self.use_active_retrieval, active_retrieval_fn=active_retrieval_fn if self.use_active_retrieval else None, local_window_attn=self.local_window_attn, m_local=ml_in, local_mask=lm_in, delta_memory=self.delta_memory, delta_state=new_delta, force_active_retrieval_cb=force_active_retrieval_cb)
        else:
            r_out = self._run_fixed_depth(x_node, eff_e, nm, m_local=ml_in, local_mask=lm_in, m_ext=me_in, ext_mask=em_in, delta_state=new_delta)
        vo = self.verifier(r_out.z_final, r_out.y_final, nm) if self.verifier is not None else None
        p_ver, v_logits = (vo.probs, vo.logits) if vo is not None else (None, None)
        z_next: torch.Tensor | None = None
        if world_action_vec is not None:
            wm = self.world_model
            if wm is None:
                raise RuntimeError("world_action_vec passed but use_world_model=False")
            z_next = wm(_L.masked_mean_pool(r_out.z_final, nm), world_action_vec) if world_action_vec.ndim == 2 else _L.zero_masked(wm(r_out.z_final, _L.zero_masked(world_action_vec.to(dev), nm)), nm)
        bsz_out = int(r_out.y_final.shape[0])
        m_slots, k_fin = int(r_out.y_final.shape[1]), (0 if r_out.m_ext_final is None else int(r_out.m_ext_final.shape[1]))
        ep_ctx, ep_m = self._encode_ep_concepts(ep_concept_vecs, ep_concept_mask, batch_size=bsz_out, device=dev, dtype=r_out.y_final.dtype)
        u_fin = 0 if ep_ctx is None else int(ep_ctx.shape[1])
        gv, gp = _to_additive_mask(grammar_vocab_mask, "grammar_vocab_mask"), _to_additive_mask(grammar_ptr_mask, "grammar_ptr_mask")
        if grammar_phases is not None:
            ex_p = _pad_ptr_mask(gp, m_slots, m_slots + k_fin, r_out.ext_mask_final) if gp is not None else None
            if ex_p is not None and u_fin > 0 and ex_p.shape[-1] == m_slots + k_fin:
                ep_pad = torch.zeros((*ex_p.shape[:-1], u_fin), device=dev, dtype=ex_p.dtype)
                if ep_m is not None:
                    ep_pad = ep_pad.masked_fill(~ep_m.unsqueeze(1), float("-inf"))
                ex_p = torch.cat([ex_p, ep_pad], dim=-1)
            gv, gp = _C.build_grammar_mask(self.coda.vocab, grammar_phases, m_slots, num_ext=k_fin, node_mask=nm, ext_mask=r_out.ext_mask_final, batch_size=bsz_out, device=dev, extra_vocab_mask=gv, extra_ptr_mask=ex_p, num_ep=u_fin, ep_mask=ep_m)
        elif gp is not None and gp.shape[-1] != m_slots + k_fin + u_fin and (u_fin == 0 or gp.shape[-1] != m_slots + k_fin):
            gp = _pad_ptr_mask(gp, m_slots, m_slots + k_fin, r_out.ext_mask_final)
        co = (
            self.coda(r_out.y_final, node_mask=nm, m_ext=r_out.m_ext_final, ext_mask=r_out.ext_mask_final, dec_input_ids=dec_input_ids, grammar_vocab_mask=gv, grammar_ptr_mask=gp)
            if ep_ctx is None
            else self.coda(r_out.y_final, node_mask=nm, m_ext=r_out.m_ext_final, ext_mask=r_out.ext_mask_final, dec_input_ids=dec_input_ids, grammar_vocab_mask=gv, grammar_ptr_mask=gp, ep_context=ep_ctx, ep_mask=ep_m)
        )
        return BinForwardOutput(p_out.h_surf, x_node, nm, eff_e, p_out.slot_attn, r_out.z_final, r_out.y_final, new_delta, surp, r_out.steps_run, r_out.no_grad_steps, r_out.grad_steps, r_out.state_deltas, r_out.p_halt, r_out.q_logits_seq, r_out.ponder_lambdas_seq, p_ver, v_logits, r_out.active_ret_outputs, r_out.retrieval_hops, r_out.retrieval_trace, co.logits_vocab, co.logits_ptr, co.g_copy, co.probs_combined, co.intent_logits, co.node_kind_logits, co.node_mod_logits, co.query_slot_logits, co.edge_logits, z_next, co, r_out, p_out)

    def parameter_breakdown(self) -> dict[str, int]:
        """Return deduplicated parameter counts across all 9 §4.6 module groups plus ``total``."""
        seen: set[int] = set()

        def _cnt(*mods: nn.Module | None) -> int:
            return sum(int(p.numel()) for m in mods if m is not None for p in m.parameters() if id(p) not in seen and not seen.add(id(p)))  # type: ignore[func-returns-value]

        rec = isinstance(self.reasoning_core, _R.RecurrentReasoningCore)
        groups = {
            "closed_embed_and_concept_proj": _cnt(self.closed_embed, self.concept_encoder, self.prelude.cand_proj, self.prelude.input_norm, self.fact_encoder),
            "byte_oov_encoder": _cnt(self.byte_encoder),
            "prelude_surface_encoder": _cnt(self.prelude.surface_encoder),
            "slot_graph_extractor": _cnt(self.prelude.slot_extractor, self.prelude.edge_src_proj, self.prelude.edge_dst_proj, self.prelude.edge_cls),
            "working_memory_delta": _cnt(self.delta_memory, self.local_window_attn),
            "recurrent_core_shared": _cnt(self.reasoning_core.shared_block) if rec else _cnt(self.reasoning_core, self.fixed_norm_in, self.fixed_norm_out),
            "active_retrieval_head": _cnt(self.reasoning_core.active_retrieval_head if rec else None),
            "latent_world_model": _cnt(self.world_model),
            "coda_decoder_and_heads": _cnt(self.coda, self.reasoning_core.halting_gate if rec else None, self.verifier, self.construction_scorer),
        }
        groups["total"] = sum(groups.values())
        return groups


class BinBrain(BrainInterface):
    """Neural-First ``BrainInterface`` wrapping ``BinCoreModel``, ``MemoryStore`` & ``SurfaceRealizer``."""

    def __init__(
        self, model: BinCoreModel, *, store: MemoryStore | None = None, device: torch.device | str | None = None,
        session_id: str | None = None, conformal_q_hat: float | None = None,
        verifier_temperature: Sequence[float] | None = None, force_no_abstain: bool = False,
        default_target_lang: _G.Lang | None = None, use_autocast: bool | None = None,
    ) -> None:
        self.model, self.cfg, self.store = model, model.cfg, store
        self.session_id, self.conformal_q_hat = session_id, conformal_q_hat
        self._verifier_temperature = _validate_verifier_temperature(verifier_temperature)
        self.force_no_abstain, self.default_target_lang = bool(force_no_abstain), default_target_lang
        fp = next(model.parameters(), None)
        if device is not None:
            self.device = torch.device(device)
            if fp is None or fp.device != self.device:
                self.model.to(self.device)
        else:
            self.device = fp.device if fp is not None else torch.device("cpu")
        self.use_autocast = (self.device.type == "cuda" and self.cfg.use_autocast) if use_autocast is None else bool(use_autocast)
        self.working_memory = _W.WorkingMemoryBuffer.from_config(self.cfg, batch_size=1)
        if store is not None:
            mc = getattr(store, "model_config", None) or get_default_model_config()
            self.en_frontend: EnglishSurfaceFrontend | None = EnglishSurfaceFrontend(store, model_config=mc)
            self.vi_frontend: VietnameseSurfaceFrontend | None = VietnameseSurfaceFrontend(store, model_config=mc)
            self.realizer: SurfaceRealizer | None = SurfaceRealizer(store)
        else:
            self.en_frontend = self.vi_frontend = self.realizer = None
        self.episode_id: str | None = None
        self._last_lang: _G.Lang = _G.Lang.EN
        self._pending_obs: Observation | None = None
        self._pending_inputs: dict[str, Any] | None = None
        self._last_analysis: _O.SurfaceAnalysis | None = None
        self._last_output: BinForwardOutput | None = None
        self._last_trace: dict[str, Any] | None = None
        self._last_pred_graph: _G.BinGraph | None = None
        self._last_action: Action | None = None
        self.feedback_log: list[dict[str, Any]] = []

    @property
    def verifier_temperature(self) -> tuple[float, float, float] | None:
        """Optional post-hoc per-head temperatures ``(T_known, T_consistent, T_grounded)``."""
        return self._verifier_temperature

    @verifier_temperature.setter
    def verifier_temperature(self, value: Sequence[float] | None) -> None:
        self._verifier_temperature = _validate_verifier_temperature(value)

    def _proto(self, cache: dict[str, np.ndarray], cid: str) -> np.ndarray:
        vec = cache.get(cid)
        if vec is None:
            d_c = int(self.cfg.preset.concept_vec_dim)
            if self.store is None:
                vec = np.zeros((d_c,), dtype=np.float32)
            else:
                try:
                    vec = self.model.concept_encoder.concept_prototype_d_c(self.store, cid)
                except ValueError:
                    vec = None
                if vec is None or not bool(np.any(vec)):
                    ce = self.model.concept_encoder
                    vec = ce.onto_embed.weight[_D.stable_onto_bucket(cid, ce.num_onto_buckets)].detach().to(device="cpu", dtype=torch.float32).numpy().copy()
            cache[cid] = vec
        return vec

    def _encode_obs_graph_slots(self, graph: _G.BinGraph, obs_nm: torch.Tensor) -> torch.Tensor:
        """Encode nodes of a graph-only ``Observation(text='', graph=g)`` into ``[1, M, d]``."""
        m_slots, d_m = int(obs_nm.shape[1]), int(self.cfg.preset.d_model)
        ce, cl = self.model.concept_encoder, self.model.closed_embed
        out = torch.zeros((1, m_slots, d_m), device=self.device, dtype=cl.slot_embed.weight.dtype)
        nodes = [n for n in graph.nodes if 0 <= int(n.slot_id) < m_slots]
        if not nodes:
            return out
        sids = torch.tensor([int(n.slot_id) for n in nodes], device=self.device, dtype=torch.long)
        mod_bits = torch.tensor([[1.0 if (int(n.modifiers) & int(fl)) else 0.0 for fl in _G.MODIFIER_FLAG_BITS] for n in nodes], device=self.device, dtype=out.dtype)
        c_vecs = torch.zeros((len(nodes), d_m), device=self.device, dtype=out.dtype)
        cid_pairs = [(i, n.concept_id) for i, n in enumerate(nodes) if n.concept_id]
        if cid_pairs:
            if self.store is not None:
                enc = ce.encode_concepts_from_store(self.store, [c for _, c in cid_pairs], device=self.device, dtype=out.dtype)
            else:
                bidxs = torch.tensor([_D.stable_onto_bucket(c, ce.num_onto_buckets) for _, c in cid_pairs], device=self.device, dtype=torch.long)
                enc = ce.encode_prototype(ce.onto_embed(bidxs), None, None).to(device=self.device, dtype=out.dtype)
            c_vecs[torch.tensor([i for i, _ in cid_pairs], device=self.device, dtype=torch.long)] = enc
        emb = cl.slot_embed(sids) + cl.embed_node_modifiers(mod_bits).to(dtype=out.dtype) + c_vecs
        out[0, sids] = self.model.prelude.input_norm(emb).to(dtype=out.dtype)
        return _L.zero_masked(out, obs_nm)

    def observe(self, obs: Observation) -> None:
        """Run soft surface frontend inside ``scoped_store_cache`` and stage input tensors."""
        st, d_c = self.cfg.structure, int(self.cfg.preset.concept_vec_dim)
        obs.validate(max_entity_slots=st.max_entity_slots, max_frame_depth=st.max_frame_depth)
        lang = _detect_surface_lang(obs)
        self._last_lang = lang
        if obs.episode_id is not None:
            self.episode_id = obs.episode_id
        max_len, max_oov, pcache = int(self.cfg.hardware.max_surface_len), int(st.max_oov_bytes), {}
        if self.store is not None and self.en_frontend is not None and self.vi_frontend is not None:
            with scoped_store_cache(self.store):
                analysis: _O.SurfaceAnalysis | None = (self.vi_frontend if lang == _G.Lang.VI else self.en_frontend).analyze(obs.text, max_surface_len=max_len, max_oov_bytes=max_oov)
                cv_np, cm_np = analysis.build_cand_concept_vecs(lambda c: self._proto(pcache, c), concept_vec_dim=d_c, return_mask=True)
            sb_np, sm_np, cc_np = (np.array(a, copy=True) for a in (analysis.surf_bytes, analysis.surf_mask, analysis.cand_closed_ids))
        else:
            analysis, toks = None, obs.text.split()[:max_len]
            sb_np, sm_np = _O.encode_sequence_bytes(toks, max_surface_len=len(toks), max_oov_bytes=max_oov)
            cc_np = np.zeros((len(toks), 4), dtype=np.int32)
            if toks:
                cc_np[:] = (int(lang), int(_G.PosTag.OOV), int(ParticleHint.NONE), 1)
            cv_np = np.zeros((len(toks), _O.MAX_LATTICE_CANDIDATES, d_c), dtype=np.float32)
            cm_np = np.zeros((len(toks), _O.MAX_LATTICE_CANDIDATES), dtype=np.bool_)
        obs_e = obs_nm = obs_g = None
        if not obs.text.strip() and obs.graph is not None:
            gt = obs.graph.to_tensors(max_entity_slots=st.max_entity_slots, concept_vec_dim=d_c)
            obs_e, obs_nm, obs_g = torch.from_numpy(gt["E_type"]).unsqueeze(0).to(self.device), torch.from_numpy(gt["node_mask"]).unsqueeze(0).to(self.device), obs.graph
        self._pending_obs, self._last_analysis = obs, analysis
        self._pending_inputs = {
            "lang": lang, "proto_cache": pcache, "obs_e_type": obs_e, "obs_node_mask": obs_nm, "obs_graph": obs_g,
            **{k: torch.from_numpy(v).unsqueeze(0).to(self.device) for k, v in (("surf_bytes", sb_np), ("surf_mask", sm_np), ("cand_closed_ids", cc_np), ("cand_concept_vecs", cv_np), ("cand_mask", cm_np))},
        }
        self._last_output = self._last_trace = self._last_pred_graph = self._last_action = None

    def _map_slots_with_cands(
        self, slot_attn: torch.Tensor, nm: torch.Tensor, analysis: _O.SurfaceAnalysis | None
    ) -> tuple[dict[int, str | None], dict[int, tuple[str, ...]], list[str]]:
        m_slots = int(nm.shape[1])
        out: dict[int, str | None] = dict.fromkeys(range(m_slots), None)
        cands_out: dict[int, tuple[str, ...]] = dict.fromkeys(range(m_slots), ())
        if analysis is None or slot_attn.shape[1] == 0:
            return out, cands_out, []
        attn_np, mask_np, gmass = slot_attn[0].detach().cpu().float().numpy(), nm[0].detach().cpu().numpy(), {}
        toks = getattr(analysis, "tokens", None)
        real_len = len(toks) if toks is not None else len(analysis.cand_concept_ids)
        n_tok = min(attn_np.shape[0], len(analysis.cand_concept_ids), real_len)
        if n_tok == 0:
            return out, cands_out, []
        valid_mask = mask_np.astype(bool)
        n_valid = max(1, int(valid_mask.sum()))
        # Length- and scale-invariant floor (0.5 / n_valid under softmax) drops noise slots without wiping L > M slots.
        min_peak = 0.5 * float(attn_np[:n_tok, valid_mask].sum()) / float(n_tok * n_valid)
        tok_uniq: list[list[str]] = [list(dict.fromkeys(c for c in analysis.cand_concept_ids[i] if c is not None)) for i in range(n_tok)]
        for m in range(m_slots):
            if not bool(valid_mask[m]):
                continue
            col = attn_np[:n_tok, m]
            top_i = int(np.argmax(col))
            if float(col[top_i]) <= min_peak:
                continue
            sc: dict[str, float] = {}
            for i in range(n_tok):
                w = float(col[i])
                if w > 0.0 and tok_uniq[i]:
                    sh = w / float(len(tok_uniq[i]))
                    for c in tok_uniq[i]:
                        sc[c] = sc.get(c, 0.0) + sh
                        gmass[c] = gmass.get(c, 0.0) + sh
            top_cands = tok_uniq[top_i]
            if not top_cands:
                continue
            ranked = tuple(sorted(top_cands, key=lambda c: (-sc.get(c, 0.0), top_cands.index(c))))
            cands_out[m] = ranked
            out[m] = ranked[0]
        ordered = [c for c, _ in sorted(gmass.items(), key=lambda kv: (-kv[1], kv[0]))]
        return out, cands_out, ([c for c in ordered if not c.startswith("FUNC:")] or ordered)

    def _map_slots(self, slot_attn: torch.Tensor, nm: torch.Tensor, analysis: _O.SurfaceAnalysis | None) -> tuple[dict[int, str | None], list[str]]:
        out, _, seeds = self._map_slots_with_cands(slot_attn, nm, analysis)
        return out, seeds

    def _map_slot_peak_tokens(
        self, slot_attn: torch.Tensor, nm: torch.Tensor, analysis: _O.SurfaceAnalysis | None
    ) -> dict[int, _O.LatticeToken]:
        toks = getattr(analysis, "tokens", None)
        if analysis is None or not toks or slot_attn.shape[1] == 0:
            return {}
        attn_np, mask_np = slot_attn[0].detach().cpu().float().numpy(), nm[0].detach().cpu().numpy()
        n_tok = min(attn_np.shape[0], len(analysis.cand_concept_ids), len(toks))
        if n_tok == 0:
            return {}
        valid_mask = mask_np.astype(bool)
        n_valid = max(1, int(valid_mask.sum()))
        min_peak = 0.5 * float(attn_np[:n_tok, valid_mask].sum()) / float(n_tok * n_valid)
        peaks: dict[int, _O.LatticeToken] = {}
        for m in range(int(nm.shape[1])):
            if not bool(valid_mask[m]):
                continue
            col = attn_np[:n_tok, m]
            top_i = int(np.argmax(col))
            if float(col[top_i]) > min_peak:
                peaks[m] = toks[top_i]
        return peaks

    def _resolve_entity_concept_and_name(self, orig_cid: str) -> tuple[str, str | None]:
        if not orig_cid.startswith("ENTITY:") or self.store is None:
            return orig_cid, None
        row = self.store.get_concept(orig_cid)
        resolved = str(row["parent_id"]) if (row is not None and row.get("parent_id")) else orig_cid
        proper_name: str | None = None
        for frow in self.store.get_active_facts(src_id=orig_cid, rel_type="IS_A"):
            meta = frow.get("metadata")
            if isinstance(meta, Mapping):
                pn = meta.get("proper_name")
                if isinstance(pn, str) and pn.strip():
                    proper_name = pn.strip()
                    break
        return resolved, proper_name

    def _select_slot_concept(
        self, src_sid: int, pred_kind: _G.NodeKind,
        slot_concepts: Mapping[int, str | None], slot_cands: Mapping[int, tuple[str, ...]] | None,
    ) -> str | None:
        cands = slot_cands.get(src_sid, ()) if slot_cands is not None else ()
        if len(cands) >= 2 and self.store is not None:
            allow = _KIND_ONTO_ALLOW.get(pred_kind)
            for c in cands:
                if c.startswith("FUNC:"):
                    continue
                row = self.store.get_concept(c)
                ot = str(row.get("onto_type", "")).upper() if row is not None else ""
                if allow is not None:
                    if ot in allow:
                        return c
                elif pred_kind == _G.NodeKind.ENTITY and ot and ot not in _NON_ENTITY_ONTO:
                    return c
            return cands[0]
        return slot_concepts.get(src_sid)

    def _encode_facts(self, recs: Sequence[Mapping[str, Any]], pcache: dict[str, np.ndarray], dtype: torch.dtype) -> tuple[torch.Tensor | None, torch.Tensor | None]:
        if not recs:
            return None, None
        src = torch.from_numpy(np.stack([self._proto(pcache, str(r["src_id"])) for r in recs])).unsqueeze(0).to(self.device)
        dst = torch.from_numpy(np.stack([self._proto(pcache, str(r["dst_id"])) for r in recs])).unsqueeze(0).to(self.device)
        rel = torch.tensor([[_edge_id(str(r["rel_type"])) for r in recs]], device=self.device, dtype=torch.long)
        pol = torch.tensor([[int(r.get("polarity", 1)) for r in recs]], device=self.device, dtype=torch.long)
        return self.model.fact_encoder(src, rel, dst, polarity=pol).to(dtype=dtype), torch.ones((1, len(recs)), device=self.device, dtype=torch.bool)

    def _make_active_cb(
        self, slot_concepts: Mapping[int, str | None], fact_records: list[dict[str, Any]],
        fact_keys: set[tuple[str, str, str, int]], pcache: dict[str, np.ndarray], node_dtype: torch.dtype,
    ) -> _R.ActiveRetrievalCallback | None:
        if self.store is None or not self.model.use_active_retrieval:
            return None
        store_ref, step_k, k_max = self.store, int(self.cfg.memory.retrieval.active_step_k), int(self.cfg.memory.retrieval.max_total_facts)
        tried_queries: set[tuple[str, str | None]] = set()

        def _cb(step_idx: int, ro: _R.ActiveRetrievalOutput, _zr: torch.Tensor, cur_m: torch.Tensor | None, cur_em: torch.Tensor | None) -> tuple[torch.Tensor | None, torch.Tensor | None, int, dict[str, Any]]:
            rid = int(ro.pi_rel[0].argmax().item())
            renum = _G.EdgeType(rid) if 0 <= rid < len(_G.EdgeType) else _G.EdgeType.NO_EDGE
            q_rel = None if renum == _G.EdgeType.NO_EDGE else renum.name
            b_slot, b_cid = -1, None
            m_slots = int(ro.pi_slot.shape[1])
            pi_vec = getattr(ro, "pi_cand", None)
            if pi_vec is None:
                pi_vec = ro.pi_slot
            if pi_vec.shape[1] > 0:
                for cand_s in pi_vec[0].argsort(descending=True).tolist():
                    idx_c = int(cand_s)
                    if idx_c < m_slots:
                        cid_s = slot_concepts.get(idx_c)
                    elif idx_c - m_slots < len(fact_records):
                        cid_s = str(fact_records[idx_c - m_slots]["dst_id"])
                    else:
                        cid_s = None
                    if cid_s is not None and not cid_s.startswith("FUNC:") and (cid_s, q_rel) not in tried_queries:
                        b_slot, b_cid = idx_c, cid_s
                        break
                if b_cid is None:
                    b_slot = int(pi_vec[0].argmax().item())
            rem = k_max - len(fact_records)
            added, skipped = [], (b_cid is None or rem <= 0)
            if b_cid is not None and rem > 0:
                tried_queries.add((b_cid, q_rel))
                cap = min(step_k, rem)
                for row in store_ref.query_hop(b_cid, rel_type=q_rel, direction="both", active_only=True, limit=len(fact_keys) + cap, include_ontology=True):
                    if len(added) >= cap:
                        break
                    fk = (str(row["src_id"]), str(row["rel_type"]), str(row["dst_id"]), int(row.get("polarity", 1)))
                    if fk not in fact_keys:
                        fact_keys.add(fk)
                        rec = {"fact_id": int(row["fact_id"]), "src_id": fk[0], "rel_type": fk[1], "dst_id": fk[2], "polarity": fk[3], "confidence": float(row.get("confidence", 1.0)), "tier": 2, "hop_step": int(step_idx)}
                        fact_records.append(rec)
                        added.append(rec)
            nm_out, nem_out = cur_m, cur_em
            if added:
                am, aem = self._encode_facts(added, pcache, node_dtype)
                assert am is not None and aem is not None
                if cur_m is None or cur_m.shape[1] == 0:
                    nm_out, nem_out = am, aem
                else:
                    bem = torch.ones((1, cur_m.shape[1]), device=self.device, dtype=torch.bool) if cur_em is None else cur_em
                    nm_out, nem_out = torch.cat([cur_m, am], dim=1)[:, :k_max], torch.cat([bem, aem], dim=1)[:, :k_max]
            return nm_out, nem_out, len(added), {"step": int(step_idx), "gate": float(ro.g_ret[0, 0].item()), "bridge_slot": b_slot, "bridge_concept": b_cid, "rel_type": renum.name, "num_added": len(added), "skipped": bool(skipped), "added_fact_ids": [int(r["fact_id"]) for r in added]}

        return _cb

    def _decode_slot_pointers(
        self, out: BinForwardOutput, pred_intent: _G.Intent, tgt_lang: _G.Lang,
        active: Sequence[int], pred_kinds: Mapping[int, _G.NodeKind],
        *, ep_context: torch.Tensor | None = None, ep_mask: torch.Tensor | None = None,
        ep_concept_vecs: torch.Tensor | None = None, ep_concept_mask: torch.Tensor | None = None,
    ) -> dict[int, int]:
        """Run batched Coda pointer pass matching ``encode_target_graph_sequence`` step indexing."""
        if not active:
            return {}
        if ep_context is None and ep_concept_vecs is not None:
            ep_context, ep_mask = self.model._encode_ep_concepts(
                ep_concept_vecs, ep_concept_mask, batch_size=1, device=self.device, dtype=out.y_final.dtype,
            )
        v = self.model.coda.vocab
        m_slots = int(out.y_final.shape[1])
        m_ext_f, ext_mask_f = out.reasoning_out.m_ext_final, out.reasoning_out.ext_mask_final
        k_fin = 0 if m_ext_f is None else int(m_ext_f.shape[1])
        u_fin = 0 if ep_context is None else int(ep_context.shape[1])
        d_seq = [v.bos_id, v.encode_enum(pred_intent), v.encode_enum(tgt_lang)]
        p_seq = ["INTENT", "TARGET_LANG"]
        for j, sid in enumerate(active):
            d_seq.append(v.encode_enum(pred_kinds[sid]))
            if j + 1 < len(active):
                d_seq.append(v.copy_slot_marker_id)
            p_seq.extend(["NODE_KIND_OR_EOS", "PTR_SLOT"])
        if ep_context is None:
            gv, gp = _C.build_grammar_mask(v, p_seq, m_slots, num_ext=k_fin, node_mask=out.node_mask, ext_mask=ext_mask_f, batch_size=1, device=self.device)
            co = self.model.coda(
                out.y_final, node_mask=out.node_mask, m_ext=m_ext_f, ext_mask=ext_mask_f,
                dec_input_ids=torch.tensor([d_seq], device=self.device, dtype=torch.long),
                grammar_vocab_mask=gv, grammar_ptr_mask=gp,
            )
        else:
            gv, gp = _C.build_grammar_mask(v, p_seq, m_slots, num_ext=k_fin, node_mask=out.node_mask, ext_mask=ext_mask_f, batch_size=1, device=self.device, num_ep=u_fin, ep_mask=ep_mask)
            co = self.model.coda(
                out.y_final, node_mask=out.node_mask, m_ext=m_ext_f, ext_mask=ext_mask_f,
                dec_input_ids=torch.tensor([d_seq], device=self.device, dtype=torch.long),
                grammar_vocab_mask=gv, grammar_ptr_mask=gp,
                ep_context=ep_context, ep_mask=ep_mask,
            )
        probs = co.probs_combined[0].detach().float()
        return {sid: int(probs[3 + 2 * j].argmax().item()) for j, sid in enumerate(active) if float(probs[3 + 2 * j].max().item()) > 0.0}

    def _decode_fact_dst(self, rec: Mapping[str, Any]) -> tuple[str, str | None]:
        orig_dst = str(rec["dst_id"])
        raw_cid = str(rec.get("dst_concept_id") or orig_dst)
        if raw_cid.startswith("ENTITY:"):
            return self._resolve_entity_concept_and_name(raw_cid)
        if orig_dst.startswith("ENTITY:"):
            _, lit_val = self._resolve_entity_concept_and_name(orig_dst)
            return raw_cid, lit_val
        return raw_cid, None

    def _decode_graph(
        self, out: BinForwardOutput, obs: Observation, src_lang: _G.Lang, tgt_lang: _G.Lang,
        slot_concepts: Mapping[int, str | None], fact_records: Sequence[Mapping[str, Any]],
        cptr: int | None, *, slot_tokens: Mapping[int, int] | None = None,
        slot_cands: Mapping[int, tuple[str, ...]] | None = None,
        slot_peak_tokens: Mapping[int, Any] | None = None,
        ep_concepts: Sequence[str] | None = None,
        k_facts: int | None = None,
    ) -> _G.BinGraph:
        il = out.intent_logits[0].detach().float().clone()
        if obs.domain == _G.Domain.NL:
            il[_NL_CODE_INTENT_IDS] = float("-inf")
        pred_intent = _G.Intent(int(il.argmax().item()))
        mask_row, pres_row = out.node_mask[0].detach().cpu().tolist(), out.prelude_out.slot_presence_logits[0].detach().cpu().float().tolist()
        valid = [m for m, ok in enumerate(mask_row) if ok]
        active = sorted([m for m in valid if pres_row[m] > 0.0] or ([max(valid, key=lambda m: pres_row[m])] if valid else []))
        m_slots = len(mask_row)
        eff_k = len(fact_records) if k_facts is None else int(k_facts)
        v = self.model.coda.vocab
        vs = v.vocab_size
        copied_cid: str | None = None
        copied_lit: str | None = None
        if cptr is not None:
            if 0 <= cptr - m_slots < eff_k and cptr - m_slots < len(fact_records):
                rcid, rlit = self._decode_fact_dst(fact_records[cptr - m_slots])
                if not _G.is_arbitrary_var_name(rcid):
                    copied_cid, copied_lit = rcid, rlit
            elif ep_concepts and 0 <= cptr - m_slots - eff_k < len(ep_concepts):
                ecid = str(ep_concepts[cptr - m_slots - eff_k])
                copied_cid = None if _G.is_arbitrary_var_name(ecid) else ecid
        kl_all, ml_all, ql_all = (t[0].detach().float() for t in (out.node_kind_logits, out.node_mod_logits, out.query_slot_logits))
        pred_kinds: dict[int, _G.NodeKind] = {}
        for sid in active:
            kl = kl_all[sid].clone()
            kl[int(_G.NodeKind.PAD)] = float("-inf")
            pred_kinds[sid] = _G.NodeKind(int(kl.argmax().item()))
        top_sid = max(active, key=lambda m: pres_row[m]) if active else None
        nodes, q_slots = [], []
        for sid in active:
            pk = pred_kinds[sid]
            lit_val: str | None = None
            src_slot: int | None = None
            is_marker_none = False
            if slot_tokens is not None and sid in slot_tokens:
                tok = int(slot_tokens[sid])
                if tok == v.copy_slot_marker_id:
                    cid: str | None = None
                    is_marker_none = True
                elif vs <= tok < vs + m_slots:
                    src_slot = tok - vs
                    cid = self._select_slot_concept(src_slot, pk, slot_concepts, slot_cands)
                elif vs + m_slots <= tok < vs + m_slots + eff_k:
                    fidx = tok - vs - m_slots
                    if 0 <= fidx < len(fact_records):
                        cid, lit_val = self._decode_fact_dst(fact_records[fidx])
                    else:
                        cid = None
                elif ep_concepts and vs + m_slots + eff_k <= tok < vs + m_slots + eff_k + len(ep_concepts):
                    cid = str(ep_concepts[tok - vs - m_slots - eff_k])
                else:
                    src_slot = sid
                    cid = self._select_slot_concept(sid, pk, slot_concepts, slot_cands)
            elif sid == top_sid and copied_cid is not None:
                cid, lit_val = copied_cid, copied_lit
            else:
                src_slot = sid
                cid = self._select_slot_concept(sid, pk, slot_concepts, slot_cands)
            if cid is not None and (not cid.strip() or _G.is_arbitrary_var_name(cid)):
                cid = None
            if lit_val is None and slot_peak_tokens is not None and not is_marker_none and src_slot is not None:
                ptok = slot_peak_tokens.get(src_slot)
                if ptok is not None:
                    raw_txt = str(getattr(ptok, "text", "")).strip()
                    non_punct = bool(raw_txt) and not is_punct_token(raw_txt)
                    if pk == _G.NodeKind.LITERAL and non_punct:
                        lit_val = raw_txt
                    elif pk == _G.NodeKind.QUANTITY:
                        if _NUM_LITERAL_RE.fullmatch(raw_txt):
                            lit_val = raw_txt
                        elif cid is not None and cid in _NUMERAL_CONCEPT_TO_INT:
                            lit_val = str(_NUMERAL_CONCEPT_TO_INT[cid])
                    elif pk == _G.NodeKind.ENTITY and cid is None and bool(getattr(ptok, "is_oov", False)) and non_punct:
                        lit_val = raw_txt
            ml, mods = ml_all[sid].tolist(), 0
            for bi, fl in enumerate(_G.MODIFIER_FLAG_BITS):
                if ml[bi] > 0.0:
                    mods |= int(fl)
            nodes.append(_G.GraphNode(sid, pk, cid, mods & _G.VALID_MODIFIER_MASK, literal_value=lit_val))
            if float(ql_all[sid].item()) > 0.0:
                q_slots.append(sid)
        edges: list[_G.GraphEdge] = []
        if len(active) >= 2:
            el, no_id, scored = out.edge_logits[0].detach().float(), int(_G.EdgeType.NO_EDGE), []
            for s in active:
                for d in active:
                    if s == d:
                        continue
                    row = el[s, d].clone()
                    if obs.domain == _G.Domain.NL:
                        row[_NL_EDGE_MASK_IDS] = float("-inf")
                    bid = int(row.argmax().item())
                    if bid != no_id:
                        scored.append((float((row[bid] - row[no_id]).item()), s, d, _G.EdgeType(bid)))
            scored.sort(key=lambda x: (-x[0], x[1], x[2], int(x[3])))
            edges = [_G.GraphEdge(s, d, et) for _, s, d, et in scored[: 2 * len(active)]]
        g = _G.BinGraph(obs.domain, pred_intent, tuple(nodes), tuple(edges), tuple(q_slots), target_lang=tgt_lang, source_lang=src_lang)
        g.validate(max_entity_slots=self.cfg.structure.max_entity_slots)
        return g

    def think(self) -> dict[str, Any]:
        """Run inference-mode ``Prelude -> 2-tier retrieval -> Core -> Verifier -> Coda``."""
        if self._pending_obs is None or self._pending_inputs is None:
            raise RuntimeError("observe() must be called before think()")
        obs, inp, analysis = self._pending_obs, self._pending_inputs, self._last_analysis
        lang: _G.Lang = inp["lang"]
        tgt_lang = lang if self.default_target_lang is None else self.default_target_lang
        pcache, ret_cfg = inp["proto_cache"], self.cfg.memory.retrieval
        k_init, k_max = int(ret_cfg.initial_topk), int(ret_cfg.max_total_facts)
        ac = torch.amp.autocast(self.device.type, dtype=getattr(torch, self.cfg.compute_dtype)) if self.use_autocast else contextlib.nullcontext()
        was_train = self.model.training
        self.model.eval()
        try:
            with scoped_store_cache(self.store), torch.inference_mode(), ac:
                obs_g: _G.BinGraph | None = inp.get("obs_graph")
                if obs_g is not None and inp["obs_node_mask"] is not None:
                    init_slots = self._encode_obs_graph_slots(obs_g, inp["obs_node_mask"])
                    p_out = self.model.prelude(inp["surf_bytes"], inp["surf_mask"], inp["cand_closed_ids"], inp["cand_concept_vecs"], cand_mask=inp["cand_mask"], node_mask=inp["obs_node_mask"], init_slots=init_slots)
                    slot_concepts = dict.fromkeys(range(int(p_out.node_mask.shape[1])), None)
                    for gn in obs_g.nodes:
                        if 0 <= int(gn.slot_id) < len(slot_concepts) and gn.concept_id:
                            slot_concepts[int(gn.slot_id)] = gn.concept_id
                    slot_cands: dict[int, tuple[str, ...]] = {k: ((vv,) if vv is not None else ()) for k, vv in slot_concepts.items()}
                    slot_peak_tokens: dict[int, _O.LatticeToken] = {}
                    seeds = [c for c in dict.fromkeys(v for v in slot_concepts.values() if v is not None) if not c.startswith("FUNC:")]
                else:
                    p_out = self.model.prelude(inp["surf_bytes"], inp["surf_mask"], inp["cand_closed_ids"], inp["cand_concept_vecs"], cand_mask=inp["cand_mask"], node_mask=inp["obs_node_mask"])
                    slot_concepts, slot_cands, seeds = self._map_slots_with_cands(p_out.slot_attn, p_out.node_mask, analysis)
                    slot_peak_tokens = self._map_slot_peak_tokens(p_out.slot_attn, p_out.node_mask, analysis)
                cur_concepts: set[str] = set()
                if analysis is not None:
                    n_an = min(len(analysis.tokens), len(analysis.cand_concept_ids))
                    for ti in range(n_an):
                        row_c = analysis.cand_concept_ids[ti]
                        c0 = row_c[0] if row_c else None
                        if isinstance(c0, str) and c0.startswith("CONCEPT:") and len(c0) > 8:
                            cur_concepts.add(c0)
                fact_records: list[dict[str, Any]] = []
                fact_keys: set[tuple[str, str, str, int]] = set()
                if self.store is not None and seeds:
                    q_emb: np.ndarray | None = None
                    if int(getattr(self.store, "concept_vec_dim", -1)) == int(self.cfg.preset.concept_vec_dim):
                        cand_q = np.mean(np.stack([self._proto(pcache, c) for c in seeds]), axis=0, dtype=np.float32)
                        if float(np.linalg.norm(cand_q)) > 1e-12:
                            q_emb = cand_q
                    for h in self.store.hybrid_retrieve(seed_entities=seeds, query_embed=q_emb, top_k=k_init, active_only=True, include_ontology=True, expand_type_instances=True):
                        if len(fact_records) >= k_max:
                            break
                        fk = (h.src_id, h.rel_type, h.dst_id, int(h.polarity))
                        if fk not in fact_keys:
                            fact_keys.add(fk)
                            fact_records.append({"fact_id": int(h.fact_id), "src_id": h.src_id, "rel_type": h.rel_type, "dst_id": h.dst_id, "polarity": int(h.polarity), "confidence": float(h.confidence), "score": float(h.score), "tier": 1})
                tier1_n = len(fact_records)
                fact_dst_concepts: set[str] = set()
                for rec in fact_records:
                    did_s = str(rec["dst_id"])
                    fact_dst_concepts.add(did_s)
                    if did_s.startswith("ENTITY:"):
                        fact_dst_concepts.add(self._resolve_entity_concept_and_name(did_s)[0])
                ep_concepts = sorted(set(self.working_memory.seen_concepts()) - cur_concepts - fact_dst_concepts)[:64]
                if ep_concepts:
                    ep_vecs: torch.Tensor | None = torch.from_numpy(np.stack([self._proto(pcache, c) for c in ep_concepts])).unsqueeze(0).to(self.device)
                    ep_mask: torch.Tensor | None = torch.ones((1, len(ep_concepts)), device=self.device, dtype=torch.bool)
                else:
                    ep_vecs = ep_mask = None
                m_ext, ext_mask = self._encode_facts(fact_records, pcache, p_out.x_node.dtype)
                cb = self._make_active_cb(slot_concepts, fact_records, fact_keys, pcache, p_out.x_node.dtype)
                m_loc, loc_mask = self.working_memory.get_local_window(device=self.device, dtype=p_out.x_node.dtype)
                v = self.model.coda.vocab
                dec_ids = torch.tensor([[v.bos_id, v.copy_slot_marker_id]], device=self.device, dtype=torch.long)
                ep_kw: dict[str, Any] = {"ep_concept_vecs": ep_vecs, "ep_concept_mask": ep_mask} if ep_vecs is not None else {}
                out = self.model(inp["surf_bytes"], inp["surf_mask"], inp["cand_closed_ids"], inp["cand_concept_vecs"], cand_mask=inp["cand_mask"], e_type=inp["obs_e_type"], node_mask=inp["obs_node_mask"], m_local=m_loc, local_mask=loc_mask, m_ext=m_ext, ext_mask=ext_mask, delta_state=self.working_memory.delta_state, dec_input_ids=dec_ids, grammar_phases=[_C.default_graph_phases(1)[0], "PTR_SLOT"], enable_delta_update=True, active_retrieval_fn=cb, prelude_out=p_out, **ep_kw)
                turn_vec = _L.masked_mean_pool(out.y_final, out.node_mask)
                surp = float(out.surprise_delta[0].item()) if out.surprise_delta is not None else None
                self.working_memory.push_turn(turn_vec, surprise=surp, delta_state=out.delta_state)
                self.working_memory.add_seen_concepts(cur_concepts)
                if out.p_ver is not None:
                    raw_ver = out.verifier_logits[0] if out.verifier_logits is not None else out.p_ver[0]
                    if not bool(torch.isfinite(raw_ver).all().item()):
                        p_ver_eff = raw_ver
                    elif self._verifier_temperature is not None:
                        p_ver_eff = apply_temperature_scaling(
                            raw_ver,
                            self._verifier_temperature,
                            from_logits=(out.verifier_logits is not None),
                        )
                    else:
                        p_ver_eff = out.p_ver[0]
                    vdec = _C.VerifierHead.decide_action(p_ver_eff, self.cfg.reasoning.verifier_thresholds, conformal_q_hat=self.conformal_q_hat)
                    pk, pc, pg = (float(x) for x in p_ver_eff.detach().cpu().tolist())
                else:
                    vdec, pk, pc, pg = _C.VerifierDecision("answer", 1), None, None, None
                cptr = int(out.logits_ptr[0, 1].argmax().item()) if (out.logits_ptr.shape[-1] > 0 and bool(torch.isfinite(out.logits_ptr[0, 1]).any().item())) else None
                il0 = out.intent_logits[0].detach().float().clone()
                if obs.domain == _G.Domain.NL:
                    il0[_NL_CODE_INTENT_IDS] = float("-inf")
                pi0 = _G.Intent(int(il0.argmax().item()))
                mr0, pr0 = out.node_mask[0].detach().cpu().tolist(), out.prelude_out.slot_presence_logits[0].detach().cpu().float().tolist()
                val0 = [m for m, ok in enumerate(mr0) if ok]
                act0 = sorted([m for m in val0 if pr0[m] > 0.0] or ([max(val0, key=lambda m: pr0[m])] if val0 else []))
                kl0 = out.node_kind_logits[0].detach().float()
                pk0: dict[int, _G.NodeKind] = {}
                for sid in act0:
                    kr = kl0[sid].clone()
                    kr[int(_G.NodeKind.PAD)] = float("-inf")
                    pk0[sid] = _G.NodeKind(int(kr.argmax().item()))
                eff_k = 0 if out.reasoning_out.m_ext_final is None else int(out.reasoning_out.m_ext_final.shape[1])
                slot_tokens = self._decode_slot_pointers(out, pi0, tgt_lang, act0, pk0, ep_concept_vecs=ep_vecs, ep_concept_mask=ep_mask)
                pred_g = self._decode_graph(out, obs, lang, tgt_lang, slot_concepts, fact_records, cptr, slot_tokens=slot_tokens, slot_cands=slot_cands, slot_peak_tokens=slot_peak_tokens, ep_concepts=ep_concepts or None, k_facts=eff_k)
                sel_cx: str | None = None
                if self.store is not None and obs.domain == _G.Domain.NL:
                    rows = self.store.get_constructions(
                        lang=tgt_lang.name,
                        intent=pred_g.intent.name,
                        status=("SEED", "VERIFIED"),
                    )
                    if rows:
                        f_roles: set[str] | None = None
                        f_pred: str | None = None
                        f_neg = False
                        cand_rows = rows
                        try:
                            pframe = SemanticFrame.from_bin_graph(pred_g)
                            f_roles = {arg.role.name for arg in pframe.arguments}
                            f_pred = pframe.predicate
                            f_neg = bool(int(pframe.predicate_modifiers) & int(_G.ModifierFlag.NEG))
                            f_conns = {sc.connector.name for sc in pframe.sub_clauses}
                            q_roles = {
                                arg.role.name
                                for arg in pframe.arguments
                                if is_query_entity(arg.entity)
                            }
                            compat = [
                                r
                                for r in rows
                                if score_parsed_construction(
                                    parse_construction_row(r), pframe, f_roles, f_conns, q_roles
                                )
                                is not None
                            ]
                            if compat:
                                cand_rows = compat
                        except (ValueError, KeyError):
                            f_roles, f_pred, f_neg = _C.ConstructionScorer.graph_structural_hints(pred_g)
                        _, bi = self.model.construction_scorer.score_rows(
                            turn_vec,
                            cand_rows,
                            intent_id=pred_g.intent,
                            target_lang=tgt_lang,
                            target_intent=pred_g.intent,
                            frame_roles=f_roles,
                            frame_predicate=f_pred,
                            frame_has_neg=f_neg,
                        )
                        sel_cx = str(cand_rows[bi]["construction_id"]) if bi is not None else None
        finally:
            if was_train:
                self.model.train()

        trace: dict[str, Any] = {
            "preset": self.cfg.preset_name, "variant": self.cfg.variant_name, "domain": obs.domain.name, "lang": lang.name,
            "steps_run": int(out.steps_run), "state_deltas": [float(x) for x in out.state_deltas[0].detach().cpu().tolist()],
            "halted_at": int(out.reasoning_out.halted_at[0].item()), "retrieval_tier1_count": tier1_n,
            "retrieval_hops": sum(1 for x in out.retrieval_trace if not x.get("skipped", False)), "retrieval_trace": [dict(x) for x in out.retrieval_trace],
            "total_facts_buffered": len(fact_records), "p_known": pk, "p_consistent": pc, "p_grounded": pg,
            "verifier_temperature": list(self._verifier_temperature) if self._verifier_temperature is not None else None,
            "verifier_decision": vdec.action, "conformal_set_size": int(vdec.conformal_set_size),
            "delta_state_norm": self.working_memory.delta_state_norm(),
            "delta_snapshot_bytes": len(self.working_memory.to_snapshot_bytes()) if self.model.use_delta_state else 0,
            "surprise_delta": surp, "surprise_ema": float(self.working_memory.surprise_ema),
            "wrappers": [w.wrapper_id for w in analysis.wrappers] if analysis is not None else [],
            "oov_tokens": [t.text for t in analysis.tokens if t.is_oov] if analysis is not None else [],
            "predicted_intent": pred_g.intent.name, "selected_construction_id": sel_cx,
            "slot_concepts": {str(k): v for k, v in sorted(slot_concepts.items()) if v is not None}, "graph": pred_g.to_dict(),
        }
        self._last_output, self._last_pred_graph, self._last_trace = out, pred_g, trace
        return trace

    def act(self) -> Action:
        """Emit a validated ``Action`` built strictly from neural predictions."""
        if self._last_trace is None or self._last_pred_graph is None:
            self.think()
        assert self._pending_obs is not None and self._pending_inputs is not None and self._last_trace is not None and self._last_pred_graph is not None
        obs, src_lang, st = self._pending_obs, self._pending_inputs["lang"], self.cfg.structure
        tgt_lang = src_lang if self.default_target_lang is None else self.default_target_lang
        dec = str(self._last_trace["verifier_decision"])
        if dec == "abstain" and not self.force_no_abstain:
            ag = _G.BinGraph(obs.domain, _G.Intent.ABSTAIN, (), (), target_lang=tgt_lang, source_lang=src_lang)
            act = Action(text_out="Tôi chưa biết." if tgt_lang == _G.Lang.VI else "I don't know.", lang=tgt_lang, domain=obs.domain, graph=ag, abstain=True, trace=self._last_trace)
        else:
            pg, txt, sel_cx = self._last_pred_graph, "", self._last_trace.get("selected_construction_id")
            if self.realizer is not None and self.store is not None and obs.domain == _G.Domain.NL:
                for cx in ((sel_cx, None) if sel_cx is not None else (None,)):
                    try:
                        with scoped_store_cache(self.store):
                            txt = self.realizer.realize(pg, lang=tgt_lang, construction_id=cx)
                        break
                    except (ValueError, LookupError, KeyError):
                        continue
            clarify = dec == "clarify" and not self.force_no_abstain
            if clarify and not txt:
                txt = "Bạn có thể làm rõ hơn không?" if tgt_lang == _G.Lang.VI else "Could you clarify?"
            act = Action(text_out=txt, lang=tgt_lang, domain=obs.domain, graph=pg, abstain=False, clarify=clarify, trace=self._last_trace)
        act.validate(max_entity_slots=st.max_entity_slots, max_frame_depth=st.max_frame_depth)
        self._last_action = act
        return act

    def feedback(self, fb: Feedback) -> None:
        """Record Wake feedback and apply optional ``teach_payload`` (strictly 0 backward)."""
        fb.validate(max_entity_slots=self.cfg.structure.max_entity_slots)
        raw_s = 1.0 if (fb.correction_text is not None or fb.correction_graph is not None or not fb.accepted or fb.correct is False) else max(0.0, -float(fb.reward))
        mom = float(self.cfg.memory.surprise_momentum)
        new_ema = mom * self.working_memory.surprise_ema + (1.0 - mom) * raw_s
        if fb.teach_payload is not None and self.store is not None:
            p = fb.teach_payload
            with self.store.transaction():
                for c in _records(p, "concept", "concepts"):
                    self.store.upsert_concept(str(c["concept_id"]), str(c.get("onto_type", "ENTITY")), parent_id=c.get("parent_id"), gloss_en=str(c.get("gloss_en", "")), gloss_vi=str(c.get("gloss_vi", "")), vi_classifier=c.get("vi_classifier"), default_props=tuple(c.get("default_props", ())), embed=c.get("embed"), status=str(c.get("status", "VERIFIED")), created_tick=int(c.get("created_tick", fb.tick)))
                for r in _records(p, "relation", "relations", "concept_relations"):
                    self.store.add_concept_relation(str(r["src_id"]), str(r["rel_type"]), str(r["dst_id"]), weight=float(r.get("weight", 1.0)), status=str(r.get("status", "VERIFIED")))
                for lx in _records(p, "lexicon_en"):
                    sf = str(lx["surface"])
                    self.store.upsert_lexicon_en(sf, str(lx.get("lemma", sf)), str(lx.get("pos", "NOUN")), str(lx["concept_id"]), sense_rank=int(lx.get("sense_rank", 1)), prior_prob=float(lx.get("prior_prob", 1.0)), morph_features=lx.get("morph_features"), status=str(lx.get("status", "VERIFIED")))
                for lx in _records(p, "lexicon_vi"):
                    self.store.upsert_lexicon_vi(str(lx["surface"]), str(lx.get("pos", "NOUN")), str(lx["concept_id"]), classifier=lx.get("classifier"), sense_rank=int(lx.get("sense_rank", 1)), prior_prob=float(lx.get("prior_prob", 1.0)), features=lx.get("features"), status=str(lx.get("status", "VERIFIED")))
                for fct in _records(p, "fact", "facts", "semantic_facts"):
                    self.store.add_semantic_fact(str(fct["src_id"]), str(fct["rel_type"]), str(fct["dst_id"]), fact_kind=str(fct.get("fact_kind", "TRANSIENT")), polarity=int(fct.get("polarity", 1)), confidence=float(fct.get("confidence", 1.0)), valid_from_tick=int(fct.get("valid_from_tick", fb.tick)), source=str(fct.get("source", "teach")), status=str(fct.get("status", "VERIFIED")), embed=fct.get("embed"), metadata=fct.get("metadata"))
        self.working_memory.surprise_ema = new_ema
        self.feedback_log.append({"tick": int(fb.tick), "reward": float(fb.reward), "accepted": bool(fb.accepted), "correct": fb.correct, "done": bool(fb.done), "has_teach": fb.teach_payload is not None, "surprise_ema": float(new_ema)})

    def reset(self, episode_id: str | None = None) -> None:
        """Reset transient working memory, pending observation, and last trace."""
        self.episode_id = episode_id
        self.working_memory.reset()
        self._pending_obs = self._pending_inputs = self._last_analysis = None
        self._last_output = self._last_trace = self._last_pred_graph = self._last_action = None

    def save_session_snapshot(self, session_id: str | None = None, *, dtype: str | None = None) -> bytes:
        """Serialize ``S_t`` snapshot bytes (``32,768`` B ``bfloat16`` for ``bin-base``)."""
        sd = self.cfg.state_snapshot_dtype if dtype is None else dtype
        blob = self.working_memory.to_snapshot_bytes(dtype=sd)
        sid = self.session_id if session_id is None else session_id
        if self.store is not None and sid is not None:
            self.store.upsert_session(sid, active_lang=self._last_lang.name if self._last_lang in (_G.Lang.EN, _G.Lang.VI) else "EN", state_blob=blob, state_dtype=sd)
        return blob

    def load_session_snapshot(self, blob_or_session: bytes | bytearray | memoryview | str | None = None, *, dtype: str | None = None) -> torch.Tensor:
        """Restore ``S_t`` into ``working_memory`` from raw bytes or ``user_mem.sessions``."""
        sd = self.cfg.state_snapshot_dtype if dtype is None else dtype
        if isinstance(blob_or_session, (bytes, bytearray, memoryview)):
            blob: bytes | bytearray | memoryview = blob_or_session
        else:
            sid = blob_or_session if isinstance(blob_or_session, str) else self.session_id
            if self.store is None or sid is None:
                raise ValueError("load_session_snapshot requires raw bytes or an attached store + session_id")
            row = self.store.get_session(sid)
            if row is None or row.get("state_blob") is None:
                raise KeyError(f"No saved session state_blob found for session_id={sid!r}")
            blob, sd = row["state_blob"], (str(row["state_dtype"]) if (dtype is None and row.get("state_dtype")) else sd)
        return self.working_memory.load_snapshot_bytes(blob, dtype=sd, device=self.device)

    def realize_slot_graph(self, graph: _G.BinGraph, lang: _G.Lang | None = None, *, construction_id: str | None = None, wrapper_ids: Sequence[str] | None = None, attach_wrappers: bool = True) -> str:
        """Realize a ``BinGraph`` into EN/VI surface text using the attached ``SurfaceRealizer``."""
        if self.realizer is None or self.store is None:
            raise RuntimeError("realize_slot_graph requires an attached MemoryStore")
        with scoped_store_cache(self.store):
            return self.realizer.realize(graph, lang=lang, construction_id=construction_id, wrapper_ids=wrapper_ids, attach_wrappers=attach_wrappers)
