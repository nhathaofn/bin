"""End-to-end differentiable ``BinCoreModel`` and Neural-First ``BinBrain(BrainInterface)``.

Implements ``docs/AI_RESEARCH_FOUNDATIONS.md`` §3.1 (Neural-First boundary), §3.2 (2-tier
retrieval: PPR + mid-loop ``ActiveRetrievalHead``), §4.2 Tensor Contract, and §4.6 budget.
"""

from __future__ import annotations

import contextlib
import dataclasses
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
from src.representation import graph as _G
from src.representation import oov as _O
from src.representation.en_surface import EnglishSurfaceFrontend
from src.representation.realizer import SurfaceRealizer
from src.representation.surface_common import ParticleHint, scoped_store_cache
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
    """Extend a caller-supplied ``ptr_mask`` (bool or additive float) after active retrieval."""
    cur = int(pm.shape[-1])
    if cur >= total:
        return pm if cur == total else pm[..., :total]
    extra, dev = total - cur, pm.device
    tail = ext_mask[:, cur - m_slots : total - m_slots].to(device=dev, dtype=torch.bool).unsqueeze(1) if (ext_mask is not None and cur >= m_slots) else None
    valid_fn = (lambda t: t) if pm.dtype == torch.bool else torch.isfinite
    has_slot = valid_fn(pm[..., :m_slots]).any(dim=-1, keepdim=True) if m_slots > 0 else torch.zeros((*pm.shape[:-1], 1), device=dev, dtype=torch.bool)
    has_ext = valid_fn(pm[..., m_slots:]).any(dim=-1, keepdim=True) if cur > m_slots else has_slot
    allow = (has_ext | has_slot).expand(*pm.shape[:-1], extra)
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
        self.prelude = _P.SoftSurfacePrelude(eff, closed_embed=self.closed_embed, byte_encoder=self.byte_encoder, d_ff_override=self.d_ff_override)
        self.local_window_attn = _W.LocalWindowCrossAttention.from_config(eff)
        self.delta_memory: _W.GatedDeltaMemory | None = _W.GatedDeltaMemory.from_config(eff, beta_scale=beta_scale_override) if df else None
        self.fact_encoder = FactEncoder(p.concept_vec_dim, p.d_model, edge_type_embed=self.closed_embed.edge_type_embed, norm_type=r.norm_type, norm_eps=r.norm_eps)
        self.reasoning_core: _R.RecurrentReasoningCore | nn.ModuleList
        self.fixed_norm_in: nn.Module | None = None
        self.fixed_norm_out: nn.Module | None = None
        self._fixed_world_model: _R.LatentWorldModel | None = None
        if rf:
            self.reasoning_core = _R.RecurrentReasoningCore(eff, d_ff_override=core_dff, use_active_retrieval=self.use_active_retrieval, use_world_model=self.use_world_model)
            self.unshared_reason_layers = 0
        else:
            n_sub = p.reason_sublayers if unshared_reason_layers is None else int(unshared_reason_layers)
            if n_sub < 1:
                raise ValueError(f"unshared_reason_layers must be >= 1, got {n_sub}")
            self.unshared_reason_layers = n_sub
            self.reasoning_core = nn.ModuleList([_R.ReasonSublayer.from_config(eff, d_ff_override=core_dff) for _ in range(n_sub)])
            self.fixed_norm_in, self.fixed_norm_out = _L.build_norm(r.norm_type, p.d_model, eps=r.norm_eps), _L.build_norm(r.norm_type, p.d_model, eps=r.norm_eps)
            self._fixed_world_model = _R.LatentWorldModel.from_config(eff, d_ff_override=self.d_ff_override) if self.use_world_model else None
        self.verifier: _C.VerifierHead | None = _C.VerifierHead(p.d_model) if vf else None
        self.coda = _C.PointerGeneratorCoda(eff, d_ff_override=self.d_ff_override)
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
            r_out = self.reasoning_core(x_node, eff_e, node_mask=nm, m_ext=me_in, ext_mask=em_in, fixed_steps=fixed_steps, tbptt_steps_override=tbptt_steps_override, enable_halting=enable_halting, enable_active_retrieval=self.use_active_retrieval, active_retrieval_fn=active_retrieval_fn if self.use_active_retrieval else None, local_window_attn=self.local_window_attn, m_local=ml_in, local_mask=lm_in, delta_memory=self.delta_memory, delta_state=new_delta)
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
        m_slots, k_fin = int(r_out.y_final.shape[1]), (0 if r_out.m_ext_final is None else int(r_out.m_ext_final.shape[1]))
        gv, gp = _to_additive_mask(grammar_vocab_mask, "grammar_vocab_mask"), _to_additive_mask(grammar_ptr_mask, "grammar_ptr_mask")
        if grammar_phases is not None:
            ex_p = _pad_ptr_mask(gp, m_slots, m_slots + k_fin, r_out.ext_mask_final) if gp is not None else None
            gv, gp = _C.build_grammar_mask(self.coda.vocab, grammar_phases, m_slots, num_ext=k_fin, node_mask=nm, ext_mask=r_out.ext_mask_final, batch_size=int(r_out.y_final.shape[0]), device=dev, extra_vocab_mask=gv, extra_ptr_mask=ex_p)
        elif gp is not None and gp.shape[-1] != m_slots + k_fin:
            gp = _pad_ptr_mask(gp, m_slots, m_slots + k_fin, r_out.ext_mask_final)
        co = self.coda(r_out.y_final, node_mask=nm, m_ext=r_out.m_ext_final, ext_mask=r_out.ext_mask_final, dec_input_ids=dec_input_ids, grammar_vocab_mask=gv, grammar_ptr_mask=gp)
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
        session_id: str | None = None, conformal_q_hat: float | None = None, force_no_abstain: bool = False,
        default_target_lang: _G.Lang | None = None, use_autocast: bool | None = None,
    ) -> None:
        self.model, self.cfg, self.store = model, model.cfg, store
        self.session_id, self.conformal_q_hat = session_id, conformal_q_hat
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
                    ce = self.model.concept_encoder
                    vec = ce.onto_embed.weight[_D.stable_onto_bucket(cid, ce.num_onto_buckets)].detach().to(device="cpu", dtype=torch.float32).numpy().copy()
            cache[cid] = vec
        return vec

    def _encode_obs_graph_slots(self, graph: _G.BinGraph, obs_nm: torch.Tensor) -> torch.Tensor:
        """Encode nodes of a graph-only ``Observation(text='', graph=g)`` into ``[1, M, d]``."""
        m_slots, d_m = int(obs_nm.shape[1]), int(self.cfg.preset.d_model)
        ce, cl = self.model.concept_encoder, self.model.closed_embed
        out = torch.zeros((1, m_slots, d_m), device=self.device, dtype=cl.node_kind_embed.weight.dtype)
        nodes = [n for n in graph.nodes if 0 <= int(n.slot_id) < m_slots]
        if not nodes:
            return out
        sids = torch.tensor([int(n.slot_id) for n in nodes], device=self.device, dtype=torch.long)
        kids = torch.tensor([int(n.kind) for n in nodes], device=self.device, dtype=torch.long)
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
        emb = cl.node_kind_embed(kids) + cl.slot_embed(sids) + cl.embed_node_modifiers(mod_bits).to(dtype=out.dtype) + c_vecs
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

    def _map_slots(self, slot_attn: torch.Tensor, nm: torch.Tensor, analysis: _O.SurfaceAnalysis | None) -> tuple[dict[int, str | None], list[str]]:
        m_slots = int(nm.shape[1])
        out: dict[int, str | None] = dict.fromkeys(range(m_slots), None)
        if analysis is None or slot_attn.shape[1] == 0:
            return out, []
        attn_np, mask_np, gmass = slot_attn[0].detach().cpu().float().numpy(), nm[0].detach().cpu().numpy(), {}
        n_tok = min(attn_np.shape[0], len(analysis.cand_concept_ids))
        slot_best: dict[int, tuple[float, str]] = {}
        n_valid = 0
        for m in range(m_slots):
            if not bool(mask_np[m]):
                continue
            n_valid += 1
            sc: dict[str, float] = {}
            for i in range(n_tok):
                w = float(attn_np[i, m])
                cids = [c for c in analysis.cand_concept_ids[i] if c is not None] if w > 0.0 else []
                if cids:
                    sh = w / float(len(cids))
                    for c in cids:
                        sc[c], gmass[c] = sc.get(c, 0.0) + sh, gmass.get(c, 0.0) + sh
            if sc:
                slot_best[m] = (sum(sc.values()), max(sc.items(), key=lambda kv: (kv[1], kv[0]))[0])
        if slot_best:
            thresh = sum(v[0] for v in slot_best.values()) / float(max(1, n_valid))
            for m, (tot, cid) in slot_best.items():
                if tot > thresh + 1e-12:
                    out[m] = cid
            if not any(v is not None for v in out.values()):
                bm = max(slot_best.items(), key=lambda kv: (kv[1][0], -kv[0]))[0]
                out[bm] = slot_best[bm][1]
        ordered = [c for c, _ in sorted(gmass.items(), key=lambda kv: (-kv[1], kv[0]))]
        return out, ([c for c in ordered if not c.startswith("FUNC:")] or ordered)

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
            if ro.pi_slot.shape[1] > 0:
                for cand_s in ro.pi_slot[0].argsort(descending=True).tolist():
                    cid_s = slot_concepts.get(int(cand_s))
                    if cid_s is not None and not cid_s.startswith("FUNC:") and (cid_s, q_rel) not in tried_queries:
                        b_slot, b_cid = int(cand_s), cid_s
                        break
                if b_cid is None:
                    b_slot = int(ro.pi_slot[0].argmax().item())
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

    def _decode_graph(self, out: BinForwardOutput, obs: Observation, src_lang: _G.Lang, tgt_lang: _G.Lang, slot_concepts: Mapping[int, str | None], fact_records: Sequence[Mapping[str, Any]], cptr: int | None) -> _G.BinGraph:
        il = out.intent_logits[0].detach().float().clone()
        if obs.domain == _G.Domain.NL:
            il[_NL_CODE_INTENT_IDS] = float("-inf")
        pred_intent = _G.Intent(int(il.argmax().item()))
        mask_row, pres_row = out.node_mask[0].detach().cpu().tolist(), out.prelude_out.slot_presence_logits[0].detach().cpu().float().tolist()
        valid = [m for m, ok in enumerate(mask_row) if ok]
        active = [m for m in valid if pres_row[m] > 0.0] or ([max(valid, key=lambda m: pres_row[m])] if valid else [])
        m_slots = len(mask_row)
        copied_cid = (lambda s: None if _G.is_arbitrary_var_name(s) else s)(str(fact_records[cptr - m_slots]["dst_id"])) if (cptr is not None and 0 <= cptr - m_slots < len(fact_records)) else None
        kl_all, ml_all, ql_all = (t[0].detach().float() for t in (out.node_kind_logits, out.node_mod_logits, out.query_slot_logits))
        top_sid = max(active, key=lambda m: pres_row[m]) if active else None
        nodes, q_slots = [], []
        for sid in active:
            kl = kl_all[sid].clone()
            kl[int(_G.NodeKind.PAD)] = float("-inf")
            cid = copied_cid if (sid == top_sid and copied_cid is not None) else slot_concepts.get(sid)
            if cid is not None and (not cid.strip() or _G.is_arbitrary_var_name(cid)):
                cid = None
            ml, mods = ml_all[sid].tolist(), 0
            for bi, fl in enumerate(_G.MODIFIER_FLAG_BITS):
                if ml[bi] > 0.0:
                    mods |= int(fl)
            nodes.append(_G.GraphNode(sid, _G.NodeKind(int(kl.argmax().item())), cid, mods & _G.VALID_MODIFIER_MASK))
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
                    seeds = [c for c in dict.fromkeys(v for v in slot_concepts.values() if v is not None) if not c.startswith("FUNC:")]
                else:
                    p_out = self.model.prelude(inp["surf_bytes"], inp["surf_mask"], inp["cand_closed_ids"], inp["cand_concept_vecs"], cand_mask=inp["cand_mask"], node_mask=inp["obs_node_mask"])
                    slot_concepts, seeds = self._map_slots(p_out.slot_attn, p_out.node_mask, analysis)
                fact_records: list[dict[str, Any]] = []
                fact_keys: set[tuple[str, str, str, int]] = set()
                if self.store is not None and seeds:
                    q_emb: np.ndarray | None = None
                    if int(getattr(self.store, "concept_vec_dim", -1)) == int(self.cfg.preset.concept_vec_dim):
                        cand_q = np.mean(np.stack([self._proto(pcache, c) for c in seeds]), axis=0, dtype=np.float32)
                        if float(np.linalg.norm(cand_q)) > 1e-12:
                            q_emb = cand_q
                    for h in self.store.hybrid_retrieve(seed_entities=seeds, query_embed=q_emb, top_k=k_init, active_only=True):
                        if len(fact_records) >= k_max:
                            break
                        fk = (h.src_id, h.rel_type, h.dst_id, int(h.polarity))
                        if fk not in fact_keys:
                            fact_keys.add(fk)
                            fact_records.append({"fact_id": int(h.fact_id), "src_id": h.src_id, "rel_type": h.rel_type, "dst_id": h.dst_id, "polarity": int(h.polarity), "confidence": float(h.confidence), "score": float(h.score), "tier": 1})
                tier1_n = len(fact_records)
                m_ext, ext_mask = self._encode_facts(fact_records, pcache, p_out.x_node.dtype)
                cb = self._make_active_cb(slot_concepts, fact_records, fact_keys, pcache, p_out.x_node.dtype)
                m_loc, loc_mask = self.working_memory.get_local_window(device=self.device, dtype=p_out.x_node.dtype)
                v = self.model.coda.vocab
                dec_ids = torch.tensor([[v.bos_id, v.copy_slot_marker_id]], device=self.device, dtype=torch.long)
                out = self.model(inp["surf_bytes"], inp["surf_mask"], inp["cand_closed_ids"], inp["cand_concept_vecs"], cand_mask=inp["cand_mask"], e_type=inp["obs_e_type"], node_mask=inp["obs_node_mask"], m_local=m_loc, local_mask=loc_mask, m_ext=m_ext, ext_mask=ext_mask, delta_state=self.working_memory.delta_state, dec_input_ids=dec_ids, grammar_phases=[_C.default_graph_phases(1)[0], "PTR_SLOT"], enable_delta_update=True, active_retrieval_fn=cb, prelude_out=p_out)
                turn_vec = _L.masked_mean_pool(out.y_final, out.node_mask)
                surp = float(out.surprise_delta[0].item()) if out.surprise_delta is not None else None
                self.working_memory.push_turn(turn_vec, surprise=surp, delta_state=out.delta_state)
                if out.p_ver is not None:
                    vdec = _C.VerifierHead.decide_action(out.p_ver[0], self.cfg.reasoning.verifier_thresholds, conformal_q_hat=self.conformal_q_hat)
                    pk, pc, pg = (float(x) for x in out.p_ver[0].detach().cpu().tolist())
                else:
                    vdec, pk, pc, pg = _C.VerifierDecision("answer", 1), None, None, None
                cptr = int(out.logits_ptr[0, 1].argmax().item()) if (out.logits_ptr.shape[-1] > 0 and bool(torch.isfinite(out.logits_ptr[0, 1]).any().item())) else None
                pred_g = self._decode_graph(out, obs, lang, tgt_lang, slot_concepts, fact_records, cptr)
                sel_cx: str | None = None
                if self.store is not None and obs.domain == _G.Domain.NL:
                    rows = self.store.get_constructions(lang=tgt_lang.name, intent=pred_g.intent.name)
                    if rows:
                        _, bi = self.model.construction_scorer.score_rows(turn_vec, rows, intent_id=pred_g.intent, target_lang=tgt_lang, target_intent=pred_g.intent)
                        sel_cx = str(rows[bi]["construction_id"]) if bi is not None else None
        finally:
            if was_train:
                self.model.train()

        trace: dict[str, Any] = {
            "preset": self.cfg.preset_name, "variant": self.cfg.variant_name, "domain": obs.domain.name, "lang": lang.name,
            "steps_run": int(out.steps_run), "state_deltas": [float(x) for x in out.state_deltas[0].detach().cpu().tolist()],
            "halted_at": int(out.reasoning_out.halted_at[0].item()), "retrieval_tier1_count": tier1_n,
            "retrieval_hops": sum(1 for x in out.retrieval_trace if not x.get("skipped", False)), "retrieval_trace": [dict(x) for x in out.retrieval_trace],
            "total_facts_buffered": len(fact_records), "p_known": pk, "p_consistent": pc, "p_grounded": pg,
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
