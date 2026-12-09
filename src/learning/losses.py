"""Loss functions, RLVR (`Dr. GRPO`/`GRPO`), preference ranking (`SimPO`/`DPO`),
DER++ continual replay, Active Inference EFE, calibration metrics, and staged aggregator.

Implements `docs/AI_RESEARCH_FOUNDATIONS.md` §3.2, §4.3(8), and §4.4(1–8).
All losses run in ``float32`` with strict ``NaN``-safe masking for forward & backward.
"""

from __future__ import annotations

import dataclasses
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, NamedTuple

import torch
import torch.nn.functional as F

from src.config import (
    VALID_HALTING_MODES,
    VALID_PREFERENCE_ALGORITHMS,
    VALID_RLVR_ALGORITHMS,
    DerPpConfig,
    EffectiveConfig,
    HaltingConfig,
    LossWeights,
    TrainingConfig,
)
from src.core.layers import as_bool_mask
from src.core.reasoning_core import HaltingGate, LatentWorldModel
from src.learning.calibration import (
    ConformalSetOutput,
    apply_temperature_scaling,
    calibrate_threshold,
    compute_aurc,
    compute_brier,
    compute_conformal_coverage,
    compute_ece,
    conformal_predict_set,
    fit_temperature_scaler,
    nonconformity_scores,
    probs_to_logits,
)
from src.utils import require_finite_float, require_strict_int

if TYPE_CHECKING:
    from src.core.coda import CodaOutput

_LOSS_WEIGHT_FIELDS: frozenset[str] = frozenset(f.name for f in dataclasses.fields(LossWeights))

__all__ = [
    "ActiveRetrievalLossOutput", "ConformalSetOutput", "DerPpLossOutput", "EfeScoreOutput",
    "PreferenceLossOutput", "RlvrLossOutput", "StructuredGraphLossOutput", "VerifierLossOutput",
    "active_retrieval_loss", "apply_retrieval_penalty", "apply_temperature_scaling",
    "calibrate_threshold", "compute_aurc",
    "compute_brier", "compute_conformal_coverage", "compute_ece", "compute_efe",
    "compute_staged_loss", "conformal_predict_set", "decide_epistemic_action",
    "depth_supervision_loss", "der_pp_loss", "dpo_loss", "dr_grpo_loss",
    "fit_temperature_scaler", "grpo_loss",
    "halting_loss", "jepa_world_model_loss", "nonconformity_scores", "parse_loss",
    "pointer_gen_nll_loss", "preference_loss", "probs_to_logits", "reason_loss",
    "rlvr_loss", "score_action_efe",
    "simpo_loss", "slot_alignment_loss", "verifier_loss",
]


def _zero_loss(ref: torch.Tensor | None = None, *, device: torch.device | None = None) -> torch.Tensor:
    if ref is None:
        return torch.zeros((), device=device, dtype=torch.float32)
    if ref.requires_grad and ref.numel() > 0:
        safe = torch.where(torch.isfinite(ref), ref.float(), torch.zeros((), device=ref.device, dtype=torch.float32))
        return safe.sum() * 0.0
    return torch.zeros((), device=ref.device, dtype=torch.float32)


def _masked_ce(
    logits: torch.Tensor, targets: torch.Tensor, *, mask: torch.Tensor | None = None,
    ignore_index: int = -100, label_smoothing: float = 0.0, weight: torch.Tensor | None = None,
) -> torch.Tensor:
    """Row-masked float32 CE preserving ``-inf`` class masks on valid rows, NaN-free on invalid rows."""
    ls_f = require_finite_float(label_smoothing, "label_smoothing", minimum=0.0, maximum=1.0, exclusive_max=True)
    lead, num_c, dev = tuple(logits.shape[:-1]), int(logits.shape[-1]), logits.device
    w_t = None
    if weight is not None:
        w_t = weight.to(device=dev, dtype=torch.float32)
        if tuple(w_t.shape) != (num_c,):
            raise ValueError(f"weight expected shape {(num_c,)}, got {tuple(w_t.shape)}")
    t = targets.to(device=dev, dtype=torch.long)
    if tuple(t.shape) != lead:
        raise ValueError(f"targets expected shape {lead}, got {tuple(t.shape)}")
    valid = t.ne(ignore_index)
    if mask is not None:
        valid = valid & as_bool_mask(mask, lead, dev, "mask")
    if logits.numel() == 0 or not bool(valid.any().item()):
        return _zero_loss(logits)
    if bool(((t[valid] < 0) | (t[valid] >= num_c)).any().item()):
        raise ValueError(f"targets contain out-of-range class index for C={num_c}")
    flat_l, flat_v = logits.float().reshape(-1, num_c), valid.reshape(-1)
    safe_l = torch.where(flat_v.unsqueeze(-1), flat_l, torch.zeros_like(flat_l))
    safe_t = torch.where(flat_v, t.reshape(-1), torch.zeros_like(t.reshape(-1)))
    per = F.cross_entropy(safe_l, safe_t, weight=w_t, reduction="none", label_smoothing=ls_f)
    denom = (
        torch.where(flat_v, w_t.gather(0, safe_t), torch.zeros_like(per)).sum().clamp_min(1e-8)
        if w_t is not None
        else flat_v.float().sum().clamp_min(1.0)
    )
    return torch.where(flat_v, per, torch.zeros_like(per)).sum() / denom


def _masked_bce(
    logits: torch.Tensor, targets: torch.Tensor, *, mask: torch.Tensor | None = None,
    pos_weight: torch.Tensor | None = None,
) -> torch.Tensor:
    dev = logits.device
    t = targets.to(device=dev, dtype=torch.float32)
    if tuple(t.shape) != tuple(logits.shape):
        raise ValueError(f"targets expected shape {tuple(logits.shape)}, got {tuple(t.shape)}")
    mb = as_bool_mask(mask, tuple(logits.shape), dev, "mask")
    if logits.numel() == 0 or (mb is not None and not bool(mb.any().item())):
        return _zero_loss(logits)
    lf = torch.where(mb, logits.float(), torch.zeros_like(logits.float())) if mb is not None else logits.float()
    tf = torch.where(mb, t, torch.zeros_like(t)) if mb is not None else t
    pw = pos_weight.to(device=dev, dtype=torch.float32) if pos_weight is not None else None
    per = F.binary_cross_entropy_with_logits(lf, tf, reduction="none", pos_weight=pw)
    return per.mean() if mb is None else torch.where(mb, per, torch.zeros_like(per)).sum() / mb.float().sum().clamp_min(1.0)


def _squeeze_last_if_unit(t: torch.Tensor, ndim: int, name: str) -> torch.Tensor:
    if t.ndim == ndim + 1 and t.shape[-1] == 1:
        return t.squeeze(-1)
    if t.ndim != ndim:
        raise ValueError(f"{name} expected {ndim}D (or trailing dim 1), got {tuple(t.shape)}")
    return t


# --- 1. Supervised Parse & Reason (§4.4(1)) ---


@dataclass(frozen=True)
class StructuredGraphLossOutput:
    loss: torch.Tensor
    intent_loss: torch.Tensor
    node_kind_loss: torch.Tensor
    edge_loss: torch.Tensor
    node_mod_loss: torch.Tensor
    query_slot_loss: torch.Tensor
    pointer_loss: torch.Tensor


def pointer_gen_nll_loss(
    probs_combined: torch.Tensor, targets: torch.Tensor, *, mask: torch.Tensor | None = None,
    ignore_index: int = -100, eps: float = 1e-8,
) -> torch.Tensor:
    """Negative log-likelihood ``-log(clamp(p_target, eps))`` over Pointer-Generator probs."""
    eps_f = require_finite_float(eps, "eps", minimum=0.0, exclusive_min=True)
    lead, v_tot, dev = tuple(probs_combined.shape[:-1]), int(probs_combined.shape[-1]), probs_combined.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        t = targets.to(device=dev, dtype=torch.long)
        if tuple(t.shape) != lead:
            raise ValueError(f"targets expected shape {lead}, got {tuple(t.shape)}")
        valid = t.ne(ignore_index)
        if mask is not None:
            valid = valid & as_bool_mask(mask, lead, dev, "mask")
        if probs_combined.numel() == 0 or v_tot == 0 or not bool(valid.any().item()):
            return _zero_loss(probs_combined)
        if bool(((t[valid] < 0) | (t[valid] >= v_tot)).any().item()):
            raise ValueError(f"pointer targets out of range [0, {v_tot - 1}]")
        p_raw = probs_combined.float().gather(dim=-1, index=torch.where(valid, t, torch.zeros_like(t)).unsqueeze(-1)).squeeze(-1)
        nll = -torch.log(torch.where(valid, p_raw, torch.ones_like(p_raw)).clamp(min=eps_f))
        return torch.where(valid, nll, torch.zeros_like(nll)).sum() / valid.float().sum().clamp_min(1.0)


def _coda_pointer_nll_loss(
    coda_out: CodaOutput, targets: torch.Tensor, *, mask: torch.Tensor | None, ignore_index: int, eps_f: float,
) -> torch.Tensor:
    """Log-space Pointer-Generator NLL (``log_softmax`` + ``logsigmoid``; no ``clamp(eps)`` dead zone)."""
    lv, lp, cl = coda_out.logits_vocab.float(), coda_out.logits_ptr.float(), coda_out.copy_logits
    assert cl is not None
    lead, v_sz, p_sz, dev = tuple(lv.shape[:-1]), int(lv.shape[-1]), int(lp.shape[-1]), lv.device
    v_tot, t = v_sz + p_sz, targets.to(device=dev, dtype=torch.long)
    if tuple(t.shape) != lead:
        raise ValueError(f"targets expected shape {lead}, got {tuple(t.shape)}")
    valid = t.ne(ignore_index) & (as_bool_mask(mask, lead, dev, "mask") if mask is not None else torch.ones(lead, device=dev, dtype=torch.bool))
    if not bool(valid.any().item()):
        return _zero_loss(coda_out.probs_combined)
    if bool(((t[valid] < 0) | (t[valid] >= v_tot)).any().item()):
        raise ValueError(f"pointer targets out of range [0, {v_tot - 1}]")
    fin_v = torch.isfinite(lv)
    has_v = fin_v.any(dim=-1, keepdim=True)
    log_pv = F.log_softmax(torch.where(has_v, lv, torch.zeros_like(lv)), dim=-1)
    has_p = torch.isfinite(lp).any(dim=-1, keepdim=True) if p_sz > 0 else torch.zeros_like(has_v)
    both, cf, is_ptr = (has_v & has_p).squeeze(-1), cl.float().squeeze(-1), t >= v_sz
    vi = torch.where(valid & ~is_ptr, t, torch.zeros_like(t))
    v_ok = fin_v.gather(-1, vi.unsqueeze(-1)).squeeze(-1)
    v_lp = torch.where(both, F.logsigmoid(-cf), torch.zeros_like(cf)) + log_pv.gather(-1, vi.unsqueeze(-1)).squeeze(-1)
    if p_sz > 0:
        fin_p = torch.isfinite(lp)
        log_pp = F.log_softmax(torch.where(has_p, lp, torch.zeros_like(lp)), dim=-1)
        pi = torch.where(valid & is_ptr, t - v_sz, torch.zeros_like(t))
        p_ok = fin_p.gather(-1, pi.unsqueeze(-1)).squeeze(-1)
        p_lp = torch.where(both, F.logsigmoid(cf), torch.zeros_like(cf)) + log_pp.gather(-1, pi.unsqueeze(-1)).squeeze(-1)
        ok, chosen_lp = torch.where(is_ptr, p_ok, v_ok), torch.where(is_ptr, p_lp, v_lp)
    else:
        ok, chosen_lp = v_ok, v_lp
    good = valid & ok
    nll = torch.where(good, -torch.where(good, chosen_lp, torch.zeros_like(chosen_lp)), torch.full_like(chosen_lp, -math.log(eps_f)))
    return torch.where(valid, nll, torch.zeros_like(nll)).sum() / valid.float().sum().clamp_min(1.0)


def _structured_graph_loss(
    *, intent_logits: torch.Tensor | None = None, intent_targets: torch.Tensor | None = None,
    node_kind_logits: torch.Tensor | None = None, node_kind_targets: torch.Tensor | None = None,
    edge_logits: torch.Tensor | None = None, edge_targets: torch.Tensor | None = None,
    node_mask: torch.Tensor | None = None, node_mod_logits: torch.Tensor | None = None,
    node_mod_targets: torch.Tensor | None = None, query_slot_logits: torch.Tensor | None = None,
    query_slot_targets: torch.Tensor | None = None, probs_combined: torch.Tensor | None = None,
    pointer_targets: torch.Tensor | None = None, pointer_mask: torch.Tensor | None = None,
    coda_out: CodaOutput | None = None, label_smoothing: float | None = None,
    ignore_index: int = -100, cfg: EffectiveConfig | TrainingConfig | None = None,
    component_weights: Mapping[str, float] | None = None, eps: float = 1e-8,
    mask_edge_diagonal: bool = False, edge_no_edge_weight: float | None = None,
    node_mod_pos_weight: float | torch.Tensor | None = None,
) -> StructuredGraphLossOutput:
    if coda_out is not None:
        intent_logits = coda_out.intent_logits if intent_logits is None else intent_logits
        node_kind_logits = coda_out.node_kind_logits if node_kind_logits is None else node_kind_logits
        edge_logits = coda_out.edge_logits if edge_logits is None else edge_logits
        node_mod_logits = coda_out.node_mod_logits if node_mod_logits is None else node_mod_logits
        query_slot_logits = coda_out.query_slot_logits if query_slot_logits is None else query_slot_logits
        probs_combined = coda_out.probs_combined if probs_combined is None else probs_combined

    tr = cfg.training if isinstance(cfg, EffectiveConfig) else cfg
    ls_raw = (tr.label_smoothing if tr is not None else 0.0) if label_smoothing is None else label_smoothing
    ls = require_finite_float(ls_raw, "label_smoothing", minimum=0.0, maximum=1.0, exclusive_max=True)
    eps_f = require_finite_float(eps, "eps", minimum=0.0, exclusive_min=True)
    enw = None if edge_no_edge_weight is None else require_finite_float(edge_no_edge_weight, "edge_no_edge_weight", minimum=0.0, exclusive_min=True)
    if node_mod_pos_weight is not None and not isinstance(node_mod_pos_weight, torch.Tensor):
        require_finite_float(node_mod_pos_weight, "node_mod_pos_weight", minimum=0.0)
    ref = next((x for x in (intent_logits, node_kind_logits, edge_logits, node_mod_logits, query_slot_logits, probs_combined) if x is not None), None)
    cw = {k: require_finite_float(v, f"component_weights[{k!r}]", minimum=0.0) for k, v in component_weights.items()} if component_weights is not None else {}

    with torch.amp.autocast(device_type=ref.device.type if ref is not None else "cpu", enabled=False):
        z = _zero_loss(ref)
        l_int = _masked_ce(intent_logits, intent_targets, ignore_index=ignore_index, label_smoothing=ls) if (intent_logits is not None and intent_targets is not None) else z
        l_nk = _masked_ce(node_kind_logits, node_kind_targets, mask=node_mask, ignore_index=ignore_index, label_smoothing=ls) if (node_kind_logits is not None and node_kind_targets is not None) else z
        if edge_logits is not None and edge_targets is not None:
            nm_e = as_bool_mask(node_mask, (edge_logits.shape[0], edge_logits.shape[1]), edge_logits.device, "node_mask")
            edge_mask = None if nm_e is None else (nm_e[:, :, None] & nm_e[:, None, :])
            if mask_edge_diagonal:
                m_sz = int(edge_logits.shape[1])
                off_diag = ~torch.eye(m_sz, dtype=torch.bool, device=edge_logits.device).unsqueeze(0)
                edge_mask = off_diag.expand(edge_logits.shape[0], m_sz, m_sz) if edge_mask is None else (edge_mask & off_diag)
            ew: torch.Tensor | None = None
            if enw is not None:
                num_ec = int(edge_logits.shape[-1])
                ew = torch.ones((num_ec,), device=edge_logits.device, dtype=torch.float32)
                if num_ec > 0:
                    ew[0] = enw
            l_edge = _masked_ce(edge_logits, edge_targets, mask=edge_mask, ignore_index=ignore_index, label_smoothing=ls, weight=ew)
        else:
            l_edge = z
        if node_mod_logits is not None and node_mod_targets is not None:
            nm_m = as_bool_mask(node_mask, (node_mod_logits.shape[0], node_mod_logits.shape[1]), node_mod_logits.device, "node_mask")
            mod_pw = None if node_mod_pos_weight is None else torch.as_tensor(node_mod_pos_weight, device=node_mod_logits.device, dtype=torch.float32)
            l_mod = _masked_bce(node_mod_logits, node_mod_targets, mask=None if nm_m is None else nm_m.unsqueeze(-1).expand_as(node_mod_logits), pos_weight=mod_pw)
        else:
            l_mod = z
        l_qs = _masked_bce(query_slot_logits, query_slot_targets, mask=node_mask) if (query_slot_logits is not None and query_slot_targets is not None) else z
        if probs_combined is not None and pointer_targets is not None:
            use_log_ptr = coda_out is not None and probs_combined is coda_out.probs_combined and coda_out.copy_logits is not None and int(coda_out.logits_vocab.shape[-1]) > 0
            l_ptr = _coda_pointer_nll_loss(coda_out, pointer_targets, mask=pointer_mask, ignore_index=ignore_index, eps_f=eps_f) if use_log_ptr else pointer_gen_nll_loss(probs_combined, pointer_targets, mask=pointer_mask, ignore_index=ignore_index, eps=eps_f)
        else:
            l_ptr = z
        parts = [
            float(cw.get(k, 1.0)) * term for k, term, on in (
                ("intent", l_int, intent_logits is not None and intent_targets is not None),
                ("node_kind", l_nk, node_kind_logits is not None and node_kind_targets is not None),
                ("edge", l_edge, edge_logits is not None and edge_targets is not None),
                ("node_mod", l_mod, node_mod_logits is not None and node_mod_targets is not None),
                ("query_slot", l_qs, query_slot_logits is not None and query_slot_targets is not None),
                ("pointer", l_ptr, probs_combined is not None and pointer_targets is not None),
            ) if on and float(cw.get(k, 1.0)) != 0.0
        ]
        total = sum(parts[1:], parts[0]) if parts else z
    return StructuredGraphLossOutput(total, l_int, l_nk, l_edge, l_mod, l_qs, l_ptr)


def parse_loss(
    *, intent_logits: torch.Tensor | None = None, intent_targets: torch.Tensor | None = None,
    node_kind_logits: torch.Tensor | None = None, node_kind_targets: torch.Tensor | None = None,
    edge_logits: torch.Tensor | None = None, edge_targets: torch.Tensor | None = None,
    node_mask: torch.Tensor | None = None, node_mod_logits: torch.Tensor | None = None,
    node_mod_targets: torch.Tensor | None = None, query_slot_logits: torch.Tensor | None = None,
    query_slot_targets: torch.Tensor | None = None, probs_combined: torch.Tensor | None = None,
    pointer_targets: torch.Tensor | None = None, pointer_mask: torch.Tensor | None = None,
    coda_out: CodaOutput | None = None, label_smoothing: float | None = None,
    ignore_index: int = -100, cfg: EffectiveConfig | TrainingConfig | None = None,
    component_weights: Mapping[str, float] | None = None, eps: float = 1e-8,
    mask_edge_diagonal: bool = False, edge_no_edge_weight: float | None = None,
    node_mod_pos_weight: float | torch.Tensor | None = None,
) -> StructuredGraphLossOutput:
    """Supervised surface-to-``BinGraph`` parse loss (`§4.4(1)`)."""
    return _structured_graph_loss(
        intent_logits=intent_logits, intent_targets=intent_targets, node_kind_logits=node_kind_logits,
        node_kind_targets=node_kind_targets, edge_logits=edge_logits, edge_targets=edge_targets,
        node_mask=node_mask, node_mod_logits=node_mod_logits, node_mod_targets=node_mod_targets,
        query_slot_logits=query_slot_logits, query_slot_targets=query_slot_targets,
        probs_combined=probs_combined, pointer_targets=pointer_targets, pointer_mask=pointer_mask,
        coda_out=coda_out, label_smoothing=label_smoothing, ignore_index=ignore_index,
        cfg=cfg, component_weights=component_weights, eps=eps,
        mask_edge_diagonal=mask_edge_diagonal, edge_no_edge_weight=edge_no_edge_weight,
        node_mod_pos_weight=node_mod_pos_weight,
    )


def reason_loss(
    *, intent_logits: torch.Tensor | None = None, intent_targets: torch.Tensor | None = None,
    node_kind_logits: torch.Tensor | None = None, node_kind_targets: torch.Tensor | None = None,
    edge_logits: torch.Tensor | None = None, edge_targets: torch.Tensor | None = None,
    node_mask: torch.Tensor | None = None, node_mod_logits: torch.Tensor | None = None,
    node_mod_targets: torch.Tensor | None = None, query_slot_logits: torch.Tensor | None = None,
    query_slot_targets: torch.Tensor | None = None, probs_combined: torch.Tensor | None = None,
    pointer_targets: torch.Tensor | None = None, pointer_mask: torch.Tensor | None = None,
    coda_out: CodaOutput | None = None, label_smoothing: float | None = None,
    ignore_index: int = -100, cfg: EffectiveConfig | TrainingConfig | None = None,
    component_weights: Mapping[str, float] | None = None, eps: float = 1e-8,
    mask_edge_diagonal: bool = False, edge_no_edge_weight: float | None = None,
    node_mod_pos_weight: float | torch.Tensor | None = None,
) -> StructuredGraphLossOutput:
    """Supervised answer-graph / Pointer-Generator reasoning loss (`§4.4(1)`)."""
    return _structured_graph_loss(
        intent_logits=intent_logits, intent_targets=intent_targets, node_kind_logits=node_kind_logits,
        node_kind_targets=node_kind_targets, edge_logits=edge_logits, edge_targets=edge_targets,
        node_mask=node_mask, node_mod_logits=node_mod_logits, node_mod_targets=node_mod_targets,
        query_slot_logits=query_slot_logits, query_slot_targets=query_slot_targets,
        probs_combined=probs_combined, pointer_targets=pointer_targets, pointer_mask=pointer_mask,
        coda_out=coda_out, label_smoothing=label_smoothing, ignore_index=ignore_index,
        cfg=cfg, component_weights=component_weights, eps=eps,
        mask_edge_diagonal=mask_edge_diagonal, edge_no_edge_weight=edge_no_edge_weight,
        node_mod_pos_weight=node_mod_pos_weight,
    )


def slot_alignment_loss(
    slot_attn: torch.Tensor, slot_token_targets: torch.Tensor, surf_mask: torch.Tensor | None = None, *,
    bg_token_mask: torch.Tensor | None = None, active_slot_mask: torch.Tensor | None = None,
    bg_weight: float = 0.2, ignore_index: int = -100, eps: float = 1e-8,
    slot_attn_logits: torch.Tensor | None = None,
) -> torch.Tensor:
    """Supervised slot-to-token alignment loss (col NLL + row NLL + optional bg suppression).

    Accepts native ``[B, L, M]`` or transposed ``[B, M, L]`` layouts. When raw pre-softmax
    *slot_attn_logits* is given, computes exact ``log_softmax`` + ``logsumexp`` (no dead clamp zone).
    """
    if slot_attn.ndim != 3 or slot_token_targets.ndim != 2:
        raise ValueError(f"Expected 3D slot_attn and 2D targets, got {tuple(slot_attn.shape)}, {tuple(slot_token_targets.shape)}")
    if slot_attn_logits is not None and tuple(slot_attn_logits.shape) != tuple(slot_attn.shape):
        raise ValueError(f"slot_attn_logits shape {tuple(slot_attn_logits.shape)} != slot_attn shape {tuple(slot_attn.shape)}")
    eps_f = require_finite_float(eps, "eps", minimum=0.0, exclusive_min=True)
    bg_w = require_finite_float(bg_weight, "bg_weight", minimum=0.0)
    bsz, m_slots = int(slot_token_targets.shape[0]), int(slot_token_targets.shape[1])
    if int(slot_attn.shape[0]) != bsz:
        raise ValueError(f"slot_attn batch {slot_attn.shape[0]} != slot_token_targets batch {bsz}")
    d1, d2 = int(slot_attn.shape[1]), int(slot_attn.shape[2])
    if d1 == m_slots and d2 != m_slots:
        need_t, seq_len = False, d2
    elif d2 == m_slots and d1 != m_slots:
        need_t, seq_len = True, d1
    elif d1 == m_slots and d2 == m_slots:
        seq_len = d1
        with torch.no_grad():
            af = slot_attn.detach().float()
            sm_chk = as_bool_mask(surf_mask, (bsz, seq_len), af.device, "surf_mask")
            if sm_chk is not None and bool(sm_chk.any().item()):
                err_last, err_mid = (af.sum(-1)[sm_chk] - 1.0).abs().mean().item(), (af.sum(1)[sm_chk] - 1.0).abs().mean().item()
            elif af.numel() > 0:
                err_last, err_mid = (af.sum(-1) - 1.0).abs().mean().item(), (af.sum(1) - 1.0).abs().mean().item()
            else:
                err_last = err_mid = 0.0
        need_t = not (err_mid + 1e-4 < err_last)
    else:
        raise ValueError(f"slot_attn shape {tuple(slot_attn.shape)} incompatible with M={m_slots}")
    attn_bml = slot_attn.transpose(1, 2) if need_t else slot_attn
    logits_bml = (slot_attn_logits.transpose(1, 2) if need_t else slot_attn_logits) if slot_attn_logits is not None else None
    dev = attn_bml.device
    if bsz == 0 or m_slots == 0 or seq_len == 0:
        return _zero_loss(slot_attn_logits if slot_attn_logits is not None else slot_attn)
    sm = torch.ones((bsz, seq_len), device=dev, dtype=torch.bool) if surf_mask is None else as_bool_mask(surf_mask, (bsz, seq_len), dev, "surf_mask")
    act_mask = as_bool_mask(active_slot_mask, (bsz, m_slots), dev, "active_slot_mask") if active_slot_mask is not None else None
    tgt = slot_token_targets.to(device=dev, dtype=torch.long)
    sup = tgt.ne(ignore_index) & (tgt >= 0) & (tgt < seq_len)
    safe_idx = torch.where(sup, tgt, torch.zeros_like(tgt))
    sup = sup & sm.gather(1, safe_idx)
    if act_mask is not None:
        sup = sup & act_mask
    bg = (as_bool_mask(bg_token_mask, (bsz, seq_len), dev, "bg_token_mask") & sm) if (bg_token_mask is not None and bg_w > 0.0) else None
    act = (sup if act_mask is None else act_mask) if bg is not None else None

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        if logits_bml is not None:
            lf = logits_bml.float()
            fin_l = torch.isfinite(lf)
            log_p = F.log_softmax(torch.where(fin_l.any(1, keepdim=True), lf, torch.zeros_like(lf)), dim=1)
            total = _zero_loss(logits_bml)
            sup_ok = sup & fin_l.gather(2, safe_idx.unsqueeze(-1)).squeeze(-1)
            if bool(sup_ok.any().item()):
                lp_c = torch.where(sup_ok, log_p.gather(2, safe_idx.unsqueeze(-1)).squeeze(-1), torch.zeros_like(sup_ok, dtype=log_p.dtype))
                l_row = torch.where(sm.unsqueeze(1) & fin_l, log_p, torch.full_like(log_p, float("-inf")))
                nll = torch.logsumexp(torch.where(sup_ok.unsqueeze(-1), l_row, torch.zeros_like(l_row)), dim=-1) - 2.0 * lp_c
                total = total + torch.where(sup_ok, nll, torch.zeros_like(nll)).sum() / sup_ok.float().sum().clamp_min(1.0)
            if bg is not None and act is not None:
                inact = (~act).unsqueeze(-1) & fin_l
                bg_v = bg & inact.any(dim=1)
                if bool(bg_v.any().item()):
                    ilp = torch.where(inact, log_p, torch.full_like(log_p, float("-inf")))
                    bn = -torch.logsumexp(torch.where(bg_v.unsqueeze(1), ilp, torch.zeros_like(ilp)), dim=1)
                    total = total + bg_w * (torch.where(bg_v, bn, torch.zeros_like(bn)).sum() / bg_v.float().sum().clamp_min(1.0))
            return total
        a, total = attn_bml.float().clamp_min(0.0), _zero_loss(slot_attn)
        if bool(sup.any().item()):
            p_col = a.gather(2, safe_idx.unsqueeze(-1)).squeeze(-1)
            row_sum = torch.where(sm.unsqueeze(1), a, torch.zeros_like(a)).sum(dim=-1).clamp_min(eps_f)
            nll = -torch.log(p_col.clamp_min(eps_f)) - torch.log((p_col / row_sum).clamp_min(eps_f))
            total = total + torch.where(sup, nll, torch.zeros_like(nll)).sum() / sup.float().sum().clamp_min(1.0)
        if bg is not None and act is not None:
            bg_v = bg & (~act).any(dim=-1, keepdim=True)
            if bool(bg_v.any().item()):
                act_mass = (a * act.float().unsqueeze(-1)).sum(dim=1).clamp(0.0, 1.0)
                bn = -torch.log((1.0 - act_mass).clamp_min(eps_f))
                total = total + bg_w * (torch.where(bg_v, bn, torch.zeros_like(bn)).sum() / bg_v.float().sum().clamp_min(1.0))
        return total


# --- 2. Depth / Halting Supervision (§4.4(2)) ---


def depth_supervision_loss(
    q_logits_seq: torch.Tensor, hop_depths: torch.Tensor, *,
    step_correct: torch.Tensor | None = None, step_mask: torch.Tensor | None = None, step_offset: int = 0,
) -> torch.Tensor:
    """Binary halting supervision ``c_r = 1[(r >= hop_depth) & step_correct_r]`` (`§4.4(2)`).

    Note: Averages over all unmasked steps in *q_logits_seq*. For exact ``1/k`` TBPTT weighting,
    pass the last ``k`` grad-enabled steps ``q_logits_seq[:, -k:]`` with
    ``step_offset=no_grad_steps`` (passing the full ``R``-step trajectory divides by ``R``).
    """
    offset_i = require_strict_int(step_offset, "step_offset", minimum=0)
    q = _squeeze_last_if_unit(q_logits_seq, 2, "q_logits_seq")
    bsz, steps, dev = int(q.shape[0]), int(q.shape[1]), q.device
    hops = hop_depths.to(device=dev)
    if tuple(hops.shape) != (bsz,):
        raise ValueError(f"hop_depths expected shape {(bsz,)}, got {tuple(hops.shape)}")
    if bsz == 0 or steps == 0:
        return _zero_loss(q_logits_seq)
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        r_idx = torch.arange(offset_i + 1, offset_i + steps + 1, device=dev, dtype=torch.float32).unsqueeze(0)
        targets = r_idx >= hops.float().unsqueeze(-1)
        if step_correct is not None:
            sc = _squeeze_last_if_unit(step_correct.to(device=dev), 2, "step_correct")
            if tuple(sc.shape) != (bsz, steps):
                raise ValueError(f"step_correct expected shape {(bsz, steps)}, got {tuple(sc.shape)}")
            targets = targets & (sc.float() > 0.5)
        sm = _squeeze_last_if_unit(step_mask, 2, "step_mask") if step_mask is not None else None
        return _masked_bce(q, targets.float(), mask=sm)


def halting_loss(
    q_logits_seq: torch.Tensor | None = None, ponder_lambdas_seq: torch.Tensor | None = None, *,
    mode: str | None = None, hop_depths: torch.Tensor | None = None, step_correct: torch.Tensor | None = None,
    step_mask: torch.Tensor | None = None, prior_lambda: float | None = None, step_offset: int = 0,
    cfg: EffectiveConfig | HaltingConfig | None = None,
) -> torch.Tensor:
    """Halting loss dispatching between ``convergence`` (BCE) and ``ponder_kl`` (geometric KL)."""
    h_cfg = cfg.reasoning.halting if isinstance(cfg, EffectiveConfig) else cfg
    eff_mode = (h_cfg.mode if h_cfg is not None else "convergence") if mode is None else mode
    if eff_mode not in VALID_HALTING_MODES:
        raise ValueError(f"Invalid halting mode {eff_mode!r}; expected {sorted(VALID_HALTING_MODES)}")
    if eff_mode == "convergence":
        if q_logits_seq is None or hop_depths is None:
            raise ValueError("convergence halting_loss requires q_logits_seq and hop_depths")
        return depth_supervision_loss(q_logits_seq, hop_depths, step_correct=step_correct, step_mask=step_mask, step_offset=step_offset)
    if ponder_lambdas_seq is None:
        raise ValueError("ponder_kl halting_loss requires ponder_lambdas_seq")
    lam = _squeeze_last_if_unit(ponder_lambdas_seq, 2, "ponder_lambdas_seq")
    if lam.shape[0] == 0 or lam.shape[1] == 0:
        return _zero_loss(ponder_lambdas_seq)
    eff_prior_raw = (h_cfg.ponder_lambda_prior if h_cfg is not None else 0.25) if prior_lambda is None else prior_lambda
    eff_prior = require_finite_float(eff_prior_raw, "prior_lambda", minimum=0.0, maximum=1.0, exclusive_min=True, exclusive_max=True)
    with torch.amp.autocast(device_type=lam.device.type, enabled=False):
        return HaltingGate.ponder_kl_loss(lam.float(), eff_prior)


# --- 3. Active Retrieval (§3.2), 4. Verifier (§4.4(3)), 5. JEPA WM (§4.3(8)) ---


@dataclass(frozen=True)
class ActiveRetrievalLossOutput:
    loss: torch.Tensor
    gate_loss: torch.Tensor
    slot_loss: torch.Tensor
    rel_loss: torch.Tensor
    num_positive_steps: int


def active_retrieval_loss(
    gate_logits: torch.Tensor, gate_targets: torch.Tensor, *,
    slot_logits: torch.Tensor | None = None, slot_targets: torch.Tensor | None = None,
    rel_logits: torch.Tensor | None = None, rel_targets: torch.Tensor | None = None,
    step_mask: torch.Tensor | None = None, ignore_index: int = -100,
    slot_weight: float = 1.0, rel_weight: float = 1.0, pos_weight: torch.Tensor | float | None = None,
) -> ActiveRetrievalLossOutput:
    """BCE for retrieval gate + masked CE for bridge slot & relation on positive steps (`§3.2`)."""
    sw = require_finite_float(slot_weight, "slot_weight", minimum=0.0)
    rw = require_finite_float(rel_weight, "rel_weight", minimum=0.0)
    if pos_weight is not None and not isinstance(pos_weight, torch.Tensor):
        require_finite_float(pos_weight, "pos_weight", minimum=0.0)
    dev = gate_logits.device
    gt, gl = gate_targets.to(device=dev, dtype=torch.float32), gate_logits
    if gl.ndim == gt.ndim + 1 and gl.shape[-1] == 1:
        gl = gl.squeeze(-1)
    elif gt.ndim == gl.ndim + 1 and gt.shape[-1] == 1:
        gt = gt.squeeze(-1)
    lead = tuple(gl.shape)
    if tuple(gt.shape) != lead:
        raise ValueError(f"gate_targets {tuple(gt.shape)} incompatible with gate_logits {lead}")
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        sm = as_bool_mask(step_mask, lead, dev, "step_mask")
        pw = None if pos_weight is None else torch.as_tensor(pos_weight, device=dev, dtype=torch.float32)
        g_loss = _masked_bce(gl, gt, mask=sm, pos_weight=pw)
        pos_mask = (gt > 0.5) if sm is None else (sm & (gt > 0.5))

        def _finite_tgt_mask(logits: torch.Tensor, targets: torch.Tensor) -> torch.Tensor:
            num_c = int(logits.shape[-1])
            if num_c <= 0 or not bool(pos_mask.any().item()):
                return pos_mask
            tl = targets.to(device=logits.device, dtype=torch.long)
            if tuple(tl.shape) != tuple(logits.shape[:-1]):
                return pos_mask
            in_rng = tl.ne(ignore_index) & (tl >= 0) & (tl < num_c)
            safe_i = torch.where(in_rng, tl, torch.zeros_like(tl))
            tgt_fin = torch.isfinite(logits).gather(-1, safe_i.unsqueeze(-1)).squeeze(-1)
            return pos_mask.to(device=logits.device) & ((~in_rng) | tgt_fin)

        s_loss = _masked_ce(slot_logits, slot_targets, mask=_finite_tgt_mask(slot_logits, slot_targets), ignore_index=ignore_index) if (slot_logits is not None and slot_targets is not None) else _zero_loss(slot_logits if slot_logits is not None else gl)
        r_loss = _masked_ce(rel_logits, rel_targets, mask=_finite_tgt_mask(rel_logits, rel_targets), ignore_index=ignore_index) if (rel_logits is not None and rel_targets is not None) else _zero_loss(rel_logits if rel_logits is not None else gl)
        return ActiveRetrievalLossOutput(g_loss + sw * s_loss + rw * r_loss, g_loss, s_loss, r_loss, int(pos_mask.sum().item()))


@dataclass(frozen=True)
class VerifierLossOutput:
    loss: torch.Tensor
    known_loss: torch.Tensor
    consistent_loss: torch.Tensor
    grounded_loss: torch.Tensor


def verifier_loss(
    verifier_logits: torch.Tensor, y_known: torch.Tensor, y_consistent: torch.Tensor, y_grounded: torch.Tensor, *,
    mask: torch.Tensor | None = None, pos_weight: torch.Tensor | Sequence[float] | None = None,
) -> VerifierLossOutput:
    """Sum of 3 BCE calibration losses: ``L_know + L_cons + L_grnd`` (`§4.4(3)`)."""
    if verifier_logits.ndim < 2 or verifier_logits.shape[-1] != 3:
        raise ValueError(f"verifier_logits expected [..., 3], got {tuple(verifier_logits.shape)}")
    dev = verifier_logits.device
    pw: tuple[torch.Tensor | None, ...] = (None, None, None)
    if pos_weight is not None:
        t = torch.as_tensor(pos_weight, device=dev, dtype=torch.float32).reshape(-1)
        if t.numel() == 1:
            pw = (t[0], t[0], t[0])
        elif t.numel() == 3:
            pw = (t[0], t[1], t[2])
        else:
            raise ValueError(f"pos_weight must have 1 or 3 entries, got {t.numel()}")
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        lk = _masked_bce(verifier_logits[..., 0], y_known, mask=mask, pos_weight=pw[0])
        lc = _masked_bce(verifier_logits[..., 1], y_consistent, mask=mask, pos_weight=pw[1])
        lg = _masked_bce(verifier_logits[..., 2], y_grounded, mask=mask, pos_weight=pw[2])
        return VerifierLossOutput(lk + lc + lg, lk, lc, lg)


def jepa_world_model_loss(
    z_pred: torch.Tensor, z_target_ema: torch.Tensor, *, mask: torch.Tensor | None = None, eps: float = 1e-6
) -> torch.Tensor:
    """JEPA stop-gradient L2-norm prediction loss reusing :meth:`LatentWorldModel.compute_jepa_loss`."""
    return LatentWorldModel.compute_jepa_loss(z_pred, z_target_ema, mask=mask, eps=eps)


# --- 6. RLVR: Dr. GRPO (§4.4(4)) + GRPO ablation ---


@dataclass(frozen=True)
class RlvrLossOutput:
    loss: torch.Tensor
    policy_loss: torch.Tensor
    kl_loss: torch.Tensor
    advantages: torch.Tensor  # [G] or [B, G] float32 (detached)
    adjusted_rewards: torch.Tensor  # [G] or [B, G] float32 (detached)
    clip_fraction: float
    mean_ratio: float


def apply_retrieval_penalty(
    rewards: torch.Tensor, extra_retrieval_hops: torch.Tensor | None, penalty_per_hop: float = -0.02
) -> torch.Tensor:
    """Apply signed per-hop RLVR retrieval penalty (`§3.2`, default ``-0.02`` per extra hop)."""
    pen = require_finite_float(penalty_per_hop, "penalty_per_hop", maximum=0.0)
    r = rewards.float()
    if extra_retrieval_hops is None:
        return r
    hops = extra_retrieval_hops.to(device=r.device, dtype=torch.float32)
    if tuple(hops.shape) != tuple(r.shape):
        raise ValueError(f"extra_retrieval_hops {tuple(hops.shape)} != rewards {tuple(r.shape)}")
    return r + pen * hops.clamp_min(0.0)


def _rlvr_core(
    logp: torch.Tensor, old_logp: torch.Tensor, rewards: torch.Tensor, *,
    unbiased_dr: bool, response_mask: torch.Tensor | None, ref_logp: torch.Tensor | None,
    l_const: float | None, clip_eps: float, kl_beta: float,
    extra_retrieval_hops: torch.Tensor | None, retrieval_penalty: float,
    eps: float = 1e-6, log_ratio_clamp: float = 20.0,
) -> RlvrLossOutput:
    clip_eps_f = require_finite_float(clip_eps, "clip_eps", minimum=0.0)
    kl_beta_f = require_finite_float(kl_beta, "kl_beta", minimum=0.0)
    eps_f = require_finite_float(eps, "eps", minimum=0.0, exclusive_min=True)
    lrc_f = require_finite_float(log_ratio_clamp, "log_ratio_clamp", minimum=0.0, exclusive_min=True)
    lc_opt = require_finite_float(l_const, "l_const", minimum=0.0, exclusive_min=True) if (unbiased_dr and l_const is not None) else None
    if logp.ndim not in (2, 3) or tuple(old_logp.shape) != tuple(logp.shape):
        raise ValueError(f"logp/old_logp expected matching [G, T] or [B, G, T], got {tuple(logp.shape)} vs {tuple(old_logp.shape)}")
    if ref_logp is not None and tuple(ref_logp.shape) != tuple(logp.shape):
        raise ValueError(f"ref_logp {tuple(ref_logp.shape)} != logp {tuple(logp.shape)}")

    sq = logp.ndim == 2
    lp3, old3 = (logp.unsqueeze(0), old_logp.unsqueeze(0)) if sq else (logp, old_logp)
    ref3 = (ref_logp.unsqueeze(0) if sq else ref_logp) if ref_logp is not None else None
    rm3 = (response_mask.unsqueeze(0) if sq else response_mask) if response_mask is not None else None
    r2 = rewards.unsqueeze(0) if sq else rewards
    h2 = (extra_retrieval_hops.unsqueeze(0) if sq else extra_retrieval_hops) if extra_retrieval_hops is not None else None
    bsz, grp, seq, dev = int(lp3.shape[0]), int(lp3.shape[1]), int(lp3.shape[2]), logp.device
    if tuple(r2.shape) != (bsz, grp):
        raise ValueError(f"rewards expected {(grp,) if sq else (bsz, grp)}, got {tuple(rewards.shape)}")

    with torch.amp.autocast(device_type=dev.type, enabled=False):
        adj_r = apply_retrieval_penalty(r2.detach().to(device=dev), h2.detach() if h2 is not None else None, retrieval_penalty)
        if adj_r.numel() > 0 and not bool(torch.isfinite(adj_r).all().item()):
            raise ValueError("rewards / extra_retrieval_hops contain NaN or Inf")
        if bsz == 0 or grp == 0 or seq == 0:
            z = _zero_loss(logp)
            ea = torch.zeros_like(adj_r)
            return RlvrLossOutput(z, z, z, ea.squeeze(0) if sq else ea, adj_r.squeeze(0) if sq else adj_r, 0.0, 1.0)

        rmask = torch.ones((bsz, grp, seq), device=dev, dtype=torch.bool) if rm3 is None else as_bool_mask(rm3, (bsz, grp, seq), dev, "response_mask")
        mean_r = adj_r.mean(dim=-1, keepdim=True)
        if unbiased_dr:
            adv = adj_r - mean_r  # NO std division (§4.4(4))
        else:
            std_r = adj_r.std(dim=-1, unbiased=False, keepdim=True)
            adv = torch.where(std_r > eps_f, (adj_r - mean_r) / (std_r + eps_f), torch.zeros_like(adj_r))

        lp_s = torch.where(rmask, lp3.float(), torch.zeros_like(lp3.float()))
        old_s = torch.where(rmask, old3.detach().float(), torch.zeros_like(old3.float()))
        ratio = torch.exp((lp_s - old_s).clamp(-lrc_f, lrc_f))
        adv_e = adv.unsqueeze(-1)
        pg_tok = torch.where(rmask, -torch.minimum(ratio * adv_e, ratio.clamp(1.0 - clip_eps_f, 1.0 + clip_eps_f) * adv_e), torch.zeros_like(ratio))
        if ref3 is not None:
            ref_s = torch.where(rmask, ref3.detach().float(), torch.zeros_like(ref3.float()))
            d_ref = (ref_s - lp_s).clamp(-lrc_f, lrc_f)
            kl_tok = torch.where(rmask, (torch.exp(d_ref) - d_ref - 1.0).clamp_min(0.0), torch.zeros_like(d_ref))
        else:
            kl_tok = torch.zeros_like(pg_tok)

        if unbiased_dr:
            lc = float(seq) if lc_opt is None else lc_opt
            denom = float(grp) * lc  # NO per-response |o_i| division (§4.4(4))
            pg_loss, kl_loss = (pg_tok.sum(dim=(1, 2)) / denom).mean(), (kl_tok.sum(dim=(1, 2)) / denom).mean()
        else:
            lens = rmask.float().sum(dim=-1)
            has = lens > 0
            pg_loss = torch.where(has, pg_tok.sum(dim=-1) / lens.clamp_min(1.0), torch.zeros_like(lens)).mean()
            kl_loss = torch.where(has, kl_tok.sum(dim=-1) / lens.clamp_min(1.0), torch.zeros_like(lens)).mean()

        total = pg_loss + kl_beta_f * kl_loss if kl_beta_f > 0.0 else pg_loss
        n_tok = float(rmask.sum().item())
        binding_clip = ((adv_e > 0.0) & (ratio > 1.0 + clip_eps_f)) | ((adv_e < 0.0) & (ratio < 1.0 - clip_eps_f))
        clip_frac = float((binding_clip & rmask).float().sum().item() / n_tok) if n_tok > 0.0 else 0.0
        mean_ratio = float((ratio * rmask.float()).sum().item() / n_tok) if n_tok > 0.0 else 1.0
    return RlvrLossOutput(total, pg_loss, kl_loss, adv.squeeze(0) if sq else adv, adj_r.squeeze(0) if sq else adj_r, clip_frac, mean_ratio)


def dr_grpo_loss(
    logp: torch.Tensor, old_logp: torch.Tensor, rewards: torch.Tensor, *,
    response_mask: torch.Tensor | None = None, ref_logp: torch.Tensor | None = None,
    l_const: float | None = None, clip_eps: float = 0.2, kl_beta: float = 0.0,
    extra_retrieval_hops: torch.Tensor | None = None, retrieval_penalty: float = -0.02,
) -> RlvrLossOutput:
    """Unbiased Dr. GRPO objective (`§4.4(4)`, COLM 2025): no ``std`` or ``|o_i|`` division."""
    return _rlvr_core(
        logp, old_logp, rewards, unbiased_dr=True, response_mask=response_mask, ref_logp=ref_logp,
        l_const=l_const, clip_eps=clip_eps, kl_beta=kl_beta,
        extra_retrieval_hops=extra_retrieval_hops, retrieval_penalty=retrieval_penalty,
    )


def grpo_loss(
    logp: torch.Tensor, old_logp: torch.Tensor, rewards: torch.Tensor, *,
    response_mask: torch.Tensor | None = None, ref_logp: torch.Tensor | None = None,
    clip_eps: float = 0.2, kl_beta: float = 0.0, extra_retrieval_hops: torch.Tensor | None = None,
    retrieval_penalty: float = -0.02, eps: float = 1e-6,
) -> RlvrLossOutput:
    """Standard GRPO ablation dividing advantage by ``std + eps`` and sequence loss by ``|o_i|``."""
    return _rlvr_core(
        logp, old_logp, rewards, unbiased_dr=False, response_mask=response_mask, ref_logp=ref_logp,
        l_const=None, clip_eps=clip_eps, kl_beta=kl_beta,
        extra_retrieval_hops=extra_retrieval_hops, retrieval_penalty=retrieval_penalty, eps=eps,
    )


def rlvr_loss(
    logp: torch.Tensor, old_logp: torch.Tensor, rewards: torch.Tensor, *,
    algorithm: str | None = None, cfg: EffectiveConfig | TrainingConfig | None = None, **kwargs: Any,
) -> RlvrLossOutput:
    """Dispatch RLVR loss to ``dr_grpo`` or ``grpo`` via *cfg.training.rlvr_algorithm*."""
    tr = cfg.training if isinstance(cfg, EffectiveConfig) else cfg
    algo = (tr.rlvr_algorithm if tr is not None else "dr_grpo") if algorithm is None else algorithm
    if algo not in VALID_RLVR_ALGORITHMS:
        raise ValueError(f"Invalid rlvr_algorithm {algo!r}; expected {sorted(VALID_RLVR_ALGORITHMS)}")
    if algo == "dr_grpo":
        return dr_grpo_loss(logp, old_logp, rewards, **kwargs)
    kwargs.pop("l_const", None)
    return grpo_loss(logp, old_logp, rewards, **kwargs)


# --- 7. Preference Ranking: SimPO (§4.4(5)) + DPO ablation ---


@dataclass(frozen=True)
class PreferenceLossOutput:
    loss: torch.Tensor
    chosen_rewards: torch.Tensor  # [B] float32 (detached)
    rejected_rewards: torch.Tensor  # [B] float32 (detached)
    margins: torch.Tensor  # [B] float32 (detached: chosen - rejected)
    preference_acc: float


def _reduce_seq_logp(
    logp: torch.Tensor, mask: torch.Tensor | None, lengths: torch.Tensor | None, *,
    length_normalize: bool, name: str,
) -> tuple[torch.Tensor, torch.Tensor]:
    dev = logp.device
    if logp.ndim == 2:
        bsz, seq = int(logp.shape[0]), int(logp.shape[1])
        if seq == 0:
            return torch.zeros((bsz,), device=dev, dtype=torch.float32), torch.zeros((bsz,), device=dev, dtype=torch.bool)
        mb = torch.ones((bsz, seq), device=dev, dtype=torch.bool) if mask is None else as_bool_mask(mask, (bsz, seq), dev, f"{name}_mask")
        cnt = mb.float().sum(dim=-1)
        summed = torch.where(mb, logp.float(), torch.zeros_like(logp.float())).sum(dim=-1)
        return (summed / cnt.clamp_min(1.0) if length_normalize else summed), cnt > 0
    if logp.ndim == 1:
        val = logp.float()
        if lengths is not None:
            ln = lengths.to(device=dev, dtype=torch.float32)
            if tuple(ln.shape) != tuple(val.shape):
                raise ValueError(f"{name}_lengths {tuple(ln.shape)} != {tuple(val.shape)}")
            has = ln > 0
            return torch.where(has, val / ln.clamp_min(1.0) if length_normalize else val, torch.zeros_like(val)), has
        return val, torch.ones_like(val, dtype=torch.bool)
    raise ValueError(f"{name}_logp expected 1D [B] or 2D [B, T], got {tuple(logp.shape)}")


def simpo_loss(
    chosen_logp: torch.Tensor, rejected_logp: torch.Tensor, *,
    chosen_mask: torch.Tensor | None = None, rejected_mask: torch.Tensor | None = None,
    chosen_lengths: torch.Tensor | None = None, rejected_lengths: torch.Tensor | None = None,
    beta: float | None = None, margin: float | None = None, cfg: EffectiveConfig | TrainingConfig | None = None,
) -> PreferenceLossOutput:
    """Reference-free length-normalized SimPO preference ranking loss (`§4.4(5)`)."""
    tr = cfg.training if isinstance(cfg, EffectiveConfig) else cfg
    eff_beta = require_finite_float((tr.simpo_beta if tr is not None else 2.0) if beta is None else beta, "beta", minimum=0.0, exclusive_min=True)
    eff_margin = require_finite_float((tr.simpo_margin if tr is not None else 0.5) if margin is None else margin, "margin", minimum=0.0)
    dev = chosen_logp.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        mw, hw = _reduce_seq_logp(chosen_logp, chosen_mask, chosen_lengths, length_normalize=True, name="chosen")
        ml, hl = _reduce_seq_logp(rejected_logp.to(device=dev), rejected_mask, rejected_lengths, length_normalize=True, name="rejected")
        if mw.shape != ml.shape:
            raise ValueError(f"Batch mismatch: chosen {tuple(mw.shape)} vs rejected {tuple(ml.shape)}")
        valid, rw, rl = hw & hl, eff_beta * mw, eff_beta * ml
        diff = rw - rl
        if mw.numel() == 0 or not bool(valid.any().item()):
            return PreferenceLossOutput(_zero_loss(chosen_logp) + _zero_loss(rejected_logp), rw.detach(), rl.detach(), diff.detach(), 0.0)
        per = -F.logsigmoid(torch.where(valid, diff - eff_margin, torch.zeros_like(diff)))
        loss = torch.where(valid, per, torch.zeros_like(per)).sum() / valid.float().sum().clamp_min(1.0)
        acc = float(((diff.detach() > 0.0) & valid).float().sum().item() / valid.float().sum().item())
    return PreferenceLossOutput(loss, rw.detach(), rl.detach(), diff.detach(), acc)


def dpo_loss(
    chosen_logp: torch.Tensor, rejected_logp: torch.Tensor,
    ref_chosen_logp: torch.Tensor, ref_rejected_logp: torch.Tensor, *,
    chosen_mask: torch.Tensor | None = None, rejected_mask: torch.Tensor | None = None,
    beta: float | None = 0.1,
) -> PreferenceLossOutput:
    """Standard reference-based DPO ablation loss."""
    eff_beta = require_finite_float(0.1 if beta is None else beta, "beta", minimum=0.0, exclusive_min=True)
    dev = chosen_logp.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        sw, hw = _reduce_seq_logp(chosen_logp, chosen_mask, None, length_normalize=False, name="chosen")
        sl, hl = _reduce_seq_logp(rejected_logp.to(device=dev), rejected_mask, None, length_normalize=False, name="rejected")
        rsw, _ = _reduce_seq_logp(ref_chosen_logp.detach().to(device=dev), chosen_mask, None, length_normalize=False, name="ref_chosen")
        rsl, _ = _reduce_seq_logp(ref_rejected_logp.detach().to(device=dev), rejected_mask, None, length_normalize=False, name="ref_rejected")
        if not (sw.shape == sl.shape == rsw.shape == rsl.shape):
            raise ValueError(f"Batch mismatch across DPO logps: {(tuple(sw.shape), tuple(sl.shape), tuple(rsw.shape), tuple(rsl.shape))}")
        valid, rw, rl = hw & hl, eff_beta * (sw - rsw), eff_beta * (sl - rsl)
        diff = rw - rl
        if sw.numel() == 0 or not bool(valid.any().item()):
            return PreferenceLossOutput(_zero_loss(chosen_logp) + _zero_loss(rejected_logp), rw.detach(), rl.detach(), diff.detach(), 0.0)
        per = -F.logsigmoid(torch.where(valid, diff, torch.zeros_like(diff)))
        loss = torch.where(valid, per, torch.zeros_like(per)).sum() / valid.float().sum().clamp_min(1.0)
        acc = float(((diff.detach() > 0.0) & valid).float().sum().item() / valid.float().sum().item())
    return PreferenceLossOutput(loss, rw.detach(), rl.detach(), diff.detach(), acc)


def preference_loss(
    chosen_logp: torch.Tensor, rejected_logp: torch.Tensor, *,
    algorithm: str | None = None, cfg: EffectiveConfig | TrainingConfig | None = None,
    ref_chosen_logp: torch.Tensor | None = None, ref_rejected_logp: torch.Tensor | None = None,
    **kwargs: Any,
) -> PreferenceLossOutput:
    """Dispatch preference loss to ``simpo`` or ``dpo`` via *cfg.training.preference_algorithm*."""
    tr = cfg.training if isinstance(cfg, EffectiveConfig) else cfg
    algo = (tr.preference_algorithm if tr is not None else "simpo") if algorithm is None else algorithm
    if algo not in VALID_PREFERENCE_ALGORITHMS:
        raise ValueError(f"Invalid preference_algorithm {algo!r}; expected {sorted(VALID_PREFERENCE_ALGORITHMS)}")
    if algo == "simpo":
        return simpo_loss(chosen_logp, rejected_logp, cfg=cfg, **kwargs)
    if ref_chosen_logp is None or ref_rejected_logp is None:
        raise ValueError("dpo preference_loss requires ref_chosen_logp and ref_rejected_logp")
    for key in ("margin", "chosen_lengths", "rejected_lengths"):
        kwargs.pop(key, None)
    return dpo_loss(chosen_logp, rejected_logp, ref_chosen_logp, ref_rejected_logp, **kwargs)


# --- 8. DER++ (§4.4(6)), 9. Active Inference EFE (§4.4(7)), 11. Staged Aggregator ---


@dataclass(frozen=True)
class DerPpLossOutput:
    loss: torch.Tensor
    mse_loss: torch.Tensor
    ce_loss: torch.Tensor


def der_pp_loss(
    current_logits: torch.Tensor, teacher_logits: torch.Tensor | None, *,
    targets: torch.Tensor | None = None, mask: torch.Tensor | None = None,
    alpha_der: float | None = None, beta_der: float | None = None, ignore_index: int = -100,
    cfg: EffectiveConfig | DerPpConfig | None = None,
) -> DerPpLossOutput:
    """DER++ loss ``alpha_der * MSE(sg(teacher), current) + beta_der * CE(current, targets)`` (`§4.4(6)`).

    Note: Uses elementwise ``mean`` MSE over unmasked, non-mutual-``-inf`` logits (matching
    PyTorch/Buzzega; differs from vector ``||.||_2^2`` in §4.4(6) by a constant ``1/C`` factor).
    Mutual grammar-masked ``-inf`` pairs are excluded cleanly without ``(-inf)-(-inf) = NaN``.
    """
    d_cfg = cfg.memory.der_pp if isinstance(cfg, EffectiveConfig) else cfg
    alpha = require_finite_float((d_cfg.logit_mse_weight if d_cfg is not None else 0.5) if alpha_der is None else alpha_der, "alpha_der", minimum=0.0)
    beta = require_finite_float((d_cfg.label_ce_weight if d_cfg is not None else 1.0) if beta_der is None else beta_der, "beta_der", minimum=0.0)
    dev = current_logits.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        cur_f = current_logits.float()
        elem_mask: torch.Tensor | None = None
        row_mask: torch.Tensor | None = None
        has_elem_mask = mask is not None and tuple(mask.shape) == tuple(cur_f.shape)
        if mask is not None:
            if has_elem_mask:
                elem_mask = as_bool_mask(mask, tuple(cur_f.shape), dev, "mask")
                row_mask = elem_mask.any(dim=-1) if cur_f.ndim >= 2 else elem_mask
            else:
                row_mask = as_bool_mask(mask, tuple(cur_f.shape[:-1]), dev, "mask")
                elem_mask = row_mask.unsqueeze(-1).expand_as(cur_f)

        if teacher_logits is not None and current_logits.numel() > 0:
            if tuple(teacher_logits.shape) != tuple(current_logits.shape):
                raise ValueError(f"teacher_logits {tuple(teacher_logits.shape)} != current_logits {tuple(current_logits.shape)}")
            tgt_f = teacher_logits.detach().to(device=dev, dtype=torch.float32)
            neg_inf_both = torch.isneginf(cur_f) & torch.isneginf(tgt_f)
            mse_mask = (~neg_inf_both) if elem_mask is None else (elem_mask & (~neg_inf_both))
            if not bool(mse_mask.any().item()):
                mse = _zero_loss(current_logits)
            else:
                cur_s = torch.where(mse_mask, cur_f, torch.zeros_like(cur_f))
                tgt_s = torch.where(mse_mask, tgt_f, torch.zeros_like(tgt_f))
                mse = (cur_s - tgt_s).pow(2).sum() / mse_mask.float().sum().clamp_min(1.0)
        else:
            mse = _zero_loss(current_logits)

        if targets is not None:
            if has_elem_mask and elem_mask is not None:
                lead, num_c = tuple(cur_f.shape[:-1]), int(cur_f.shape[-1])
                t_dev = targets.to(device=dev, dtype=torch.long)
                if tuple(t_dev.shape) != lead:
                    raise ValueError(f"targets expected shape {lead}, got {tuple(t_dev.shape)}")
                if num_c == 0:
                    ce_row_mask = torch.zeros(lead, device=dev, dtype=torch.bool)
                else:
                    in_range = t_dev.ne(ignore_index) & (t_dev >= 0) & (t_dev < num_c)
                    safe_idx = torch.where(in_range, t_dev, torch.zeros_like(t_dev))
                    tgt_visible = elem_mask.gather(dim=-1, index=safe_idx.unsqueeze(-1)).squeeze(-1)
                    keep = (~in_range) | tgt_visible
                    ce_row_mask = keep if row_mask is None else (row_mask & keep)
                ce_logits = torch.where(elem_mask, cur_f, torch.full_like(cur_f, float("-inf")))
            else:
                ce_row_mask = row_mask
                ce_logits = current_logits
            ce = _masked_ce(ce_logits, targets, mask=ce_row_mask, ignore_index=ignore_index)
        else:
            ce = _zero_loss(current_logits)
        total = _zero_loss(current_logits)
        if alpha > 0.0 and teacher_logits is not None:
            total = total + alpha * mse
        if beta > 0.0 and targets is not None:
            total = total + beta * ce
    return DerPpLossOutput(total, mse, ce)


class EfeScoreOutput(NamedTuple):
    """Unpackable ``(efe, epistemic, pragmatic)`` returned by :func:`score_action_efe`."""

    efe: torch.Tensor
    epistemic: torch.Tensor
    pragmatic: torch.Tensor


def score_action_efe(
    posterior_probs: torch.Tensor, prior_probs: torch.Tensor, *,
    outcome_log_probs: torch.Tensor | None = None, eps: float = 1e-8,
) -> EfeScoreOutput:
    """Compute ``G(pi) = -D_KL(posterior || prior) - E_Q[ln P(o)]`` (`§4.4(7)`)."""
    eps_f = require_finite_float(eps, "eps", minimum=0.0, exclusive_min=True)
    if tuple(posterior_probs.shape) != tuple(prior_probs.shape):
        raise ValueError(f"posterior {tuple(posterior_probs.shape)} != prior {tuple(prior_probs.shape)}")
    dev = posterior_probs.device
    with torch.amp.autocast(device_type=dev.type, enabled=False):
        post, prior = posterior_probs.float(), prior_probs.to(device=dev, dtype=torch.float32)
        pos = post > 0.0
        post_s = torch.where(pos, post, torch.zeros_like(post))
        p_s = torch.where(pos, post.clamp_min(eps_f), torch.ones_like(post))
        q_s = torch.where(pos, prior.clamp_min(eps_f), torch.ones_like(prior))
        epistemic = (post_s * (torch.log(p_s) - torch.log(q_s))).sum(dim=-1).clamp_min(0.0)
        if outcome_log_probs is None:
            pragmatic = torch.zeros_like(epistemic)
        else:
            olp = outcome_log_probs.to(device=dev, dtype=torch.float32)
            if tuple(olp.shape) == tuple(post.shape):
                olp_s = torch.where(pos, olp, torch.zeros_like(olp))
                pragmatic = (post_s * olp_s).sum(dim=-1)
            elif tuple(olp.shape) == tuple(epistemic.shape):
                pragmatic = olp
            else:
                raise ValueError(f"outcome_log_probs shape {tuple(olp.shape)} incompatible with {tuple(post.shape)}")
        return EfeScoreOutput(-epistemic - pragmatic, epistemic, pragmatic)


def compute_efe(
    posterior_probs: torch.Tensor, prior_probs: torch.Tensor, *,
    outcome_log_probs: torch.Tensor | None = None, eps: float = 1e-8,
) -> torch.Tensor:
    """Return Expected Free Energy ``G = -epistemic_kl - pragmatic_logp`` (`§4.4(7)`)."""
    return score_action_efe(posterior_probs, prior_probs, outcome_log_probs=outcome_log_probs, eps=eps).efe


def decide_epistemic_action(
    probs: torch.Tensor | Sequence[float], *, oov_ratio: float = 0.0, retrieval_hops_used: int = 0,
    max_hops: int = 3, entropy_threshold: float = 0.6, oov_clarify_threshold: float = 0.35, eps: float = 1e-8,
) -> str:
    """Select ``'answer' | 'retrieve' | 'clarify'`` via normalized entropy & OOV uncertainty."""
    oov_r = require_finite_float(oov_ratio, "oov_ratio", minimum=0.0)
    hops_u = require_strict_int(retrieval_hops_used, "retrieval_hops_used", minimum=0)
    max_h = require_strict_int(max_hops, "max_hops", minimum=0)
    ent_thr = require_finite_float(entropy_threshold, "entropy_threshold", minimum=0.0)
    oov_thr = require_finite_float(oov_clarify_threshold, "oov_clarify_threshold", minimum=0.0)
    eps_f = require_finite_float(eps, "eps", minimum=0.0, exclusive_min=True)
    p = (probs.detach().float() if isinstance(probs, torch.Tensor) else torch.as_tensor(probs, dtype=torch.float32)).reshape(-1)
    if p.numel() == 0 or not bool(torch.isfinite(p).all().item()) or oov_r >= oov_thr:
        return "clarify"
    c = int(p.numel())
    if c == 1:
        norm_ent = 0.0
    else:
        pn = p.clamp_min(0.0)
        tot = float(pn.sum().item())
        pn = (pn / tot) if tot > 0.0 else torch.full_like(pn, 1.0 / c)
        pos = pn > 0.0
        norm_ent = float((-torch.where(pos, pn * torch.log(pn.clamp_min(eps_f)), torch.zeros_like(pn)).sum()).item()) / math.log(c)
    if norm_ent >= ent_thr:
        return "retrieve" if hops_u < max_h else "clarify"
    return "answer"


def compute_staged_loss(
    components: Mapping[str, torch.Tensor], weights: LossWeights
) -> tuple[torch.Tensor, dict[str, float]]:
    """Combine named scalar losses using ``LossWeights``, skipping entries with ``weight == 0``."""
    unknown = sorted(set(components.keys()) - _LOSS_WEIGHT_FIELDS)
    if unknown:
        raise ValueError(f"Unknown loss component(s): {unknown}; expected subset of {sorted(_LOSS_WEIGHT_FIELDS)}")
    metrics: dict[str, float] = {}
    terms: list[torch.Tensor] = []
    first_ref: torch.Tensor | None = None
    for name, val in components.items():
        if val.ndim != 0:
            raise ValueError(f"Loss component {name!r} must be scalar (0D), got shape {tuple(val.shape)}")
        if first_ref is None:
            first_ref = val
        w = float(getattr(weights, name))
        if w == 0.0:
            continue
        vf = val.float()
        terms.append(w * vf)
        metrics[name] = float(vf.detach().item())
    total = sum(terms[1:], terms[0]) if terms else _zero_loss(first_ref)
    metrics["total"] = float(total.detach().item())
    return total, metrics
