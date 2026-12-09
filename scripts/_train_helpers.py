"""Cohesive loss, multi-turn context, JEPA, RLVR, eval & conformal helpers for ``train_curriculum``."""

from __future__ import annotations

import contextlib
import dataclasses
import math
from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from scripts._common import (
    SurfaceBatchCollator,
    _parse_context_turn,
    encode_batch_concepts,
    encode_batch_facts,
    is_der_pp_enabled,
    score_batch_constructions,
    temporary_store_overlay,
)
from scripts.export_bundle import tensor_storage_sig
from src.config import EffectiveConfig, LossWeights
from src.core.brain import BinBrain, BinCoreModel
from src.core.layers import masked_mean_pool
from src.core.working_memory import WorkingMemoryBuffer
from src.env.curriculum.g3_eval import AssociativeRecallEpisode, VerifierExample
from src.env.curriculum_gen import CurriculumExample
from src.env.interface import Observation
from src.learning.losses import (
    active_retrieval_loss,
    apply_temperature_scaling,
    calibrate_threshold,
    compute_aurc,
    compute_brier,
    compute_ece,
    depth_supervision_loss,
    der_pp_loss,
    fit_temperature_scaler,
    halting_loss,
    jepa_world_model_loss,
    nonconformity_scores,
    parse_loss,
    reason_loss,
    rlvr_loss,
    simpo_loss,
    slot_alignment_loss,
    verifier_loss,
)
from src.memory.store import MemoryStore
from src.representation.graph import Domain, Intent, graphs_isomorphic
from src.representation.oov import encode_token_bytes
from src.representation.surface_common import clear_store_cache, scoped_store_cache


def clone_sd_preserving_ties(sd: Mapping[str, torch.Tensor]) -> dict[str, torch.Tensor]:
    """Clone state dict tensors onto CPU while preserving shared-storage alias ties."""
    memo: dict[tuple[Any, ...], torch.Tensor] = {}
    out: dict[str, torch.Tensor] = {}
    for k, v in sd.items():
        sig = tensor_storage_sig(v)
        if sig is None:
            out[str(k)] = v.detach().cpu().clone()
            continue
        if sig not in memo:
            memo[sig] = v.detach().cpu().clone()
        out[str(k)] = memo[sig]
    return out


def weight_frobenius_norm(model: nn.Module) -> float:
    """Return global Frobenius norm over all floating-point parameters of *model*."""
    with torch.no_grad():
        sq = sum(float(p.detach().float().pow(2).sum().item()) for p in model.parameters() if p.is_floating_point())
    return math.sqrt(max(sq, 0.0))


def strip_hop_chains(examples: Sequence[CurriculumExample]) -> list[CurriculumExample]:
    """Return shallow copies with ``hop_chain=None`` to prevent gold-fact leakage during eval/cal."""
    return [dataclasses.replace(ex, hop_chain=None) if ex.hop_chain is not None else ex for ex in examples]


def chunk_examples(items: Sequence[Any], batch_size: int) -> list[list[Any]]:
    """Split *items* into consecutive mini-batches of at most *batch_size*."""
    return [list(items[i : i + batch_size]) for i in range(0, len(items), batch_size)] if items else []


def ensure_fallback_facts(batch: dict[str, Any], store: MemoryStore, collator: SurfaceBatchCollator) -> dict[str, Any]:
    """Attach real SQLite ontology facts when a batch has empty, single-item, or all-zero facts."""
    src, dst, fm = batch.get("fact_src_vecs"), batch.get("fact_dst_vecs"), batch.get("fact_mask")
    has_two_nonzero = (
        isinstance(src, torch.Tensor)
        and isinstance(dst, torch.Tensor)
        and src.ndim == 3
        and src.shape[1] >= 2
        and bool((src.abs().sum() + dst.abs().sum()).item() > 0.0)
        and (not isinstance(fm, torch.Tensor) or bool(fm.any().item()))
    )
    if has_two_nonzero:
        return batch
    bsz = int(batch.get("num_examples", 0))
    pairs: Sequence[tuple[int, int, str]] = batch.get("slot_concept_pairs") or ()
    per_b: list[list[dict[str, Any]]] = [[] for _ in range(bsz)]
    seen_b: list[set[tuple[str, str, str, int]]] = [set() for _ in range(bsz)]
    for b, _, cid in pairs:
        if len(per_b[b]) >= 2:
            continue
        for direction in ("out", "in"):
            for r in store.query_hop(cid, direction=direction, active_only=True, limit=2, include_ontology=True):
                fk = (str(r["src_id"]), str(r["rel_type"]), str(r["dst_id"]), int(r.get("polarity", 1)))
                if fk not in seen_b[b]:
                    seen_b[b].add(fk)
                    per_b[b].append({"src_id": fk[0], "rel_type": fk[1], "dst_id": fk[2], "polarity": fk[3]})
                    if len(per_b[b]) >= 2:
                        break
            if len(per_b[b]) >= 2:
                break
    already_one = (
        isinstance(src, torch.Tensor)
        and isinstance(dst, torch.Tensor)
        and src.ndim == 3
        and src.shape[1] == 1
        and bool((src.abs().sum() + dst.abs().sum()).item() > 0.0)
        and (not isinstance(fm, torch.Tensor) or bool(fm.any().item()))
    )
    def _with_shifted_ep(updated: dict[str, Any], old_k: int, new_k: int) -> dict[str, Any]:
        delta_k = new_k - old_k
        if delta_k != 0 and "ep_concept_vecs" in updated and isinstance((pt := updated.get("pointer_targets")), torch.Tensor):
            ep_base = int(collator.vocab.vocab_size) + int(collator.max_entity_slots) + old_k
            updated["pointer_targets"] = torch.where(pt >= ep_base, pt + delta_k, pt)
        return updated

    if already_one:
        # Append 1 ontology fact at index 1 so any pointer_targets referencing fact[0] stay valid!
        extra_one = [fl[:1] for fl in per_b]
        if any(extra_one):
            pf = collator.pack_facts(extra_one, max_facts=1)
            add_k = int(pf["fact_src_vecs"].shape[1])
            if add_k > 0:
                return _with_shifted_ep(
                    {
                        **batch,
                        "fact_src_vecs": torch.cat([src, pf["fact_src_vecs"].to(src.dtype)], dim=1),
                        "fact_dst_vecs": torch.cat([dst, pf["fact_dst_vecs"].to(dst.dtype)], dim=1),
                        "fact_rel_ids": torch.cat([batch["fact_rel_ids"], pf["fact_rel_ids"]], dim=1),
                        "fact_polarity": torch.cat([batch["fact_polarity"], pf["fact_polarity"]], dim=1),
                        "fact_mask": torch.cat([fm if isinstance(fm, torch.Tensor) else torch.ones((bsz, 1), dtype=torch.bool), pf["fact_mask"]], dim=1),
                    },
                    old_k=1,
                    new_k=1 + add_k,
                )
        return batch
    if any(per_b):
        old_k = int(src.shape[1]) if (isinstance(src, torch.Tensor) and src.ndim == 3) else 0
        pf = collator.pack_facts(per_b, max_facts=2)
        return _with_shifted_ep({**batch, **pf}, old_k=old_k, new_k=int(pf["fact_src_vecs"].shape[1]))
    return batch


def _world_group_key(ex: CurriculumExample) -> tuple[Any, ...]:
    parts = ex.example_id.rsplit("_", 1)
    stem = parts[0] if (len(parts) == 2 and parts[1].lower() in ("en", "vi")) else ex.example_id
    return (ex.world_seed, stem, ex.is_unknown)


@torch.no_grad()
def _roll_context_for_example(
    model: BinCoreModel, collator: SurfaceBatchCollator, ex: CurriculumExample, device: torch.device,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Roll ``ex.context_turns`` sequentially storing pooled ``y_final`` (matching ``BinBrain.think``)."""
    if not ex.context_turns:
        return None, None, None
    lwm = WorkingMemoryBuffer.from_config(model.cfg)
    cb = collator._pad_surfaces([collator.analyze_text(ct.text, ct.lang) for ct in ex.context_turns], {})
    sb, sm, cc, cv, cm = (cb[k].to(device) for k in ("surf_bytes", "surf_mask", "cand_closed_ids", "cand_concept_vecs", "cand_mask"))
    dec_ids = torch.tensor([[model.coda.vocab.bos_id]], device=device, dtype=torch.long)
    was_train = model.training
    model.eval()
    try:
        for t in range(len(ex.context_turns)):
            ml, lm = lwm.get_local_window(device=device)
            out = model(
                sb[t : t + 1], sm[t : t + 1], cc[t : t + 1], cv[t : t + 1],
                cand_mask=cm[t : t + 1], m_local=ml, local_mask=lm,
                delta_state=lwm.delta_state, dec_input_ids=dec_ids, enable_delta_update=True,
            )
            surp = float(out.surprise_delta[0].item()) if out.surprise_delta is not None else None
            lwm.push_turn(masked_mean_pool(out.y_final, out.node_mask).detach(), surprise=surp, delta_state=out.delta_state)
    finally:
        model.train(was_train)
    ml, lm = lwm.get_local_window(device=device)
    ds = lwm.delta_state.detach() if lwm.delta_state is not None else None
    return ml, lm, ds


def build_multiturn_context(
    model: BinCoreModel, collator: SurfaceBatchCollator, recall_ep: AssociativeRecallEpisode | None,
    *, step_idx: int, batch_size: int, window_turns: int, device: torch.device,
    examples: Sequence[CurriculumExample] | None = None,
    grad_last_turns: int = 0, max_window_override: int | None = None, cbp: Any = None,
) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
    """Encode real ``ex.context_turns`` (or rotated recall turns) as pooled ``y_final`` -> ``(m_local, local_mask, prev_delta)``."""
    if batch_size <= 0:
        return None, None, None
    win_cap = int(max_window_override) if max_window_override is not None else min(int(window_turns), 4)
    max_win = max(1, win_cap)
    k_grad_turns = max(0, int(grad_last_turns))
    r_ctx = 1 if k_grad_turns > 0 else min(2, int(model.cfg.hardware.r_max_train))
    bos_id = int(model.coda.vocab.bos_id)

    if examples is not None and len(examples) == batch_size and any(getattr(ex, "context_turns", None) for ex in examples):
        ctxs = [list(ex.context_turns)[-max_win:] for ex in examples]
        max_t = max(len(c) for c in ctxs)
        d_model = int(model.cfg.preset.d_model)
        grad_starts = [max(0, len(c) - k_grad_turns) for c in ctxs]
        local_mask = torch.zeros((batch_size, max_t), device=device, dtype=torch.bool)
        m_slots: list[torch.Tensor] = []
        delta_state: torch.Tensor | None = None
        was_train = model.training
        cbp_ctx = cbp.no_track() if (cbp is not None and hasattr(cbp, "no_track")) else contextlib.nullcontext()
        try:
            with cbp_ctx, scoped_store_cache(collator.store):
                for t in range(max_t):
                    active = [b for b, c in enumerate(ctxs) if t < len(c)]
                    row_grad = [k_grad_turns > 0 and t >= grad_starts[b] for b in active]
                    step_wants_grad = any(row_grad) and torch.is_grad_enabled()
                    model.train(was_train if step_wants_grad else False)
                    parsed = [_parse_context_turn(ctxs[b][t], examples[b].input_lang) for b in active]
                    tb = collator._pad_surfaces([collator.analyze_text(txt, lg) for txt, lg in parsed], {})
                    idx_t = torch.tensor(active, device=device, dtype=torch.long)
                    dec_ids = torch.full((len(active), 1), bos_id, device=device, dtype=torch.long)
                    ml_in = torch.stack(m_slots, dim=1).index_select(0, idx_t) if t > 0 else None
                    lm_in = local_mask.index_select(0, idx_t)[:, :t] if t > 0 else None
                    ds_in = delta_state.index_select(0, idx_t) if delta_state is not None else None
                    grad_ctx = contextlib.nullcontext() if step_wants_grad else torch.no_grad()
                    with grad_ctx:
                        t_out = model(
                            tb["surf_bytes"].to(device), tb["surf_mask"].to(device),
                            tb["cand_closed_ids"].to(device), tb["cand_concept_vecs"].to(device),
                            cand_mask=tb["cand_mask"].to(device),
                            m_local=ml_in, local_mask=lm_in, delta_state=ds_in,
                            dec_input_ids=dec_ids, fixed_steps=r_ctx,
                            enable_halting=False, enable_delta_update=True,
                        )
                        y_raw = masked_mean_pool(t_out.y_final, t_out.node_mask).to(dtype=torch.float32)
                    if not step_wants_grad:
                        y_vec = y_raw.detach()
                    elif all(row_grad):
                        y_vec = y_raw
                    else:
                        rg_m = torch.tensor(row_grad, device=device, dtype=torch.bool).unsqueeze(-1)
                        y_vec = torch.where(rg_m, y_raw, y_raw.detach())
                    slot_t = torch.zeros((batch_size, d_model), device=device, dtype=torch.float32).index_copy(0, idx_t, y_vec)
                    m_slots.append(slot_t)
                    local_mask[idx_t, t] = True
                    if t_out.delta_state is not None:
                        ds_raw = t_out.delta_state.to(dtype=torch.float32)
                        if not step_wants_grad:
                            ds_step = ds_raw.detach()
                        elif all(row_grad):
                            ds_step = ds_raw
                        else:
                            rg_d = torch.tensor(row_grad, device=device, dtype=torch.bool).view(len(active), *([1] * (ds_raw.ndim - 1)))
                            ds_step = torch.where(rg_d, ds_raw, ds_raw.detach())
                        if delta_state is None:
                            delta_state = torch.zeros((batch_size, *ds_step.shape[1:]), device=device, dtype=torch.float32)
                        act_m = torch.zeros((batch_size,), device=device, dtype=torch.bool)
                        act_m[idx_t] = True
                        ds_upd = torch.zeros_like(delta_state).index_copy(0, idx_t, ds_step)
                        delta_state = torch.where(act_m.view(batch_size, *([1] * (delta_state.ndim - 1))), ds_upd, delta_state)
        finally:
            model.train(was_train)
        return torch.stack(m_slots, dim=1), local_mask, delta_state

    with torch.no_grad():
        if recall_ep is None or len(recall_ep.turns) < 2:
            return None, None, None
        turns = recall_ep.turns
        nt = len(turns)
        win = min(nt, max(2, max_win))
        base = (max(1, step_idx) - 1) % nt
        uniq_idx: list[int] = []
        pos_map: dict[int, int] = {}
        rows_idx: list[list[int]] = []
        for b in range(batch_size):
            row: list[int] = []
            for j in range(win):
                ti = (base + b + j) % nt
                if ti not in pos_map:
                    pos_map[ti] = len(uniq_idx)
                    uniq_idx.append(ti)
                row.append(pos_map[ti])
            rows_idx.append(row)
        tb = collator.collate_recall_turns([turns[i] for i in uniq_idx])
        was_train = model.training
        model.eval()
        try:
            dec_ids = torch.full((len(uniq_idx), 1), bos_id, device=device, dtype=torch.long)
            t_out = model(
                tb["surf_bytes"].to(device), tb["surf_mask"].to(device),
                tb["cand_closed_ids"].to(device), tb["cand_concept_vecs"].to(device),
                cand_mask=tb["cand_mask"].to(device),
                dec_input_ids=dec_ids, fixed_steps=r_ctx,
                enable_halting=False, enable_delta_update=True,
            )
            y_pooled = masked_mean_pool(t_out.y_final, t_out.node_mask).detach()
            idx_t = torch.tensor(rows_idx, device=device, dtype=torch.long)
            m_local = y_pooled.index_select(0, idx_t.reshape(-1)).view(batch_size, win, -1).contiguous()
            local_mask = torch.ones((batch_size, win), device=device, dtype=torch.bool)
            prev_delta: torch.Tensor | None = None
            if model.delta_memory is not None:
                x_pooled = masked_mean_pool(t_out.x_node, t_out.node_mask).detach()
                x_win = x_pooled.index_select(0, idx_t.reshape(-1)).view(batch_size, win, -1)
                ds: torch.Tensor | None = None
                for t in range(min(win, 2)):
                    ds = model.delta_memory.step(x_win[:, t, :], state=ds, update=True).state
                prev_delta = ds.detach() if ds is not None else None
        finally:
            model.train(was_train)
        return m_local, local_mask, prev_delta


def collate_jepa_pair(
    collator: SurfaceBatchCollator, recall_ep: AssociativeRecallEpisode | None, *, step_idx: int, batch_size: int,
) -> tuple[dict[str, Any], dict[str, Any]] | None:
    """Freshly collate rotated consecutive turn pairs ``(t_i, t_{i+1})`` from *recall_ep*."""
    if recall_ep is None or len(recall_ep.turns) < 2:
        return None
    turns = recall_ep.turns
    n_avail = len(turns) - 1
    n_pair = min(n_avail, max(1, batch_size))
    off = (max(1, step_idx) - 1) % n_avail
    idxs = [(off + j) % n_avail for j in range(n_pair)]
    return (
        collator.collate_recall_turns([turns[i] for i in idxs]),
        collator.collate_recall_turns([turns[i + 1] for i in idxs]),
    )


def encode_action_cmds(
    model: BinCoreModel, cmds: Sequence[str], *, max_oov_bytes: int, device: torch.device, dtype: torch.dtype,
) -> torch.Tensor:
    """Encode ``RecallTurn.action_cmd`` strings via ``model.byte_encoder`` (zero target leakage)."""
    arr = np.stack([encode_token_bytes((c.strip() or "noop"), max_oov_bytes=max_oov_bytes) for c in cmds], axis=0)
    bt = torch.from_numpy(arr).to(device=device).unsqueeze(1)
    bm = torch.ones((len(cmds), 1), device=device, dtype=torch.bool)
    return model.byte_encoder(bt, bm).squeeze(1).to(dtype=dtype)


def concept_grounding_loss(model: BinCoreModel, store: MemoryStore, batch: Mapping[str, Any], x_node: torch.Tensor) -> torch.Tensor:
    c_slots, c_mask = encode_batch_concepts(model, store, batch, device=x_node.device, dtype=torch.float32)
    if c_slots is None or c_mask is None or not bool(c_mask.any().item()):
        return x_node.new_zeros((), dtype=torch.float32)
    xn = F.normalize(x_node.float(), p=2, dim=-1, eps=1e-6)
    cn = F.normalize(c_slots.float(), p=2, dim=-1, eps=1e-6)
    sq = (xn - cn).pow(2).sum(dim=-1)
    return torch.where(c_mask, sq, torch.zeros_like(sq)).sum() / c_mask.float().sum().clamp_min(1.0)


def construction_ce_and_simpo(
    model: BinCoreModel, y_final: torch.Tensor, batch: Mapping[str, Any], *,
    node_mask: torch.Tensor, eff: EffectiveConfig, want_simpo: bool,
) -> tuple[torch.Tensor, torch.Tensor | None]:
    scores, ctgt = score_batch_constructions(model, y_final, batch, node_mask=node_mask)
    zero = y_final.new_zeros((), dtype=torch.float32)
    if scores is None or ctgt is None or scores.shape[1] == 0:
        return zero, (zero if want_simpo else None)
    sf = scores.float()
    finite_mask = torch.isfinite(sf)
    safe_idx = ctgt.clamp(0, scores.shape[1] - 1)
    tgt_ok = finite_mask.gather(1, safe_idx.unsqueeze(1)).squeeze(1)
    valid = ctgt.ne(-100) & (ctgt >= 0) & (ctgt < scores.shape[1]) & tgt_ok
    if not bool(valid.any().item()):
        return zero, (zero if want_simpo else None)
    masked_v = torch.where(finite_mask[valid], sf[valid], torch.full_like(sf[valid], float("-inf")))
    chosen_idx = ctgt[valid]
    ce = F.cross_entropy(masked_v, chosen_idx)
    if not want_simpo or scores.shape[1] < 2:
        return ce, (zero if want_simpo else None)
    logp_all = F.log_softmax(masked_v, dim=-1)
    chosen_lp = logp_all.gather(-1, chosen_idx.unsqueeze(-1)).squeeze(-1)
    neg_scores = masked_v.detach().clone()
    neg_scores.scatter_(1, chosen_idx.unsqueeze(-1), float("-inf"))
    has_alt = torch.isfinite(neg_scores).any(dim=-1)
    if not bool(has_alt.any().item()):
        return ce, zero
    rej_idx = torch.where(has_alt, neg_scores.argmax(dim=-1), chosen_idx)
    rej_lp = logp_all.gather(-1, rej_idx.unsqueeze(-1)).squeeze(-1)
    return ce, simpo_loss(chosen_lp[has_alt], rej_lp[has_alt], cfg=eff).loss


def compute_rlvr_term(out: Any, batch: Mapping[str, Any], eff: EffectiveConfig, *, smoke: bool) -> torch.Tensor:
    """Group-sampled RLVR (Dr. GRPO / GRPO) jointly sampling intent and pointer tokens."""
    probs = out.probs_combined.float()
    i_logits = out.intent_logits.float()
    bsz, seq_len, v_tot = int(probs.shape[0]), int(probs.shape[1]), int(probs.shape[2])
    n_int = int(i_logits.shape[-1])
    if bsz == 0 or seq_len == 0 or v_tot == 0 or n_int == 0:
        return probs.new_zeros((), dtype=torch.float32)
    grp = max(2, 4 if smoke else int(eff.training.rlvr_group_size))
    pmask = batch["pointer_mask"].to(device=probs.device, dtype=torch.bool)
    ptgt = batch["pointer_targets"].to(device=probs.device, dtype=torch.long)
    itgt = batch["intent_targets"].to(device=probs.device, dtype=torch.long)
    is_unk = batch.get("is_unknown")
    unk_b = is_unk.to(device=probs.device, dtype=torch.bool) if isinstance(is_unk, torch.Tensor) else torch.zeros((bsz,), device=probs.device, dtype=torch.bool)
    with torch.no_grad():
        p_safe = probs.detach().clamp_min(0.0)
        row_sum = p_safe.sum(dim=-1, keepdim=True)
        p_norm = torch.where(row_sum > 0.0, p_safe / row_sum.clamp_min(1e-8), torch.full_like(p_safe, 1.0 / v_tot))
        sampled_tok = torch.multinomial(p_norm.reshape(-1, v_tot), num_samples=grp, replacement=True).view(bsz, seq_len, grp).permute(0, 2, 1)
        ip = F.softmax(i_logits.detach(), dim=-1)
        ip = torch.where(torch.isfinite(ip) & (ip >= 0.0), ip, torch.full_like(ip, 1.0 / n_int))
        ip = ip / ip.sum(dim=-1, keepdim=True).clamp_min(1e-8)
        sampled_int = torch.multinomial(ip, num_samples=grp, replacement=True)
        abstained = sampled_int == int(Intent.ABSTAIN)
        int_match = (sampled_int == itgt.unsqueeze(1)).float()
        tok_match = ((sampled_tok == ptgt.unsqueeze(1)) & pmask.unsqueeze(1)).float().sum(dim=-1) / pmask.float().sum(dim=-1, keepdim=True).clamp_min(1.0)
        rc = eff.rewards
        r_w, r_c = float(rc.wrong_or_contradiction), float(rc.correct_answer)
        shaped = r_w + (r_c - r_w) * (0.5 * tok_match + 0.5 * int_match)
        known_r = torch.where(abstained, torch.full_like(shaped, float(rc.unnecessary_abstain_known)), shaped)
        unk_r = torch.where(abstained, torch.full_like(shaped, float(rc.calibrated_abstain_unknown)), torch.full_like(shaped, r_w))
        rewards = torch.where(unk_b.unsqueeze(1), unk_r, known_r) + float(rc.extra_step_penalty) * float(out.steps_run)
    tok_lp = torch.log(probs.clamp_min(1e-8)).unsqueeze(1).expand(bsz, grp, seq_len, v_tot).gather(-1, sampled_tok.unsqueeze(-1)).squeeze(-1)
    int_lp = F.log_softmax(i_logits, dim=-1).gather(-1, sampled_int).unsqueeze(-1)
    logp = torch.cat([int_lp, tok_lp], dim=-1)
    rmask = torch.cat([torch.ones((bsz, grp, 1), device=probs.device, dtype=torch.bool), pmask.unsqueeze(1).expand(bsz, grp, seq_len)], dim=-1)
    return rlvr_loss(logp, logp.detach(), rewards, response_mask=rmask, cfg=eff).loss


def compute_batch_loss(
    model: BinCoreModel, batch: Mapping[str, Any], weights: LossWeights, *,
    store: MemoryStore, eff: EffectiveConfig, forward_kwargs: Mapping[str, Any],
    ema: Any | None = None, smoke: bool = False,
    multiturn_ctx: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None] | None = None,
    jepa_pair: tuple[Mapping[str, Any], Mapping[str, Any]] | None = None,
    der_replay_batch: tuple[Mapping[str, Any], torch.Tensor] | None = None,
) -> tuple[dict[str, torch.Tensor], dict[str, Any]]:
    """Compute staged loss components exercising Prelude, Delta, LocalWindow, Core, Verifier, WM, Coda."""
    dev = next(model.parameters()).device
    z_target_ema: torch.Tensor | None = None
    if weights.world_model > 0.0 and model.world_model is not None and jepa_pair is not None:
        _, t_nxt = jepa_pair
        with torch.no_grad():
            was_train = model.training
            model.eval()
            try:
                ctx_mgr = ema.use_ema_weights(model) if (ema is not None and eff.training.ema.enabled) else contextlib.nullcontext()
                with ctx_mgr:
                    pn = model.prelude(
                        t_nxt["surf_bytes"].to(dev), t_nxt["surf_mask"].to(dev),
                        t_nxt["cand_closed_ids"].to(dev), t_nxt["cand_concept_vecs"].to(dev),
                        cand_mask=t_nxt["cand_mask"].to(dev),
                    )
                    z_target_ema = masked_mean_pool(pn.x_node, pn.node_mask).detach()
            finally:
                model.train(was_train)

    m_ext, ext_mask = encode_batch_facts(model, batch, device=dev)
    m_local, local_mask, prev_delta = multiturn_ctx if multiturn_ctx is not None else (None, None, None)
    call_kwargs = dict(forward_kwargs)
    if (ep_vecs := batch.get("ep_concept_vecs")) is not None:
        call_kwargs["ep_concept_vecs"] = ep_vecs.to(dev)
        if (ep_mask := batch.get("ep_concept_mask")) is not None:
            call_kwargs["ep_concept_mask"] = ep_mask.to(dev)
    if "staged_hop_counts" in batch and model.training and "active_retrieval_fn" not in call_kwargs:
        staged_hc = [int(v) for v in batch["staged_hop_counts"].tolist()]

        def _staged_reveal_cb(
            r: int,
            _ret_out: Any,
            _z_det: torch.Tensor,
            cur_m_ext: torch.Tensor | None,
            cur_ext_mask: torch.Tensor | None,
        ) -> tuple[torch.Tensor | None, torch.Tensor | None, int, None]:
            if cur_ext_mask is None:
                return cur_m_ext, cur_ext_mask, 0, None
            new_mask = cur_ext_mask.clone()
            k_lim = int(new_mask.shape[1])
            added = 0
            if 1 <= r < k_lim:
                n_rows = min(len(staged_hc), int(new_mask.shape[0]))
                for b_i in range(n_rows):
                    if r < staged_hc[b_i] and not bool(new_mask[b_i, r].item()):
                        new_mask[b_i, r] = True
                        added += 1
            return cur_m_ext, new_mask, added, None

        call_kwargs["active_retrieval_fn"] = _staged_reveal_cb
        call_kwargs["force_active_retrieval_cb"] = True
    out = model(
        batch["surf_bytes"].to(dev), batch["surf_mask"].to(dev),
        batch["cand_closed_ids"].to(dev), batch["cand_concept_vecs"].to(dev),
        cand_mask=batch["cand_mask"].to(dev),
        m_local=m_local, local_mask=local_mask, m_ext=m_ext, ext_mask=ext_mask, delta_state=prev_delta,
        dec_input_ids=batch["dec_input_ids"].to(dev), grammar_phases=batch["grammar_phases"],
        **call_kwargs,
    )

    p_nm = batch["parse_node_mask"].to(dev)
    t_nm = batch["node_mask"].to(dev)
    p_struct = parse_loss(
        edge_logits=out.prelude_out.edge_logits, edge_targets=batch["parse_edge_targets"].to(dev),
        node_mask=p_nm, cfg=eff, mask_edge_diagonal=True, edge_no_edge_weight=0.25,
    )
    # Supervise slot presence against target_graph node_mask so L0 translation/QA emit exact active slots.
    pres_bce = F.binary_cross_entropy_with_logits(out.prelude_out.slot_presence_logits.float(), t_nm.float())
    sa_loss = (
        slot_alignment_loss(
            out.slot_attn,
            batch["parse_slot_token_targets"].to(dev),
            batch["surf_mask"].to(dev),
            bg_token_mask=batch["parse_bg_token_mask"].to(dev) if "parse_bg_token_mask" in batch else None,
            active_slot_mask=p_nm,
            bg_weight=0.2,
            slot_attn_logits=out.prelude_out.slot_attn_logits,
        )
        if "parse_slot_token_targets" in batch
        else out.x_node.new_zeros((), dtype=torch.float32)
    )
    l_parse = p_struct.loss + 0.5 * pres_bce + 1.0 * sa_loss + 0.1 * concept_grounding_loss(model, store, batch, out.x_node)

    r_struct = reason_loss(
        coda_out=out.coda_out, intent_targets=batch["intent_targets"].to(dev),
        node_kind_targets=batch["node_kind_targets"].to(dev), edge_targets=batch["edge_targets"].to(dev),
        node_mask=batch["node_mask"].to(dev), node_mod_targets=batch["node_mod_targets"].to(dev),
        query_slot_targets=batch["query_slot_targets"].to(dev),
        pointer_targets=batch["pointer_targets"].to(dev), pointer_mask=batch["pointer_mask"].to(dev),
        cfg=eff, mask_edge_diagonal=True, edge_no_edge_weight=0.25, node_mod_pos_weight=4.0,
    )
    cx_ce, cx_simpo = construction_ce_and_simpo(model, out.y_final, batch, node_mask=out.node_mask, eff=eff, want_simpo=(weights.collocation > 0.0))
    l_reason = r_struct.loss + 0.2 * cx_ce

    der_val = 0.0
    if der_replay_batch is not None and is_der_pp_enabled(eff):
        rb, teacher_logits = der_replay_batch
        rm_ext, rem = encode_batch_facts(model, rb, device=dev)
        r_kw: dict[str, Any] = {
            "enable_halting": False,
            "enable_delta_update": bool(forward_kwargs.get("enable_delta_update", True)),
        }
        teacher_fs = rb.get("teacher_fixed_steps", batch.get("teacher_fixed_steps"))
        if teacher_fs is not None:
            r_kw["fixed_steps"] = int(teacher_fs)
        if (rep_v := rb.get("ep_concept_vecs")) is not None:
            r_kw["ep_concept_vecs"] = rep_v.to(dev)
            if (rep_m := rb.get("ep_concept_mask")) is not None:
                r_kw["ep_concept_mask"] = rep_m.to(dev)
        r_out = model(
            rb["surf_bytes"].to(dev), rb["surf_mask"].to(dev),
            rb["cand_closed_ids"].to(dev), rb["cand_concept_vecs"].to(dev),
            cand_mask=rb["cand_mask"].to(dev), m_ext=rm_ext, ext_mask=rem,
            dec_input_ids=rb["dec_input_ids"].to(dev), grammar_phases=rb["grammar_phases"],
            **r_kw,
        )
        d_out = der_pp_loss(r_out.intent_logits, teacher_logits.to(dev), targets=rb["intent_targets"].to(dev), cfg=eff)
        l_reason = l_reason + d_out.loss
        der_val = float(d_out.loss.detach().item())

    comps: dict[str, torch.Tensor] = {"parse": l_parse, "reason": l_reason}
    hops = batch["hop_depths"].to(dev)
    q_len = int(out.q_logits_seq.shape[1])
    k_grad = max(1, min(int(out.grad_steps) if out.grad_steps > 0 else q_len, q_len))
    offset = max(0, q_len - k_grad)
    with torch.no_grad():
        i_ok = out.intent_logits.argmax(dim=-1) == batch["intent_targets"].to(dev)
        intent_acc = float(i_ok.float().mean().item())
        nm_ok = batch["node_mask"].to(device=dev, dtype=torch.bool)
        nk_match = (out.node_kind_logits.argmax(dim=-1) == batch["node_kind_targets"].to(dev)) | (~nm_ok)
        nk_ok = nk_match.all(dim=-1)
        pm_ok = batch["pointer_mask"].to(device=dev, dtype=torch.bool)
        ptr_match = (out.probs_combined.argmax(dim=-1) == batch["pointer_targets"].to(dev)) | (~pm_ok)
        ptr_ok = ptr_match.all(dim=-1)
        full_ok = (i_ok & nk_ok & ptr_ok).float()
        step_correct = full_ok.unsqueeze(1).expand(-1, k_grad) if q_len > 0 else None

    if weights.depth_sup > 0.0 and q_len > 0:
        comps["depth_sup"] = depth_supervision_loss(out.q_logits_seq[:, -k_grad:], hops, step_correct=step_correct, step_offset=offset)
    if weights.active_ret > 0.0 and out.active_ret_outputs and "active_gate_targets" in batch:
        ar_all = out.active_ret_outputs
        n_ar = len(ar_all)
        gl = torch.stack([a.gate_logits for a in ar_all], dim=1)
        rl = torch.stack([a.rel_logits for a in ar_all], dim=1)
        bsz_ar = int(gl.shape[0])
        grad_flags = [bool(a.gate_logits.requires_grad) for a in ar_all]
        ar_sm = (
            torch.tensor(grad_flags, device=dev, dtype=torch.bool).unsqueeze(0).expand(bsz_ar, n_ar)
            if any(grad_flags) and not all(grad_flags)
            else None
        )
        base_g = batch["active_gate_targets"].to(dev).unsqueeze(1).expand(-1, n_ar)
        step_idx = torch.arange(1, n_ar + 1, device=dev).unsqueeze(0)
        gt = torch.where(step_idx < hops.unsqueeze(1), base_g, torch.zeros_like(base_g))
        cands_raw = [getattr(a, "cand_logits", None) for a in ar_all]
        raw_cseq = batch.get("active_cand_seq_targets")
        if isinstance(raw_cseq, torch.Tensor) and raw_cseq.ndim == 2 and all(isinstance(c, torch.Tensor) for c in cands_raw):
            cands_t = [c for c in cands_raw if isinstance(c, torch.Tensor)]
            max_mk = max(int(c.shape[-1]) for c in cands_t)
            padded_c = [
                c if int(c.shape[-1]) == max_mk else F.pad(c, (0, max_mk - int(c.shape[-1])), value=float("-inf"))
                for c in cands_t
            ]
            sl = torch.stack(padded_c, dim=1)
            cand_seq = raw_cseq.to(device=dev, dtype=torch.long)
            st = torch.full((bsz_ar, n_ar), -100, device=dev, dtype=torch.long)
            for j in range(min(n_ar, int(cand_seq.shape[1]))):
                col = cand_seq[:, j]
                st[:, j] = torch.where((col >= 0) & (col < max_mk), col, torch.full_like(col, -100))
        else:
            sl = torch.stack([a.slot_logits for a in ar_all], dim=1)
            st = batch["active_slot_targets"].to(dev).unsqueeze(1).expand(-1, n_ar)
        raw_rseq = batch.get("active_rel_seq_targets")
        if isinstance(raw_rseq, torch.Tensor) and raw_rseq.ndim == 2:
            rel_seq = raw_rseq.to(device=dev, dtype=torch.long)
            rt = torch.full((bsz_ar, n_ar), -100, device=dev, dtype=torch.long)
            for j in range(min(n_ar, int(rel_seq.shape[1]))):
                rt[:, j] = rel_seq[:, j]
        else:
            rt = batch["active_rel_targets"].to(dev).unsqueeze(1).expand(-1, n_ar)
        comps["active_ret"] = active_retrieval_loss(
            gl, gt, slot_logits=sl, slot_targets=st, rel_logits=rl, rel_targets=rt,
            step_mask=ar_sm, pos_weight=6.0,
        ).loss
    if weights.halting > 0.0 and q_len > 0 and (eff.reasoning.halting.mode != "convergence" or weights.depth_sup <= 0.0):
        comps["halting"] = halting_loss(
            q_logits_seq=out.q_logits_seq[:, -k_grad:], ponder_lambdas_seq=out.ponder_lambdas_seq[:, -k_grad:],
            hop_depths=hops, step_correct=step_correct, step_offset=offset, cfg=eff,
        )
    if weights.verifier > 0.0 and out.verifier_logits is not None:
        comps["verifier"] = verifier_loss(out.verifier_logits, batch["y_known"].to(dev), batch["y_consistent"].to(dev), batch["y_grounded"].to(dev)).loss
    if weights.world_model > 0.0 and model.world_model is not None and jepa_pair is not None and z_target_ema is not None:
        t_cur, t_nxt = jepa_pair
        p_cur = model.prelude(
            t_cur["surf_bytes"].to(dev), t_cur["surf_mask"].to(dev),
            t_cur["cand_closed_ids"].to(dev), t_cur["cand_concept_vecs"].to(dev),
            cand_mask=t_cur["cand_mask"].to(dev),
        )
        z_cur = masked_mean_pool(p_cur.x_node, p_cur.node_mask)
        world_act = encode_action_cmds(model, t_nxt["action_cmds"], max_oov_bytes=eff.structure.max_oov_bytes, device=dev, dtype=z_cur.dtype)
        comps["world_model"] = jepa_world_model_loss(model.world_model(z_cur, world_act), z_target_ema)
    if weights.rlvr > 0.0:
        comps["rlvr"] = compute_rlvr_term(out, batch, eff, smoke=smoke)
    if weights.collocation > 0.0 and cx_simpo is not None:
        comps["collocation"] = cx_simpo
    return comps, {"out": out, "intent_acc": intent_acc, "slot_align_loss": float(sa_loss.detach().item()), "der_pp_loss": der_val}


@torch.no_grad()
def eval_intent_accuracy_batches(
    model: BinCoreModel, batches: Sequence[Mapping[str, Any]], device: torch.device,
    *, forward_kwargs: Mapping[str, Any] | None = None,
) -> float:
    fkw: dict[str, Any] = {"enable_delta_update": False}
    if forward_kwargs is not None:
        fkw.update(forward_kwargs)
    hits = total = 0
    was_train = model.training
    model.eval()
    try:
        for b in batches:
            m_ext, ext_mask = encode_batch_facts(model, b, device=device)
            out = model(
                b["surf_bytes"].to(device), b["surf_mask"].to(device),
                b["cand_closed_ids"].to(device), b["cand_concept_vecs"].to(device),
                cand_mask=b["cand_mask"].to(device), m_ext=m_ext, ext_mask=ext_mask,
                dec_input_ids=b["dec_input_ids"].to(device), grammar_phases=b["grammar_phases"],
                **fkw,
            )
            tgt = b["intent_targets"].to(device)
            hits += int((out.intent_logits.argmax(dim=-1) == tgt).sum().item())
            total += int(tgt.numel())
    finally:
        model.train(was_train)
    return float(hits / total) if total > 0 else 0.0


@torch.no_grad()
def eval_composite_metrics(
    model: BinCoreModel, collator: SurfaceBatchCollator, examples: Sequence[CurriculumExample],
    batch_size: int, device: torch.device, *, strip_hops: bool = True, compute_graph_iso: bool = True,
    enable_delta_update: bool = False,
) -> dict[str, float]:
    """Re-collate *examples* fresh (syncing L3 worlds in a rolled-back overlay & rolling ``context_turns``)."""
    if not examples:
        return {
            "composite": 0.0, "intent_acc": 0.0, "node_kind_acc": 0.0, "node_mod_acc": 0.0,
            "slot_presence_acc": 0.0, "edge_acc": 0.0, "pointer_acc": 0.0,
            "slot_align_acc": 0.0, "graph_iso_acc": 0.0,
        }
    src = strip_hop_chains(examples) if strip_hops else list(examples)
    ih = it = nh = nt = mh = mt_n = pr_h = pr_t = eh = et = ph = pt = sh = st_n = gh = gt_n = 0

    def _accum_batch(b: Mapping[str, Any], out: Any) -> None:
        nonlocal ih, it, nh, nt, mh, mt_n, pr_h, pr_t, eh, et, ph, pt, sh, st_n
        itgt = b["intent_targets"].to(device)
        ih += int((out.intent_logits.argmax(dim=-1) == itgt).sum().item())
        it += int(itgt.numel())
        nm = b["node_mask"].to(device=device, dtype=torch.bool)
        pres_l = getattr(out.prelude_out, "slot_presence_logits", None)
        if isinstance(pres_l, torch.Tensor):
            pr_h += int(((pres_l.detach().float() >= 0.0) == nm).sum().item())
            pr_t += int(nm.numel())
        if bool(nm.any().item()):
            nh += int(((out.node_kind_logits.argmax(dim=-1) == b["node_kind_targets"].to(device)) & nm).sum().item())
            nt += int(nm.sum().item())
            nmt = b["node_mod_targets"].to(device=device, dtype=torch.float32)
            nm3 = nm.unsqueeze(-1)
            mh += int((((out.node_mod_logits.detach().float() >= 0.0) == (nmt >= 0.5)) & nm3).sum().item())
            mt_n += int(nm3.expand_as(nmt).sum().item())
            eye = torch.eye(int(nm.shape[1]), device=device, dtype=torch.bool).unsqueeze(0)
            em = nm.unsqueeze(2) & nm.unsqueeze(1) & (~eye)
            if bool(em.any().item()):
                eh += int(((out.edge_logits.argmax(dim=-1) == b["edge_targets"].to(device)) & em).sum().item())
                et += int(em.sum().item())
        pm = b["pointer_mask"].to(device=device, dtype=torch.bool)
        if bool(pm.any().item()):
            ph += int(((out.probs_combined.argmax(dim=-1) == b["pointer_targets"].to(device)) & pm).sum().item())
            pt += int(pm.sum().item())
        if "parse_slot_token_targets" in b and out.slot_attn.shape[1] > 0:
            stt = b["parse_slot_token_targets"].to(device)
            sm = b["surf_mask"].to(device=device, dtype=torch.bool)
            sup = (stt >= 0) & (stt < out.slot_attn.shape[1])
            if bool(sup.any().item()):
                masked_a = out.slot_attn.float().masked_fill(~sm.unsqueeze(-1), -1.0)
                pred_tok = masked_a.argmax(dim=1)  # [B, M]
                sh += int(((pred_tok == stt) & sup).sum().item())
                st_n += int(sup.sum().item())

    plain = [ex for ex in src if ex.sync_world_to_store is None and not ex.context_turns]
    ctx_only = [ex for ex in src if ex.sync_world_to_store is None and bool(ex.context_turns)]
    world_groups: dict[tuple[Any, ...], list[CurriculumExample]] = {}
    for ex in src:
        if ex.sync_world_to_store is not None:
            world_groups.setdefault(_world_group_key(ex), []).append(ex)

    was_tr = model.training
    model.eval()
    brain = BinBrain(model, store=collator.store, device=device, force_no_abstain=True, use_autocast=False) if compute_graph_iso else None

    def _eval_iso_one(ex: CurriculumExample) -> None:
        nonlocal gh, gt_n
        if brain is None:
            return
        brain.reset(episode_id=ex.example_id)
        brain.default_target_lang = ex.target_lang
        for t_i, ct in enumerate(ex.context_turns):
            brain.respond(Observation(text=ct.text, lang=ct.lang, domain=Domain.NL, tick=t_i, episode_id=ex.example_id))
        brain.observe(Observation(text=ex.input_text, lang=ex.input_lang, domain=ex.target_graph.domain, tick=len(ex.context_turns), episode_id=ex.example_id))
        brain.think()
        if brain._last_pred_graph is not None and graphs_isomorphic(brain._last_pred_graph, ex.target_graph):
            gh += 1
        gt_n += 1

    def _eval_ctx_one(ex: CurriculumExample) -> None:
        ml, lm, d_state = _roll_context_for_example(model, collator, ex, device)
        b = collator.collate_curriculum([ex])
        m_ext, ext_mask = encode_batch_facts(model, b, device=device)
        ep_kw = {k: b[k].to(device) for k in ("ep_concept_vecs", "ep_concept_mask") if b.get(k) is not None}
        out = model(
            b["surf_bytes"].to(device), b["surf_mask"].to(device),
            b["cand_closed_ids"].to(device), b["cand_concept_vecs"].to(device),
            cand_mask=b["cand_mask"].to(device), m_local=ml, local_mask=lm,
            m_ext=m_ext, ext_mask=ext_mask, delta_state=d_state,
            dec_input_ids=b["dec_input_ids"].to(device), grammar_phases=b["grammar_phases"],
            enable_delta_update=enable_delta_update, **ep_kw,
        )
        _accum_batch(b, out)
        _eval_iso_one(ex)

    try:
        for ch in chunk_examples(plain, batch_size):
            b = collator.collate_curriculum(ch)
            m_ext, ext_mask = encode_batch_facts(model, b, device=device)
            out = model(
                b["surf_bytes"].to(device), b["surf_mask"].to(device),
                b["cand_closed_ids"].to(device), b["cand_concept_vecs"].to(device),
                cand_mask=b["cand_mask"].to(device), m_ext=m_ext, ext_mask=ext_mask,
                dec_input_ids=b["dec_input_ids"].to(device), grammar_phases=b["grammar_phases"],
                enable_delta_update=enable_delta_update,
            )
            _accum_batch(b, out)
        for ex in plain:
            _eval_iso_one(ex)
        for ex in ctx_only:
            _eval_ctx_one(ex)
        for grp in world_groups.values():
            sync_fn = grp[0].sync_world_to_store
            assert sync_fn is not None
            with temporary_store_overlay(collator.store) as ov_store:
                sync_fn(ov_store)
                ov_store.invalidate_graph_cache()
                clear_store_cache(ov_store)
                with scoped_store_cache(ov_store):
                    for ex in grp:
                        _eval_ctx_one(ex)
    finally:
        model.train(was_tr)

    ia = float(ih / it) if it > 0 else 0.0
    na = float(nh / nt) if nt > 0 else ia
    ma = float(mh / mt_n) if mt_n > 0 else ia
    pra = float(pr_h / pr_t) if pr_t > 0 else ia
    ea = float(eh / et) if et > 0 else ia
    pa = float(ph / pt) if pt > 0 else ia
    sa = float(sh / st_n) if st_n > 0 else ia
    ga = float(gh / gt_n) if gt_n > 0 else 0.0
    parts = [ia, na, ma, pra, ea, pa] + ([sa] if st_n > 0 else [])
    tf_comp = float(sum(parts) / len(parts))
    comp = float(0.5 * tf_comp + 0.5 * ga) if (compute_graph_iso and gt_n > 0) else tf_comp
    return {
        "composite": comp, "intent_acc": ia, "node_kind_acc": na, "node_mod_acc": ma,
        "slot_presence_acc": pra, "edge_acc": ea, "pointer_acc": pa,
        "slot_align_acc": sa, "graph_iso_acc": ga,
    }


def split_verifier_stratified(
    examples: Sequence[VerifierExample], *, temp_frac: float = 0.25, max_temp_fit: int = 80,
) -> tuple[list[VerifierExample], list[VerifierExample]]:
    """Split *examples* into 2 strictly disjoint category-stratified folds ``(temp_fit, conf_cal)``."""
    groups: dict[str, list[VerifierExample]] = {}
    for ex in examples:
        groups.setdefault(str(ex.category), []).append(ex)
    if not groups:
        return [], []
    n_tot = len(examples)
    eff_frac = min(float(temp_frac), float(max_temp_fit) / float(max(1, n_tot))) if max_temp_fit > 0 else 0.0
    temp_fit: list[VerifierExample] = []
    conf_cal: list[VerifierExample] = []
    for cat in sorted(groups):
        rows = groups[cat]
        g = len(rows)
        if g < 2 or eff_frac <= 0.0:
            conf_cal.extend(rows)
            continue
        k = max(1, min(int(round(g * eff_frac)), g - 1))
        temp_fit.extend(rows[:k])
        conf_cal.extend(rows[k:])
    return temp_fit, conf_cal


def _binary_cal_stats(p_known: torch.Tensor, y_known: torch.Tensor) -> tuple[float, float, float]:
    pk = p_known.detach().float()
    yk = y_known.detach().float()
    yi = (yk > 0.5).long()
    pred = (pk >= 0.5).long()
    conf = torch.where(pred == 1, pk, 1.0 - pk)
    corr = (pred == yi).float()
    return float(compute_ece(pk, yk)), float(compute_brier(pk, yk)), float(compute_aurc(conf, corr))


@torch.no_grad()
def calibrate_conformal(
    model: BinCoreModel, collator: SurfaceBatchCollator, cal_examples: Sequence[CurriculumExample],
    ver_cal_examples: Sequence[VerifierExample], batch_size: int, device: torch.device, alpha: float,
) -> dict[str, Any]:
    """Fit post-hoc 3-head verifier temperature scaling on a disjoint fold, then run Split Conformal."""
    temp_fit_ex, ver_conf_ex = split_verifier_stratified(ver_cal_examples, temp_frac=0.25, max_temp_fit=80)
    fit_logits_l: list[torch.Tensor] = []
    fit_targets_l: list[torch.Tensor] = []
    probs_list: list[torch.Tensor] = []
    tgts_list: list[torch.Tensor] = []
    conf_logits_l: list[torch.Tensor] = []
    conf_targets_l: list[torch.Tensor] = []

    def _record_curr(b: Mapping[str, Any], out: Any) -> None:
        probs_list.append(F.softmax(out.intent_logits.float(), dim=-1).cpu())
        tgts_list.append(b["intent_targets"].long().cpu())
        if not ver_conf_ex and out.verifier_logits is not None and "y_known" in b:
            conf_logits_l.append(out.verifier_logits.float().cpu())
            conf_targets_l.append(torch.stack([b["y_known"], b["y_consistent"], b["y_grounded"]], dim=-1).float().cpu())

    def _cal_ctx_one(ex: CurriculumExample) -> None:
        ml, lm, d_state = _roll_context_for_example(model, collator, ex, device)
        b = collator.collate_curriculum([ex], include_constructions=False)
        m_ext, ext_mask = encode_batch_facts(model, b, device=device)
        ep_kw = {k: b[k].to(device) for k in ("ep_concept_vecs", "ep_concept_mask") if b.get(k) is not None}
        out = model(
            b["surf_bytes"].to(device), b["surf_mask"].to(device),
            b["cand_closed_ids"].to(device), b["cand_concept_vecs"].to(device),
            cand_mask=b["cand_mask"].to(device), m_local=ml, local_mask=lm,
            m_ext=m_ext, ext_mask=ext_mask, delta_state=d_state,
            dec_input_ids=b["dec_input_ids"].to(device), grammar_phases=b["grammar_phases"],
            enable_halting=True, enable_delta_update=True, **ep_kw,
        )
        _record_curr(b, out)

    was_tr = model.training
    model.eval()
    try:
        for ch in chunk_examples(temp_fit_ex, batch_size):
            vb = collator.collate_verifier(ch, include_constructions=False)
            m_ext, ext_mask = encode_batch_facts(model, vb, device=device)
            out = model(
                vb["surf_bytes"].to(device), vb["surf_mask"].to(device),
                vb["cand_closed_ids"].to(device), vb["cand_concept_vecs"].to(device),
                cand_mask=vb["cand_mask"].to(device), m_ext=m_ext, ext_mask=ext_mask,
                dec_input_ids=vb["dec_input_ids"].to(device), grammar_phases=vb["grammar_phases"],
                enable_halting=True, enable_delta_update=True,
            )
            if out.verifier_logits is not None:
                fit_logits_l.append(out.verifier_logits.float().cpu())
                fit_targets_l.append(torch.stack([vb["y_known"], vb["y_consistent"], vb["y_grounded"]], dim=-1).float().cpu())

        stripped_cal = strip_hop_chains(cal_examples)
        plain_cal = [ex for ex in stripped_cal if ex.sync_world_to_store is None and not ex.context_turns]
        ctx_cal = [ex for ex in stripped_cal if ex.sync_world_to_store is None and bool(ex.context_turns)]
        world_cal: dict[tuple[Any, ...], list[CurriculumExample]] = {}
        for ex in stripped_cal:
            if ex.sync_world_to_store is not None:
                world_cal.setdefault(_world_group_key(ex), []).append(ex)

        for ch in chunk_examples(plain_cal, batch_size):
            b = collator.collate_curriculum(ch, include_constructions=False)
            m_ext, ext_mask = encode_batch_facts(model, b, device=device)
            out = model(
                b["surf_bytes"].to(device), b["surf_mask"].to(device),
                b["cand_closed_ids"].to(device), b["cand_concept_vecs"].to(device),
                cand_mask=b["cand_mask"].to(device), m_ext=m_ext, ext_mask=ext_mask,
                dec_input_ids=b["dec_input_ids"].to(device), grammar_phases=b["grammar_phases"],
                enable_halting=True, enable_delta_update=True,
            )
            _record_curr(b, out)
        for ex in ctx_cal:
            _cal_ctx_one(ex)
        for grp in world_cal.values():
            sync_fn = grp[0].sync_world_to_store
            assert sync_fn is not None
            with temporary_store_overlay(collator.store) as ov_store:
                sync_fn(ov_store)
                ov_store.invalidate_graph_cache()
                clear_store_cache(ov_store)
                with scoped_store_cache(ov_store):
                    for ex in grp:
                        _cal_ctx_one(ex)

        for ch in chunk_examples(ver_conf_ex, batch_size):
            vb = collator.collate_verifier(ch, include_constructions=False)
            m_ext, ext_mask = encode_batch_facts(model, vb, device=device)
            out = model(
                vb["surf_bytes"].to(device), vb["surf_mask"].to(device),
                vb["cand_closed_ids"].to(device), vb["cand_concept_vecs"].to(device),
                cand_mask=vb["cand_mask"].to(device), m_ext=m_ext, ext_mask=ext_mask,
                dec_input_ids=vb["dec_input_ids"].to(device), grammar_phases=vb["grammar_phases"],
                enable_halting=True, enable_delta_update=True,
            )
            if out.verifier_logits is not None:
                conf_logits_l.append(out.verifier_logits.float().cpu())
                conf_targets_l.append(torch.stack([vb["y_known"], vb["y_consistent"], vb["y_grounded"]], dim=-1).float().cpu())
    finally:
        model.train(was_tr)

    res: dict[str, Any] = {
        "conformal_q_hat": None, "intent_q_hat": None, "verifier_temperature": None,
        "ece": 0.0, "brier": 0.0, "cal_n": 0, "temp_fit_n": 0, "ver_cal_n": 0,
    }
    if probs_list:
        probs_all, tgts_all = torch.cat(probs_list, dim=0), torch.cat(tgts_list, dim=0)
        res["intent_q_hat"] = float(calibrate_threshold(nonconformity_scores(probs_all, tgts_all), alpha=alpha))
        res["ece"] = float(compute_ece(probs_all, tgts_all))
        res["brier"] = float(compute_brier(probs_all, tgts_all))
        res["cal_n"] = int(tgts_all.numel())
    if conf_logits_l:
        if fit_logits_l:
            fl, ft = torch.cat(fit_logits_l, dim=0), torch.cat(fit_targets_l, dim=0)
            temps = tuple(float(t) for t in fit_temperature_scaler(fl, ft, from_logits=True))
            res["temp_fit_n"] = int(ft.shape[0])
        else:
            temps = (1.0, 1.0, 1.0)
        cl, ct = torch.cat(conf_logits_l, dim=0), torch.cat(conf_targets_l, dim=0)
        raw_p = torch.sigmoid(cl)[:, 0]
        scaled_p = apply_temperature_scaling(cl, temps, from_logits=True)[:, 0]
        vy_k = ct[:, 0]
        r_ece, r_brier, r_aurc = _binary_cal_stats(raw_p, vy_k)
        s_ece, s_brier, s_aurc = _binary_cal_stats(scaled_p, vy_k)
        res["verifier_temperature"] = [float(x) for x in temps]
        res["conformal_q_hat"] = float(calibrate_threshold(nonconformity_scores(scaled_p, vy_k), alpha=alpha))
        res["ver_cal_n"] = int(vy_k.numel())
        res["raw_verifier_ece"], res["raw_verifier_brier"], res["raw_verifier_aurc"] = r_ece, r_brier, r_aurc
        res["verifier_ece"], res["verifier_brier"], res["verifier_aurc"] = s_ece, s_brier, s_aurc
    return res
