"""Seven scientific metric evaluators for ``scripts/eval_suite.py`` (PLAN.md §6.2)."""

from __future__ import annotations

import contextlib
import dataclasses
import math
import pathlib
import random
import shutil
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from typing import Any

import torch
import torch.nn as nn
import torch.nn.functional as F

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts._common import (  # noqa: E402
    SurfaceBatchCollator,
    apply_mup_logit_scale,
    assert_all_finite_json,
    encode_batch_facts,
    is_der_pp_enabled,
    is_finite_float,
    move_batch_to_device,
    normalize_verifier_temperature,
    open_memory_store,
)
from scripts._eval_data import (  # noqa: E402
    EvalDatasetBundle,
    MultiHopQueryItem,
    StateTrackSequence,
    _AccBucket,
    _batched_eval_forward,
    _eval_curriculum_item,
    _fork_rng_for,
    _mean,
    _rate,
    _restore_wm,
    _roll_surface_turns,
    _score_query_dual,
    _snapshot_wm,
    _stratified_two_fold_indices,
    _trace_store_retrieval,
    build_eval_datasets,
    open_cloned_store,
    prepare_distractor_snapshot,
    snapshot_store_pair,
)
from src.config import EffectiveConfig, ModelConfig, PathsConfig  # noqa: E402
from src.core.baselines import build_variant_brain, build_variant_model  # noqa: E402
from src.core.brain import BinBrain, BinCoreModel  # noqa: E402
from src.core.coda import VerifierHead  # noqa: E402
from src.core.working_memory import (  # noqa: E402
    GatedDeltaMemory,
    WorkingMemoryBuffer,
    symmetric_delta_update,
    transition_matrix,
)
from src.env.curriculum.g3_eval import MIN_RECALL_TURNS, VERIFIER_CATEGORIES  # noqa: E402
from src.env.curriculum_gen import CROSS_LINGUAL_DIRECTIONS, VARIATION_TYPES, CurriculumExample  # noqa: E402
from src.env.mini_world import compute_query_embed, retrieve_multihop_facts  # noqa: E402
from src.learning.calibration import (  # noqa: E402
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
from src.learning.losses import (  # noqa: E402
    der_pp_loss,
    halting_loss,
    parse_loss,
    reason_loss,
    rlvr_loss,
    verifier_loss,
)
from src.learning.replay import PrioritizedReplayManager  # noqa: E402
from src.learning.sleep_trainer import SleepTrainer  # noqa: E402
from src.memory.store import MemoryStore  # noqa: E402
from src.representation.graph import Lang  # noqa: E402
from src.representation.surface_common import scoped_store_cache  # noqa: E402

LITMUS_MAX_ACC: float = 0.15


# --- Metric 1: ID EN & VI Accuracy (L0-L1) + VI Natural Split ---


def eval_id_and_vi_natural(brain: BinBrain, ds: EvalDatasetBundle) -> dict[str, Any]:
    """Evaluate Level 0-1 ID accuracy (EN & VI) and Vietnamese natural variation splits."""
    overall, en_b, vi_b, vi_nat, vi_clean, en_nat = (_AccBucket() for _ in range(6))
    by_lv, vi_var = {"L0": _AccBucket(), "L1": _AccBucket()}, {vt: _AccBucket() for vt in VARIATION_TYPES}
    oov_n = oov_h = 0
    with scoped_store_cache(brain.store), torch.inference_mode():
        for ex in (*ds.l0_id, *ds.l1_id):
            r = _eval_curriculum_item(brain, ex)
            vals = (r["frc_g"], r["frc_i"], r["frc_t"], r["def_abstain"], r["steps_run"], 0, r["slot_hit"], r["slot_tot"])
            overall.add(*vals)
            by_lv[f"L{ex.level}"].add(*vals)
            if ex.input_lang == Lang.EN:
                en_b.add(*vals)
                if ex.is_natural_variant:
                    en_nat.add(*vals)
            elif ex.input_lang == Lang.VI:
                vi_b.add(*vals)
                if ex.is_natural_variant:
                    vi_nat.add(*vals)
                    for tag in ex.variation_tags:
                        vi_var.setdefault(tag, _AccBucket()).add(*vals)
                else:
                    vi_clean.add(*vals)
            if ex.level == 0 and ex.oov_tokens:
                oov_n, oov_h = oov_n + 1, oov_h + int(r["oov_detected"])
    return {
        "overall": overall.to_dict(), "en": en_b.to_dict(), "vi": vi_b.to_dict(),
        "by_level": {k: v.to_dict() for k, v in by_lv.items()},
        "l0_oov_detection": {"count": oov_n, "hits": oov_h, "acc": _rate(oov_h, oov_n)},
        "en_natural_split": en_nat.to_dict(),
        "vi_natural_split": {
            "overall": vi_nat.to_dict(), "clean_vi": vi_clean.to_dict(),
            "variation_types": list(VARIATION_TYPES),
            "by_variation": {k: v.to_dict() for k, v in vi_var.items()},
        },
    }


# --- Metric 2: OOD Compositional, Cross-Lingual (VI <-> EN) & MLC Zero-Shot ---


def eval_ood_cross_lingual_mlc(
    brain: BinBrain, ds: EvalDatasetBundle, *, model_config: ModelConfig, paths_config: PathsConfig,
    preset_name: str, repo_root: pathlib.Path, source_base_db: pathlib.Path | None = None,
    source_user_db: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Evaluate L2 compositional OOD, cross-lingual VI<->EN transfer, and MLC zero-shot."""
    ood_all, xling_all = _AccBucket(), _AccBucket()
    by_dir = {d: _AccBucket() for d in CROSS_LINGUAL_DIRECTIONS}
    with scoped_store_cache(brain.store), torch.inference_mode():
        for ex in ds.l2_ood:
            r = _eval_curriculum_item(brain, ex)
            vals = (r["frc_g"], r["frc_i"], r["frc_t"], r["def_abstain"], r["steps_run"], 0, r["slot_hit"], r["slot_tot"])
            ood_all.add(*vals)
            by_dir.setdefault(ex.direction, _AccBucket()).add(*vals)
            if ex.input_lang != ex.target_lang:
                xling_all.add(*vals)

    mlc_all, mlc_en, mlc_vi = _AccBucket(), _AccBucket(), _AccBucket()
    n_nonces = n_supp = 0
    for ep in ds.mlc_episodes:
        n_nonces, n_supp = n_nonces + len(ep.nonce_lexemes), n_supp + len(ep.support_turns)
        with open_cloned_store(
            base_snap=source_base_db, user_snap=source_user_db, model_config=model_config,
            paths_config=paths_config, preset_name=preset_name, repo_root=repo_root, prefix="bin_eval_mlc_",
        ) as es:
            ep.register_in_store(es)
            eb = BinBrain(brain.model, store=es, device=brain.device, conformal_q_hat=brain.conformal_q_hat, verifier_temperature=brain.verifier_temperature)
            coll = SurfaceBatchCollator(es, eb.cfg, model=eb.model)
            with scoped_store_cache(es), torch.inference_mode():
                eb.reset(episode_id=ep.episode_id)
                if ep.support_turns:
                    sb = coll._pad_surfaces([coll.analyze_text(t.text, t.lang) for t in ep.support_turns], {})
                    sb["num_turns"] = len(ep.support_turns)
                    _roll_surface_turns(eb, sb)
                wm_snap = _snapshot_wm(eb.working_memory)
                ql = list(ep.query_examples)
                if ds.smoke and len(ql) > 4:
                    ql = [q for q in ql if q.input_lang == Lang.EN][:2] + [q for q in ql if q.input_lang == Lang.VI][:2]
                for qex in ql:
                    _restore_wm(eb.working_memory, wm_snap)
                    r = _score_query_dual(
                        eb, qex.input_text, qex.input_lang, qex.target_lang,
                        qex.target_text, qex.target_graph, tick=len(ep.support_turns), episode_id=ep.episode_id,
                    )
                    vals = (r["frc_g"], r["frc_i"], r["frc_t"], r["def_abstain"], r["steps_run"], 0, r["slot_hit"], r["slot_tot"])
                    mlc_all.add(*vals)
                    (mlc_en if qex.input_lang == Lang.EN else mlc_vi).add(*vals)
    return {
        "compositional_ood": ood_all.to_dict(),
        "cross_lingual": {"overall": xling_all.to_dict(), "by_direction": {k: v.to_dict() for k, v in by_dir.items()}},
        "mlc_zero_shot": {
            "num_episodes": len(ds.mlc_episodes), "num_nonces": n_nonces, "num_support_turns": n_supp,
            "overall": mlc_all.to_dict(), "en": mlc_en.to_dict(), "vi": mlc_vi.to_dict(),
        },
    }


# --- Metric 3: Multi-Hop Reasoning (2-4 hops on >= 1,000 facts) + E[R] & Hops ---


def eval_multihop_reasoning(
    brain: BinBrain, ds: EvalDatasetBundle, *, template_base_db: pathlib.Path,
    template_user_db: pathlib.Path | None = None, base_fact_count: int, distractor_count: int,
    model_config: ModelConfig, paths_config: PathsConfig, preset_name: str, repo_root: pathlib.Path,
) -> dict[str, Any]:
    """Evaluate 1-4 hop reasoning, separating genuine model retrieval from oracle upper bounds."""
    tmp_root = pathlib.Path(paths_config.cache["tmp"])
    tmp_root.mkdir(parents=True, exist_ok=True)
    k_max = int(brain.cfg.memory.retrieval.max_total_facts)
    by_hop = {h: _AccBucket() for h in (1, 2, 3, 4)}
    skeys = ("steps", "halted", "ret_hops", "t1_cnt", "buf_cnt", "t1_rec", "t2_rec", "ret_ms", "ot1_rec", "ot2_rec", "ot1_ms", "ot2_ms")
    stats: dict[int, dict[str, list[float]]] = {h: {k: [] for k in skeys} for h in (1, 2, 3, 4)}
    obs_fc: list[int] = []
    grouped: dict[int, list[MultiHopQueryItem]] = {}
    for it in ds.multihop_items:
        grouped.setdefault(id(it.scenario), []).append(it)

    with tempfile.TemporaryDirectory(prefix="bin_eval_mh_", dir=tmp_root) as td:
        tdir = pathlib.Path(td)
        for idx, q_items in enumerate(grouped.values()):
            sc = q_items[0].scenario
            sb, su = tdir / f"sc_{idx}_base.db", tdir / f"sc_{idx}_user.db"
            shutil.copy2(template_base_db, sb)
            if template_user_db is not None and template_user_db.is_file():
                shutil.copy2(template_user_db, su)
            with open_memory_store(
                base_db_path=sb, user_db_path=su, model_config=model_config, paths_config=paths_config,
                preset_name=preset_name, auto_seed=False, repo_root=repo_root,
            ) as ms:
                sc.world.sync_to_store(ms, include_ontology_facts=True)
                obs_fc.append(int(ms.table_counts()["semantic_facts"]))
                qe = compute_query_embed(sc.query_entity, sc.query_rel, dim=ms.concept_vec_dim)
                gold = {(hp.src_id, hp.rel_type, hp.dst_id) for hp in sc.chain.hops}

                # Standalone gold-seeded oracle upper bounds (timed independently, never double-counted).
                to1 = time.perf_counter()
                ot1 = ms.hybrid_retrieve(seed_entities=[sc.query_entity], query_embed=qe, active_only=True, include_ontology=True)
                ot1_ms = (time.perf_counter() - to1) * 1000.0
                to2 = time.perf_counter()
                ot2 = retrieve_multihop_facts(ms, sc.query_entity, query_rel=sc.query_rel, query_embed=qe, active_only=True, include_ontology=True)
                ot2_ms = (time.perf_counter() - to2) * 1000.0
                ot1_rec = _rate(len(gold & {(f.src_id, f.rel_type, f.dst_id) for f in ot1}), len(gold))
                ot2_rec = _rate(len(gold & {(f.src_id, f.rel_type, f.dst_id) for f in ot2}), len(gold))

                mb = BinBrain(brain.model, store=ms, device=brain.device, conformal_q_hat=brain.conformal_q_hat, verifier_temperature=brain.verifier_temperature)
                with scoped_store_cache(ms), torch.inference_mode():
                    for item in q_items:
                        mb.reset(episode_id=item.scenario_id)
                        with _trace_store_retrieval(ms, max_total_facts=k_max) as ret_rec:
                            r = _score_query_dual(
                                mb, item.query_text, item.lang, item.lang, item.expected_text, item.expected_graph,
                                episode_id=item.scenario_id, expected_concepts=(item.expected_answer_concept, item.expected_answer_id),
                            )
                        t1_set = set(ret_rec["t1_ordered"][: r["tier1_cnt"]])
                        added_ids = [int(fid) for hi in r["retrieval_trace"] if not hi.get("skipped", False) for fid in hi.get("added_fact_ids", ())]
                        t2_added = {ret_rec["t2_by_id"][fid] for fid in added_ids if fid in ret_rec["t2_by_id"]}
                        m_t1_rec = _rate(len(gold & t1_set), len(gold))
                        m_t2_rec = _rate(len(gold & (t1_set | t2_added)), len(gold))
                        m_ret_ms = float(ret_rec["t1_ms"] + ret_rec["t2_ms"])
                        by_hop[item.hops].add(r["frc_g"], r["frc_i"], r["frc_t"], r["def_abstain"], r["steps_run"], r["concept_hit"], r["slot_hit"], r["slot_tot"])
                        hs = stats[item.hops]
                        vals = (r["steps_run"], r["halted_at"], r["retrieval_hops"], r["tier1_cnt"], r["buf_cnt"], m_t1_rec, m_t2_rec, m_ret_ms, ot1_rec, ot2_rec, ot1_ms, ot2_ms)
                        for k, v in zip(skeys, vals, strict=True):
                            hs[k].append(float(v))

    out_h, agg24 = {}, _AccBucket()
    s24_keys = ("steps", "ret_hops", "t1_rec", "t2_rec", "ret_ms", "ot1_rec", "ot2_rec", "ot1_ms", "ot2_ms")
    s24: dict[str, list[float]] = {k: [] for k in s24_keys}
    for h in (1, 2, 3, 4):
        b, hs = by_hop[h], stats[h]
        out_h[f"{h}_hop"] = {**b.to_dict(include_concept=True), "expected_r": _mean(hs["steps"]), "mean_halted_at": _mean(hs["halted"]), "retrieval_hops": _mean(hs["ret_hops"]), "mean_tier1_facts": _mean(hs["t1_cnt"]), "mean_buffered_facts": _mean(hs["buf_cnt"]), "tier1_chain_recall": _mean(hs["t1_rec"]), "tier2_chain_recall": _mean(hs["t2_rec"]), "mean_retrieval_ms": _mean(hs["ret_ms"]), "oracle_tier1_recall": _mean(hs["ot1_rec"]), "oracle_tier2_recall": _mean(hs["ot2_rec"]), "oracle_tier1_ms": _mean(hs["ot1_ms"]), "oracle_tier2_ms": _mean(hs["ot2_ms"])}
        if h >= 2:
            agg24.merge(b)
            for k in s24_keys:
                s24[k].extend(hs[k])
    er1, er3 = out_h["1_hop"]["expected_r"], out_h["3_hop"]["expected_r"]
    mfc = int(round(_mean([float(x) for x in obs_fc]))) if obs_fc else base_fact_count
    m24 = {**agg24.to_dict(include_concept=True), "expected_r": _mean(s24["steps"]), "retrieval_hops": _mean(s24["ret_hops"]), "tier1_chain_recall": _mean(s24["t1_rec"]), "tier2_chain_recall": _mean(s24["t2_rec"]), "mean_retrieval_ms": _mean(s24["ret_ms"]), "oracle_tier1_recall": _mean(s24["ot1_rec"]), "oracle_tier2_recall": _mean(s24["ot2_rec"]), "oracle_tier1_ms": _mean(s24["ot1_ms"]), "oracle_tier2_ms": _mean(s24["ot2_ms"])}
    return {"distractor_count": int(distractor_count), "base_fact_count": int(base_fact_count), "fact_count": mfc, "meets_1000_fact_contract": bool(mfc >= 1000), "uses_active_retrieval": bool(brain.model.use_active_retrieval), "by_hop": out_h, "multihop_2_to_4": m24, "expected_r_1hop": float(er1), "expected_r_3hop": float(er3), "expected_r_2_to_4hop": _mean(s24["steps"]), "expected_r_diff_3hop_vs_1hop": float(er3 - er1), "retrieval_hops_1hop": float(out_h["1_hop"]["retrieval_hops"]), "retrieval_hops_3hop": float(out_h["3_hop"]["retrieval_hops"]), "retrieval_hops_2_to_4hop": _mean(s24["ret_hops"])}


# --- Metric 4: State-Tracking & Parity (explicit delta_beta_scale ablation) ---


def _sample_disjoint_bitstrings(n_tr: int, n_ev: int, slen: int, *, seed: int) -> tuple[torch.Tensor, torch.Tensor, int]:
    """Sample strictly disjoint binary sequences without replacement from ``[0, 2**slen)``."""
    total_space = 1 << slen
    if n_tr + n_ev > total_space:
        raise ValueError(f"Cannot sample {n_tr}+{n_ev} disjoint bitstrings of length {slen}")
    picked = random.Random(seed).sample(range(total_space), k=n_tr + n_ev)
    tr_ids, ev_ids = picked[:n_tr], picked[n_tr:]
    def _bits(ids: Sequence[int]) -> torch.Tensor:
        return torch.tensor([[(v >> b) & 1 for b in range(slen - 1, -1, -1)] for v in ids], dtype=torch.long)
    return _bits(tr_ids), _bits(ev_ids), len(set(tr_ids) & set(ev_ids))


def compute_constructive_parity_reference(delta_beta_scale: float, *, seed: int, smoke: bool) -> dict[str, Any]:
    """Compute the variant-independent Delta-rule parity theory & toy probe reference once."""
    bs = float(delta_beta_scale)
    with _fork_rng_for(None):
        torch.manual_seed(seed + 901)
        lengths, n_seq, c_accs = ((16,) if smoke else (16, 32, 64)), (16 if smoke else 32), {}
        with torch.no_grad():
            for ln in lengths:
                bits = torch.randint(0, 2, (n_seq, ln))
                st = torch.eye(4).view(1, 1, 4, 4).expand(n_seq, 1, 4, 4).clone()
                key, zv = torch.zeros((n_seq, 1, 4)), torch.zeros((n_seq, 1, 4))
                key[..., 0] = 1.0
                for t in range(ln):
                    st, _ = symmetric_delta_update(st, key, zv, 1.0, (bs * bits[:, t].float()).view(n_seq, 1), normalize_key=False)
                c_accs[f"len_{ln}"] = float(((st[:, 0, 0, 0] < 0.0).long() == (bits.sum(dim=-1) % 2)).float().mean().item())
        slen, n_tr, steps = (6, 24, 40) if smoke else (8, 48, 160)
        b_tr, b_ev, overlap = _sample_disjoint_bitstrings(n_tr, n_tr, slen, seed=seed + 905)
        t_tr, t_ev = (b_tr.sum(dim=-1) % 2).float(), (b_ev.sum(dim=-1) % 2).float()
        bos = torch.full((n_tr, 1), 2, dtype=torch.long)
        x_tr, x_ev = torch.cat([bos, b_tr], dim=1), torch.cat([bos, b_ev], dim=1)
        emb = nn.Embedding(3, 8)
        mem = GatedDeltaMemory(8, 2, d_head=4, beta_scale=bs, alpha_init_bias=4.0, beta_init_bias=0.0)
        head = nn.Linear(8, 1)
        opt = torch.optim.Adam([*emb.parameters(), *mem.parameters(), *head.parameters()], lr=0.05)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(head(mem(emb(x_tr)).readout[:, -1]).squeeze(-1), t_tr)
            loss.backward()
            opt.step()
            if float(loss.detach().item()) < 0.02:
                break
        with torch.no_grad():
            tr_a = float(((head(mem(emb(x_tr)).readout[:, -1]).squeeze(-1) > 0.0).float() == t_tr).float().mean().item())
            ev_a = float(((head(mem(emb(x_ev)).readout[:, -1]).squeeze(-1) > 0.0).float() == t_ev).float().mean().item())
    return {
        "delta_beta_scale": bs, "constructive_by_length": c_accs, "constructive_parity_acc": _mean(list(c_accs.values())),
        "learned_probe_seq_len": int(slen), "learned_probe_steps": int(steps),
        "learned_probe_train_acc": tr_a, "learned_probe_eval_acc": ev_a, "train_eval_bitstring_overlap": int(overlap),
    }


def _run_model_delta_parity_probe(dm: GatedDeltaMemory, *, device: torch.device, seed: int, smoke: bool) -> dict[str, Any]:
    """Fit a lightweight linear input/readout probe over a frozen clone of the model's ``delta_memory``."""
    slen, n_tr, steps = (6, 24, 25) if smoke else (8, 48, 60)
    b_tr, b_ev, overlap = _sample_disjoint_bitstrings(n_tr, n_tr, slen, seed=seed + 911)
    norm_type = "layernorm" if isinstance(dm.norm, nn.LayerNorm) else "rmsnorm"
    with _fork_rng_for(device):
        torch.manual_seed(seed + 912)
        frozen_dm = GatedDeltaMemory(
            dm.d_model, dm.n_heads, d_head=dm.d_head, eps=dm.eps, alpha_init_bias=dm.alpha_init_bias,
            beta_scale=dm.beta_scale, beta_init_bias=dm.beta_init_bias, norm_type=norm_type,
            norm_eps=float(getattr(dm.norm, "eps", 1e-6)), chunk_size=dm.chunk_size,
        )
        frozen_dm.load_state_dict({k: v.detach().cpu().float().clone() for k, v in dm.state_dict().items()}, strict=True)
        frozen_dm.to(device=device, dtype=torch.float32).eval().requires_grad_(False)
        emb = nn.Embedding(3, dm.d_model, device=device, dtype=torch.float32)
        head = nn.Linear(dm.d_model, 1, device=device, dtype=torch.float32)
        bos = torch.full((n_tr, 1), 2, dtype=torch.long, device=device)
        x_tr, x_ev = torch.cat([bos, b_tr.to(device)], dim=1), torch.cat([bos, b_ev.to(device)], dim=1)
        t_tr, t_ev = (b_tr.sum(dim=-1) % 2).float().to(device), (b_ev.sum(dim=-1) % 2).float().to(device)
        opt = torch.optim.Adam([*emb.parameters(), *head.parameters()], lr=0.05)
        for _ in range(steps):
            opt.zero_grad(set_to_none=True)
            loss = F.binary_cross_entropy_with_logits(head(frozen_dm(emb(x_tr)).readout[:, -1]).squeeze(-1), t_tr)
            loss.backward()
            opt.step()
            if float(loss.detach().item()) < 0.02:
                break
        with torch.no_grad():
            tr_a = float(((head(frozen_dm(emb(x_tr)).readout[:, -1]).squeeze(-1) > 0.0).float() == t_tr).float().mean().item())
            ev_a = float(((head(frozen_dm(emb(x_ev)).readout[:, -1]).squeeze(-1) > 0.0).float() == t_ev).float().mean().item())
    return {
        "model_delta_beta_scale": float(dm.beta_scale), "model_delta_probe_seq_len": int(slen),
        "model_delta_probe_steps": int(steps), "model_delta_probe_train_acc": tr_a,
        "model_delta_probe_eval_acc": ev_a, "train_eval_bitstring_overlap": int(overlap),
    }


def eval_state_tracking_and_parity(
    brain: BinBrain, ds: EvalDatasetBundle, *, seed: int, smoke: bool, parity_ref: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Evaluate Mini-World state tracking, Delta spectrum, and variant-honest parity probes."""
    assert brain.store is not None
    bs, st_b, d_norms, all_fin = float(brain.cfg.memory.delta_beta_scale), _AccBucket(), [], True
    coll = SurfaceBatchCollator(brain.store, brain.cfg, model=brain.model)
    with scoped_store_cache(brain.store), torch.inference_mode():
        for seq in ds.state_sequences:
            brain.reset(episode_id=seq.seq_id)
            if seq.turns:
                tb = coll._pad_surfaces([coll.analyze_text(txt, lg) for txt, lg in seq.turns], {})
                tb["num_turns"] = len(seq.turns)
                all_fin = _roll_surface_turns(brain, tb) and all_fin
            r = _score_query_dual(
                brain, seq.query_text, seq.lang, seq.lang, seq.expected_text, seq.expected_graph,
                tick=len(seq.turns), episode_id=seq.seq_id, expected_concepts=(seq.expected_answer_concept,),
            )
            dn = r["delta_norm"] if math.isfinite(r["delta_norm"]) else 0.0
            all_fin = all_fin and math.isfinite(r["delta_norm"])
            d_norms.append(dn)
            st_b.add(r["frc_g"], r["frc_i"], r["frc_t"], r["def_abstain"], r["steps_run"], r["concept_hit"], r["slot_hit"], r["slot_tot"])

        dm = brain.model.delta_memory
        if dm is not None:
            n_probe = max(8, int(dm.n_heads))
            with _fork_rng_for(brain.device):
                torch.manual_seed(seed + 902)
                px = torch.randn((n_probe, dm.d_model), device=brain.device)
                pk = torch.randn((n_probe, dm.n_heads, dm.d_head), device=brain.device)
            so = dm.step(px)
            mt = transition_matrix(pk.float(), so.alpha.float(), so.beta.float())
            eigs, svs = torch.linalg.eigvalsh(mt), torch.linalg.svdvals(mt)
            # Exact unit-RMS Cauchy-Schwarz maximizer for w_beta(norm(x))_h (scale-invariant RMSNorm).
            wb = dm.w_beta.weight.detach().float()
            gamma = getattr(dm.norm, "weight", None)
            eff_wb = wb * gamma.detach().float().unsqueeze(0) if isinstance(gamma, torch.Tensor) else wb
            if isinstance(dm.norm, nn.LayerNorm):
                eff_wb = eff_wb - eff_wb.mean(dim=-1, keepdim=True)
            ex_dir = F.normalize(eff_wb, dim=-1, eps=1e-12) * math.sqrt(float(dm.d_model))
            so_ex = dm.step(ex_dir.to(device=brain.device, dtype=px.dtype))
            mt_ex = transition_matrix(pk[: ex_dir.shape[0]].float(), so_ex.alpha.float(), so_ex.beta.float())
            eigs_ex, svs_ex = torch.linalg.eigvalsh(mt_ex), torch.linalg.svdvals(mt_ex)
            spec: dict[str, Any] = {"applicable": True, "beta_min": float(so.beta.min().item()), "beta_max": float(so.beta.max().item()), "min_eigenvalue": float(eigs.min().item()), "max_singular_value": float(svs.max().item()), "has_negative_eigenvalue": bool((eigs < 0.0).any().item()), "excited_beta_max": float(so_ex.beta.max().item()), "excited_min_eigenvalue": float(eigs_ex.min().item()), "excited_has_negative_eigenvalue": bool((eigs_ex < 0.0).any().item()), "contractive": bool((svs < 1.0).all().item() and (svs_ex < 1.0).all().item())}
        else:
            spec = {"applicable": False, "beta_min": 0.0, "beta_max": 0.0, "min_eigenvalue": 0.0, "max_singular_value": 0.0, "has_negative_eigenvalue": False, "excited_beta_max": 0.0, "excited_min_eigenvalue": 0.0, "excited_has_negative_eigenvalue": False, "contractive": True}

    if brain.model.use_delta_state and brain.model.delta_memory is not None:
        ref = dict(parity_ref) if parity_ref is not None else compute_constructive_parity_reference(bs, seed=seed, smoke=smoke)
        own = _run_model_delta_parity_probe(brain.model.delta_memory, device=brain.device, seed=seed, smoke=smoke)
        parity: dict[str, Any] = {"applicable": True, "constructive_reference_shared": parity_ref is not None, "constructive_by_length": dict(ref["constructive_by_length"]), "constructive_parity_acc": float(ref["constructive_parity_acc"]), "learned_probe_seq_len": int(ref["learned_probe_seq_len"]), "learned_probe_steps": int(ref["learned_probe_steps"]), "learned_probe_train_acc": float(ref["learned_probe_train_acc"]), "learned_probe_eval_acc": float(ref["learned_probe_eval_acc"]), **own, "ref_train_eval_bitstring_overlap": int(ref["train_eval_bitstring_overlap"])}
    else:
        parity = {"applicable": False, "reason": "variant disables GatedDeltaMemory (use_delta_state=False)", "constructive_reference_shared": False, "constructive_by_length": None, "constructive_parity_acc": None, "learned_probe_seq_len": None, "learned_probe_steps": None, "learned_probe_train_acc": None, "learned_probe_eval_acc": None, "model_delta_beta_scale": None, "model_delta_probe_seq_len": None, "model_delta_probe_steps": None, "model_delta_probe_train_acc": None, "model_delta_probe_eval_acc": None, "train_eval_bitstring_overlap": 0}
    return {"delta_beta_scale": bs, "uses_delta_state": bool(brain.model.use_delta_state), "negative_eigenvalues_possible": bool(brain.model.use_delta_state and bs > 1.0), "world_state_tracking": {**st_b.to_dict(include_concept=True), "mean_delta_state_norm": _mean(d_norms), "delta_state_finite": bool(all_fin)}, "delta_spectral": spec, "parity": parity}


# --- Metric 5: Associative Recall (50-200 turns) ---


def eval_associative_recall(brain: BinBrain, ds: EvalDatasetBundle) -> dict[str, Any]:
    """Evaluate sequential 50-200 turn associative recall (long-distance anchors & overwrites)."""
    assert brain.store is not None
    overall, anc, ovw, by_tc = _AccBucket(), _AccBucket(), _AccBucket(), {}
    dists, f_norms, snap_b, all_fin = [], [], 0, True
    coll = SurfaceBatchCollator(brain.store, brain.cfg, model=brain.model)
    with scoped_store_cache(brain.store), torch.inference_mode():
        for ep in ds.recall_episodes:
            tcb = by_tc.setdefault(str(ep.num_turns), _AccBucket())
            brain.reset(episode_id=ep.episode_id)
            all_fin = _roll_surface_turns(brain, coll.collate_recall_episode(ep)["turns"]) and all_fin
            wm_snap = _snapshot_wm(brain.working_memory)
            f_norms.append(float(brain.working_memory.delta_state_norm()))
            snap_b = len(brain.working_memory.to_snapshot_bytes()) if brain.model.use_delta_state else 0
            for q in ep.queries:
                _restore_wm(brain.working_memory, wm_snap)
                r = _score_query_dual(
                    brain, q.text, q.lang, q.lang, q.expected_text, q.expected_graph,
                    tick=q.query_tick, episode_id=ep.episode_id, expected_concepts=(q.expected_answer_concept,),
                )
                vals = (r["frc_g"], r["frc_i"], r["frc_t"], r["def_abstain"], r["steps_run"], r["concept_hit"], r["slot_hit"], r["slot_tot"])
                overall.add(*vals)
                tcb.add(*vals)
                (ovw if q.is_overwritten else anc).add(*vals)
                dists.append(float(q.recall_distance))
    tcs = [int(ep.num_turns) for ep in ds.recall_episodes]
    return {
        "min_recall_turns_contract": int(MIN_RECALL_TURNS), "meets_min_turns_contract": bool(tcs and min(tcs) >= MIN_RECALL_TURNS),
        "turn_counts": tcs, "num_episodes": len(ds.recall_episodes), "num_queries": int(overall.n),
        "max_recall_distance": int(max(dists)) if dists else 0, "mean_recall_distance": _mean(dists),
        "overall": overall.to_dict(include_concept=True), "anchor": anc.to_dict(include_concept=True),
        "overwritten": ovw.to_dict(include_concept=True),
        "by_turn_count": {k: v.to_dict(include_concept=True) for k, v in sorted(by_tc.items(), key=lambda kv: int(kv[0]))},
        "final_delta_state_norm": _mean(f_norms), "delta_state_finite": bool(all_fin), "delta_snapshot_bytes": int(snap_b),
    }


# --- Metric 6: Calibration & Abstention (ECE, Brier, AURC, Split Conformal) ---


def _world_group_key(ex: CurriculumExample) -> tuple[Any, ...]:
    parts = ex.example_id.rsplit("_", 1)
    stem = parts[0] if (len(parts) == 2 and parts[1].lower() in ("en", "vi")) else ex.example_id
    return (ex.world_seed, stem, ex.is_unknown)


def _forward_curriculum_with_context(
    brain: BinBrain, examples: Sequence[CurriculumExample], *, fkw: Mapping[str, Any],
    source_base_db: pathlib.Path | None, source_user_db: pathlib.Path | None,
    model_config: ModelConfig | None, paths_config: PathsConfig | None, repo_root: pathlib.Path | None,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor, torch.Tensor, int, int]:
    """Evaluate curriculum examples syncing L3 worlds & rolling ``context_turns`` (``hop_chain=None``)."""
    assert brain.store is not None
    n = len(examples)
    stripped = [dataclasses.replace(e, hop_chain=None) for e in examples]
    intent_t = torch.tensor([int(e.target_graph.intent) for e in stripped], dtype=torch.long)
    is_unk = torch.tensor([bool(e.is_unknown) for e in stripped], dtype=torch.bool)
    plain_idx = [i for i, e in enumerate(stripped) if e.sync_world_to_store is None and not e.context_turns]
    ctx_idx = [i for i, e in enumerate(stripped) if e.sync_world_to_store is not None or bool(e.context_turns)]
    il_rows: list[torch.Tensor | None] = [None] * n
    pv_rows: list[torch.Tensor | None] = [None] * n
    lv_rows: list[torch.Tensor | None] = [None] * n
    has_pv, base_coll = False, SurfaceBatchCollator(brain.store, brain.cfg, model=brain.model)

    if plain_idx:
        pb = base_coll.collate_curriculum([stripped[i] for i in plain_idx], retrieve_facts=True, include_constructions=False)
        pil, ppv, plv = _batched_eval_forward(brain.model, pb, **fkw)
        has_pv = has_pv or (ppv is not None)
        for k, idx in enumerate(plain_idx):
            il_rows[idx] = pil[k]
            if ppv is not None and plv is not None:
                pv_rows[idx], lv_rows[idx] = ppv[k], plv[k]

    l3_synced = ctx_rolled = 0
    if ctx_idx:
        dev, compute_dt, use_ac = brain.device, fkw["compute_dtype"], bool(fkw["use_autocast"])
        can_clone = all(x is not None for x in (source_base_db, model_config, paths_config, repo_root))

        def _eval_one(ex: CurriculumExample, coll: SurfaceBatchCollator) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
            nonlocal ctx_rolled
            ml = lm = d_state = None
            if ex.context_turns:
                ctx_rolled += 1
                lwm = WorkingMemoryBuffer.from_config(brain.cfg)
                cb = coll._pad_surfaces([coll.analyze_text(ct.text, ct.lang) for ct in ex.context_turns], {})
                cb["num_turns"] = len(ex.context_turns)
                _roll_surface_turns(brain, cb, wm=lwm)
                ml, lm, d_state = *lwm.get_local_window(device=dev), lwm.delta_state
            sub = move_batch_to_device(coll.collate_curriculum([ex], retrieve_facts=True, include_constructions=False), dev)
            ac = torch.amp.autocast(dev.type, dtype=compute_dt) if use_ac else contextlib.nullcontext()
            with torch.inference_mode(), ac:
                me, em = encode_batch_facts(brain.model, sub, device=dev)
                out = brain.model(sub["surf_bytes"], sub["surf_mask"], sub["cand_closed_ids"], sub["cand_concept_vecs"], cand_mask=sub.get("cand_mask"), m_local=ml, local_mask=lm, m_ext=me, ext_mask=em, delta_state=d_state, enable_delta_update=True)
            p1 = out.p_ver[0].detach().float().cpu() if out.p_ver is not None else None
            lv_t = getattr(out, "logits_ver", None)
            if lv_t is None:
                lv_t = getattr(out, "verifier_logits", None)
            l1 = (lv_t[0].detach().float().cpu() if lv_t is not None else (probs_to_logits(p1) if p1 is not None else None))
            return out.intent_logits[0].detach().float().cpu(), p1, l1

        was_tr = brain.model.training
        brain.model.eval()
        try:
            groups: dict[tuple[Any, ...], list[int]] = {}
            no_sync_idx: list[int] = []
            for idx in ctx_idx:
                ex = stripped[idx]
                if ex.sync_world_to_store is not None and can_clone:
                    groups.setdefault(_world_group_key(ex), []).append(idx)
                else:
                    no_sync_idx.append(idx)
            for idx in no_sync_idx:
                il1, pv1, lv1 = _eval_one(stripped[idx], base_coll)
                il_rows[idx] = il1
                if pv1 is not None and lv1 is not None:
                    has_pv, pv_rows[idx], lv_rows[idx] = True, pv1, lv1
            if groups:
                assert source_base_db is not None and model_config is not None and paths_config is not None and repo_root is not None
                tmp_root = pathlib.Path(paths_config.cache["tmp"])
                tmp_root.mkdir(parents=True, exist_ok=True)
                with tempfile.TemporaryDirectory(prefix="bin_eval_cal_l3_", dir=tmp_root) as td:
                    tdir = pathlib.Path(td)
                    for g_i, idxs in enumerate(groups.values()):
                        sb, su = tdir / f"w_{g_i}_base.db", tdir / f"w_{g_i}_user.db"
                        shutil.copy2(source_base_db, sb)
                        if source_user_db is not None and source_user_db.is_file():
                            shutil.copy2(source_user_db, su)
                        with open_memory_store(base_db_path=sb, user_db_path=su, model_config=model_config, paths_config=paths_config, preset_name=brain.cfg.preset_name, auto_seed=False, repo_root=repo_root) as es:
                            sync_fn = stripped[idxs[0]].sync_world_to_store
                            assert sync_fn is not None
                            sync_fn(es)
                            l3_synced += len(idxs)
                            ecoll = SurfaceBatchCollator(es, brain.cfg, model=brain.model)
                            with scoped_store_cache(es):
                                for idx in idxs:
                                    il1, pv1, lv1 = _eval_one(stripped[idx], ecoll)
                                    il_rows[idx] = il1
                                    if pv1 is not None and lv1 is not None:
                                        has_pv, pv_rows[idx], lv_rows[idx] = True, pv1, lv1
        finally:
            brain.model.train(was_tr)
    return (
        torch.stack([r for r in il_rows if r is not None], dim=0),
        torch.stack([r for r in pv_rows if r is not None], dim=0) if has_pv else None,
        torch.stack([r for r in lv_rows if r is not None], dim=0) if has_pv else None,
        intent_t, is_unk, l3_synced, ctx_rolled,
    )


def _decide_verifier_actions(pk: torch.Tensor, pc: torch.Tensor, pg: torch.Tensor, *, thresholds: Any, q_hat: float) -> list[str]:
    """Map ``(p_known, p_consistent, p_grounded)`` via ``VerifierHead.decide_action``."""
    return [VerifierHead.decide_action((float(pk[i].item()), float(pc[i].item()), float(pg[i].item())), thresholds, conformal_q_hat=float(q_hat)).action for i in range(int(pk.shape[0]))]


def eval_calibration_and_abstention(
    brain: BinBrain, ds: EvalDatasetBundle, *, checkpoint_q_hat: float | None = None,
    checkpoint_intent_q_hat: float | None = None,
    checkpoint_verifier_temperature: Sequence[float] | None = None,
    source_base_db: pathlib.Path | None = None, source_user_db: pathlib.Path | None = None,
    model_config: ModelConfig | None = None, paths_config: PathsConfig | None = None,
    repo_root: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Compute raw & temperature-scaled ECE, Brier, AURC, Split Conformal coverage & ``q_hat``."""
    assert brain.store is not None
    alpha, thresholds = float(brain.cfg.training.conformal_alpha), brain.cfg.reasoning.verifier_thresholds
    ckpt_vt = normalize_verifier_temperature(checkpoint_verifier_temperature)
    coll = SurfaceBatchCollator(brain.store, brain.cfg, model=brain.model)
    fkw: dict[str, Any] = {"device": brain.device, "use_autocast": brain.use_autocast, "compute_dtype": getattr(torch, brain.cfg.compute_dtype), "chunk_size": max(1, int(brain.cfg.hardware.eval_batch_size))}
    ctx_kw = dict(fkw=fkw, source_base_db=source_base_db, source_user_db=source_user_db, model_config=model_config, paths_config=paths_config, repo_root=repo_root)
    il_cal, pv_cal, lv_cal, it_c, is_unk_c, sync_c, roll_c = _forward_curriculum_with_context(brain, ds.cal_examples, **ctx_kw)
    il_ev, pv_ev, lv_ev, it_e, is_unk, sync_e, roll_e = _forward_curriculum_with_context(brain, ds.cal_eval_examples, **ctx_kw)
    bv_cal = coll.collate_verifier(ds.verifier_cal, include_constructions=False)
    bv_ev = coll.collate_verifier(ds.verifier_eval, include_constructions=False)
    (vil_cal, vpv_cal, vlv_cal) = _batched_eval_forward(brain.model, bv_cal, **fkw)
    (vil_ev, vpv_ev, vlv_ev) = _batched_eval_forward(brain.model, bv_ev, **fkw)

    # Disjoint stratified 40%/60% split of verifier_cal: temp-fit fold vs conformal-cal fold (0 leakage).
    fit_idx, cal_idx = _stratified_two_fold_indices(list(bv_cal["categories"]), frac_first=0.4)
    fold_overlap = len(set(fit_idx) & set(cal_idx))
    fit_t, cal_t = torch.tensor(fit_idx, dtype=torch.long), torch.tensor(cal_idx, dtype=torch.long)
    yk_c_all, yk_e = bv_cal["y_known"].float(), bv_ev["y_known"].float()
    yc_e, yg_e = bv_ev["y_consistent"].float(), bv_ev["y_grounded"].float()
    yk_cal = yk_c_all[cal_t]

    has_ver = vpv_cal is not None and vpv_ev is not None and vlv_cal is not None and vlv_ev is not None
    if has_ver:
        assert vpv_cal is not None and vpv_ev is not None and vlv_cal is not None and vlv_ev is not None
        y3_c = torch.stack([yk_c_all, bv_cal["y_consistent"].float(), bv_cal["y_grounded"].float()], dim=-1)
        fresh_temps = fit_temperature_scaler(vlv_cal[fit_t], y3_c[fit_t], from_logits=True) if len(fit_idx) >= 2 else (1.0, 1.0, 1.0)
        p_cal_s = apply_temperature_scaling(vlv_cal[cal_t], fresh_temps, from_logits=True)
        p_ev_s = apply_temperature_scaling(vlv_ev, fresh_temps, from_logits=True)
        raw_pk_c, raw_pk_e, raw_pc_e, raw_pg_e = vpv_cal[cal_t, 0], vpv_ev[:, 0], vpv_ev[:, 1], vpv_ev[:, 2]
        pk_c, pk_e, pc_e, pg_e, psrc = p_cal_s[:, 0], p_ev_s[:, 0], p_ev_s[:, 1], p_ev_s[:, 2], "verifier_head"
    else:
        fresh_temps, psrc = (1.0, 1.0, 1.0), "intent_softmax_fallback"
        raw_pk_c = pk_c = F.softmax(vil_cal[cal_t], dim=-1).max(dim=-1).values
        raw_pk_e = raw_pc_e = raw_pg_e = pk_e = pc_e = pg_e = F.softmax(vil_ev, dim=-1).max(dim=-1).values

    # Raw (unscaled) vs fresh temperature-scaled Split Conformal & calibration metrics.
    rqh_r = float(calibrate_threshold(nonconformity_scores(raw_pk_c, yk_cal), alpha=alpha))
    raw_q_hat = rqh_r if math.isfinite(rqh_r) else 1.0
    raw_cov = compute_conformal_coverage(torch.stack([1.0 - raw_pk_e, raw_pk_e], dim=-1), yk_e.to(torch.long), raw_q_hat)
    rpred_k = (raw_pk_e >= 0.5).float()
    raw_ece, raw_brier = compute_ece(raw_pk_e, yk_e), compute_brier(raw_pk_e, yk_e)
    raw_aurc = compute_aurc(torch.where(rpred_k > 0.5, raw_pk_e, 1.0 - raw_pk_e), (rpred_k == yk_e).float())

    qh_raw = float(calibrate_threshold(nonconformity_scores(pk_c, yk_cal), alpha=alpha))
    q_hat = qh_raw if math.isfinite(qh_raw) else 1.0
    p2_e = torch.stack([1.0 - pk_e, pk_e], dim=-1)
    cov = compute_conformal_coverage(p2_e, yk_e.to(torch.long), q_hat)
    ver_actions = _decide_verifier_actions(pk_e, pc_e, pg_e, thresholds=thresholds, q_hat=q_hat)
    n_ev = len(ver_actions)
    v_abs_rate = _rate(sum(a == "abstain" for a in ver_actions), n_ev)
    v_ans_rate = _rate(sum(a == "answer" for a in ver_actions), n_ev)
    v_clr_rate = _rate(sum(a == "clarify" for a in ver_actions), n_ev)
    pred_k = (pk_e >= 0.5).float()
    corr_k, ece, brier = (pred_k == yk_e).float(), compute_ece(pk_e, yk_e), compute_brier(pk_e, yk_e)
    aurc = compute_aurc(torch.where(pred_k > 0.5, pk_e, 1.0 - pk_e), corr_k)
    cov_se = math.sqrt(max(0.0, (1.0 - alpha) * alpha / float(max(1, n_ev))))

    per_cat, cats = {}, list(bv_ev["categories"])
    for cat in VERIFIER_CATEGORIES:
        idxs = [i for i, c in enumerate(cats) if c == cat]
        if not idxs:
            per_cat[cat] = {**dict.fromkeys(("mean_p_known", "mean_p_consistent", "mean_p_grounded", "known_acc", "consistent_acc", "grounded_acc", "abstain_rate", "answer_rate", "clarify_rate"), 0.0), "count": 0}
            continue
        ti, decs = torch.tensor(idxs, dtype=torch.long), [ver_actions[i] for i in idxs]
        per_cat[cat] = {"count": len(idxs), "mean_p_known": float(pk_e[ti].mean().item()), "mean_p_consistent": float(pc_e[ti].mean().item()), "mean_p_grounded": float(pg_e[ti].mean().item()), "known_acc": float(((pk_e[ti] >= 0.5).float() == yk_e[ti]).float().mean().item()), "consistent_acc": float(((pc_e[ti] >= 0.5).float() == yc_e[ti]).float().mean().item()), "grounded_acc": float(((pg_e[ti] >= 0.5).float() == yg_e[ti]).float().mean().item()), "abstain_rate": _rate(sum(d == "abstain" for d in decs), len(idxs)), "answer_rate": _rate(sum(d == "answer" for d in decs), len(idxs)), "clarify_rate": _rate(sum(d == "clarify" for d in decs), len(idxs))}

    # Curriculum split conformal (multiclass intent + disjoint temperature-scaled binary verifier abstention).
    ip_c, ip_e = F.softmax(il_cal, dim=-1), F.softmax(il_ev, dim=-1)
    iq_raw = float(calibrate_threshold(nonconformity_scores(ip_c, it_c), alpha=alpha))
    iq = iq_raw if math.isfinite(iq_raw) else 1.0
    icov, (iconf, ipred) = compute_conformal_coverage(ip_e, it_e, iq), ip_e.max(dim=-1)
    curr_ver_q: float | None = None
    curr_ver_temp: float | None = None
    c_fit_n, c_cal_n = 0, len(ds.cal_examples)
    if pv_cal is not None and pv_ev is not None and lv_cal is not None and lv_ev is not None:
        cf_i, cc_i = _stratified_two_fold_indices([int(x) for x in is_unk_c.tolist()], frac_first=0.4)
        c_fit_n, c_cal_n = len(cf_i), len(cc_i)
        cft, cct = torch.tensor(cf_i, dtype=torch.long), torch.tensor(cc_i, dtype=torch.long)
        yk_curr = (~is_unk_c).float()
        curr_ver_temp = float(fit_temperature_scaler(lv_cal[cft, 0], yk_curr[cft], from_logits=True)[0]) if len(cf_i) >= 2 else 1.0
        cp_cal = apply_temperature_scaling(lv_cal[cct, 0], curr_ver_temp, from_logits=True)
        cp_ev_k = apply_temperature_scaling(lv_ev[:, 0], curr_ver_temp, from_logits=True)
        cvq_raw = float(calibrate_threshold(nonconformity_scores(cp_cal, yk_curr[cct]), alpha=alpha))
        curr_ver_q = cvq_raw if math.isfinite(cvq_raw) else 1.0
        curr_actions = _decide_verifier_actions(cp_ev_k, pv_ev[:, 1], pv_ev[:, 2], thresholds=thresholds, q_hat=curr_ver_q)
        curr_src = "verifier_conformal_q_hat"
    else:
        curr_actions, curr_src = list(conformal_predict_set(ip_e, iq).decisions), "intent_conformal_q_hat"

    p_abs = torch.tensor([a == "abstain" for a in curr_actions], dtype=torch.bool)
    p_ans = torch.tensor([a == "answer" for a in curr_actions], dtype=torch.bool)
    unk_n, kno_n = int(is_unk.sum().item()), int((~is_unk).sum().item())

    # Checkpoint conformal evaluated strictly on checkpoint temperature-scaled probabilities (raw if None).
    if ckpt_vt is not None and has_ver and vlv_ev is not None:
        ck_s = apply_temperature_scaling(vlv_ev, ckpt_vt, from_logits=True)
        ck_pk, ck_pc, ck_pg, ck_ta = ck_s[:, 0], ck_s[:, 1], ck_s[:, 2], True
    else:
        ck_pk, ck_pc, ck_pg, ck_ta = raw_pk_e, raw_pc_e, raw_pg_e, False
    ck_vt_list = None if ckpt_vt is None else [float(t) for t in ckpt_vt]
    if checkpoint_q_hat is not None and is_finite_float(checkpoint_q_hat):
        cqf = float(checkpoint_q_hat)
        cq_acts = _decide_verifier_actions(ck_pk, ck_pc, ck_pg, thresholds=thresholds, q_hat=cqf)
        cq_out: dict[str, Any] = {
            "present": True, "target_distribution": "binary_verifier_p_known", "q_hat": cqf,
            "verifier_temperature": ck_vt_list, "temperature_applied": bool(ck_ta),
            "ece": float(compute_ece(ck_pk, yk_e)), "brier": float(compute_brier(ck_pk, yk_e)),
            "raw_ece": float(raw_ece), "raw_brier": float(raw_brier),
            "coverage": compute_conformal_coverage(torch.stack([1.0 - ck_pk, ck_pk], dim=-1), yk_e.to(torch.long), cqf),
            "decision_rates": {"abstain_rate": _rate(sum(a == "abstain" for a in cq_acts), len(cq_acts)), "answer_rate": _rate(sum(a == "answer" for a in cq_acts), len(cq_acts)), "clarify_rate": _rate(sum(a == "clarify" for a in cq_acts), len(cq_acts))},
        }
    else:
        cq_out = {"present": False, "target_distribution": "binary_verifier_p_known", "q_hat": None, "verifier_temperature": ck_vt_list, "temperature_applied": bool(ck_ta), "coverage": None, "decision_rates": None}

    ciq_out: dict[str, Any] = (
        {"present": True, "target_distribution": "multiclass_intent_softmax", "q_hat": float(checkpoint_intent_q_hat), "coverage": compute_conformal_coverage(ip_e, it_e, float(checkpoint_intent_q_hat))}
        if (checkpoint_intent_q_hat is not None and is_finite_float(checkpoint_intent_q_hat))
        else {"present": False, "target_distribution": "multiclass_intent_softmax", "q_hat": None, "coverage": None}
    )
    return {
        "has_verifier_head": bool(has_ver), "prob_source": psrc, "decision_policy": "VerifierHead.decide_action",
        "conformal_alpha": alpha, "coverage_target": float(1.0 - alpha),
        "calibration_n": len(ds.verifier_cal), "temp_fit_n": len(fit_idx), "conformal_cal_n": len(cal_idx),
        "temp_fit_vs_conformal_cal_overlap": int(fold_overlap), "eval_n": len(ds.verifier_eval),
        "temperatures": [float(t) for t in fresh_temps], "temperature_scaled": bool(has_ver),
        "raw_ece": float(raw_ece), "raw_brier": float(raw_brier), "raw_aurc": float(raw_aurc),
        "raw_q_hat": float(raw_q_hat), "raw_coverage": float(raw_cov["coverage"]),
        "ece": float(ece), "brier": float(brier), "aurc": float(aurc), "q_hat": float(q_hat),
        "coverage": float(cov["coverage"]), "coverage_se": float(cov_se), "avg_set_size": float(cov["avg_set_size"]),
        "abstain_rate": float(v_abs_rate), "answer_rate": float(v_ans_rate), "singleton_rate": float(v_ans_rate), "clarify_rate": float(v_clr_rate),
        "raw_conformal_set_rates": {k: float(cov[k]) for k in ("abstain_rate", "singleton_rate", "clarify_rate")},
        "ece_pass": bool(ece <= 0.08), "brier_pass": bool(brier <= 0.12),
        "coverage_pass": bool(cov["coverage"] >= (1.0 - alpha) - 1e-12), "coverage_within_1se": bool(cov["coverage"] >= (1.0 - alpha) - cov_se - 1e-12),
        "verifier_heads": {
            "known": {"temperature": float(fresh_temps[0]), "raw_ece": float(raw_ece), "raw_brier": float(raw_brier), "ece": float(ece), "brier": float(brier), "acc": float(corr_k.mean().item())},
            "consistent": {"temperature": float(fresh_temps[1]), "raw_ece": float(compute_ece(raw_pc_e, yc_e)), "raw_brier": float(compute_brier(raw_pc_e, yc_e)), "ece": float(compute_ece(pc_e, yc_e)), "brier": float(compute_brier(pc_e, yc_e)), "acc": float(((pc_e >= 0.5).float() == yc_e).float().mean().item())},
            "grounded": {"temperature": float(fresh_temps[2]), "raw_ece": float(compute_ece(raw_pg_e, yg_e)), "raw_brier": float(compute_brier(raw_pg_e, yg_e)), "ece": float(compute_ece(pg_e, yg_e)), "brier": float(compute_brier(pg_e, yg_e)), "acc": float(((pg_e >= 0.5).float() == yg_e).float().mean().item())},
        },
        "verifier_by_category": per_cat,
        "curriculum_split_conformal": {"cal_n": len(ds.cal_examples), "temp_fit_n": int(c_fit_n), "conformal_cal_n": int(c_cal_n), "eval_n": len(ds.cal_eval_examples), "l3_synced_cal": int(sync_c), "l3_synced_eval": int(sync_e), "context_rolled_cal": int(roll_c), "context_rolled_eval": int(roll_e), "unknown_count": unk_n, "known_count": kno_n, "q_hat": float(iq), "verifier_q_hat": curr_ver_q, "verifier_temperature_known": curr_ver_temp, "abstain_decision_source": curr_src, **{k: float(v) for k, v in icov.items()}, "ece": float(compute_ece(ip_e, it_e)), "brier": float(compute_brier(ip_e, it_e)), "aurc": float(compute_aurc(iconf, (ipred == it_e).float())), "unknown_abstain_rate": float(p_abs[is_unk].float().mean().item()) if unk_n > 0 else 0.0, "unknown_reject_rate": float((~p_ans[is_unk]).float().mean().item()) if unk_n > 0 else 0.0, "known_answer_rate": float(p_ans[~is_unk].float().mean().item()) if kno_n > 0 else 0.0, "abstention_accuracy": float((p_abs == is_unk).float().mean().item()) if is_unk.numel() > 0 else 0.0},
        "checkpoint_conformal": cq_out, "checkpoint_intent_conformal": ciq_out,
    }


# --- Metric 7a: Rule-Abuse Litmus (fresh random untrained model <= 0.15) ---


def _litmus_rates(rows: Sequence[tuple[CurriculumExample, dict[str, Any]]], mode: str) -> dict[str, float]:
    p, n = ("def" if mode == "default" else "frc"), len(rows)
    en, vi = [(e, r) for e, r in rows if e.input_lang == Lang.EN], [(e, r) for e, r in rows if e.input_lang == Lang.VI]
    return {
        "count": float(n), "graph": _rate(sum(r[f"{p}_g"] for _, r in rows), n),
        "in_graph": _rate(sum(r[f"{p}_ig"] for _, r in rows), n), "text": _rate(sum(r[f"{p}_t"] for _, r in rows), n),
        "en_graph": _rate(sum(r[f"{p}_g"] for _, r in en), len(en)), "en_text": _rate(sum(r[f"{p}_t"] for _, r in en), len(en)),
        "vi_graph": _rate(sum(r[f"{p}_g"] for _, r in vi), len(vi)), "vi_text": _rate(sum(r[f"{p}_t"] for _, r in vi), len(vi)),
        "abstain": _rate(sum(r[f"{p}_abstain"] for _, r in rows), n),
    }


def eval_rule_abuse_litmus(eff: EffectiveConfig, store: MemoryStore, ds: EvalDatasetBundle, *, device: torch.device, seed: int) -> dict[str, Any]:
    """Run exact ``test_rule_abuse_litmus.py`` check on a fresh UNTRAINED random model."""
    with _fork_rng_for(device):
        torch.manual_seed(seed + 1337)
        untrained = build_variant_brain(eff, store=store, device=device, match_param_budget=True, strict_budget=False, beta_scale_override=eff.memory.delta_beta_scale, force_no_abstain=False)
    untrained.model.eval()
    with scoped_store_cache(store), torch.inference_mode():
        l1_r = [(ex, _eval_curriculum_item(untrained, ex)) for ex in ds.litmus_l1]
        l2_r = [(ex, _eval_curriculum_item(untrained, ex)) for ex in ds.litmus_l2]
    all_r, modes, max_acc = l1_r + l2_r, {}, 0.0
    checked = ("graph", "in_graph", "text", "en_graph", "en_text", "vi_graph", "vi_text")
    for mode in ("default", "forced"):
        m1, m2, ma = _litmus_rates(l1_r, mode), _litmus_rates(l2_r, mode), _litmus_rates(all_r, mode)
        modes[mode] = {"L1": m1, "L2": m2, "combined": ma}
        max_acc = max(max_acc, *(float(b[k]) for b in (m1, m2, ma) for k in checked))
    fz = modes["forced"]["combined"]["abstain"] == 0.0
    return {
        "threshold": float(LITMUS_MAX_ACC), "untrained_seed": int(seed + 1337), "max_acc": float(max_acc),
        "combined_default_graph_acc": float(modes["default"]["combined"]["graph"]),
        "combined_forced_graph_acc": float(modes["forced"]["combined"]["graph"]),
        "combined_default_text_acc": float(modes["default"]["combined"]["text"]),
        "combined_forced_text_acc": float(modes["forced"]["combined"]["text"]),
        "forced_zero_abstain": bool(fz), "passed": bool(max_acc <= LITMUS_MAX_ACC and fz), "modes": modes,
    }


# --- Metric 7b: Wake-Sleep Regression & Plasticity (honoring ablations) ---


def _eval_batch_score(model: BinCoreModel, batch: Mapping[str, Any], *, device: torch.device, cfg: EffectiveConfig) -> tuple[float, float]:
    sub = move_batch_to_device(batch, device)
    me, em = encode_batch_facts(model, sub, device=device)
    out = model(sub["surf_bytes"], sub["surf_mask"], sub["cand_closed_ids"], sub["cand_concept_vecs"], cand_mask=sub.get("cand_mask"), m_ext=me, ext_mask=em, dec_input_ids=sub["dec_input_ids"], grammar_phases=sub["grammar_phases"], enable_delta_update=True)
    rl = reason_loss(intent_logits=out.intent_logits, intent_targets=sub["intent_targets"], node_kind_logits=out.node_kind_logits, node_kind_targets=sub["node_kind_targets"], edge_logits=out.edge_logits, edge_targets=sub["edge_targets"], node_mask=sub["node_mask"], cfg=cfg)
    return float((out.intent_logits.detach().float().argmax(dim=-1) == sub["intent_targets"]).float().mean().item()), float(rl.loss.detach().float().item())


def _build_rlvr_group_rollouts(
    intent_logits: torch.Tensor, old_intent_logp: torch.Tensor, probs_combined: torch.Tensor | None,
    gold_intent: torch.Tensor, *, eff: EffectiveConfig, rlvr_algo: str, step_seed: int,
) -> Any:
    """Build non-degenerate ``G=4`` multi-length candidate rollouts so ``dr_grpo`` != ``grpo``."""
    dev, (bsz, n_cls), grp, max_t = intent_logits.device, (int(intent_logits.shape[0]), int(intent_logits.shape[1])), 4, 4
    lpa, old_lpa = F.log_softmax(intent_logits.float(), dim=-1), old_intent_logp.to(device=dev, dtype=torch.float32)
    with _fork_rng_for(dev), torch.no_grad():
        torch.manual_seed(step_seed)
        sampled = torch.multinomial(F.softmax(intent_logits.detach().float(), dim=-1), num_samples=grp - 1, replacement=True)
        alt_ids = torch.stack([gold_intent, sampled[:, 0], (gold_intent + 1) % n_cls, (gold_intent + 2) % n_cls], dim=-1)
    tok_lp = torch.zeros((bsz, grp, max_t), device=dev, dtype=torch.float32)
    old_tok_lp = torch.zeros((bsz, grp, max_t), device=dev, dtype=torch.float32)
    tok_lp[:, :, 0], old_tok_lp[:, :, 0] = lpa.gather(-1, alt_ids), old_lpa.gather(-1, alt_ids)
    if probs_combined is not None and probs_combined.ndim == 3 and probs_combined.shape[1] >= 1 and probs_combined.shape[2] >= 2:
        pc_lp, v_tot = torch.log(probs_combined.float().clamp_min(1e-8)), int(probs_combined.shape[2])
        for t in range(1, max_t):
            t_idx = min(t - 1, int(pc_lp.shape[1]) - 1)
            tok_lp[:, :, t] = pc_lp[:, t_idx, :].gather(-1, (alt_ids + t) % v_tot)
            old_tok_lp[:, :, t] = tok_lp[:, :, t].detach()
    else:
        for t in range(1, max_t):
            pick = (alt_ids + t) % n_cls
            tok_lp[:, :, t], old_tok_lp[:, :, t] = lpa.gather(-1, pick), old_lpa.gather(-1, pick)
    rmask = (torch.arange(max_t, device=dev).view(1, 1, max_t) < torch.tensor([1, 2, 3, 4], device=dev).view(1, grp, 1)).expand(bsz, grp, max_t)
    rc = eff.rewards
    base_rew = torch.where(alt_ids == gold_intent.unsqueeze(-1), torch.full((bsz, grp), float(rc.correct_answer), device=dev), torch.full((bsz, grp), float(rc.wrong_or_contradiction), device=dev))
    extra_hops = torch.tensor([0.0, 1.0, 2.0, 1.0], device=dev).view(1, grp).expand(bsz, grp)
    return rlvr_loss(tok_lp, old_tok_lp, base_rew, response_mask=rmask, extra_retrieval_hops=extra_hops, algorithm=rlvr_algo, cfg=eff)


def eval_wake_sleep_continual(
    model: BinCoreModel, eff: EffectiveConfig, model_config: ModelConfig, paths_config: PathsConfig,
    ds: EvalDatasetBundle, *, device: torch.device, seed: int, smoke: bool, repo_root: pathlib.Path,
    source_base_db: pathlib.Path | None = None, source_user_db: pathlib.Path | None = None,
) -> dict[str, Any]:
    """Run an isolated mini ``SleepTrainer`` cycle checking retention (<=2% drop) & plasticity."""
    dc, ema_on, der_on = eff.memory.der_pp, bool(eff.training.ema.enabled), is_der_pp_enabled(eff)
    rlvr_algo, halt_mode, n_steps = str(eff.training.rlvr_algorithm), str(eff.reasoning.halting.mode), (2 if smoke else 8)
    use_mup = bool(getattr(model, "use_mup", False))
    raw_db = getattr(model, "d_base", 128)
    d_base = int(raw_db) if (isinstance(raw_db, int) and not isinstance(raw_db, bool) and raw_db >= 1) else 128
    clone = build_variant_model(eff, match_param_budget=True, strict_budget=False, beta_scale_override=eff.memory.delta_beta_scale, use_mup=use_mup, d_base=d_base)
    clone.load_state_dict({k: v.detach().cpu().clone() for k, v in model.state_dict().items()}, strict=True)
    init_ema_num_updates = getattr(model, "_ckpt_ema_num_updates", None)
    if init_ema_num_updates is not None:
        clone._ckpt_ema_num_updates = int(init_ema_num_updates)  # type: ignore[attr-defined]
    ws_der_steps = min(4, int(eff.hardware.r_max_train))
    apply_mup_logit_scale(clone, use_mup=use_mup, d_base=d_base, d_model=eff.preset.d_model)
    clone.to(device=device, dtype=torch.float32)

    with open_cloned_store(
        base_snap=source_base_db, user_snap=source_user_db, model_config=model_config, paths_config=paths_config,
        preset_name=eff.preset_name, repo_root=repo_root, prefix="bin_eval_ws_",
    ) as ws:
        coll = SurfaceBatchCollator(ws, eff, model=clone)
        old_b = coll.collate_curriculum(ds.ws_old_examples, retrieve_facts=False, include_constructions=False)
        new_b = coll.collate_curriculum(ds.ws_new_examples, retrieve_facts=False, include_constructions=False)
        old_map, new_map = {e.example_id: e for e in ds.ws_old_examples}, {e.example_id: e for e in ds.ws_new_examples}
        replay = PrioritizedReplayManager(ws, eff)
        clone.eval()
        with torch.no_grad():
            osub, nsub0 = move_batch_to_device(old_b, device), move_batch_to_device(new_b, device)
            t_all = clone(osub["surf_bytes"], osub["surf_mask"], osub["cand_closed_ids"], osub["cand_concept_vecs"], cand_mask=osub.get("cand_mask"), fixed_steps=ws_der_steps, enable_halting=False, enable_delta_update=True).intent_logits.detach().float().cpu()
            ref_lp_all = F.log_softmax(clone(nsub0["surf_bytes"], nsub0["surf_mask"], nsub0["cand_closed_ids"], nsub0["cand_concept_vecs"], cand_mask=nsub0.get("cand_mask"), enable_delta_update=True).intent_logits.detach().float(), dim=-1).cpu()
            ref_new_map = {ex.example_id: ref_lp_all[i] for i, ex in enumerate(ds.ws_new_examples)}
        for i, ex in enumerate(ds.ws_old_examples):
            replay.record_wake_item({"example_id": ex.example_id, "kind": "old"}, bucket="review", level=int(ex.level), teacher_logits={"intent": t_all[i]})
        for ex in ds.ws_new_examples:
            replay.record_wake_item({"example_id": ex.example_id, "kind": "new"}, bucket="new", level=int(ex.level), corrected=True)

        trainer = SleepTrainer(clone, eff, model_config=model_config, device=device, use_mup=use_mup, d_base=d_base, enable_ema=ema_on, enable_cbp=True, total_steps=n_steps, repo_root=repo_root, initial_ema_num_updates=getattr(clone, "_ckpt_ema_num_updates", None))
        try:
            def _epair(b: Mapping[str, Any]) -> tuple[float, float, bool]:
                lv = [0.0]
                def _f(m: nn.Module) -> float:
                    assert isinstance(m, BinCoreModel)
                    a, lv[0] = _eval_batch_score(m, b, device=device, cfg=eff)
                    return a
                a, u = trainer.evaluate_with_ema(_f)
                return a, lv[0], u

            old_a0, old_l0, _ = _epair(old_b)
            new_a0, new_l0, _ = _epair(new_b)
            der_mses, rlvr_ls, rlvr_advs, rlvr_ratios, rlvr_clips, step_ctr = [], [], [], [], [], [0]

            def _bfn(_idx: int, recs: list[Any] | None) -> dict[str, Any]:
                rexs, rt = [], []
                for rec in recs or ():
                    eid = str(rec.payload.get("example_id", ""))
                    if eid in old_map and rec.teacher_logits_heads and "intent" in rec.teacher_logits_heads:
                        rexs.append(old_map[eid])
                        rt.append(torch.as_tensor(rec.teacher_logits_heads["intent"], dtype=torch.float32))
                if not rexs:
                    k = max(1, min(4, len(ds.ws_old_examples)))
                    rexs, rt = list(ds.ws_old_examples[:k]), [t_all[i] for i in range(k)]
                nexs = [new_map[str(r.payload["example_id"])] for r in (recs or ()) if str(r.payload.get("example_id", "")) in new_map] or list(ds.ws_new_examples)
                return {
                    "nb": coll.collate_curriculum(nexs, retrieve_facts=False, include_constructions=False),
                    "rb": coll.collate_curriculum(rexs, retrieve_facts=False, include_constructions=False),
                    "rt": torch.stack(rt, dim=0),
                    "ref_lp": torch.stack([ref_new_map[e.example_id] for e in nexs], dim=0),
                }

            def _lfn(m: nn.Module, pl: Mapping[str, Any], w: Any) -> tuple[torch.Tensor, dict[str, Any]]:
                assert isinstance(m, BinCoreModel)
                step_ctr[0] += 1
                nb, rb = move_batch_to_device(pl["nb"], device), move_batch_to_device(pl["rb"], device)
                on = m(nb["surf_bytes"], nb["surf_mask"], nb["cand_closed_ids"], nb["cand_concept_vecs"], cand_mask=nb.get("cand_mask"), dec_input_ids=nb["dec_input_ids"], grammar_phases=nb["grammar_phases"], enable_delta_update=True)
                # Supervise Prelude edges only in parse_loss (avoid conflicting Coda node_kind_logits).
                lp = parse_loss(edge_logits=on.prelude_out.edge_logits, edge_targets=nb["parse_edge_targets"], node_mask=nb["parse_node_mask"], cfg=eff).loss
                lr = reason_loss(intent_logits=on.intent_logits, intent_targets=nb["intent_targets"], node_kind_logits=on.node_kind_logits, node_kind_targets=nb["node_kind_targets"], edge_logits=on.edge_logits, edge_targets=nb["edge_targets"], node_mask=nb["node_mask"], probs_combined=on.probs_combined, pointer_targets=nb["pointer_targets"], pointer_mask=nb["pointer_mask"], cfg=eff).loss
                tot, comps = w.parse * lp + w.reason * lr, {"parse": float(lp.detach().item()), "reason": float(lr.detach().item())}
                if m.use_adaptive_recurrence and w.halting > 0.0:
                    gs = on.grad_steps
                    hl = halting_loss(q_logits_seq=(on.q_logits_seq[:, -gs:] if gs > 0 else on.q_logits_seq), ponder_lambdas_seq=(on.ponder_lambdas_seq[:, -gs:] if gs > 0 else on.ponder_lambdas_seq), hop_depths=nb["hop_depths"], step_offset=on.no_grad_steps, cfg=eff)
                    tot, comps["halting"] = tot + w.halting * hl, float(hl.detach().item())
                if on.verifier_logits is not None and w.verifier > 0.0:
                    vl = verifier_loss(on.verifier_logits, nb["y_known"], nb["y_consistent"], nb["y_grounded"]).loss
                    tot, comps["verifier"] = tot + w.verifier * vl, float(vl.detach().item())
                if w.rlvr > 0.0:
                    rlo = _build_rlvr_group_rollouts(on.intent_logits, pl["ref_lp"], on.probs_combined, nb["intent_targets"], eff=eff, rlvr_algo=rlvr_algo, step_seed=seed + 1700 + step_ctr[0])
                    tot = tot + w.rlvr * rlo.loss
                    rlvr_ls.append(float(rlo.loss.detach().item()))
                    rlvr_advs.append(float(rlo.advantages.abs().mean().item()))
                    rlvr_ratios.append(float(rlo.mean_ratio))
                    rlvr_clips.append(float(rlo.clip_fraction))
                    comps["rlvr"] = rlvr_ls[-1]
                if der_on:
                    or_ = m(rb["surf_bytes"], rb["surf_mask"], rb["cand_closed_ids"], rb["cand_concept_vecs"], cand_mask=rb.get("cand_mask"), fixed_steps=ws_der_steps, enable_halting=False, enable_delta_update=True)
                    dp = der_pp_loss(or_.intent_logits, pl["rt"].to(device=device, dtype=torch.float32), targets=rb["intent_targets"], cfg=eff)
                    tot = tot + dp.loss
                    der_mses.append(float(dp.mse_loss.detach().item()))
                    comps["der_pp_mse"], comps["der_pp_ce"] = der_mses[-1], float(dp.ce_loss.detach().item())
                return tot, {"out": on, "components": comps}

            cycle = trainer.run_sleep_cycle(
                "quick", batch_iter=_bfn, loss_fn=_lfn, replay_manager=replay,
                replay_batch_size=min(8, max(2, len(ds.ws_old_examples))), replay_seed=seed + 1500,
                regression_eval_fn=lambda m: _eval_batch_score(m, old_b, device=device, cfg=eff)[0],  # type: ignore[arg-type]
                baseline_score=old_a0, loss_stage="stage_3_interactive", steps_override=n_steps,
                save_checkpoints=False, log_metrics=False,
            )
            old_ag, old_l1, used_ema = _epair(old_b)
            new_a1, new_l1, _ = _epair(new_b)
        finally:
            trainer.close()

    gate = cycle.regression_gate
    post_raw = float(old_ag if gate.post_score is None else gate.post_score)
    return {"steps_completed": int(cycle.steps_completed), "replay_batches_sampled": int(cycle.replay_batches_sampled), "ema_enabled": bool(ema_on), "used_ema": bool(used_ema), "der_pp_enabled": bool(der_on), "der_pp_logit_mse_weight": float(dc.logit_mse_weight), "der_pp_label_ce_weight": float(dc.label_ce_weight), "der_pp_mean_mse": _mean(der_mses), "rlvr_algorithm": rlvr_algo, "rlvr_group_size": 4, "rlvr_mean_loss": _mean(rlvr_ls), "rlvr_mean_abs_adv": _mean(rlvr_advs), "rlvr_mean_ratio": _mean(rlvr_ratios) if rlvr_ratios else 1.0, "rlvr_mean_clip_frac": _mean(rlvr_clips), "halting_mode": halt_mode, "old_acc_before": float(old_a0), "old_acc_after": float(post_raw), "old_acc_after_gate": float(old_ag), "old_acc_drop": float(old_a0 - post_raw), "old_loss_before": float(old_l0), "old_loss_after": float(old_l1), "max_allowed_drop": float(gate.max_allowed_drop), "regression_passed": bool(gate.passed), "rolled_back": bool(cycle.rolled_back), "new_acc_before": float(new_a0), "new_acc_after": float(new_a1), "new_acc_delta": float(new_a1 - new_a0), "new_loss_before": float(new_l0), "new_loss_after": float(new_l1), "new_loss_delta": float(new_l1 - new_l0), "mean_sleep_loss": float(cycle.mean_loss), "final_sleep_loss": float(cycle.final_loss), "total_cbp_replaced": int(cycle.total_cbp_replaced)}


__all__ = [
    "LITMUS_MAX_ACC", "EvalDatasetBundle", "MultiHopQueryItem", "StateTrackSequence",
    "assert_all_finite_json", "build_eval_datasets", "compute_constructive_parity_reference",
    "eval_associative_recall", "eval_calibration_and_abstention", "eval_id_and_vi_natural",
    "eval_multihop_reasoning", "eval_ood_cross_lingual_mlc", "eval_rule_abuse_litmus",
    "eval_state_tracking_and_parity", "eval_wake_sleep_continual", "open_cloned_store",
    "prepare_distractor_snapshot", "snapshot_store_pair",
]
