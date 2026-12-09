"""Focused CPU regression tests for integrated ``m4_exp_v4`` core, memory, loss & training contracts."""

from __future__ import annotations

import dataclasses
import inspect
import pathlib
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from scripts._common import (
    SurfaceBatchCollator,
    encode_target_graph_sequence,
    extract_surface_concepts,
    resolve_cli_config,
    temporary_memory_store,
)
from scripts._eval_data import _restore_wm, _snapshot_wm
from scripts._train_helpers import ensure_fallback_facts
from src.config import EffectiveConfig, ModelConfig, PathsConfig
from src.core.baselines import VARIANT_NAMES, measure_variant_budgets
from src.core.brain import BinBrain, BinCoreModel
from src.core.coda import build_grammar_mask
from src.core.working_memory import WorkingMemoryBuffer
from src.env.curriculum.g3_eval import generate_verifier_dataset
from src.env.interface import Observation
from src.env.mini_world import MiniWorld
from src.env.world.models import HopStep
from src.learning.losses import active_retrieval_loss, reason_loss
from src.learning.sleep_trainer import SleepTrainer
from src.representation.graph import BinGraph, Domain, GraphNode, Intent, Lang, NodeKind

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent


def _nano_cfg(variant: str = "M1") -> tuple[EffectiveConfig, ModelConfig, PathsConfig]:
    res = resolve_cli_config(
        preset="bin-nano",
        variant=variant,
        profile="cpu-debug",
        device="cpu",
        seed=42,
        use_local_override=False,
    )
    return res.effective, res.model_config, res.paths


def _dummy_inputs(eff: EffectiveConfig, *, bsz: int = 2, seq_len: int = 4) -> dict[str, torch.Tensor]:
    g = torch.Generator().manual_seed(7)
    sb = torch.ones((bsz, seq_len, eff.structure.max_oov_bytes), dtype=torch.long)
    sm = torch.ones((bsz, seq_len), dtype=torch.bool)
    cc = torch.zeros((bsz, seq_len, 4), dtype=torch.long)
    cv = torch.randn((bsz, seq_len, 2, eff.preset.concept_vec_dim), generator=g)
    cm = torch.ones((bsz, seq_len, 2), dtype=torch.bool)
    return {"sb": sb, "sm": sm, "cc": cc, "cv": cv, "cm": cm}


def test_map_slots_with_cands_uses_unpadded_token_length() -> None:
    eff, _, _ = _nano_cfg("M1")
    brain = BinBrain(BinCoreModel(eff, use_active_retrieval=False), force_no_abstain=True)
    seq_len = 128
    attn = torch.zeros((1, seq_len, 4), dtype=torch.float32)
    attn[0, 0, 0] = 0.95
    attn[0, 0, 2] = 0.05  # Below unpadded min_peak=0.125, above padded min_peak=0.00195.
    attn[0, 1, 1] = 1.00
    nm = torch.tensor([[True, True, True, True]])
    cands = [["CONCEPT:cat"], ["CONCEPT:mat"]] + [[None] for _ in range(seq_len - 2)]
    toks = (SimpleNamespace(text="cat"), SimpleNamespace(text="mat"))
    padded_an = SimpleNamespace(tokens=toks, cand_concept_ids=cands)

    mapped, _, seeds = brain._map_slots_with_cands(attn, nm, padded_an)  # type: ignore[arg-type]
    assert mapped[0] == "CONCEPT:cat"
    assert mapped[1] == "CONCEPT:mat"
    assert mapped[2] is None
    assert "CONCEPT:cat" in seeds and "CONCEPT:mat" in seeds
    assert extract_surface_concepts(padded_an) == {"CONCEPT:cat", "CONCEPT:mat"}  # type: ignore[arg-type]

    # SimpleNamespace stub without `.tokens` remains supported.
    stub = SimpleNamespace(cand_concept_ids=[["CONCEPT:cat"], ["CONCEPT:mat"]])
    stub_mapped, _, _ = brain._map_slots_with_cands(attn[:, :2, :], nm, stub)  # type: ignore[arg-type]
    assert stub_mapped[0] == "CONCEPT:cat" and stub_mapped[1] == "CONCEPT:mat" and stub_mapped[2] is None


def test_decode_graph_entity_resolution_ep_concepts_and_literals() -> None:
    eff, mc, pc = _nano_cfg("M1")
    with temporary_memory_store(model_config=mc, paths_config=pc, preset_name="bin-nano", load_seed=False, repo_root=REPO_ROOT, prefix="bin_v4_dec_") as (store, _):
        store.upsert_concept("CONCEPT:person", "AGENT", gloss_en="person")
        store.upsert_concept("CONCEPT:kitchen", "LOCATION", gloss_en="kitchen")
        store.upsert_concept("ENTITY:alice_1", "AGENT", parent_id="CONCEPT:person", gloss_en="Alice")
        store.add_semantic_fact("ENTITY:alice_1", "IS_A", "CONCEPT:person", fact_kind="DEFINITIONAL", metadata={"proper_name": "Alice"})

        model = BinCoreModel(eff, use_active_retrieval=False)
        brain = BinBrain(model, store=store, force_no_abstain=True)
        obs = Observation(text="alice hello", domain=Domain.NL, lang=Lang.EN)
        brain.observe(obs)
        brain.think()
        raw_out = brain._last_output
        assert raw_out is not None

        pres = torch.full_like(raw_out.prelude_out.slot_presence_logits, -5.0)
        pres[0, :7] = 5.0
        nk = torch.full_like(raw_out.node_kind_logits, -5.0)
        for sid in (0, 1, 2, 5, 6):
            nk[0, sid, int(NodeKind.ENTITY)] = 5.0
        nk[0, 3, int(NodeKind.LITERAL)] = 5.0
        nk[0, 4, int(NodeKind.QUANTITY)] = 5.0
        out = dataclasses.replace(raw_out, prelude_out=dataclasses.replace(raw_out.prelude_out, slot_presence_logits=pres), node_kind_logits=nk)

        m_slots = int(out.node_mask.shape[1])
        vocab = model.coda.vocab
        vs = vocab.vocab_size
        facts = [{"dst_id": "ENTITY:alice_1"}, {"dst_id": "ENT:COPIED_FACT"}]
        ep_concepts = ["CONCEPT:box", "CONCEPT:kitchen"]
        slot_tokens = {
            0: vs + m_slots + 0,
            1: vs + m_slots + 1,
            2: vs + m_slots + len(facts) + 1,
            3: vs + 3,
            4: vs + 4,
            5: vs + 5,
            6: vocab.copy_slot_marker_id,
        }
        slot_concepts: dict[int, str | None] = {m: None for m in range(m_slots)}
        peak_tokens = {
            3: SimpleNamespace(text="hello", is_oov=False),
            4: SimpleNamespace(text="42", is_oov=False),
            5: SimpleNamespace(text="zorblax", is_oov=True),
            6: SimpleNamespace(text="zorblax", is_oov=True),
        }
        g = brain._decode_graph(
            out, obs, Lang.EN, Lang.EN, slot_concepts, facts, None,
            slot_tokens=slot_tokens, slot_peak_tokens=peak_tokens,
            ep_concepts=ep_concepts, k_facts=len(facts),
        )
        by_sid = {n.slot_id: n for n in g.nodes}
        assert (by_sid[0].concept_id, by_sid[0].literal_value) == ("CONCEPT:person", "Alice")
        assert (by_sid[1].concept_id, by_sid[1].literal_value) == ("ENT:COPIED_FACT", None)
        assert by_sid[2].concept_id == "CONCEPT:kitchen"
        assert by_sid[3].literal_value == "hello"
        assert by_sid[4].literal_value == "42"
        assert (by_sid[5].concept_id, by_sid[5].literal_value) == (None, "zorblax")
        assert (by_sid[6].concept_id, by_sid[6].literal_value) == (None, None)

        # Empty fact_records (k_facts=0) indexes ep_concepts starting immediately at V + M.
        g_nofact = brain._decode_graph(
            out, obs, Lang.EN, Lang.EN, slot_concepts, [], None,
            slot_tokens={**slot_tokens, 2: vs + m_slots + 1},
            ep_concepts=ep_concepts, k_facts=0,
        )
        assert {n.slot_id: n.concept_id for n in g_nofact.nodes}[2] == "CONCEPT:kitchen"


def test_working_memory_seen_concepts_and_snapshot_bytes() -> None:
    eff, _, _ = _nano_cfg("M1")
    wm = WorkingMemoryBuffer.from_config(eff, batch_size=1)
    snap_bytes_before = len(wm.to_snapshot_bytes())
    wm.add_seen_concepts(["CONCEPT:kitchen", "FUNC:the", "CONCEPT:", "ENTITY:e1", "CONCEPT:apple", "CONCEPT:kitchen"])
    assert wm.seen_concepts() == ("CONCEPT:apple", "CONCEPT:kitchen")
    assert len(wm.to_snapshot_bytes()) == snap_bytes_before

    snap = _snapshot_wm(wm)
    wm.reset()
    assert wm.seen_concepts() == ()
    _restore_wm(wm, snap)
    assert wm.seen_concepts() == ("CONCEPT:apple", "CONCEPT:kitchen")
    wm.reset()
    assert wm.seen_concepts() == ()


def test_coda_ep_context_strictly_in_ptr_slot() -> None:
    torch.manual_seed(11)
    eff, _, _ = _nano_cfg("M1")
    coda = BinCoreModel(eff, use_active_retrieval=False).coda
    vocab = coda.vocab
    m, k, u, d = 4, 2, 3, eff.preset.d_model
    y_r = torch.randn((1, m, d))
    m_ext = torch.randn((1, k, d))
    nm = torch.ones((1, m), dtype=torch.bool)
    em = torch.ones((1, k), dtype=torch.bool)
    dec_ids = torch.full((1, 3), vocab.copy_slot_marker_id, dtype=torch.long)
    phases = ["PTR_SLOT", "PTR_SRC", "PTR_DST"]

    gv0, gp0 = build_grammar_mask(vocab, phases, m, num_ext=k, node_mask=nm, ext_mask=em, batch_size=1)
    co_base = coda(y_r, node_mask=nm, m_ext=m_ext, ext_mask=em, dec_input_ids=dec_ids, grammar_vocab_mask=gv0, grammar_ptr_mask=gp0)
    assert tuple(co_base.logits_ptr.shape) == (1, 3, m + k)

    ep_ctx = torch.randn((1, u, d))
    ep_mask = torch.tensor([[True, False, True]])
    gv1, gp1 = build_grammar_mask(vocab, phases, m, num_ext=k, node_mask=nm, ext_mask=em, batch_size=1, num_ep=u, ep_mask=ep_mask)
    co_ep = coda(y_r, node_mask=nm, m_ext=m_ext, ext_mask=em, dec_input_ids=dec_ids, grammar_vocab_mask=gv1, grammar_ptr_mask=gp1, ep_context=ep_ctx, ep_mask=ep_mask)
    assert tuple(co_ep.logits_ptr.shape) == (1, 3, m + k + u)
    assert torch.isfinite(co_ep.logits_ptr[0, 0, m + k :]).tolist() == [True, False, True]
    assert bool(torch.isneginf(co_ep.logits_ptr[0, 1:, m + k :]).all().item())


def test_active_retrieval_cand_logits_and_pre_tbptt_staged_grad() -> None:
    torch.manual_seed(13)
    base_eff, _, _ = _nano_cfg("M1")
    eff = dataclasses.replace(
        base_eff,
        hardware=dataclasses.replace(base_eff.hardware, r_max_train=6),
        reasoning=dataclasses.replace(base_eff.reasoning, tbptt_steps=2),
    )
    model = BinCoreModel(eff).train()
    core = model.reasoning_core
    head = core.active_retrieval_head
    assert head is not None

    bsz, m, k, d = 2, 4, 4, eff.preset.d_model
    z = torch.randn((bsz, m, d))
    m_ext = torch.randn((bsz, k, d))
    nm = torch.ones((bsz, m), dtype=torch.bool)
    em = torch.tensor([[True, True, False, False], [True, False, False, False]])

    ro_base = head(z, nm)
    ro = head(z, nm, m_ext=m_ext, ext_mask=em)
    assert ro_base.pi_cand is None and ro_base.cand_logits is None
    assert tuple(ro.pi_slot.shape) == (bsz, m) and tuple(ro.slot_logits.shape) == (bsz, m)
    assert ro.pi_cand is not None and ro.cand_logits is not None
    assert tuple(ro.pi_cand.shape) == (bsz, m + k) and tuple(ro.cand_logits.shape) == (bsz, m + k)
    assert torch.allclose(ro.slot_logits, ro_base.slot_logits, atol=1e-6)
    assert torch.allclose(ro.cand_logits[:, :m], ro.slot_logits, atol=1e-6)
    assert bool(torch.isneginf(ro.cand_logits[0, m + 2 :]).all().item())

    init_em = torch.tensor([[True, False, False, False], [True, False, False, False]])
    seen_steps: list[int] = []

    def _staged_cb(
        r: int,
        _ret_out: object,
        _z_det: torch.Tensor,
        cur_m: torch.Tensor | None,
        cur_mask: torch.Tensor | None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, int, None]:
        seen_steps.append(r)
        assert cur_mask is not None
        nxt = cur_mask.clone()
        added = 0
        if 1 <= r < 3:
            nxt[:, r] = True
            added = bsz
        return cur_m, nxt, added, None

    r_out = core(
        z, None, node_mask=nm, m_ext=m_ext, ext_mask=init_em,
        fixed_steps=6, tbptt_steps_override=2, enable_halting=False,
        active_retrieval_fn=_staged_cb, force_active_retrieval_cb=True,
    )
    assert seen_steps == [1, 2, 3, 4, 5]
    assert len(r_out.active_ret_outputs) == 6 and r_out.no_grad_steps == 4
    assert r_out.ext_mask_final is not None
    assert bool(r_out.ext_mask_final[:, :3].all().item()) and not bool(r_out.ext_mask_final[:, 3].any().item())

    first = r_out.active_ret_outputs[0]
    assert first.gate_logits.requires_grad and first.cand_logits is not None and first.cand_logits.requires_grad
    loss_out = active_retrieval_loss(
        first.gate_logits,
        torch.tensor([1.0, 1.0]),
        slot_logits=first.cand_logits,
        slot_targets=torch.tensor([m + 0, m + 2]),  # Row 1 targets masked -inf fact -> safely ignored.
        rel_logits=first.rel_logits,
        rel_targets=torch.tensor([1, 1]),
        pos_weight=6.0,
    )
    assert torch.isfinite(loss_out.loss)
    model.zero_grad(set_to_none=True)
    loss_out.loss.backward()
    assert head.gate_proj.weight.grad is not None and torch.isfinite(head.gate_proj.weight.grad).all()
    assert head.bridge_proj.weight.grad is not None and torch.isfinite(head.bridge_proj.weight.grad).all()
    assert all(p.grad is None for p in core.shared_block.parameters())


def test_hybrid_retrieve_dedup_and_expand_type_instances() -> None:
    _, mc, pc = _nano_cfg("M1")
    with temporary_memory_store(model_config=mc, paths_config=pc, preset_name="bin-nano", load_seed=False, repo_root=REPO_ROOT, prefix="bin_v4_ret_") as (store, _):
        for cid, otype, parent in (
            ("CONCEPT:animal", "ENTITY", None),
            ("CONCEPT:cat", "ENTITY", "CONCEPT:animal"),
            ("CONCEPT:kitchen", "LOCATION", None),
            ("ENTITY:cat_c", "ENTITY", "CONCEPT:cat"),
            ("ENTITY:cat_a", "ENTITY", "CONCEPT:cat"),
            ("ENTITY:cat_b", "ENTITY", "CONCEPT:cat"),
        ):
            store.upsert_concept(cid, otype, parent_id=parent)
        store.add_concept_relation("CONCEPT:cat", "IS_A", "CONCEPT:animal", weight=0.9, status="SEED")
        store.add_semantic_fact("CONCEPT:cat", "IS_A", "CONCEPT:animal", fact_kind="DEFINITIONAL", polarity=1, confidence=1.0)
        for eid in ("ENTITY:cat_c", "ENTITY:cat_a", "ENTITY:cat_b"):
            store.add_semantic_fact(eid, "IS_A", "CONCEPT:cat", fact_kind="DEFINITIONAL", polarity=1)
        store.add_semantic_fact("ENTITY:cat_a", "AT_IN", "CONCEPT:kitchen", fact_kind="TRANSIENT", polarity=1)
        store.add_semantic_fact("ENTITY:cat_b", "AT_IN", "CONCEPT:kitchen", fact_kind="TRANSIENT", polarity=1)

        hops = store.query_hop("CONCEPT:cat", direction="out", rel_type="IS_A", include_ontology=True)
        isa_hits = [h for h in hops if (h["src_id"], h["rel_type"], h["dst_id"]) == ("CONCEPT:cat", "IS_A", "CONCEPT:animal")]
        assert len(isa_hits) == 1 and int(isa_hits[0]["fact_id"]) > 0

        ret_def = store.hybrid_retrieve(seed_entities=["CONCEPT:cat"], top_k=20, active_only=True, include_ontology=True)
        ret_explicit_false = store.hybrid_retrieve(seed_entities=["CONCEPT:cat"], top_k=20, active_only=True, include_ontology=True, expand_type_instances=False)
        assert [(h.src_id, h.rel_type, h.dst_id) for h in ret_def] == [(h.src_id, h.rel_type, h.dst_id) for h in ret_explicit_false]
        isa_ret = [h for h in ret_def if (h.src_id, h.rel_type, h.dst_id) == ("CONCEPT:cat", "IS_A", "CONCEPT:animal")]
        assert len(isa_ret) == 1 and int(isa_ret[0].fact_id) > 0

        ret_exp1 = store.hybrid_retrieve(seed_entities=["CONCEPT:cat"], top_k=20, active_only=True, include_ontology=True, expand_type_instances=True, max_instances_per_seed=1)
        ret_exp2 = store.hybrid_retrieve(seed_entities=["CONCEPT:cat"], top_k=20, active_only=True, include_ontology=True, expand_type_instances=True, max_instances_per_seed=1)
        triples_exp = [(h.src_id, h.rel_type, h.dst_id) for h in ret_exp1]
        assert triples_exp == [(h.src_id, h.rel_type, h.dst_id) for h in ret_exp2]
        assert ("ENTITY:cat_a", "AT_IN", "CONCEPT:kitchen") in triples_exp


def test_frames_export_include_entity_meta_default_false() -> None:
    _, mc, _ = _nano_cfg("M1")
    w = MiniWorld(seed=42, model_config=mc)
    assert inspect.signature(w.fact_to_frame).parameters["include_entity_meta"].default is False
    assert inspect.signature(w.query_to_frame).parameters["include_entity_meta"].default is False
    wf = next(f for f in w.get_active_facts(fact_kind="TRANSIENT") if f.src_id.startswith("ENTITY:"))
    g_def = w.fact_to_bin_graph(wf)
    g_meta = w.fact_to_bin_graph(wf, include_entity_meta=True)
    assert all(not n.metadata for n in g_def.nodes)
    assert any(any(k == "entity_id" for k, _ in n.metadata) for n in g_meta.nodes)


def test_hopstep_ev_bundle_proto_with_meta_and_target_encoding() -> None:
    eff, mc, pc = _nano_cfg("M1")
    with temporary_memory_store(model_config=mc, paths_config=pc, preset_name="bin-nano", load_seed=True, repo_root=REPO_ROOT, prefix="bin_v4_col_") as (store, _):
        w = MiniWorld(seed=42, model_config=mc)
        ch = w.query_location(w.items[0], transitive=True)
        assert ch.hops and isinstance(ch.hops[0], HopStep)
        assert ch.hops[0].src_concept_id is not None and ch.hops[0].src_concept_id.startswith("CONCEPT:")
        assert ch.hops[0].dst_concept_id is not None and ch.hops[0].dst_concept_id.startswith("CONCEPT:")

        ver_ds = generate_verifier_dataset(num_positive=4, num_unknown=2, num_contradiction=4, num_ungrounded=2, seed=42, store=store, model_config=mc)
        ent_fact = next(f for ex in ver_ds if ex.fact_kind == "TRANSIENT" for f in ex.evidence_facts if str(f["src_id"]).startswith("ENTITY:"))
        assert str(ent_fact["src_concept_id"]).startswith("CONCEPT:")
        assert str(ent_fact["dst_concept_id"]).startswith("CONCEPT:")
        assert isinstance(ent_fact["src_props"], tuple) and isinstance(ent_fact["dst_props"], tuple)

        d_c = eff.preset.concept_vec_dim
        v_cup = np.linspace(0.2, 1.0, d_c, dtype=np.float32)
        v_red = np.linspace(-1.0, -0.2, d_c, dtype=np.float32)
        store.upsert_concept("CONCEPT:v4_cup", "ENTITY", embed=v_cup)
        store.upsert_concept("CONCEPT:v4_red", "PROPERTY", embed=v_red)
        store.upsert_concept("ENTITY:v4_rejected", "ENTITY", parent_id="CONCEPT:v4_cup", embed=v_cup, status="REJECTED")
        model = BinCoreModel(eff, use_active_retrieval=False)
        coll = SurfaceBatchCollator(store, eff, model=model)
        packed = coll.pack_facts([[{
            "src_id": "ENTITY:g3x_missing_cup",
            "rel_type": "AT_IN",
            "dst_id": "ENTITY:v4_rejected",
            "src_concept_id": "CONCEPT:v4_cup",
            "src_props": ("CONCEPT:v4_red",),
        }]])
        pcache: dict[object, np.ndarray] = {}
        expected = 0.5 * (coll._proto(pcache, "CONCEPT:v4_cup") + coll._proto(pcache, "CONCEPT:v4_red"))
        hash_fb = coll._proto({}, "ENTITY:g3x_missing_cup")
        got_src = packed["fact_src_vecs"][0, 0].numpy()
        assert np.allclose(got_src, expected, atol=1e-5)
        assert not np.allclose(got_src, hash_fb, atol=1e-4)
        assert not bool(np.any(packed["fact_dst_vecs"][0, 0].numpy()))

        vocab = model.coda.vocab
        vs, m_slots, fcap = vocab.vocab_size, eff.structure.max_entity_slots, 4
        in_g = BinGraph(Domain.NL, Intent.ASK_WH, (GraphNode(0, NodeKind.EVENT_PRED, "CONCEPT:at_in"), GraphNode(1, NodeKind.ENTITY, "CONCEPT:key")), ())
        out_g = BinGraph(
            Domain.NL,
            Intent.ASSERT,
            (
                GraphNode(0, NodeKind.EVENT_PRED, "CONCEPT:at_in"),
                GraphNode(1, NodeKind.ENTITY, "CONCEPT:key"),
                GraphNode(2, NodeKind.ENTITY, "CONCEPT:box"),
                GraphNode(3, NodeKind.ENTITY, "CONCEPT:garden"),
            ),
            (),
        )
        facts = [
            {"dst_id": "ENTITY:box_1", "dst_concept_id": "CONCEPT:box"},
            {"dst_id": "ENTITY:box_2", "dst_concept_id": "CONCEPT:box"},
        ]
        _, tg, _ = encode_target_graph_sequence(
            out_g, vocab, max_entity_slots=m_slots, input_graph=in_g,
            fact_records=facts, ep_concepts=["CONCEPT:attic", "CONCEPT:garden"], fact_cap=fcap,
        )
        # Targets layout: [intent, lang, kind0, ptr0, kind1, ptr1, kind2, ptr2, kind3, ptr3, sep, eos]
        assert tg[7] == vs + m_slots + 1
        assert tg[9] == vs + m_slots + fcap + 1

        # ensure_fallback_facts shifts episodic concept pointers when appending fallback facts.
        ep_pt = vs + m_slots + 0 + 1
        batch = {
            "num_examples": 1,
            "slot_concept_pairs": [(0, 1, "CONCEPT:cat")],
            "fact_src_vecs": torch.zeros((1, 0, d_c)),
            "fact_dst_vecs": torch.zeros((1, 0, d_c)),
            "fact_rel_ids": torch.zeros((1, 0), dtype=torch.long),
            "fact_polarity": torch.ones((1, 0), dtype=torch.long),
            "fact_mask": torch.zeros((1, 0), dtype=torch.bool),
            "ep_concept_vecs": torch.ones((1, 2, d_c)),
            "ep_concept_mask": torch.ones((1, 2), dtype=torch.bool),
            "pointer_targets": torch.tensor([[vs + 1, ep_pt]], dtype=torch.long),
        }
        updated = ensure_fallback_facts(batch, store, coll)
        new_k = int(updated["fact_src_vecs"].shape[1])
        assert int(updated["pointer_targets"][0, 0].item()) == vs + 1
        assert int(updated["pointer_targets"][0, 1].item()) == ep_pt + new_k


def test_reason_loss_edge_diagonal_no_edge_weight_and_node_mod_pos_weight() -> None:
    torch.manual_seed(17)
    edge_logits = torch.randn((2, 3, 3, 5), requires_grad=True)
    edge_targets = torch.tensor([
        [[0, 1, 0], [0, 0, 2], [0, 0, 0]],
        [[0, 3, 0], [4, 0, 0], [0, 0, 0]],
    ])
    nm = torch.tensor([[True, True, True], [True, True, False]])
    mod_logits = torch.randn((2, 3, 4))
    mod_targets = torch.zeros((2, 3, 4))
    mod_targets[0, 0, 1] = 1.0
    mod_targets[1, 1, 2] = 1.0

    base = reason_loss(edge_logits=edge_logits, edge_targets=edge_targets, node_mod_logits=mod_logits, node_mod_targets=mod_targets, node_mask=nm)
    em_full = nm[:, :, None] & nm[:, None, :]
    ref_edge = F.cross_entropy(edge_logits[em_full], edge_targets[em_full])
    ref_mod = F.binary_cross_entropy_with_logits(mod_logits[nm], mod_targets[nm])
    assert torch.allclose(base.edge_loss, ref_edge, atol=1e-6)
    assert torch.allclose(base.node_mod_loss, ref_mod, atol=1e-6)

    corrupt = edge_logits.detach().clone()
    corrupt[:, range(3), range(3), 4] = 1e4
    corrupt.requires_grad_(True)
    masked_a = reason_loss(edge_logits=edge_logits.detach(), edge_targets=edge_targets, node_mask=nm, mask_edge_diagonal=True)
    masked_b = reason_loss(edge_logits=corrupt, edge_targets=edge_targets, node_mask=nm, mask_edge_diagonal=True)
    assert torch.allclose(masked_a.edge_loss, masked_b.edge_loss, atol=1e-6)
    masked_b.edge_loss.backward()
    assert corrupt.grad is not None and bool((corrupt.grad[:, range(3), range(3)] == 0.0).all().item())

    weighted = reason_loss(
        edge_logits=edge_logits.detach(), edge_targets=edge_targets,
        node_mod_logits=mod_logits, node_mod_targets=mod_targets,
        node_mask=nm, mask_edge_diagonal=True, edge_no_edge_weight=0.25, node_mod_pos_weight=4.0,
    )
    off = em_full & (~torch.eye(3, dtype=torch.bool).unsqueeze(0))
    cls_w = torch.tensor([0.25, 1.0, 1.0, 1.0, 1.0])
    assert torch.allclose(weighted.edge_loss, F.cross_entropy(edge_logits.detach()[off], edge_targets[off], weight=cls_w), atol=1e-6)
    assert torch.allclose(weighted.node_mod_loss, F.binary_cross_entropy_with_logits(mod_logits[nm], mod_targets[nm], pos_weight=torch.tensor(4.0)), atol=1e-6)


def test_sleep_trainer_cbp_step_gating_and_initial_ema_num_updates() -> None:
    torch.manual_seed(19)
    eff, mc, _ = _nano_cfg("M1")
    model = BinCoreModel(eff)
    inp = _dummy_inputs(eff, bsz=2, seq_len=4)
    with SleepTrainer(model, eff, model_config=mc, device="cpu", enable_ema=True, enable_cbp=True, total_steps=6, initial_ema_num_updates=250) as tr:
        assert tr.ema is not None and tr.cbp is not None
        assert tr.ema.num_updates == 250
        core_keys = [k for k in tr.cbp.module_names if "shared_block" in k]
        assert core_keys

        def _lfn(m: BinCoreModel, b: dict[str, torch.Tensor]) -> torch.Tensor:
            return m(b["sb"], b["sm"], b["cc"], b["cv"], cand_mask=b["cm"], fixed_steps=2, enable_halting=False).intent_logits.pow(2).mean()

        tr.train_step(inp, loss_fn=_lfn, step_cbp=False)
        assert all(int(a.max().item()) == 0 for a in tr.cbp.get_ages().values())
        tr.train_step(inp, loss_fn=_lfn, step_cbp=True)
        assert all(bool((tr.cbp.get_ages()[k] == 1).all().item()) for k in core_keys)


@pytest.mark.parametrize("preset", ("bin-nano", "bin-base"))
def test_measure_variant_budgets_within_3pct(preset: str) -> None:
    _, mc, _ = _nano_cfg("M1")
    report = measure_variant_budgets(presets=(preset,), variants=VARIANT_NAMES, cfg=mc, profile="cpu-debug")
    for var in VARIANT_NAMES:
        assert report[preset][var]["within_3pct"] is True, (preset, var, report[preset][var])
