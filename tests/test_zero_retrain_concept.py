"""M3-A tests for zero-retrain Wake concept acquisition (§4.3(1), §4.3(9)).

Proves that brand-new bilingual concepts taught at Wake time with explicit ``v_c = 0``
and **0 backward steps** (frozen, bitwise-identical weights) immediately:
1. Inherit ontology semantics via ``IS_A`` ancestors and ``HAS_PROP`` properties.
2. Invalidate ``knowledge_epoch`` caches for EN & VI Soft Lexicon Lattice recognition.
3. Bind into arbitrary TPR working slots (``SLOT_0``, ``SLOT_5``) and support
   grammar-constrained ``PointerGeneratorCoda`` copy without ``<UNK>``.
4. Realize grammatically in EN & VI (NFC) and flow through ``BinBrain.respond()``
   with valid ``/trace`` and zero ``NaN``.
"""

from __future__ import annotations

import hashlib
import json
import math
import pathlib
import unicodedata
from typing import Any

import numpy as np
import pytest
import torch
import torch.nn.functional as F

from src.config import load_model_config
from src.core import (
    BinBrain,
    BinCoreModel,
    PointerGeneratorCoda,
    build_grammar_mask,
    ensure_effective_config,
    stable_onto_bucket,
)
from src.env.interface import Feedback, Observation
from src.memory import MemoryStore
from src.representation import (
    BinGraph,
    Domain,
    EdgeType,
    EnglishSurfaceFrontend,
    GraphEdge,
    GraphNode,
    Intent,
    Lang,
    ModifierFlag,
    NodeKind,
    SurfaceAnalysis,
    SurfaceRealizer,
    VietnameseSurfaceFrontend,
    normalize_nfc,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent
SEED_DIR = ROOT / "data" / "seed"

# CONCEPT:penguin already exists in data/seed/concepts.json (parent: CONCEPT:bird), so we
# teach genuinely novel Wake concepts and use CONCEPT:penguin as an existing seed sibling.
FLAMINGO_ID = "CONCEPT:flamingo"
OTTER_ID = "CONCEPT:otter"


def _make_frozen_brain(store: MemoryStore, *, seed: int = 42, preset: str = "bin-base", force_no_abstain: bool = False) -> BinBrain:
    torch.manual_seed(seed)
    cfg = ensure_effective_config(load_model_config(ROOT, use_local_override=False), preset=preset, variant="M1", profile="cpu-debug")
    model = BinCoreModel(cfg).eval()
    for p in model.parameters():
        p.requires_grad_(False)
    return BinBrain(model, store=store, device="cpu", force_no_abstain=force_no_abstain, use_autocast=False)


def _snapshot_weights(model: torch.nn.Module) -> tuple[dict[str, str], dict[str, torch.Tensor]]:
    digests: dict[str, str] = {}
    clones: dict[str, torch.Tensor] = {}
    for name, p in model.named_parameters():
        raw = p.detach().cpu().contiguous()
        digests[name] = hashlib.sha256(raw.view(torch.uint8).numpy().tobytes()).hexdigest()
        clones[name] = raw.clone()
    return digests, clones


def _assert_weights_identical(model: torch.nn.Module, digests: dict[str, str], clones: dict[str, torch.Tensor]) -> None:
    assert [n for n, _ in model.named_parameters()] == list(digests.keys())
    for name, p in model.named_parameters():
        assert not p.requires_grad and p.grad is None, f"Unexpected grad/trainable state on {name}"
        raw = p.detach().cpu().contiguous()
        assert torch.equal(raw, clones[name]), f"Parameter {name} mutated"
        assert hashlib.sha256(raw.view(torch.uint8).numpy().tobytes()).hexdigest() == digests[name]


def _forbid_backward(monkeypatch: pytest.MonkeyPatch) -> None:
    def _boom(*_args: Any, **_kwargs: Any) -> None:
        raise AssertionError("Backward pass is strictly forbidden during Wake zero-retrain path")

    monkeypatch.setattr(torch.Tensor, "backward", _boom)
    monkeypatch.setattr(torch.autograd, "backward", _boom)


def _flamingo_payload(store: MemoryStore, d_c: int, *, include_fact: bool = False) -> dict[str, Any]:
    zero_blob = store.pack_embed(np.zeros((d_c,), dtype=np.float32))
    payload: dict[str, Any] = {
        "concept": {
            "concept_id": FLAMINGO_ID, "onto_type": "ANIMAL", "parent_id": "CONCEPT:bird",
            "gloss_en": "a tall wading bird", "gloss_vi": "chim hồng hạc",
            "vi_classifier": "con", "default_props": ["CONCEPT:alive"], "embed": zero_blob,
        },
        "relations": [
            {"src_id": FLAMINGO_ID, "rel_type": "IS_A", "dst_id": "CONCEPT:bird"},
            {"src_id": FLAMINGO_ID, "rel_type": "HAS_PROP", "dst_id": "CONCEPT:alive"},
        ],
        "lexicon_en": [{"surface": "flamingo", "lemma": "flamingo", "pos": "NOUN", "concept_id": FLAMINGO_ID}],
        "lexicon_vi": [{"surface": "chim hồng hạc", "pos": "NOUN", "concept_id": FLAMINGO_ID, "classifier": "con"}],
    }
    if include_fact:
        payload["fact"] = {"src_id": FLAMINGO_ID, "rel_type": "AT_IN", "dst_id": "CONCEPT:box", "fact_kind": "TRANSIENT", "polarity": 1}
    return payload


def _teach_otter(store: MemoryStore, d_c: int) -> None:
    zero_blob = store.pack_embed(np.zeros((d_c,), dtype=np.float32))
    store.upsert_concept(OTTER_ID, "ANIMAL", parent_id="CONCEPT:mammal", gloss_en="a semi-aquatic mammal", gloss_vi="rái cá", vi_classifier="con", default_props=("CONCEPT:alive", "CONCEPT:furry"), embed=zero_blob)
    store.add_concept_relation(OTTER_ID, "IS_A", "CONCEPT:mammal")
    store.add_concept_relation(OTTER_ID, "HAS_PROP", "CONCEPT:furry")
    store.upsert_lexicon_en("otter", "otter", "NOUN", OTTER_ID)
    store.upsert_lexicon_vi("rái cá", "NOUN", OTTER_ID, classifier="con")


def _all_concepts(analysis: SurfaceAnalysis) -> set[str]:
    found = {cid for row in analysis.cand_concept_ids for cid in row if cid is not None}
    for sp in analysis.spans:
        found.update(c.concept_id for c in sp.candidates)
    return found


@pytest.fixture()
def wake_store(tmp_path: pathlib.Path) -> MemoryStore:
    cfg = load_model_config(ROOT, use_local_override=False)
    store = MemoryStore(tmp_path / "base_knowledge.db", tmp_path / "user_memory.db", model_config=cfg, preset_name="bin-base")
    try:
        store.load_seed_dir(SEED_DIR)
        assert store.get_concept(FLAMINGO_ID) is None and store.get_concept(OTTER_ID) is None
        assert store.get_concept("CONCEPT:bird") is not None and store.get_concept("CONCEPT:penguin") is not None
        yield store
    finally:
        store.close()


def test_zero_backward_wake_weights_bitwise_frozen(wake_store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Wake teaching + inference run 0 backward steps and leave every parameter bitwise identical."""
    _forbid_backward(monkeypatch)
    brain = _make_frozen_brain(wake_store, seed=42, force_no_abstain=True)
    digests, clones = _snapshot_weights(brain.model)
    d_c = brain.cfg.preset.concept_vec_dim

    brain.feedback(Feedback(tick=1, reward=1.0, accepted=True, correct=True, teach_payload=_flamingo_payload(wake_store, d_c, include_fact=True)))
    row = wake_store.get_concept(FLAMINGO_ID)
    assert row is not None and row["embed"] is not None
    assert np.all(wake_store.unpack_embed(row["embed"]) == 0.0)

    brain.respond(Observation(text="The flamingo is in the box.", lang=Lang.EN, domain=Domain.NL, tick=2))
    brain.respond(Observation(text="Con chim hồng hạc ở trong cái hộp.", lang=Lang.VI, domain=Domain.NL, tick=3))
    _assert_weights_identical(brain.model, digests, clones)


def test_ontology_inheritance_with_zero_identity_vector(wake_store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """With v_c = 0, e(c) matches §4.3(1) exactly, clusters with ancestor/sibling, and blocks REJECTED."""
    _forbid_backward(monkeypatch)
    brain = _make_frozen_brain(wake_store, seed=7)
    enc, d_c = brain.model.concept_encoder, brain.cfg.preset.concept_vec_dim

    brain.feedback(Feedback(tick=1, reward=1.0, teach_payload=_flamingo_payload(wake_store, d_c)))
    comp = enc.resolve_concept_components(wake_store, FLAMINGO_ID)
    assert comp["exists"] is True and np.all(comp["id_vec"] == 0.0)
    assert {"CONCEPT:bird", "CONCEPT:animal", "CONCEPT:entity", "CONCEPT:thing"}.issubset(comp["ancestors"])
    assert "CONCEPT:alive" in comp["properties"]

    def _mean_keys(keys: tuple[str, ...], stored: dict[str, np.ndarray]) -> torch.Tensor:
        return torch.stack([
            torch.from_numpy(stored[k].copy()) if k in stored else enc.onto_embed(torch.tensor(stable_onto_bucket(k, enc.num_onto_buckets)))
            for k in keys
        ], dim=0).mean(dim=0)

    expected = enc.norm(enc.w_onto(_mean_keys(comp["onto_keys"], comp["onto_stored_vecs"])) + enc.w_prop(_mean_keys(comp["properties"], comp["prop_stored_vecs"])) + enc.w_id(torch.zeros((d_c,))))
    actual = enc.encode_concept_from_store(wake_store, FLAMINGO_ID)
    assert torch.allclose(actual, expected, atol=1e-6) and float(actual.norm().item()) > 0.0

    # Cosine to ancestor (bird) & seed sibling (penguin) strictly exceeds inanimate concepts across seeds
    for seed in (0, 7, 42):
        em = _make_frozen_brain(wake_store, seed=seed).model.concept_encoder
        ef, eb, ep = (em.encode_concept_from_store(wake_store, c) for c in (FLAMINGO_ID, "CONCEPT:bird", "CONCEPT:penguin"))
        cos_sib = float(F.cosine_similarity(ef, ep, dim=0).item())
        cos_anc = float(F.cosine_similarity(ef, eb, dim=0).item())
        assert cos_sib > 0.999
        for unrel in ("CONCEPT:table", "CONCEPT:box", "CONCEPT:room"):
            cos_u = float(F.cosine_similarity(ef, em.encode_concept_from_store(wake_store, unrel), dim=0).item())
            assert cos_sib > cos_u and cos_anc > cos_u

    # Adding HAS_PROP CONCEPT:tall shifts away from plain flamingo & closer to CONCEPT:tree (tall+alive)
    zero_blob = wake_store.pack_embed(np.zeros((d_c,), dtype=np.float32))
    tall_id = "CONCEPT:flamingo_tall"
    wake_store.upsert_concept(tall_id, "ANIMAL", parent_id="CONCEPT:bird", default_props=("CONCEPT:alive",), embed=zero_blob)
    wake_store.add_concept_relation(tall_id, "HAS_PROP", "CONCEPT:tall")
    e_tall, e_tree = enc.encode_concept_from_store(wake_store, tall_id), enc.encode_concept_from_store(wake_store, "CONCEPT:tree")
    assert float(F.cosine_similarity(actual, e_tall, dim=0).item()) < 0.995
    assert float(F.cosine_similarity(e_tall, e_tree, dim=0).item()) > float(F.cosine_similarity(actual, e_tree, dim=0).item())

    # REJECTED concept never leaks ancestor/property inheritance
    rej_id = "CONCEPT:rejected_bird"
    wake_store.upsert_concept(rej_id, "ANIMAL", parent_id="CONCEPT:bird", default_props=("CONCEPT:alive",), embed=zero_blob, status="REJECTED")
    wake_store.add_concept_relation(rej_id, "IS_A", "CONCEPT:bird")
    wake_store.add_semantic_fact(rej_id, "HAS_PROP", "CONCEPT:tall", fact_kind="DEFINITIONAL")
    rc = enc.resolve_concept_components(wake_store, rej_id)
    assert rc["exists"] is False and rc["ancestors"] == () and rc["onto_keys"] == () and rc["properties"] == ()
    assert torch.all(enc.encode_concept_from_store(wake_store, rej_id) == 0.0)
    assert np.all(enc.concept_prototype_d_c(wake_store, rej_id) == 0.0)


def test_instant_en_vi_soft_lattice_and_epoch_invalidation(wake_store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Teaching increments knowledge_epoch and enables EN/VI lattice hits on the same store instance."""
    _forbid_backward(monkeypatch)
    brain = _make_frozen_brain(wake_store, seed=42)
    en_fe, vi_fe = EnglishSurfaceFrontend(wake_store), VietnameseSurfaceFrontend(wake_store)
    d_c = brain.cfg.preset.concept_vec_dim
    en_sent, vi_sent = "The flamingo is in the box.", "Con chim hồng hạc ở trong cái hộp."

    pre_en = en_fe.analyze(en_sent)
    assert next(t for t in pre_en.tokens if t.normalized == "flamingo").is_oov is True
    assert FLAMINGO_ID not in _all_concepts(pre_en) and FLAMINGO_ID not in _all_concepts(vi_fe.analyze(vi_sent))
    assert OTTER_ID not in _all_concepts(en_fe.analyze("The otter is near the river."))
    assert OTTER_ID not in _all_concepts(vi_fe.analyze("Con rái cá ở gần con sông."))

    epoch_before = wake_store.knowledge_epoch
    brain.feedback(Feedback(tick=1, reward=1.0, teach_payload=_flamingo_payload(wake_store, d_c)))
    _teach_otter(wake_store, d_c)
    assert wake_store.knowledge_epoch > epoch_before

    post_en = en_fe.analyze(en_sent)
    assert next(t for t in post_en.tokens if t.normalized == "flamingo").is_oov is False
    assert FLAMINGO_ID in _all_concepts(post_en)
    for variant in (vi_sent, unicodedata.normalize("NFD", vi_sent)):
        post_vi = vi_fe.analyze(variant)
        assert post_vi.normalized_text == normalize_nfc(variant) and FLAMINGO_ID in _all_concepts(post_vi)
        assert any(sp.surface == "chim hồng hạc" and any(c.concept_id == FLAMINGO_ID for c in sp.candidates) for sp in post_vi.spans)

    post_ot = en_fe.analyze("The otter is near the river.")
    assert next(t for t in post_ot.tokens if t.normalized == "otter").is_oov is False and OTTER_ID in _all_concepts(post_ot)
    assert OTTER_ID in _all_concepts(vi_fe.analyze("Con rái cá ở gần con sông."))

    # Non-zero inherited prototype from build_cand_concept_vecs despite stored v_c == 0
    enc = brain.model.concept_encoder
    vecs, cmask = post_en.build_cand_concept_vecs(lambda cid: enc.concept_prototype_d_c(wake_store, cid), concept_vec_dim=d_c, return_mask=True)
    idx = next(i for i, row in enumerate(post_en.cand_concept_ids) if FLAMINGO_ID in row)
    pos = post_en.cand_concept_ids[idx].index(FLAMINGO_ID)
    assert bool(cmask[idx, pos]) is True and np.all(np.isfinite(vecs[idx, pos])) and float(np.linalg.norm(vecs[idx, pos])) > 0.0


def test_tpr_slot_binding_and_pointer_copy_without_unk(wake_store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Bind CONCEPT:flamingo into SLOT_0 and SLOT_5 and copy via grammar-masked PointerGeneratorCoda."""
    _forbid_backward(monkeypatch)
    brain = _make_frozen_brain(wake_store, seed=11)
    digests, clones = _snapshot_weights(brain.model)
    enc, coda = brain.model.concept_encoder, brain.model.coda
    d, d_c, m_slots = brain.cfg.preset.d_model, brain.cfg.preset.concept_vec_dim, brain.cfg.structure.max_entity_slots

    brain.feedback(Feedback(tick=1, reward=1.0, teach_payload=_flamingo_payload(wake_store, d_c)))
    e_flam = enc.encode_concept_from_store(wake_store, FLAMINGO_ID)
    e_box = enc.encode_concept_from_store(wake_store, "CONCEPT:box")

    mods = torch.zeros((1, 2, enc.modifier_proj.in_features), dtype=torch.float32)
    mods[0, 0, 10] = 1.0  # ModifierFlag.DEF (1 << 10)
    pair = torch.stack([e_flam, e_box], dim=0).unsqueeze(0)
    b0 = enc.bind_slots(pair, torch.tensor([[0, 2]]), modifiers=mods)
    b5 = enc.bind_slots(pair, torch.tensor([[5, 2]]), modifiers=mods)
    assert torch.allclose(b5[0, 0], e_flam + enc.slot_embed(torch.tensor(5)) + enc.modifier_proj(mods[0, 0]), atol=1e-6)
    assert not torch.allclose(b0[0, 0], b5[0, 0])
    assert torch.allclose(b0[0, 0] - enc.slot_embed(torch.tensor(0)), b5[0, 0] - enc.slot_embed(torch.tensor(5)), atol=1e-6)

    dec_ids = torch.tensor([[coda.vocab.copy_slot_marker_id]], dtype=torch.long)
    for target_slot, other_slot in ((0, 2), (5, 2)):
        slot_concepts = {target_slot: FLAMINGO_ID, other_slot: "CONCEPT:box"}
        y_r, nm = torch.zeros((1, m_slots, d)), torch.zeros((1, m_slots), dtype=torch.bool)
        bound = b0 if target_slot == 0 else b5
        y_r[0, target_slot], y_r[0, other_slot] = bound[0, 0], bound[0, 1]
        nm[0, target_slot] = nm[0, other_slot] = True
        vm, pm = build_grammar_mask(coda.vocab, ["PTR_SLOT"], num_slots=m_slots, node_mask=nm)
        probe = coda(y_r, node_mask=nm, dec_input_ids=dec_ids, grammar_vocab_mask=vm, grammar_ptr_mask=pm)
        assert probe.probs_combined.dtype == torch.float32 and abs(float(probe.probs_combined.sum(-1).item()) - 1.0) < 1e-5
        assert torch.all(probe.probs_combined[0, 0, coda.vocab.vocab_size :][~nm[0]] == 0.0)

        q_ptr = F.normalize(F.linear(probe.decoder_hidden[0, 0].float(), coda.w_ptr.weight.float()), dim=0)
        y_al = y_r.clone()
        y_al[0, target_slot], y_al[0, other_slot] = y_al[0, target_slot] + 50.0 * q_ptr, y_al[0, other_slot] - 50.0 * q_ptr
        out = coda(y_al, node_mask=nm, dec_input_ids=dec_ids, grammar_vocab_mask=vm, grammar_ptr_mask=pm)
        p_ptr = torch.softmax(out.logits_ptr[0, 0], dim=-1)
        copied = int(p_ptr.argmax().item())
        assert copied == target_slot and float(p_ptr[target_slot].item()) > 0.99 and slot_concepts[copied] == FLAMINGO_ID
        assert abs(float(out.probs_combined.sum(-1).item()) - 1.0) < 1e-5

    # Separate Coda probe verifying high copy gate puts >0.95 combined prob mass on copied SLOT_5 (no <UNK>)
    pc = PointerGeneratorCoda(brain.cfg).eval()
    with torch.no_grad():
        pc.w_copy.bias.fill_(6.0)
        nm, yr = torch.zeros((1, m_slots), dtype=torch.bool), torch.zeros((1, m_slots, d))
        nm[0, 5], yr[0, 5] = True, b5[0, 0]
        vm, pm = build_grammar_mask(pc.vocab, ["PTR_SLOT"], num_slots=m_slots, node_mask=nm)
        pout = pc(yr, node_mask=nm, dec_input_ids=dec_ids, grammar_vocab_mask=vm, grammar_ptr_mask=pm)
        assert float(pout.probs_combined[0, 0, pc.vocab.vocab_size + 5].item()) > 0.95
        assert abs(float(pout.probs_combined.sum(-1).item()) - 1.0) < 1e-5

    _assert_weights_identical(brain.model, digests, clones)


def test_bilingual_en_vi_realization_and_slot_invariance(wake_store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """Realize location & taxonomic BinGraphs in EN and VI across arbitrary slots without leaks/UNK."""
    _forbid_backward(monkeypatch)
    brain = _make_frozen_brain(wake_store, seed=42)
    d_c = brain.cfg.preset.concept_vec_dim
    brain.feedback(Feedback(tick=1, reward=1.0, teach_payload=_flamingo_payload(wake_store, d_c)))
    _teach_otter(wake_store, d_c)
    realizer = SurfaceRealizer(wake_store)

    def _loc(s_slot: int, b_slot: int, p_slot: int, mods: int) -> BinGraph:
        return BinGraph(
            Domain.NL, Intent.ASSERT,
            (GraphNode(p_slot, NodeKind.EVENT_PRED, "CONCEPT:at_in", int(ModifierFlag.PRES)), GraphNode(s_slot, NodeKind.ENTITY, FLAMINGO_ID, mods), GraphNode(b_slot, NodeKind.ENTITY, "CONCEPT:box", int(ModifierFlag.DEF))),
            (GraphEdge(p_slot, s_slot, EdgeType.THEME), GraphEdge(p_slot, b_slot, EdgeType.LOCATION)),
        )

    for g in (_loc(0, 2, 1, int(ModifierFlag.DEF)), _loc(5, 9, 3, int(ModifierFlag.DEF))):
        en, vi = brain.realize_slot_graph(g, lang=Lang.EN), brain.realize_slot_graph(g, lang=Lang.VI)
        assert en == realizer.realize(g, lang=Lang.EN) == "The flamingo is in the box."
        assert vi == realizer.realize(g, lang=Lang.VI) == "Con chim hồng hạc ở trong cái hộp."
        assert vi == unicodedata.normalize("NFC", vi)
        assert all(tok not in txt for txt in (en, vi) for tok in ("CONCEPT:", "<UNK>"))

    g_pl = _loc(5, 9, 3, int(ModifierFlag.DEF | ModifierFlag.PLURAL))
    assert brain.realize_slot_graph(g_pl, lang=Lang.EN) == "The flamingos are in the box."
    assert brain.realize_slot_graph(g_pl, lang=Lang.VI) == "Các con chim hồng hạc ở trong cái hộp."

    g_isa_f = BinGraph(
        Domain.NL, Intent.ASSERT,
        (GraphNode(1, NodeKind.EVENT_PRED, "CONCEPT:be", int(ModifierFlag.PRES)), GraphNode(5, NodeKind.ENTITY, FLAMINGO_ID, int(ModifierFlag.INDEF)), GraphNode(8, NodeKind.ENTITY, "CONCEPT:bird", int(ModifierFlag.INDEF))),
        (GraphEdge(1, 5, EdgeType.THEME), GraphEdge(1, 8, EdgeType.IS_A)),
    )
    assert brain.realize_slot_graph(g_isa_f, lang=Lang.EN) == "A flamingo is a bird."
    vi_isa = brain.realize_slot_graph(g_isa_f, lang=Lang.VI)
    assert vi_isa == "Một con chim hồng hạc là một con chim." and vi_isa == normalize_nfc(vi_isa)

    # Vowel-initial novel EN noun verifies a/an agreement ("An otter is a mammal.")
    g_isa_o = BinGraph(
        Domain.NL, Intent.ASSERT,
        (GraphNode(0, NodeKind.EVENT_PRED, "CONCEPT:be", int(ModifierFlag.PRES)), GraphNode(5, NodeKind.ENTITY, OTTER_ID, int(ModifierFlag.INDEF)), GraphNode(7, NodeKind.ENTITY, "CONCEPT:mammal", int(ModifierFlag.INDEF))),
        (GraphEdge(0, 5, EdgeType.THEME), GraphEdge(0, 7, EdgeType.IS_A)),
    )
    assert brain.realize_slot_graph(g_isa_o, lang=Lang.EN) == "An otter is a mammal."
    assert brain.realize_slot_graph(g_isa_o, lang=Lang.VI) == "Một con rái cá là một động vật có vú."


def test_full_brain_respond_en_vi_with_wake_concept(wake_store: MemoryStore, monkeypatch: pytest.MonkeyPatch) -> None:
    """End-to-end frozen BinBrain.respond() on EN & VI inputs mentioning brand-new Wake concept."""
    _forbid_backward(monkeypatch)
    brain = _make_frozen_brain(wake_store, seed=42, force_no_abstain=True)
    digests, clones = _snapshot_weights(brain.model)
    d_c, st = brain.cfg.preset.concept_vec_dim, brain.cfg.structure

    brain.feedback(Feedback(tick=1, reward=1.0, teach_payload=_flamingo_payload(wake_store, d_c, include_fact=True)))
    cases = [
        ("The flamingo is in the box.", Lang.EN, "EN", 2, False),
        ("flamingo", Lang.EN, "EN", 3, True),
        ("Con chim hồng hạc ở trong cái hộp.", Lang.VI, "VI", 4, True),
        ("Con chim hồng hạc ở trong cái hộp.", Lang.NEUTRAL, "VI", 5, True),
    ]
    for text, lang_in, exp_lang, tick, require_slot in cases:
        action = brain.respond(Observation(text=text, lang=lang_in, domain=Domain.NL, tick=tick))
        action.validate(max_entity_slots=st.max_entity_slots, max_frame_depth=st.max_frame_depth)
        assert json.dumps(action.to_dict(), ensure_ascii=False)
        assert action.trace is not None and action.trace["lang"] == exp_lang
        assert all(math.isfinite(float(action.trace[k])) for k in ("p_known", "p_consistent", "p_grounded", "delta_state_norm"))
        assert all(math.isfinite(float(d)) for d in action.trace["state_deltas"])
        assert all(w not in action.trace["oov_tokens"] for w in ("flamingo", "hồng", "hạc"))
        assert brain._last_analysis is not None and FLAMINGO_ID in _all_concepts(brain._last_analysis)
        assert action.trace["retrieval_tier1_count"] >= 1
        if require_slot:
            assert FLAMINGO_ID in action.trace["slot_concepts"].values()

    _assert_weights_identical(brain.model, digests, clones)
