"""Tests for the 3-tier CxG & Top-Down MDL/Stitch Formula Inducer (§3.5)."""

from __future__ import annotations

import dataclasses
import inspect
import math
import shutil
from collections.abc import Iterator
from pathlib import Path

import pytest
import torch
from torch import nn

from src.learning.formula_inducer import (
    CorePatternSlot,
    DreamedExample,
    FormulaInducer,
    InducedCandidate,
    InductionResult,
    MdlScore,
    ObservedUtterance,
    RejectedCandidate,
    VerificationReport,
    compute_mdl_gain,
    detect_conflicts,
    merge_slot_sequences,
    strip_pragmatic_wrapper,
    surface_skeleton,
)
from src.learning.sleep_trainer import SleepTrainer, make_g0_sanity_config
from src.memory.store import MemoryStore
from src.representation.frames import FrameArgument, FrameEntity, SemanticFrame
from src.representation.graph import (
    EdgeType,
    Intent,
    Lang,
    ModifierFlag,
    NodeKind,
    validate_bin_graph,
)
from src.representation.oov import normalize_nfc
from src.representation.surface_common import (
    DEFAULT_LEXICON_CACHE_MAXSIZE,
    cached_get_concept,
    cached_lookup_irregular_inflected,
    cached_lookup_irregular_lemma,
    cached_lookup_lexicon_en,
    cached_lookup_lexicon_vi_exact,
    cached_lookup_lexicon_vi_no_accent,
    cached_lookup_surface_rows,
    clear_store_cache,
    get_store_cache,
)
from tests.conftest import make_base_model_config, make_seeded_store

_VI_PARTICLES = frozenset({"dạ", "ạ", "đấy", "nhé", "nhỉ", "à"})
_EN_WRAPPERS = frozenset({"well", "please", "right", "hey"})
_BAD_LEAKS = ("CONCEPT:", "FUNC:", "<UNK>", "{", "}")


@pytest.fixture(scope="module")
def _seed_template_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    """Seed once per module inside pytest tmp_path_factory; each test copies fresh DBs."""
    root = tmp_path_factory.mktemp("formula_inducer_seed")
    st = make_seeded_store(root, "tpl")
    st.close()
    return root / "tpl"


@pytest.fixture()
def seeded_store(tmp_path: Path, _seed_template_dir: Path) -> Iterator[MemoryStore]:
    """Isolated dual-SQLite WAL store under ``tmp_path`` (never touches ``data/``)."""
    sub = tmp_path / "store"
    sub.mkdir(parents=True, exist_ok=True)
    for fn in ("base_knowledge.db", "user_memory.db"):
        shutil.copy2(_seed_template_dir / fn, sub / fn)
    store = MemoryStore(sub / "base_knowledge.db", sub / "user_memory.db", model_config=make_base_model_config())
    try:
        yield store
    finally:
        store.close()


@pytest.fixture()
def inducer(seeded_store: MemoryStore) -> FormulaInducer:
    return FormulaInducer(seeded_store)


def _ent(cid: str, mod: int = int(ModifierFlag.DEF)) -> FrameEntity:
    return FrameEntity(cid, NodeKind.ENTITY, mod)


def _vi_loc(pred: str, subj: str, loc: str, *, role: EdgeType = EdgeType.THEME, pmod: int = int(ModifierFlag.PRES), smod: int = int(ModifierFlag.DEF)) -> SemanticFrame:
    return SemanticFrame(Intent.ASSERT, pred, pmod, arguments=(FrameArgument(role, _ent(subj, smod)), FrameArgument(EdgeType.LOCATION, _ent(loc))), target_lang=Lang.VI)


def _en_act(verb: str, agent: str, loc: str, *, intent: Intent = Intent.ASSERT, pmod: int = int(ModifierFlag.PRES)) -> SemanticFrame:
    return SemanticFrame(intent, verb, pmod, arguments=(FrameArgument(EdgeType.AGENT, _ent(agent)), FrameArgument(EdgeType.LOCATION, _ent(loc))), target_lang=Lang.EN)


def _vi_five_variants() -> list[ObservedUtterance]:
    """Five VI location utterances ordered with NEG before TOPIC to verify canonical sorting."""
    return [
        ObservedUtterance("Không ở trong phòng đấy.", Lang.VI, _vi_loc("CONCEPT:at_in", "CONCEPT:cat", "CONCEPT:room", pmod=int(ModifierFlag.PRES | ModifierFlag.NEG), smod=int(ModifierFlag.DEF | ModifierFlag.PRO_DROP)), episode_id="ep3"),
        ObservedUtterance("Dạ, con mèo ở trong cái hộp ạ.", Lang.VI, _vi_loc("CONCEPT:at_in", "CONCEPT:cat", "CONCEPT:box"), episode_id="ep1"),
        ObservedUtterance("Chó đã ở trên bàn nhé.", Lang.VI, _vi_loc("CONCEPT:at_on", "CONCEPT:dog", "CONCEPT:table", pmod=int(ModifierFlag.PAST), smod=int(ModifierFlag.INDEF)), episode_id="ep2"),
        ObservedUtterance("Quyển sách thì ở dưới cái bàn nhỉ.", Lang.VI, _vi_loc("CONCEPT:at_under", "CONCEPT:book", "CONCEPT:table", role=EdgeType.TOPIC), episode_id="ep4"),
        ObservedUtterance("Quả táo ở gần cái cốc à.", Lang.VI, _vi_loc("CONCEPT:at_near", "CONCEPT:apple", "CONCEPT:cup").to_bin_graph(), episode_id="ep5"),
    ]


def _en_three_inside() -> list[ObservedUtterance]:
    return [
        ObservedUtterance("Well, the cat sleeps inside the box, right.", Lang.EN, _en_act("CONCEPT:sleep", "CONCEPT:cat", "CONCEPT:box"), episode_id="en1"),
        ObservedUtterance("The dog eats inside the room.", Lang.EN, _en_act("CONCEPT:eat", "CONCEPT:dog", "CONCEPT:room"), episode_id="en2"),
        ObservedUtterance("The bird plays inside the house.", Lang.EN, _en_act("CONCEPT:play", "CONCEPT:bird", "CONCEPT:house"), episode_id="en3"),
    ]


# 1. Tier-1 Pragmatic Wrapper stripping (VI & EN)
def test_vi_pragmatic_wrapper_stripping_and_convergence(seeded_store: MemoryStore, inducer: FormulaInducer) -> None:
    """VI pragmatic wrappers strip cleanly and converge onto one core proposition."""
    variants = [
        "Dạ, con mèo ở trong cái hộp ạ.",
        "Con mèo ở trong cái hộp đấy.",
        "Con mèo ở trong cái hộp nhé.",
        "Con mèo ở trong cái hộp nhỉ.",
        "Con mèo ở trong cái hộp à.",
    ]
    cores: set[str] = set()
    for text in variants:
        core, wrappers = strip_pragmatic_wrapper(seeded_store, text, Lang.VI)
        assert inducer.strip_wrapper(text, Lang.VI) == (core, wrappers)
        assert len(wrappers) >= 1, f"Expected wrapper stripped from {text!r}"
        assert core == normalize_nfc(core)
        assert not ({w.strip(".,?!").lower() for w in core.split()} & _VI_PARTICLES)
        cores.add(core.strip(".,?!").lower())
    assert cores == {"con mèo ở trong cái hộp"}

    bare_core, bare_wraps = strip_pragmatic_wrapper(seeded_store, "Con mèo ở trong cái hộp.", Lang.VI)
    assert bare_wraps == () and bare_core == "Con mèo ở trong cái hộp."


def test_en_pragmatic_wrapper_stripping(seeded_store: MemoryStore) -> None:
    """EN outer discourse markers (well, please, right, hey) strip cleanly."""
    c_wr, w_wr = strip_pragmatic_wrapper(seeded_store, "Well, the cat is in the box, right?", Lang.EN)
    c_pl, w_pl = strip_pragmatic_wrapper(seeded_store, "Please open the box!", Lang.EN)
    c_hy, w_hy = strip_pragmatic_wrapper(seeded_store, "Hey, the dog is on the table.", Lang.EN)
    assert len(w_wr) >= 2 and len(w_pl) >= 1 and len(w_hy) >= 1
    for core in (c_wr, c_pl, c_hy):
        assert not ({t.strip(".,?!").lower() for t in core.split()} & _EN_WRAPPERS)
    assert "cat is in the box" in c_wr.lower() and "open the box" in c_pl.lower() and "dog is on the table" in c_hy.lower()


# 2. Optional slot '?' unification & EN vs VI differentiation
def test_vi_unification_optional_slots_prefix_order_and_classifiers(seeded_store: MemoryStore, inducer: FormulaInducer) -> None:
    """Five heterogeneous VI utterances unify into one CxG pattern with canonical optional slots."""
    utts = _vi_five_variants()
    slots0, wraps0, punct0, core_n0 = inducer.abstract_utterance(utts[1])
    assert len(slots0) == 4 and len(wraps0) >= 1 and punct0 == "." and core_n0 >= 5
    assert merge_slot_sequences([]) == ()

    res = inducer.induce_candidates(utts, persist=False)
    assert isinstance(res, InductionResult) and res.total_examples == 5 and len(res.admitted) == 1 and res.rejected == ()
    cand = res.admitted[0]
    assert isinstance(cand, InducedCandidate) and cand.candidate_id is None and cand.match_count == 5 and cand.status == "CANDIDATE"
    assert len(cand.stripped_wrappers) == 5

    literals = {(s.text or "").lower() for s in cand.pattern if s.kind == "literal"}
    assert not (literals & _VI_PARTICLES) and {"ở", "thì"} <= literals

    idx = {
        "topic": next(i for i, s in enumerate(cand.pattern) if s.kind == "slot" and s.role == "TOPIC"),
        "thi": next(i for i, s in enumerate(cand.pattern) if s.kind == "literal" and s.text == "thì"),
        "theme": next(i for i, s in enumerate(cand.pattern) if s.kind == "slot" and s.role == "THEME"),
        "tense": next(i for i, s in enumerate(cand.pattern) if s.kind == "aux" and s.aux_type == "tense_vi"),
        "neg": next(i for i, s in enumerate(cand.pattern) if s.kind == "neg" and s.style == "vi_khong"),
    }
    assert idx["topic"] < idx["thi"] < idx["theme"] < idx["tense"] < idx["neg"], cand.pattern_notation()
    assert all(cand.pattern[pos].optional for pos in idx.values())
    assert cand.pattern[idx["thi"]].requires_role == "TOPIC"

    loc_slot = next(s for s in cand.pattern if s.kind == "slot" and s.role == "LOCATION")
    pred_slot = next(s for s in cand.pattern if s.kind == "pred")
    assert not loc_slot.optional and not pred_slot.optional and pred_slot.pos == "PREP"
    for s in cand.pattern:
        if s.kind == "slot" and s.pos == "NP":
            assert s.classifier == "auto"
        assert CorePatternSlot.from_realizer_dict(s.to_realizer_dict()) == s
    assert "cls=auto" in cand.pattern_notation()

    # Regression (#69.1): multi-token VI spatial lexicon entry ("ở trong") must NOT emit duplicate "ở"
    seeded_store.upsert_lexicon_vi("ở trong", "ADP", "CONCEPT:at_in", is_compound=True, syllable_count=2)
    mt_slots, _, _, _ = inducer.abstract_utterance(
        ObservedUtterance("Con mèo ở trong cái hộp.", Lang.VI, _vi_loc("CONCEPT:at_in", "CONCEPT:cat", "CONCEPT:box"))
    )
    assert [s.notation() for s in mt_slots] == ['{THEME:NP, cls=auto}', '"ở"', '{PRED:PREP}', '{LOCATION:NP, cls=auto}']


def test_en_morphosyntactic_agreement_and_multi_verb_generalization(inducer: FormulaInducer) -> None:
    """EN patterns encode agreement metadata (num/tense/agr) and generalize across verbs."""
    res = inducer.induce_candidates(_en_three_inside(), persist=False)
    assert len(res.admitted) == 1 and res.rejected == ()
    cand = res.admitted[0]
    assert cand.match_count == 3 and cand.mdl_score.delta_l > 0.0 and cand.frame_template["predicates"] == []
    assert surface_skeleton(cand.pattern) == ("SLOT:NP", "PRED:VERB", "LIT:inside", "SLOT:NP")

    agent_slot = next(s for s in cand.pattern if s.kind == "slot" and s.role == "AGENT")
    pred_slot = next(s for s in cand.pattern if s.kind == "pred")
    assert agent_slot.classifier == "none" and agent_slot.morph_agreement == "num=agree"
    assert pred_slot.agree_role == "AGENT" and pred_slot.form == "finite" and pred_slot.morph_agreement == "tense=T,agr=AGENT"
    assert all(CorePatternSlot.from_realizer_dict(s.to_realizer_dict()) == s for s in cand.pattern)

    neg_utt = ObservedUtterance("The cat does not sleep inside the box.", Lang.EN, _en_act("CONCEPT:sleep", "CONCEPT:cat", "CONCEPT:box", pmod=int(ModifierFlag.PRES | ModifierFlag.NEG)))
    neg_slots, _, _, _ = inducer.abstract_utterance(neg_utt)
    assert any(s.kind == "neg" and s.style == "en_do_not" and s.optional for s in neg_slots)
    assert any(s.kind == "pred" and s.form == "base" for s in neg_slots)


# 3. Top-Down Stitch MDL scoring (delta_L > 0) & rejections
def test_mdl_scoring_positive_vs_negative_and_thresholds(inducer: FormulaInducer) -> None:
    """Repeated patterns yield positive delta_L; sparse/trivial/duplicate groups are rejected."""
    vi_cand = inducer.induce_candidates(_vi_five_variants(), persist=True, created_tick=1).admitted[0]
    en_cand = inducer.induce_candidates(_en_three_inside(), persist=True, created_tick=2).admitted[0]
    for cand in (vi_cand, en_cand):
        ms = cand.mdl_score
        assert isinstance(ms, MdlScore) and ms.delta_l > 0.0 and ms.conflict_count == 0
        assert math.isclose(ms.delta_l, ms.savings_bits - ms.rule_cost_bits, abs_tol=1e-6)

    assert compute_mdl_gain(["Cat sleeps inside box."], en_cand.pattern).delta_l < 0.0
    assert compute_mdl_gain(["The cat sleeps inside the box."], en_cand.pattern).delta_l <= 0.0
    assert compute_mdl_gain(["Con mèo ở trong cái hộp."], vi_cand.pattern).delta_l < 0.0
    m_int = compute_mdl_gain([6, 6, 6], en_cand.pattern)
    m_map = compute_mdl_gain([{"core_token_count": 6, "filled_open": 3}] * 3, en_cand.pattern)
    assert m_int.delta_l == m_map.delta_l and m_int.delta_l > 0.0
    assert compute_mdl_gain(_en_three_inside(), en_cand.pattern).delta_l > 0.0

    low = inducer.induce_candidates(_en_three_inside()[:2], persist=False)
    assert not low.admitted and isinstance(low.rejected[0], RejectedCandidate) and low.rejected[0].reason == "below_min_count"

    trivial = [ObservedUtterance(w, Lang.EN, SemanticFrame(Intent.ASSERT, None, 0, arguments=(FrameArgument(EdgeType.THEME, _ent(cid, 0)),), target_lang=Lang.EN)) for w, cid in (("cat.", "CONCEPT:cat"), ("dog.", "CONCEPT:dog"), ("bird.", "CONCEPT:bird"))]
    r_triv = inducer.induce_candidates(trivial, persist=False)
    assert not r_triv.admitted and r_triv.rejected[0].reason == "non_positive_mdl" and r_triv.rejected[0].mdl_score.delta_l <= 0.0

    empty = [ObservedUtterance("...", Lang.EN, SemanticFrame(Intent.ASSERT, None, 0, target_lang=Lang.EN)) for _ in range(3)]
    assert inducer.induce_candidates(empty, persist=False).rejected[0].reason == "empty_pattern"

    dup = inducer.induce_candidates(_vi_five_variants(), persist=True, created_tick=3)
    assert not dup.admitted and dup.rejected[0].reason == "duplicate_existing"
    assert len(inducer.induce_candidates(_vi_five_variants(), persist=False, skip_duplicates=False).admitted) == 1

    with pytest.raises(TypeError):
        compute_mdl_gain([True], en_cand.pattern)
    for kw in ({"conflict_count": True}, {"conflict_count": -1}, {"lambda_amb": float("nan")}):
        with pytest.raises(ValueError):
            compute_mdl_gain(["a b c"], en_cand.pattern, **kw)  # type: ignore[arg-type]


# 4. Conflict detection & rejection
def test_conflict_detection_and_rejection_not_persisted(seeded_store: MemoryStore, inducer: FormulaInducer) -> None:
    """Identical surface skeleton with conflicting intent/roles is penalized, rejected, and not persisted."""
    conf_utts = [
        ObservedUtterance("The cat sleeps outside the box.", Lang.EN, _en_act("CONCEPT:sleep", "CONCEPT:cat", "CONCEPT:box")),
        ObservedUtterance("The dog eats outside the room.", Lang.EN, _en_act("CONCEPT:eat", "CONCEPT:dog", "CONCEPT:room")),
        ObservedUtterance("The bird plays outside the house.", Lang.EN, _en_act("CONCEPT:play", "CONCEPT:bird", "CONCEPT:house")),
        ObservedUtterance("The cat sleeps outside the box?", Lang.EN, _en_act("CONCEPT:sleep", "CONCEPT:cat", "CONCEPT:box", intent=Intent.ASK_YN)),
    ]
    res = inducer.induce_candidates(conf_utts, persist=True, lambda_amb=100.0)
    assert res.admitted == () and seeded_store.list_induction_candidates(status=("CANDIDATE", "VERIFIED", "REJECTED")) == []
    conf_rej = [r for r in res.rejected if r.reason == "surface_conflict"]
    assert len(conf_rej) == 1 and conf_rej[0].mdl_score.conflict_count >= 1 and conf_rej[0].mdl_score.delta_l < 0.0

    p_ap = (CorePatternSlot("slot", role="AGENT", pos="NP"), CorePatternSlot("pred", pos="VERB"), CorePatternSlot("slot", role="PATIENT", pos="NP"))
    p_pa = (CorePatternSlot("slot", role="PATIENT", pos="NP"), CorePatternSlot("pred", pos="VERB"), CorePatternSlot("slot", role="AGENT", pos="NP"))
    d_ap, d_pa = [s.to_realizer_dict() for s in p_ap], [s.to_realizer_dict() for s in p_pa]
    assert detect_conflicts(p_ap, Intent.ASSERT, "ACTION", [{"intent": "ASSERT", "pattern": d_pa}], []) == 1
    assert detect_conflicts(p_ap, Intent.ASSERT, "ACTION", [], [{"intent": "ASSERT", "status": "SEED", "pattern": d_ap, "frame_template": {"predicates": ["CONCEPT:have"]}}]) == 1
    assert detect_conflicts(p_ap, Intent.ASSERT, "ACTION", [], [{"intent": "ASK_YN", "status": "REJECTED", "pattern": d_ap, "frame_template": {}}]) == 0
    assert detect_conflicts(p_ap, Intent.ASSERT, "ACTION", [], [{"intent": "ASSERT", "status": "SEED", "pattern": d_ap, "frame_template": {"predicates": []}}]) == 0
    with pytest.raises(TypeError):
        detect_conflicts(p_ap, Intent.ASSERT, "ACTION", [conf_utts[0]], [])


# 5. Strict NO auto-promotion
def test_strict_no_auto_promotion_on_induction(seeded_store: MemoryStore, inducer: FormulaInducer) -> None:
    """Admitted constructions enter induction_candidates strictly as CANDIDATE, never VERIFIED."""
    dry = inducer.induce_candidates(_en_three_inside(), persist=False)
    assert len(dry.admitted) == 1 and dry.admitted[0].candidate_id is None and inducer.list_candidates() == []

    res = inducer.induce_candidates(_vi_five_variants() + _en_three_inside(), persist=True, created_tick=5)
    assert len(res.admitted) == 2 and all(c.status == "CANDIDATE" and c.candidate_id is not None for c in res.admitted)
    assert seeded_store.get_constructions(status=("VERIFIED",)) == []
    rows = inducer.list_candidates(status="CANDIDATE")
    assert len(rows) == 2 and all(r["status"] == "CANDIDATE" and r["promoted_construction_id"] is None for r in rows)


# 6. Round-trip verification (>= 95% on 20 combos) & manual approve/reject
def test_verify_candidate_roundtrip_promote_and_hold(seeded_store: MemoryStore, inducer: FormulaInducer) -> None:
    """Valid EN & VI candidates achieve >= 95% on 20 seeded round-trips; promote_on_pass toggles promotion."""
    vi_id = inducer.induce_candidates(_vi_five_variants(), persist=True).admitted[0].candidate_id
    en_id = inducer.induce_candidates(_en_three_inside(), persist=True).admitted[0].candidate_id
    assert vi_id is not None and en_id is not None

    assert inspect.signature(FormulaInducer.verify_candidate).parameters["promote_on_pass"].default is False
    hold_default = inducer.verify_candidate(vi_id, seed=42, updated_tick=9)
    assert isinstance(hold_default, VerificationReport) and not hold_default.promoted and hold_default.reason == "passed_not_promoted"
    assert seeded_store.get_constructions(status=("VERIFIED",)) == []

    hold1 = inducer.verify_candidate(vi_id, seed=42, promote_on_pass=False, updated_tick=10)
    hold2 = inducer.verify_candidate(vi_id, seed=42, promote_on_pass=False, updated_tick=11)
    assert isinstance(hold1, VerificationReport) and not hold1.promoted and hold1.reason == "passed_not_promoted"
    assert hold1.samples_tested == 20 and hold1.roundtrip_acc >= 0.95
    assert (hold1.passed_samples, hold1.roundtrip_acc) == (hold2.passed_samples, hold2.roundtrip_acc)
    assert seeded_store.get_constructions(status=("VERIFIED",)) == []

    rep_vi = inducer.verify_candidate(vi_id, seed=42, promote_on_pass=True, updated_tick=12)
    rep_en = inducer.verify_candidate(en_id, seed=42, promote_on_pass=True, updated_tick=13)
    assert rep_vi.promoted and rep_vi.samples_tested == 20 and rep_vi.roundtrip_acc >= 0.95 and rep_vi.construction_id
    assert rep_en.promoted and rep_en.samples_tested == 20 and rep_en.roundtrip_acc >= 0.95 and rep_en.construction_id
    assert seeded_store.get_construction(rep_vi.construction_id)["status"] == "VERIFIED"
    assert seeded_store.get_construction(rep_en.construction_id)["status"] == "VERIFIED"

    again = inducer.verify_candidate(vi_id)
    assert again.promoted and again.reason == "already_verified" and again.construction_id == rep_vi.construction_id


def test_verify_candidate_broken_pattern_reject_manual_approve_and_custom_cfg(seeded_store: MemoryStore, inducer: FormulaInducer) -> None:
    """Broken patterns fail round-trip; reject/approve & custom MemoryConfig overrides work strictly."""
    bad_lit = seeded_store.add_induction_candidate("EN", "ASSERT", [{"kind": "literal", "text": "{BAD}", "optional": False}], frame_template={"punctuation": "."}, match_count=5, conflicts=0, mdl_gain=40.0, status="CANDIDATE")
    bad_role = seeded_store.add_induction_candidate("EN", "ASSERT", [{"kind": "slot", "role": "NONEXISTENT_ROLE", "pos": "NP", "optional": False}], frame_template={"punctuation": "."}, match_count=5, conflicts=0, mdl_gain=40.0, status="CANDIDATE")
    for cid in (bad_lit, bad_role):
        rep = inducer.verify_candidate(cid, updated_tick=20)
        assert not rep.promoted and rep.roundtrip_acc == 0.0 and rep.reason == "below_roundtrip_accuracy"
    assert seeded_store.get_constructions(status=("VERIFIED",)) == []

    inducer.reject_candidate(bad_lit, updated_tick=21)
    assert all(r["candidate_id"] != bad_lit for r in inducer.list_candidates())
    assert [r["candidate_id"] for r in inducer.list_candidates(status="REJECTED")] == [bad_lit]
    rep_rej = inducer.verify_candidate(bad_lit)
    assert not rep_rej.promoted and rep_rej.reason == "candidate_rejected"

    manual_id = seeded_store.add_induction_candidate("EN", "ASSERT", [{"kind": "literal", "text": "hello world", "optional": False}], frame_template={"punctuation": "."}, match_count=1, conflicts=0, mdl_gain=1.0, status="CANDIDATE")
    assert seeded_store.get_construction(inducer.approve_candidate(manual_id, updated_tick=22))["status"] == "VERIFIED"

    # Regression (#69.2): falsy roundtrip_acc=0.0 must NOT be reported as 1.0 when already VERIFIED
    zero_id = seeded_store.add_induction_candidate("EN", "ASSERT", [{"kind": "literal", "text": "{BAD2}", "optional": False}], frame_template={"punctuation": "."}, match_count=5, conflicts=0, mdl_gain=20.0, status="CANDIDATE")
    rep_z0 = inducer.verify_candidate(zero_id, updated_tick=22)
    assert not rep_z0.promoted and rep_z0.roundtrip_acc == 0.0 and rep_z0.samples_tested == 20
    inducer.approve_candidate(zero_id, force=True, updated_tick=22)
    rep_zv = inducer.verify_candidate(zero_id)
    assert rep_zv.promoted and rep_zv.reason == "already_verified" and rep_zv.roundtrip_acc == 0.0 and rep_zv.samples_tested == 20 and rep_zv.passed_samples == 0

    en_cand = inducer.induce_candidates(_en_three_inside(), persist=False).admitted[0]
    custom_cfg = dataclasses.replace(seeded_store.memory_config, formula_induction_min_count=2, formula_auto_verify_samples=5, formula_auto_verify_accuracy=0.80)
    custom_mcfg = dataclasses.replace(seeded_store.model_config, memory=custom_cfg)
    low_id = seeded_store.add_induction_candidate("EN", "ASSERT", en_cand.pattern_dicts(), frame_template=en_cand.frame_template, match_count=2, conflicts=0, mdl_gain=20.0, status="CANDIDATE")
    with MemoryStore(seeded_store.base_db_path, seeded_store.user_db_path, model_config=custom_mcfg) as custom_store:
        rep_custom = FormulaInducer(custom_store, custom_cfg).verify_candidate(low_id, promote_on_pass=True, updated_tick=23)
    assert rep_custom.promoted and rep_custom.samples_tested == 5

    with pytest.raises(KeyError):
        inducer.verify_candidate(999_999)
    for fn in (lambda: inducer.verify_candidate(True), lambda: inducer.approve_candidate(False), lambda: inducer.reject_candidate(True), lambda: inducer.verify_candidate(bad_role, min_accuracy=float("nan"))):
        with pytest.raises(ValueError):
            fn()


# 7. Dreaming (dream_examples)
def test_dream_examples_empty_fallback_validity_wrappers_and_usage(seeded_store: MemoryStore, inducer: FormulaInducer) -> None:
    """Dreaming returns [] before promotion, generates valid NFC/graph utterances, and tracks usage."""
    assert inducer.dream_examples(count=8, include_seed_fallback=False) == [] and inducer.dream_examples(count=0) == []
    for bad_cnt in (-1, True):
        with pytest.raises(ValueError):
            inducer.dream_examples(count=bad_cnt)

    fb = inducer.dream_examples(Lang.VI, count=4, include_seed_fallback=True, track_usage=False, seed=11)
    assert len(fb) == 4 and all(isinstance(d, DreamedExample) and d.lang == Lang.VI for d in fb)

    vi_id = inducer.induce_candidates(_vi_five_variants(), persist=True).admitted[0].candidate_id
    en_id = inducer.induce_candidates(_en_three_inside(), persist=True).admitted[0].candidate_id
    assert vi_id is not None and en_id is not None
    rep_vi = inducer.verify_candidate(vi_id, seed=42, promote_on_pass=True)
    rep_en = inducer.verify_candidate(en_id, seed=42, promote_on_pass=True)
    assert rep_vi.construction_id and rep_en.construction_id

    d_a = inducer.dream_examples(count=6, statuses=("VERIFIED",), attach_wrappers=False, track_usage=False, seed=7)
    d_b = inducer.dream_examples(count=6, statuses=("VERIFIED",), attach_wrappers=False, track_usage=False, seed=7)
    assert [d.text for d in d_a] == [d.text for d in d_b]
    assert seeded_store.get_construction(rep_vi.construction_id)["usage_count"] == 0
    assert seeded_store.get_construction(rep_en.construction_id)["usage_count"] == 0

    dreams = inducer.dream_examples(count=12, statuses="VERIFIED", attach_wrappers=True, track_usage=True, seed=7)
    assert len(dreams) == 12 and {d.lang for d in dreams} == {Lang.EN, Lang.VI} and any(d.pragmatic_wrapper_ids for d in dreams)
    for d in dreams:
        assert d.text == normalize_nfc(d.text) and not any(bad in d.text for bad in _BAD_LEAKS)
        validate_bin_graph(d.graph)

    exp_vi = sum(1 for d in dreams if d.construction_id == rep_vi.construction_id)
    exp_en = sum(1 for d in dreams if d.construction_id == rep_en.construction_id)
    assert seeded_store.get_construction(rep_vi.construction_id)["usage_count"] == exp_vi
    assert seeded_store.get_construction(rep_en.construction_id)["usage_count"] == exp_en
    assert exp_vi + exp_en == 12

    for lg in (Lang.EN, Lang.VI):
        sd = inducer.dream_examples(lg, count=16, statuses=("SEED",), track_usage=False, seed=99)
        assert len(sd) == 16 and all(d.text == normalize_nfc(d.text) and not any(b in d.text for b in _BAD_LEAKS) for d in sd)


# 8. Regression rollback (> 2%) & SleepTrainer contract cross-check
def test_verify_candidate_regression_rollback_and_exception_safety(seeded_store: MemoryStore, inducer: FormulaInducer) -> None:
    """verify_candidate auto-rolls back when drop > 0.02 or regression_eval_fn raises."""
    assert math.isclose(inducer.memory_config.regression_max_drop, 0.02, abs_tol=1e-12)
    vi_id = inducer.induce_candidates(_vi_five_variants(), persist=True).admitted[0].candidate_id
    assert vi_id is not None

    epoch_before = seeded_store.knowledge_epoch
    rep_drop = inducer.verify_candidate(vi_id, promote_on_pass=True, baseline_score=0.95, regression_eval_fn=lambda: 0.90, updated_tick=30)
    assert not rep_drop.promoted and rep_drop.reason.startswith("regression_rollback(") and rep_drop.construction_id is None
    assert rep_drop.regression_drop is not None and math.isclose(rep_drop.regression_drop, 0.05, abs_tol=1e-9)
    assert seeded_store.get_constructions(status=("VERIFIED",)) == []
    row = next(r for r in inducer.list_candidates() if r["candidate_id"] == vi_id)
    assert row["status"] == "CANDIDATE" and row["promoted_construction_id"] is None and seeded_store.knowledge_epoch > epoch_before

    scores = [0.95, 0.92]
    rep_imp = inducer.verify_candidate(vi_id, promote_on_pass=True, regression_eval_fn=lambda _st: scores.pop(0), updated_tick=31)
    assert not rep_imp.promoted and rep_imp.reason.startswith("regression_rollback(") and seeded_store.get_constructions(status=("VERIFIED",)) == []

    def _boom(_st: MemoryStore) -> float:
        raise RuntimeError("synthetic regression eval failure")

    with pytest.raises(RuntimeError, match="synthetic regression eval failure"):
        inducer.verify_candidate(vi_id, promote_on_pass=True, baseline_score=0.95, regression_eval_fn=_boom, updated_tick=32)
    assert seeded_store.get_constructions(status=("VERIFIED",)) == []
    assert next(r for r in inducer.list_candidates() if r["candidate_id"] == vi_id)["status"] == "CANDIDATE"

    with pytest.raises(ValueError):
        inducer.verify_candidate(vi_id, promote_on_pass=True, baseline_score=float("inf"), regression_eval_fn=lambda: 0.95)
    with pytest.raises(ValueError):
        inducer.verify_candidate(vi_id, promote_on_pass=True, baseline_score=True, regression_eval_fn=lambda: 0.95)  # type: ignore[arg-type]

    # P1 #21: 0.90 - 0.879 = 0.021 > 0.02 rolls back, while exact IEEE-754 0.90 - 0.88 (0.020000000000000018) passes
    rep_over = inducer.verify_candidate(vi_id, promote_on_pass=True, baseline_score=0.90, regression_eval_fn=lambda: 0.879, updated_tick=33)
    assert not rep_over.promoted and rep_over.reason.startswith("regression_rollback(")
    rep_exact = inducer.verify_candidate(vi_id, promote_on_pass=True, baseline_score=0.90, regression_eval_fn=lambda: 0.88, updated_tick=34)
    assert rep_exact.promoted and rep_exact.construction_id is not None
    assert seeded_store.get_construction(rep_exact.construction_id)["status"] == "VERIFIED"


def test_sleep_trainer_induction_and_rollback_contract_parity(seeded_store: MemoryStore, inducer: FormulaInducer) -> None:
    """SleepTrainer shares the 0.02 rollback gate: skips induction on rollback, persists CANDIDATE on pass."""
    torch.manual_seed(0)
    tiny_model = nn.Linear(4, 2)
    w_before, b_before = tiny_model.weight.detach().clone(), tiny_model.bias.detach().clone()
    cfg = make_g0_sanity_config(seeded_store.model_config, preset="bin-nano", profile="cpu-debug")
    trainer = SleepTrainer(tiny_model, cfg, device="cpu", enable_cbp=False, total_steps=4)

    rb = trainer.run_sleep_cycle(
        "standard", batch_iter=[torch.ones(2, 4)], loss_fn=lambda m, b: (m(b) ** 2).mean(),
        formula_inducer=inducer, induction_examples=_vi_five_variants(), induction_persist=True,
        baseline_score=0.95, regression_eval_fn=lambda _m: 0.90, steps_override=1,
        save_checkpoints=False, log_metrics=False,
    )
    assert rb.rolled_back is True and rb.regression_gate.ran is True and rb.regression_gate.passed is False
    assert math.isclose(rb.regression_gate.max_allowed_drop, inducer.memory_config.regression_max_drop, abs_tol=1e-12)
    assert torch.equal(tiny_model.weight.detach(), w_before) and torch.equal(tiny_model.bias.detach(), b_before)
    assert rb.induction_result is None and inducer.list_candidates() == []
    assert seeded_store.get_constructions(status=("VERIFIED",)) == []

    ok = trainer.run_sleep_cycle(
        "standard", batch_iter=[torch.ones(2, 4)], loss_fn=lambda m, b: (m(b) ** 2).mean(),
        formula_inducer=inducer, induction_examples=_vi_five_variants(), induction_persist=True,
        baseline_score=0.95, regression_eval_fn=lambda _m: 0.94, steps_override=1,
        save_checkpoints=False, log_metrics=False,
    )
    assert ok.rolled_back is False and ok.regression_gate.passed is True
    assert isinstance(ok.induction_result, InductionResult) and len(ok.induction_result.admitted) == 1
    assert ok.induction_result.admitted[0].status == "CANDIDATE"
    assert len(inducer.list_candidates(status="CANDIDATE")) == 1
    assert seeded_store.get_constructions(status=("VERIFIED",)) == []


# 9. P1 #22, #23, #10 & P2 targeted regressions
def test_optional_slot_conflict_expansion_and_rt_strictness(inducer: FormulaInducer) -> None:
    """Optional-slot collisions are detected (P1 #22) and _check_rt enforces boundaries, order, and EN agr (P1 #23)."""
    vi_opt = (CorePatternSlot("slot", optional=True, role="THEME", pos="NP", classifier="auto"), CorePatternSlot("literal", text="ở"), CorePatternSlot("pred", pos="PREP"), CorePatternSlot("slot", role="LOCATION", pos="NP", classifier="auto"))
    vi_req_theme = tuple(dataclasses.replace(s, optional=False) for s in vi_opt)
    vi_req_pat = (CorePatternSlot("slot", role="PATIENT", pos="NP"), *vi_opt[1:])
    assert detect_conflicts(vi_opt, Intent.ASSERT, "SPATIAL", [{"intent": "ASK_YN", "pattern": [s.to_realizer_dict() for s in vi_req_theme]}], []) >= 1
    assert detect_conflicts(vi_opt, Intent.ASSERT, "SPATIAL", [{"intent": "ASSERT", "pattern": [s.to_realizer_dict() for s in vi_req_pat]}], []) >= 1
    assert detect_conflicts(vi_opt, Intent.ASSERT, "SPATIAL", [{"intent": "ASSERT", "pattern": [s.to_realizer_dict() for s in vi_req_theme]}], []) == 0
    many_opt = tuple(CorePatternSlot("literal", optional=True, text=f"m{i}") for i in range(8)) + (CorePatternSlot("slot", role="THEME", pos="NP"),)
    assert detect_conflicts(many_opt, Intent.ASSERT, None, [{"intent": "ASK_YN", "pattern": [CorePatternSlot("literal", text="m3").to_realizer_dict(), CorePatternSlot("slot", role="THEME", pos="NP").to_realizer_dict()]}], []) == 1

    # Word-boundary literal matching: "at" must NOT match substring inside "cat"
    pat_at = (CorePatternSlot("slot", role="THEME", pos="NP"), CorePatternSlot("aux", aux_type="be", agree_role="THEME"), CorePatternSlot("literal", text="at"), CorePatternSlot("slot", role="LOCATION", pos="NP"))
    f_loc = SemanticFrame(Intent.ASSERT, "CONCEPT:be", int(ModifierFlag.PRES), arguments=(FrameArgument(EdgeType.THEME, _ent("CONCEPT:cat")), FrameArgument(EdgeType.LOCATION, _ent("CONCEPT:box"))), target_lang=Lang.EN)
    assert inducer._check_rt(f_loc, "The cat is at the box.", Lang.EN, pat_at, {"punctuation": "."}) is True
    assert inducer._check_rt(f_loc, "The cat is near the box.", Lang.EN, pat_at, {"punctuation": "."}) is False

    # Ordered monotonic positions: rejects role swap and scrambled order
    pat_in = (CorePatternSlot("slot", role="THEME", pos="NP"), CorePatternSlot("aux", aux_type="be", agree_role="THEME"), CorePatternSlot("pred", pos="PREP"), CorePatternSlot("slot", role="LOCATION", pos="NP"))
    f_in = SemanticFrame(Intent.ASSERT, "CONCEPT:at_in", int(ModifierFlag.PRES), arguments=(FrameArgument(EdgeType.THEME, _ent("CONCEPT:cat")), FrameArgument(EdgeType.LOCATION, _ent("CONCEPT:box"))), target_lang=Lang.EN)
    assert inducer._check_rt(f_in, "The cat is in the box.", Lang.EN, pat_in, {"punctuation": "."}) is True
    assert inducer._check_rt(f_in, "The box is in the cat.", Lang.EN, pat_in, {"punctuation": "."}) is False
    assert inducer._check_rt(f_in, "The box the cat in is.", Lang.EN, pat_in, {"punctuation": "."}) is False
    assert inducer._check_rt(f_in, "The cat are in the box.", Lang.EN, pat_in, {"punctuation": "."}) is False

    # EN present-tense finite verb agreement (rejects bare singular & -s plural)
    pat_v = inducer.induce_candidates(_en_three_inside(), persist=False).admitted[0].pattern
    f_sg = _en_act("CONCEPT:sleep", "CONCEPT:cat", "CONCEPT:box")
    f_pl = SemanticFrame(Intent.ASSERT, "CONCEPT:sleep", int(ModifierFlag.PRES), arguments=(FrameArgument(EdgeType.AGENT, _ent("CONCEPT:cat", int(ModifierFlag.DEF | ModifierFlag.PLURAL))), FrameArgument(EdgeType.LOCATION, _ent("CONCEPT:box"))), target_lang=Lang.EN)
    f_past = _en_act("CONCEPT:sleep", "CONCEPT:cat", "CONCEPT:box", pmod=int(ModifierFlag.PAST))
    assert inducer._check_rt(f_sg, "The cat sleeps inside the box.", Lang.EN, pat_v, {"punctuation": "."}) is True
    assert inducer._check_rt(f_sg, "The cat sleep inside the box.", Lang.EN, pat_v, {"punctuation": "."}) is False
    assert inducer._check_rt(f_pl, "The cats sleep inside the box.", Lang.EN, pat_v, {"punctuation": "."}) is True
    assert inducer._check_rt(f_pl, "The cats sleeps inside the box.", Lang.EN, pat_v, {"punctuation": "."}) is False
    assert inducer._check_rt(f_past, "The cat slept inside the box.", Lang.EN, pat_v, {"punctuation": "."}) is True


def test_strict_bool_float_wrapper_mdl_and_atomic_persist(seeded_store: MemoryStore, inducer: FormulaInducer, monkeypatch: pytest.MonkeyPatch) -> None:
    """Reject bool float args, strip wrappers when store= is passed to compute_mdl_gain, and persist atomically."""
    en_pat = inducer.induce_candidates(_en_three_inside(), persist=False).admitted[0].pattern
    with pytest.raises(ValueError):
        compute_mdl_gain(["a b c"], en_pat, lambda_amb=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        inducer.induce_candidates([], lambda_amb=True)  # type: ignore[arg-type]
    cid = seeded_store.add_induction_candidate("EN", "ASSERT", [s.to_realizer_dict() for s in en_pat], frame_template={"punctuation": "."}, match_count=3, conflicts=0, mdl_gain=20.0, status="CANDIDATE")
    with pytest.raises(ValueError):
        inducer.verify_candidate(cid, min_accuracy=True)  # type: ignore[arg-type]

    wrapped = [ObservedUtterance("Dạ, con mèo ở trong cái hộp ạ.", Lang.VI, _vi_loc("CONCEPT:at_in", "CONCEPT:cat", "CONCEPT:box"))]
    vi_pat = inducer.induce_candidates(_vi_five_variants(), persist=False).admitted[0].pattern
    assert compute_mdl_gain(wrapped, vi_pat, store=seeded_store).raw_bits < compute_mdl_gain(wrapped, vi_pat).raw_bits

    orig_add, calls = seeded_store.add_induction_candidate, 0
    def _fail_second(*args, **kwargs):
        nonlocal calls
        calls += 1
        if calls == 2:
            raise RuntimeError("simulated sqlite failure")
        return orig_add(*args, **kwargs)
    monkeypatch.setattr(seeded_store, "add_induction_candidate", _fail_second)
    before = len(inducer.list_candidates(status="CANDIDATE"))
    with pytest.raises(RuntimeError, match="simulated sqlite failure"):
        inducer.induce_candidates(_vi_five_variants() + _en_three_inside(), persist=True, skip_duplicates=False)
    assert len(inducer.list_candidates(status="CANDIDATE")) == before


def test_store_read_cache_bounded_lru_on_oov(seeded_store: MemoryStore) -> None:
    """StoreReadCache caps all 7 lexicon/concept tables over 1,000 unique OOV lookups (P1 #10)."""
    assert DEFAULT_LEXICON_CACHE_MAXSIZE == 2048
    clear_store_cache(seeded_store)
    cache = get_store_cache(seeded_store, max_entries=64)
    assert cache is not None and cache.max_entries == 64
    cached_lookup_lexicon_en(seeded_store, "oov_hot_en")
    for i in range(1000):
        if i % 30 == 0:
            assert cached_lookup_lexicon_en(seeded_store, "oov_hot_en") == ()
        cached_lookup_lexicon_en(seeded_store, f"oov_en_{i}")
        if i < 150:
            cached_lookup_lexicon_vi_exact(seeded_store, f"oov_vi_{i}")
            cached_lookup_lexicon_vi_no_accent(seeded_store, f"oov_noacc_{i}")
            cached_lookup_irregular_lemma(seeded_store, f"oov_irr_{i}", "VERB")
            cached_lookup_irregular_inflected(seeded_store, f"oov_lem_{i}", "VERB", "PAST")
            cached_get_concept(seeded_store, f"CONCEPT:oov_{i}")
            cached_lookup_surface_rows(seeded_store, f"CONCEPT:oov_{i}", Lang.EN, "NOUN")
    for bucket in (cache.en_lexicon, cache.vi_lexicon_exact, cache.vi_lexicon_noacc, cache.irreg_lemma, cache.irreg_inflected, cache.concepts, cache.surface_rows):
        assert len(bucket) == 64
    assert ("oov_hot_en", False) in cache.en_lexicon and ("oov_en_0", False) not in cache.en_lexicon
    seeded_store.upsert_lexicon_en("quuxword", "quuxword", "NOUN", "CONCEPT:box")
    assert get_store_cache(seeded_store) is cache and len(cache.en_lexicon) == 0 and cache.max_entries == 64


def test_induce_candidates_redacts_raw_examples_by_default_and_supports_opt_in(
    seeded_store: MemoryStore, inducer: FormulaInducer,
) -> None:
    """Default ``store_raw_examples=False`` omits raw utterances from DB rows & templates (V-P0-02)."""
    en_utts, vi_utts = _en_three_inside(), _vi_five_variants()
    res_en = inducer.induce_candidates(en_utts, persist=True, created_tick=1)
    res_vi = inducer.induce_candidates(vi_utts, persist=True, created_tick=2)
    assert len(res_en.admitted) == 1 and len(res_vi.admitted) == 1
    en_c, vi_c = res_en.admitted[0], res_vi.admitted[0]
    assert en_c.candidate_id is not None and vi_c.candidate_id is not None
    assert en_c.source_examples == () and vi_c.source_examples == ()
    assert en_c.frame_template["example_en"] == "" and vi_c.frame_template["example_vi"] == ""

    by_id = {int(r["candidate_id"]): r for r in inducer.list_candidates(status="CANDIDATE")}
    row_en, row_vi = by_id[en_c.candidate_id], by_id[vi_c.candidate_id]
    assert row_en["sample_sentences"] == [] and row_en["sample_sentences_json"] == "[]"
    assert row_vi["sample_sentences"] == [] and row_vi["sample_sentences_json"] == "[]"
    assert row_en["frame_template"]["example_en"] == "" and row_vi["frame_template"]["example_vi"] == ""
    assert "sleeps" not in row_en["frame_template_json"].lower()
    assert "phòng" not in row_vi["frame_template_json"].lower()

    low = inducer.induce_candidates(en_utts[:2], persist=False)
    assert low.rejected and low.rejected[0].source_examples == ()
    assert low.rejected[0].frame_template["example_en"] == ""

    rep_en = inducer.verify_candidate(en_c.candidate_id, seed=42, promote_on_pass=True, updated_tick=3)
    rep_vi = inducer.verify_candidate(vi_c.candidate_id, seed=42, promote_on_pass=True, updated_tick=4)
    assert rep_en.promoted and rep_en.construction_id and rep_vi.promoted and rep_vi.construction_id
    cx_en = seeded_store.get_construction(rep_en.construction_id)
    cx_vi = seeded_store.get_construction(rep_vi.construction_id)
    assert cx_en is not None and cx_en["frame_template"]["example_en"] == ""
    assert cx_vi is not None and cx_vi["frame_template"]["example_vi"] == ""

    # Explicit opt-in store_raw_examples=True preserves verbatim examples for debug callers.
    opt_en = inducer.induce_candidates(en_utts, persist=True, skip_duplicates=False, store_raw_examples=True, created_tick=5).admitted[0]
    opt_vi = inducer.induce_candidates(vi_utts, persist=True, skip_duplicates=False, store_raw_examples=True, created_tick=6).admitted[0]
    assert opt_en.candidate_id is not None and opt_vi.candidate_id is not None
    assert opt_en.source_examples == tuple(u.text for u in en_utts)
    assert opt_vi.source_examples == tuple(u.text for u in vi_utts)
    opt_rows = {int(r["candidate_id"]): r for r in inducer.list_candidates(status="CANDIDATE")}
    assert opt_rows[opt_en.candidate_id]["sample_sentences"] == [u.text for u in en_utts]
    assert "the cat sleeps inside the box" in opt_rows[opt_en.candidate_id]["frame_template"]["example_en"].lower()
    assert opt_rows[opt_vi.candidate_id]["sample_sentences"] == [u.text for u in vi_utts]
    assert "không ở trong phòng" in opt_rows[opt_vi.candidate_id]["frame_template"]["example_vi"].lower()

    for bad_flag in (1, "yes", None):
        with pytest.raises(ValueError, match="store_raw_examples"):
            inducer.induce_candidates([], persist=False, store_raw_examples=bad_flag)  # type: ignore[arg-type]
