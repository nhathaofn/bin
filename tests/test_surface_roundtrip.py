"""M1 unit tests for closed-vocab Enums, BinGraph, SemanticFrame, UTF-8 OOV, EN/VI Soft Surface & realization."""

from __future__ import annotations

import ast
import dataclasses
import inspect
import json
import pathlib
import random
import time
import unicodedata
from collections.abc import Mapping
from typing import Any

import numpy as np
import pytest

from src.config import load_model_config
from src.memory import MemoryStore
from src.representation import (
    BOS_ID,
    BYTE_VOCAB_SIZE,
    CLAUSE_CONNECTOR_EDGES,
    CODE_EDGE_TYPES,
    CODE_INTENTS,
    EOS_ID,
    FUNCTION_TAG_TO_PARTICLE_ID,
    MAX_LATTICE_CANDIDATES,
    MODIFIER_FLAG_BITS,
    NUM_MODIFIER_BITS,
    PAD_ID,
    UNK_ID,
    BinGraph,
    Domain,
    EdgeType,
    EnglishMorphology,
    EnglishSurfaceFrontend,
    FrameArgument,
    FrameEntity,
    GraphEdge,
    GraphNode,
    Intent,
    Lang,
    LatticeToken,
    ModifierFlag,
    NodeKind,
    ParticleHint,
    PosTag,
    SemanticFrame,
    SubClause,
    SurfaceAnalysis,
    SurfaceRealizer,
    VietnameseSurfaceFrontend,
    check_frame,
    closed_vocab_sizes,
    decode_token_bytes,
    encode_sequence_bytes,
    encode_token_bytes,
    expand_contractions,
    graphs_isomorphic,
    is_arbitrary_var_name,
    is_oov_token,
    normalize_nfc,
    normalize_vi,
    permute_slots,
    strip_vi_accents,
    tokenize_en,
    tokenize_vi,
    validate_bin_graph,
    validate_frame,
)
from src.representation import en_surface as en_surface_mod
from src.representation import vi_surface as vi_surface_mod

ROOT = pathlib.Path(__file__).resolve().parent.parent
SEED_DIR = ROOT / "data" / "seed"


@pytest.fixture(scope="module")
def seeded_store(tmp_path_factory: pytest.TempPathFactory) -> MemoryStore:
    cfg = load_model_config(ROOT, use_local_override=False)
    d = tmp_path_factory.mktemp("seeded_surface")
    store = MemoryStore(
        base_db_path=d / "base_knowledge.db",
        user_db_path=d / "user_memory.db",
        model_config=cfg,
        preset_name="bin-base",
    )
    store.load_seed_dir(SEED_DIR)
    yield store
    store.close()


def _random_perm_map(slots: list[int], max_slots: int, rng: random.Random) -> dict[int, int]:
    targets = rng.sample(range(max_slots), k=len(slots))
    return dict(zip(slots, targets, strict=True))


def _shuffle_graph(graph: BinGraph, rng: random.Random) -> BinGraph:
    nodes = list(graph.nodes)
    edges = list(graph.edges)
    queries = list(graph.query_slots)
    rng.shuffle(nodes)
    rng.shuffle(edges)
    rng.shuffle(queries)
    return BinGraph(
        domain=graph.domain,
        intent=graph.intent,
        nodes=tuple(nodes),
        edges=tuple(edges),
        query_slots=tuple(queries),
        target_lang=graph.target_lang,
        nuance_vec_ref=graph.nuance_vec_ref,
        source_lang=graph.source_lang,
        pragmatic_tags=graph.pragmatic_tags,
    )


def _all_lattice_concepts(analysis: SurfaceAnalysis) -> set[str]:
    found: set[str] = set()
    for span in analysis.spans:
        for cand in span.candidates:
            found.add(cand.concept_id)
    for tok in analysis.tokens:
        for cand in tok.candidates:
            found.add(cand.concept_id)
    return found


def _build_frame_for_construction(cx: Mapping[str, Any], lang: Lang) -> tuple[SemanticFrame, set[str]]:
    """Construct a valid, realistic SemanticFrame and expected content concepts for any seed construction."""
    intent = Intent[str(cx["intent"])]
    tmpl = cx["frame_template"]
    req_roles = set(tmpl.get("required_roles") or ())
    opt_roles = set(tmpl.get("optional_roles") or ())
    preds = list(tmpl.get("predicates") or ())
    conns = list(tmpl.get("connectors") or ())
    pattern = cx["pattern"]

    wh_roles = {str(e["role"]) for e in pattern if e.get("kind") == "wh"}
    has_pred = any(e.get("kind") == "pred" for e in pattern)
    pred_pos = next((str(e.get("pos", "VERB")) for e in pattern if e.get("kind") == "pred"), None)

    predicate: str | None = None
    expected_concepts: set[str] = set()
    if preds:
        predicate = preds[0]
        if has_pred and predicate not in {"CONCEPT:be", "CONCEPT:exist"}:
            expected_concepts.add(predicate)
    elif has_pred:
        predicate = "CONCEPT:at_in" if pred_pos == "PREP" else "CONCEPT:eat"
        expected_concepts.add(predicate)

    role_entities: dict[str, FrameEntity] = {
        "AGENT": FrameEntity("CONCEPT:dog", modifiers=int(ModifierFlag.DEF)),
        "THEME": FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.DEF)),
        "PATIENT": FrameEntity("CONCEPT:bread", modifiers=int(ModifierFlag.DEF)),
        "LOCATION": FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.DEF), properties=("CONCEPT:red",)),
        "SOURCE": FrameEntity("CONCEPT:garden", modifiers=int(ModifierFlag.DEF)),
        "GOAL": FrameEntity("CONCEPT:kitchen", modifiers=int(ModifierFlag.DEF)),
        "RECIPIENT": FrameEntity("CONCEPT:student", modifiers=int(ModifierFlag.DEF)),
        "POSSESSOR": FrameEntity("CONCEPT:student", modifiers=int(ModifierFlag.DEF)),
        "TOPIC": FrameEntity("CONCEPT:key", modifiers=int(ModifierFlag.DEF)),
        "IS_A": FrameEntity("CONCEPT:mammal", modifiers=int(ModifierFlag.INDEF)),
        "HAS_PROP": FrameEntity("CONCEPT:red", kind=NodeKind.PROPERTY),
        "VALUE": FrameEntity("CONCEPT:green", kind=NodeKind.PROPERTY),
        "TRANSLATION_OF": FrameEntity("CONCEPT:book"),
    }

    chosen_roles = set(req_roles)
    cid = str(cx["construction_id"])
    # For copula/yn_state/pro-drop/state/wh constructions, populate semantic slots so realization is contentful.
    if cid in {"en_ask_yn_state", "vi_ask_yn_state"}:
        chosen_roles.add("LOCATION")
        predicate = "CONCEPT:at_in"
        expected_concepts.add("CONCEPT:at_in")
    elif cid in {"en_ask_wh_theme", "vi_ask_wh_theme"}:
        chosen_roles.add("LOCATION")
        predicate = "CONCEPT:at_in"
        expected_concepts.add("CONCEPT:at_in")
    elif cid in {"en_ask_wh_quantity", "vi_ask_wh_quantity"}:
        chosen_roles.add("LOCATION")
        role_entities["THEME"] = FrameEntity("CONCEPT:apple", modifiers=int(ModifierFlag.PLURAL))
    elif cid in {"en_ask_wh_agent", "vi_ask_wh_agent"}:
        chosen_roles.add("PATIENT")
    elif cid in {"en_ask_wh_why", "vi_ask_wh_why"}:
        chosen_roles.update({"AGENT", "PATIENT"})
    elif cid in {
        "en_assert_because_state",
        "vi_assert_because_state",
        "en_assert_conditional_state",
        "vi_assert_conditional_state",
        "en_assert_coord_state",
        "vi_assert_coord_state",
        "en_ask_wh_why_state",
        "vi_ask_wh_why_state",
    }:
        chosen_roles.add("HAS_PROP")
        predicate = "CONCEPT:be"
        expected_concepts.discard("CONCEPT:be")
    elif cid == "vi_assert_copula":
        chosen_roles.add("IS_A")
    elif cid in {
        "vi_assert_action",
        "vi_ask_yn_action",
        "vi_assert_because",
        "vi_assert_conditional",
        "vi_assert_coord",
    }:
        chosen_roles.update({"AGENT", "PATIENT"})
    elif cid in {"en_command_action", "vi_command_action"}:
        predicate = "CONCEPT:open"
        expected_concepts = {"CONCEPT:open"}
        chosen_roles.add("PATIENT")
        role_entities["PATIENT"] = FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.DEF))
    elif cid in {"en_assert_put_transfer", "vi_assert_put_transfer"}:
        chosen_roles.update({"AGENT", "THEME", "LOCATION"})
    elif cid in {"en_assert_take_source", "vi_assert_take_source"}:
        chosen_roles.update({"AGENT", "THEME", "SOURCE"})
    elif cid in {"en_assert_exist", "vi_assert_exist", "en_ask_yn_exist", "vi_ask_yn_exist"}:
        chosen_roles.add("LOCATION")
    elif cid == "vi_assert_location":
        chosen_roles.add("THEME")
    elif cid in {"vi_assert_possession", "vi_ask_yn_possession"}:
        chosen_roles.add("POSSESSOR")
    elif cid in {"en_topic_action", "vi_topic_action"}:
        predicate = "CONCEPT:put"
        expected_concepts = {"CONCEPT:put"}
        chosen_roles.update({"AGENT", "LOCATION"})
    elif cid == "vi_ask_wh_location":
        chosen_roles.add("THEME")
    elif cid == "vi_ask_wh_patient":
        chosen_roles.add("AGENT")
    elif cid in {
        "en_assert_action",
        "en_ask_yn_action",
        "en_assert_because",
        "en_assert_conditional",
        "en_assert_coord",
    }:
        if "PATIENT" in opt_roles:
            chosen_roles.add("PATIENT")

    arguments: list[FrameArgument] = []
    for role_name in sorted(chosen_roles):
        role = EdgeType[role_name]
        if role_name in wh_roles:
            arguments.append(FrameArgument(role, FrameEntity(kind=NodeKind.QUERY_VAR, is_query=True)))
        else:
            ent = role_entities[role_name]
            arguments.append(FrameArgument(role, ent))
            if ent.concept_id is not None:
                expected_concepts.add(ent.concept_id)
            for p in ent.properties:
                expected_concepts.add(p)

    sub_clauses: list[SubClause] = []
    for conn_name in conns[:1]:
        conn = EdgeType[conn_name]
        if conn == EdgeType.BECAUSE:
            sub_frame = SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:be",
                arguments=(
                    FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:day", modifiers=int(ModifierFlag.DEF))),
                    FrameArgument(EdgeType.HAS_PROP, FrameEntity("CONCEPT:hot", kind=NodeKind.PROPERTY)),
                ),
            )
            expected_concepts.update({"CONCEPT:day", "CONCEPT:hot"})
        else:
            sub_frame = SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:be",
                arguments=(
                    FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.DEF))),
                    FrameArgument(EdgeType.HAS_PROP, FrameEntity("CONCEPT:open_adj", kind=NodeKind.PROPERTY)),
                ),
            )
            expected_concepts.update({"CONCEPT:box", "CONCEPT:open_adj"})
        sub_clauses.append(SubClause(connector=conn, frame=sub_frame))

    frame = SemanticFrame(
        intent=intent,
        predicate=predicate,
        arguments=tuple(arguments),
        sub_clauses=tuple(sub_clauses),
        target_lang=lang,
    )
    validate_frame(frame)
    return frame, expected_concepts


# ---------------------------------------------------------------------------
# 1. Closed-vocab Enums & closed_vocab_sizes()
# ---------------------------------------------------------------------------


def test_closed_vocab_enums_and_sizes() -> None:
    assert int(Domain.NL) == 0 and int(Domain.CODE) == 1
    assert int(Lang.UNKNOWN) == 0
    assert int(NodeKind.PAD) == 0
    assert int(EdgeType.NO_EDGE) == 0
    assert int(PosTag.PAD) == 0
    assert int(ModifierFlag.NONE) == 0

    for enum_cls in (Domain, Lang, Intent, NodeKind, EdgeType, PosTag):
        vals = [int(m) for m in enum_cls]
        assert vals == list(range(len(enum_cls))), f"Non-contiguous enum values in {enum_cls.__name__}"

    # Phase-3 Code Property Graph (AST + CFG + PDG/DFG) edges exist and are grouped.
    required_cpg = {
        EdgeType.AST_CHILD,
        EdgeType.IN_SCOPE,
        EdgeType.SUBTYPE_OF,
        EdgeType.IN_MODULE,
        EdgeType.ARG,
        EdgeType.CALLS,
        EdgeType.READS,
        EdgeType.WRITES,
        EdgeType.RETURNS,
        EdgeType.ASSIGNS,
        EdgeType.CFG_NEXT,
        EdgeType.CFG_TRUE,
        EdgeType.CFG_FALSE,
        EdgeType.LOOP_BACK,
        EdgeType.RAISES,
        EdgeType.HAS_TYPE,
        EdgeType.DIFF_DEL,
        EdgeType.DIFF_ADD,
        EdgeType.DATA_DEP,
        EdgeType.CTRL_DEP,
    }
    assert required_cpg.issubset(CODE_EDGE_TYPES)
    assert EdgeType.NO_EDGE not in CODE_EDGE_TYPES

    assert CLAUSE_CONNECTOR_EDGES == frozenset(
        {
            EdgeType.BECAUSE,
            EdgeType.IF_THEN,
            EdgeType.THEN,
            EdgeType.AND,
            EdgeType.OR,
            EdgeType.BUT,
            EdgeType.SUB_CLAUSE,
        }
    )

    # Single-bit powers of two for ModifierFlag (27 bits total).
    assert len(MODIFIER_FLAG_BITS) == NUM_MODIFIER_BITS == 27
    for idx, flag in enumerate(MODIFIER_FLAG_BITS):
        assert int(flag) == (1 << idx)

    sizes = closed_vocab_sizes()
    assert sizes == {
        "Domain": len(Domain),
        "Lang": len(Lang),
        "Intent": len(Intent),
        "NodeKind": len(NodeKind),
        "EdgeType": len(EdgeType),
        "ModifierFlag": 27,
        "PosTag": len(PosTag),
    }


# ---------------------------------------------------------------------------
# 2. ReCOGS anti-arbitrary-variable-numbering guard & slot bounds
# ---------------------------------------------------------------------------


def test_recogs_variable_guard_and_slot_bounds() -> None:
    cfg = load_model_config(ROOT, use_local_override=False)
    m = cfg.structure.max_entity_slots

    for bad_var in ("x_1", "x_0", "x12", "X_47", "var_0", "VAR12", "v1", "e_4", "CONCEPT:x_1", "CONCEPT:var_0"):
        assert is_arbitrary_var_name(bad_var), f"Should reject {bad_var!r}"
        g = BinGraph(
            domain=Domain.NL,
            intent=Intent.ASSERT,
            nodes=(GraphNode(slot_id=0, kind=NodeKind.ENTITY, concept_id=bad_var),),
            edges=(),
        )
        with pytest.raises(ValueError, match="ReCOGS"):
            g.validate()

        f = SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:eat",
            arguments=(FrameArgument(EdgeType.AGENT, FrameEntity(concept_id=bad_var)),),
        )
        with pytest.raises(ValueError, match="ReCOGS"):
            validate_frame(f)

    # Reject arbitrary var names on predicate and entity properties too.
    with pytest.raises(ValueError, match="ReCOGS"):
        validate_frame(SemanticFrame(intent=Intent.ASSERT, predicate="x_1"))
    with pytest.raises(ValueError, match="ReCOGS"):
        validate_frame(
            SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:be",
                arguments=(FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:cat", properties=("var_0",))),),
            )
        )

    # Legitimate concept/function IDs and boundary local slot_id (0 and M-1) accepted.
    for good_id in ("CONCEPT:cat", "CONCEPT:third_sg_m", "FUNC:neg", "CONCEPT:box", "CONCEPT:at_in"):
        assert not is_arbitrary_var_name(good_id)

    valid_g = BinGraph(
        domain=Domain.NL,
        intent=Intent.ASSERT,
        nodes=(
            GraphNode(slot_id=0, kind=NodeKind.EVENT_PRED, concept_id="CONCEPT:at_in"),
            GraphNode(slot_id=m - 1, kind=NodeKind.ENTITY, concept_id="CONCEPT:cat"),
        ),
        edges=(GraphEdge(src=0, dst=m - 1, edge_type=EdgeType.THEME),),
    )
    validate_bin_graph(valid_g)

    # Out-of-range slot_id rejected.
    for bad_slot in (-1, m, m + 5):
        bad_g = BinGraph(
            domain=Domain.NL,
            intent=Intent.ASSERT,
            nodes=(GraphNode(slot_id=bad_slot, kind=NodeKind.ENTITY, concept_id="CONCEPT:cat"),),
            edges=(),
        )
        with pytest.raises(ValueError, match="out of range"):
            validate_bin_graph(bad_g)

    with pytest.raises(ValueError, match="out of range"):
        validate_bin_graph(valid_g, max_entity_slots=m - 1)


# ---------------------------------------------------------------------------
# 3. BinGraph dict & tensor serialization (§4.2 Tensor Contract)
# ---------------------------------------------------------------------------


def test_bin_graph_dict_and_tensor_serialization() -> None:
    cfg = load_model_config(ROOT, use_local_override=False)
    m = cfg.structure.max_entity_slots
    d_c = cfg.presets["bin-base"].concept_vec_dim

    rng = np.random.default_rng(7)
    cat_vec = rng.normal(0.0, 1.0, size=(d_c,)).astype(np.float32)
    box_vec = rng.normal(0.0, 1.0, size=(d_c,)).astype(np.float32)
    lookup = {"CONCEPT:cat": cat_vec, "CONCEPT:box": box_vec}

    graph = BinGraph(
        domain=Domain.NL,
        intent=Intent.ASK_WH,
        nodes=(
            GraphNode(0, NodeKind.EVENT_PRED, "CONCEPT:at_in", int(ModifierFlag.PAST | ModifierFlag.NEG)),
            GraphNode(4, NodeKind.ENTITY, "CONCEPT:cat", int(ModifierFlag.DEF), metadata=(("tag", "a"),)),
            GraphNode(11, NodeKind.QUERY_VAR, None, 0),
            GraphNode(19, NodeKind.ENTITY, "CONCEPT:box", int(ModifierFlag.DEF), literal_value="red-1"),
        ),
        edges=(
            GraphEdge(0, 4, EdgeType.THEME),
            GraphEdge(0, 11, EdgeType.LOCATION),
            GraphEdge(4, 19, EdgeType.AT_IN),
            # Multi-edge with distinct EdgeType between same (src, dst) pair.
            GraphEdge(4, 19, EdgeType.AT_NEAR),
        ),
        query_slots=(11,),
        target_lang=Lang.EN,
        source_lang=Lang.VI,
        nuance_vec_ref=2,
        pragmatic_tags=("polite",),
    )

    # JSON dict round-trip.
    payload = json.dumps(graph.to_dict(), ensure_ascii=False)
    restored_dict = BinGraph.from_dict(json.loads(payload))
    assert restored_dict == graph

    # Tensor contract round-trip (NumPy).
    tensors = graph.to_tensors(
        max_entity_slots=m, concept_vec_lookup=lookup.get, concept_vec_dim=d_c
    )
    assert tensors["node_mask"].shape == (m,) and tensors["node_mask"].dtype == np.bool_
    assert tensors["node_kind"].shape == (m,) and tensors["node_kind"].dtype == np.int16
    assert tensors["node_modifiers"].shape == (m, NUM_MODIFIER_BITS) and tensors["node_modifiers"].dtype == np.bool_
    assert tensors["node_modifier_bits"].shape == (m,) and tensors["node_modifier_bits"].dtype == np.int64
    assert tensors["E_type"].shape == (m, m) and tensors["E_type"].dtype == np.int16
    assert tensors["query_mask"].shape == (m,) and tensors["query_mask"].dtype == np.bool_
    assert tensors["concept_vecs"].shape == (m, d_c) and tensors["concept_vecs"].dtype == np.float32
    assert tensors["edge_index"].shape == (2, 4) and tensors["edge_index"].dtype == np.int16
    assert tensors["edge_attr"].shape == (4,) and tensors["edge_attr"].dtype == np.int16
    assert tensors["root_meta"].shape == (5,) and tensors["root_meta"].dtype == np.int32

    assert int(tensors["node_mask"].sum()) == 4
    assert int(tensors["E_type"][0, 4]) == int(EdgeType.THEME)
    assert int(tensors["E_type"][4, 0]) == int(EdgeType.NO_EDGE)
    assert bool(tensors["query_mask"][11]) is True and int(tensors["query_mask"].sum()) == 1
    np.testing.assert_array_equal(tensors["concept_vecs"][4], cat_vec)
    np.testing.assert_array_equal(tensors["concept_vecs"][19], box_vec)
    np.testing.assert_array_equal(tensors["concept_vecs"][11], np.zeros(d_c, dtype=np.float32))

    rebuilt = BinGraph.from_tensors(
        tensors,
        concept_ids={n.slot_id: n.concept_id for n in graph.nodes},
        literal_values={n.slot_id: n.literal_value for n in graph.nodes},
        metadata={n.slot_id: n.metadata for n in graph.nodes},
        pragmatic_tags=graph.pragmatic_tags,
    )
    assert graphs_isomorphic(graph, rebuilt, check_lang=True, check_pragmatics=True)
    assert len(rebuilt.edges) == 4

    # PyTorch tensor conversion round-trip.
    torch_tensors = graph.to_tensors(
        max_entity_slots=m, concept_vec_lookup=lookup.get, concept_vec_dim=d_c, as_torch=True
    )
    rebuilt_pt = BinGraph.from_tensors(
        torch_tensors,
        concept_ids={n.slot_id: n.concept_id for n in graph.nodes},
        literal_values={n.slot_id: n.literal_value for n in graph.nodes},
        metadata={n.slot_id: n.metadata for n in graph.nodes},
        pragmatic_tags=graph.pragmatic_tags,
    )
    assert graphs_isomorphic(graph, rebuilt_pt, check_lang=True, check_pragmatics=True)

    # Reject NaN and wrong-dim concept vectors.
    bad_nan = cat_vec.copy()
    bad_nan[0] = float("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        graph.to_tensors(concept_vec_lookup=lambda _: bad_nan, concept_vec_dim=d_c)
    with pytest.raises(ValueError, match="shape"):
        graph.to_tensors(concept_vec_lookup=lambda _: np.zeros(d_c + 1, dtype=np.float32), concept_vec_dim=d_c)

    # Phase-3 Code Property Graph dict round-trip.
    cpg = BinGraph(
        domain=Domain.CODE,
        intent=Intent.CODE_QUERY,
        nodes=(
            GraphNode(0, NodeKind.AST_NODE, "FUNC:call_expr", int(ModifierFlag.ASYNC)),
            GraphNode(1, NodeKind.SYMBOL_CODE, "CONCEPT:name", int(ModifierFlag.MUTABLE)),
        ),
        edges=(GraphEdge(0, 1, EdgeType.READS), GraphEdge(0, 1, EdgeType.DATA_DEP)),
        query_slots=(1,),
    )
    assert BinGraph.from_dict(cpg.to_dict()) == cpg


# ---------------------------------------------------------------------------
# 4. graphs_isomorphic() — permutations, perturbations & regular non-iso pairs
# ---------------------------------------------------------------------------


def test_graphs_isomorphic_invariance_and_discriminators() -> None:
    cfg = load_model_config(ROOT, use_local_override=False)
    m = cfg.structure.max_entity_slots
    rng = random.Random(2026)

    base = BinGraph(
        domain=Domain.NL,
        intent=Intent.ASK_WH,
        nodes=(
            GraphNode(0, NodeKind.EVENT_PRED, "CONCEPT:give", int(ModifierFlag.PAST)),
            GraphNode(1, NodeKind.ENTITY, "CONCEPT:teacher", int(ModifierFlag.DEF)),
            GraphNode(2, NodeKind.ENTITY, "CONCEPT:book", int(ModifierFlag.DEF)),
            GraphNode(3, NodeKind.QUERY_VAR, None, 0),
        ),
        edges=(
            GraphEdge(0, 1, EdgeType.AGENT),
            GraphEdge(0, 2, EdgeType.THEME),
            GraphEdge(0, 3, EdgeType.RECIPIENT),
        ),
        query_slots=(3,),
        target_lang=Lang.EN,
        nuance_vec_ref=1,
        pragmatic_tags=("polite",),
    )

    # Invariant across 12 random slot permutations + node/edge reorderings.
    for _ in range(12):
        perm = _random_perm_map([0, 1, 2, 3], m, rng)
        permuted = _shuffle_graph(permute_slots(base, perm), rng)
        assert graphs_isomorphic(base, permuted, check_lang=True, check_pragmatics=True)

    # Rejects swapped edge direction.
    swapped_dir = dataclasses.replace(
        base,
        edges=(
            GraphEdge(1, 0, EdgeType.AGENT),
            GraphEdge(0, 2, EdgeType.THEME),
            GraphEdge(0, 3, EdgeType.RECIPIENT),
        ),
    )
    assert not graphs_isomorphic(base, swapped_dir)

    # Rejects changed edge_type.
    diff_edge = dataclasses.replace(
        base,
        edges=(
            GraphEdge(0, 1, EdgeType.THEME),
            GraphEdge(0, 2, EdgeType.AGENT),
            GraphEdge(0, 3, EdgeType.RECIPIENT),
        ),
    )
    assert not graphs_isomorphic(base, diff_edge)

    # Rejects changed modifiers.
    diff_mod = dataclasses.replace(
        base,
        nodes=(
            GraphNode(0, NodeKind.EVENT_PRED, "CONCEPT:give", int(ModifierFlag.FUT)),
            *base.nodes[1:],
        ),
    )
    assert not graphs_isomorphic(base, diff_mod)

    # Rejects changed concept_id.
    diff_cid = dataclasses.replace(
        base,
        nodes=(
            base.nodes[0],
            GraphNode(1, NodeKind.ENTITY, "CONCEPT:student", int(ModifierFlag.DEF)),
            *base.nodes[2:],
        ),
    )
    assert not graphs_isomorphic(base, diff_cid)

    # Rejects changed query_slots.
    diff_query = dataclasses.replace(base, query_slots=(2,))
    assert not graphs_isomorphic(base, diff_query)

    # Rejects changed intent and domain.
    assert not graphs_isomorphic(base, dataclasses.replace(base, intent=Intent.ASSERT))
    assert not graphs_isomorphic(base, dataclasses.replace(base, domain=Domain.CODE))

    # Optional check_lang & check_pragmatics flags.
    diff_lang = dataclasses.replace(base, target_lang=Lang.VI)
    assert graphs_isomorphic(base, diff_lang, check_lang=False)
    assert not graphs_isomorphic(base, diff_lang, check_lang=True)
    diff_prag = dataclasses.replace(base, pragmatic_tags=("casual",))
    assert graphs_isomorphic(base, diff_prag, check_pragmatics=False)
    assert not graphs_isomorphic(base, diff_prag, check_pragmatics=True)

    # Tricky non-isomorphic graphs with IDENTICAL degree sequences & 1-WL colorings:
    # (a) Directed 6-cycle C6 vs disjoint C3 + C3 (every node has in=1, out=1).
    nodes_6 = tuple(GraphNode(i, NodeKind.ENTITY, "CONCEPT:box") for i in range(6))
    c6 = BinGraph(
        domain=Domain.NL,
        intent=Intent.ASSERT,
        nodes=nodes_6,
        edges=tuple(GraphEdge(i, (i + 1) % 6, EdgeType.AT_NEAR) for i in range(6)),
    )
    c3_c3 = BinGraph(
        domain=Domain.NL,
        intent=Intent.ASSERT,
        nodes=nodes_6,
        edges=(
            GraphEdge(0, 1, EdgeType.AT_NEAR),
            GraphEdge(1, 2, EdgeType.AT_NEAR),
            GraphEdge(2, 0, EdgeType.AT_NEAR),
            GraphEdge(3, 4, EdgeType.AT_NEAR),
            GraphEdge(4, 5, EdgeType.AT_NEAR),
            GraphEdge(5, 3, EdgeType.AT_NEAR),
        ),
    )
    assert not graphs_isomorphic(c6, c3_c3)
    assert graphs_isomorphic(c6, permute_slots(c6, {0: 10, 1: 3, 2: 25, 3: 7, 4: 0, 5: 19}))

    # (b) Symmetric 3-regular triangular prism vs K_{3,3} (all nodes deg 3, 1-WL indistinguishable).
    def _sym_edges(pairs: list[tuple[int, int]]) -> tuple[GraphEdge, ...]:
        out: list[GraphEdge] = []
        for u, v in pairs:
            out.append(GraphEdge(u, v, EdgeType.AT_NEAR))
            out.append(GraphEdge(v, u, EdgeType.AT_NEAR))
        return tuple(out)

    prism = BinGraph(
        domain=Domain.NL,
        intent=Intent.ASSERT,
        nodes=nodes_6,
        edges=_sym_edges([(0, 1), (1, 2), (2, 0), (3, 4), (4, 5), (5, 3), (0, 3), (1, 4), (2, 5)]),
    )
    k33 = BinGraph(
        domain=Domain.NL,
        intent=Intent.ASSERT,
        nodes=nodes_6,
        edges=_sym_edges([(u, v) for u in (0, 1, 2) for v in (3, 4, 5)]),
    )
    assert not graphs_isomorphic(prism, k33)
    assert graphs_isomorphic(k33, permute_slots(k33, {0: 5, 1: 4, 2: 3, 3: 2, 4: 1, 5: 0}))

    # Empty graphs and self-loops.
    empty = BinGraph(domain=Domain.NL, intent=Intent.GREET, nodes=(), edges=())
    assert graphs_isomorphic(empty, empty)
    loop_a = BinGraph(
        domain=Domain.NL,
        intent=Intent.ASSERT,
        nodes=(GraphNode(0, NodeKind.ENTITY, "CONCEPT:cat"),),
        edges=(GraphEdge(0, 0, EdgeType.EQUALS),),
    )
    loop_b = BinGraph(
        domain=Domain.NL,
        intent=Intent.ASSERT,
        nodes=(GraphNode(9, NodeKind.ENTITY, "CONCEPT:cat"),),
        edges=(GraphEdge(9, 9, EdgeType.EQUALS),),
    )
    assert graphs_isomorphic(loop_a, loop_b)


# ---------------------------------------------------------------------------
# 5. SemanticFrame <-> BinGraph 100% lossless bijection (incl. permutations)
# ---------------------------------------------------------------------------


def test_semantic_frame_bin_graph_lossless_bijection() -> None:
    cfg = load_model_config(ROOT, use_local_override=False)
    m = cfg.structure.max_entity_slots
    max_depth = cfg.structure.max_frame_depth
    assert max_depth == 4
    rng = random.Random(99)

    shared_cat = FrameEntity(
        concept_id="CONCEPT:cat",
        modifiers=int(ModifierFlag.DEF),
        properties=("CONCEPT:small", "CONCEPT:white"),
        slot_hint=5,
    )

    depth_4_frame = SemanticFrame(
        intent=Intent.ASSERT,
        predicate="CONCEPT:run",
        predicate_modifiers=int(ModifierFlag.PAST | ModifierFlag.PROG | ModifierFlag.NEG),
        arguments=(FrameArgument(EdgeType.AGENT, shared_cat),),
        sub_clauses=(
            SubClause(
                EdgeType.BECAUSE,
                SemanticFrame(
                    intent=Intent.ASSERT,
                    predicate="CONCEPT:eat",
                    predicate_modifiers=int(ModifierFlag.CAN | ModifierFlag.WANT),
                    arguments=(
                        FrameArgument(EdgeType.AGENT, shared_cat),
                        FrameArgument(EdgeType.PATIENT, FrameEntity("CONCEPT:fish", quantity="2")),
                    ),
                    sub_clauses=(
                        SubClause(
                            EdgeType.IF_THEN,
                            SemanticFrame(
                                intent=Intent.ASK_YN,
                                predicate="CONCEPT:open",
                                arguments=(
                                    FrameArgument(
                                        EdgeType.PATIENT,
                                        FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.DEF)),
                                    ),
                                ),
                                sub_clauses=(
                                    SubClause(
                                        EdgeType.AND,
                                        SemanticFrame(
                                            intent=Intent.GREET,
                                            pragmatic_tags=("warm_casual",),
                                        ),
                                    ),
                                ),
                            ),
                        ),
                    ),
                ),
            ),
        ),
        target_lang=Lang.VI,
        source_lang=Lang.EN,
        nuance_vec_ref=1,
        pragmatic_tags=("polite_deferential",),
    )
    assert depth_4_frame.depth() == max_depth

    frames: list[SemanticFrame] = [
        # Simple assertion
        SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:at_in",
            arguments=(
                FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.DEF))),
                FrameArgument(
                    EdgeType.LOCATION,
                    FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.DEF), properties=("CONCEPT:red",)),
                ),
            ),
            target_lang=Lang.EN,
        ),
        # Direct HAS_PROP argument off root + entity properties + quantity + possessor + nested relation
        SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:be",
            arguments=(
                FrameArgument(
                    EdgeType.THEME,
                    FrameEntity(
                        concept_id="CONCEPT:book",
                        modifiers=int(ModifierFlag.DEF | ModifierFlag.PLURAL),
                        properties=("CONCEPT:new", "CONCEPT:big"),
                        quantity="3",
                        possessor=FrameEntity(
                            "CONCEPT:student",
                            modifiers=int(ModifierFlag.DEF),
                            possessor=FrameEntity("CONCEPT:teacher", modifiers=int(ModifierFlag.DEF)),
                        ),
                        relations=(
                            (
                                EdgeType.AT_IN,
                                FrameEntity("CONCEPT:bag", modifiers=int(ModifierFlag.PROXIMAL)),
                            ),
                        ),
                    ),
                ),
                FrameArgument(EdgeType.HAS_PROP, FrameEntity("CONCEPT:heavy", kind=NodeKind.PROPERTY)),
            ),
            pragmatic_tags=("emphasis_inform",),
            nuance_vec_ref=11,
        ),
        # ASK_WH with entity query_slots
        SemanticFrame(
            intent=Intent.ASK_WH,
            predicate="CONCEPT:at_in",
            arguments=(
                FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:key", modifiers=int(ModifierFlag.DEF))),
                FrameArgument(EdgeType.LOCATION, FrameEntity(kind=NodeKind.QUERY_VAR, is_query=True)),
            ),
            target_lang=Lang.EN,
            source_lang=Lang.VI,
        ),
        # ASK_WH with predicate_is_query
        SemanticFrame(
            intent=Intent.ASK_WH,
            predicate=None,
            predicate_is_query=True,
            arguments=(FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:dog")),),
        ),
        # Modifiers: NEG | PAST | PROG | modal (MUST)
        SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:read",
            predicate_modifiers=int(ModifierFlag.NEG | ModifierFlag.FUT | ModifierFlag.MUST),
            arguments=(
                FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:child", modifiers=int(ModifierFlag.DEF))),
                FrameArgument(EdgeType.PATIENT, FrameEntity("CONCEPT:book", modifiers=int(ModifierFlag.INDEF))),
            ),
        ),
        # Depth-4 nested SubClauses + co-referenced slot_hint + differing sub-clause intent
        depth_4_frame,
        # Bare frames
        SemanticFrame(intent=Intent.GREET, target_lang=Lang.VI, pragmatic_tags=("polite",), nuance_vec_ref=2),
        SemanticFrame(intent=Intent.ABSTAIN, target_lang=Lang.EN),
        SemanticFrame(intent=Intent.ACK, target_lang=Lang.VI),
    ]

    for frame in frames:
        # SemanticFrame JSON dict round-trip.
        assert SemanticFrame.from_dict(json.loads(json.dumps(frame.to_dict()))) == frame

        g = frame.to_bin_graph()
        canonical_f = SemanticFrame.from_bin_graph(g)
        g_round = canonical_f.to_bin_graph()
        assert graphs_isomorphic(g, g_round, check_lang=True, check_pragmatics=True)
        assert canonical_f.pragmatic_tags == frame.pragmatic_tags
        assert canonical_f.nuance_vec_ref == frame.nuance_vec_ref
        assert canonical_f.target_lang == frame.target_lang
        assert canonical_f.source_lang == frame.source_lang

        # Permuting intermediate BinGraph slot_ids yields the EXACT same canonical SemanticFrame!
        slot_ids = [n.slot_id for n in g.nodes]
        for _ in range(5):
            perm = _random_perm_map(slot_ids, m, rng)
            g_perm = _shuffle_graph(permute_slots(g, perm), rng)
            f_perm = SemanticFrame.from_bin_graph(g_perm)
            assert f_perm == canonical_f
            assert graphs_isomorphic(g, f_perm.to_bin_graph(), check_lang=True, check_pragmatics=True)

    # Confirm co-reference preserved as a single shared GraphNode (not duplicated!).
    g_coref = depth_4_frame.to_bin_graph()
    cat_nodes = [n for n in g_coref.nodes if n.concept_id == "CONCEPT:cat"]
    assert len(cat_nodes) == 1
    cat_in_edges = [e for e in g_coref.edges if e.dst == cat_nodes[0].slot_id]
    assert len(cat_in_edges) == 2


# ---------------------------------------------------------------------------
# 6. validate_frame() negative cases
# ---------------------------------------------------------------------------


def test_validate_frame_rejects_invalid_structures_and_modifiers() -> None:
    cfg = load_model_config(ROOT, use_local_override=False)
    max_depth = cfg.structure.max_frame_depth
    max_slots = cfg.structure.max_entity_slots

    # Depth > max_frame_depth (config default AND custom override).
    nested = SemanticFrame(intent=Intent.ASSERT, predicate="CONCEPT:sleep")
    for _ in range(max_depth):
        nested = SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:go",
            sub_clauses=(SubClause(EdgeType.AND, nested),),
        )
    assert nested.depth() == max_depth + 1
    with pytest.raises(ValueError, match="depth"):
        validate_frame(nested)

    depth_3 = SemanticFrame(
        intent=Intent.ASSERT,
        predicate="CONCEPT:go",
        sub_clauses=(
            SubClause(
                EdgeType.THEN,
                SemanticFrame(
                    intent=Intent.ASSERT,
                    predicate="CONCEPT:eat",
                    sub_clauses=(SubClause(EdgeType.AND, SemanticFrame(intent=Intent.GREET)),),
                ),
            ),
        ),
    )
    validate_frame(depth_3, max_frame_depth=3)
    with pytest.raises(ValueError, match="depth"):
        validate_frame(depth_3, max_frame_depth=2)

    # Node count > max_entity_slots (including property/quantity nodes).
    too_many = SemanticFrame(
        intent=Intent.ASSERT,
        predicate="CONCEPT:see",
        arguments=tuple(
            FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:cat")) for _ in range(max_slots)
        ),
    )
    with pytest.raises(ValueError, match="max_entity_slots"):
        validate_frame(too_many)

    prop_heavy = SemanticFrame(
        intent=Intent.ASSERT,
        predicate="CONCEPT:be",
        arguments=(
            FrameArgument(
                EdgeType.THEME,
                FrameEntity("CONCEPT:box", properties=("CONCEPT:red", "CONCEPT:big"), quantity="2"),
            ),
        ),
    )
    # 1 root + 1 entity + 2 props + 1 quantity = 5 nodes.
    validate_frame(prop_heavy, max_entity_slots=5)
    with pytest.raises(ValueError, match="max_entity_slots"):
        validate_frame(prop_heavy, max_entity_slots=4)

    # ASK_WH without query slot.
    with pytest.raises(ValueError, match="ASK_WH"):
        validate_frame(
            SemanticFrame(
                intent=Intent.ASK_WH,
                predicate="CONCEPT:at_in",
                arguments=(FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:cat")),),
            )
        )

    # Conflicting tenses.
    for bad_tense in (
        ModifierFlag.PAST | ModifierFlag.FUT,
        ModifierFlag.PAST | ModifierFlag.PRES,
        ModifierFlag.PRES | ModifierFlag.FUT,
    ):
        with pytest.raises(ValueError, match="tense"):
            validate_frame(
                SemanticFrame(intent=Intent.ASSERT, predicate="CONCEPT:go", predicate_modifiers=int(bad_tense))
            )

    # Conflicting DEF|INDEF and PROXIMAL|DISTAL.
    with pytest.raises(ValueError, match="DEF and INDEF"):
        validate_frame(
            SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:see",
                arguments=(
                    FrameArgument(
                        EdgeType.THEME,
                        FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.DEF | ModifierFlag.INDEF)),
                    ),
                ),
            )
        )
    with pytest.raises(ValueError, match="PROXIMAL and DISTAL"):
        validate_frame(
            SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:see",
                arguments=(
                    FrameArgument(
                        EdgeType.THEME,
                        FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.PROXIMAL | ModifierFlag.DISTAL)),
                    ),
                ),
            )
        )

    # Invalid sub-clause connector (AGENT is not in CLAUSE_CONNECTOR_EDGES).
    with pytest.raises(ValueError, match="CLAUSE_CONNECTOR_EDGES"):
        validate_frame(
            SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:go",
                sub_clauses=(SubClause(EdgeType.AGENT, SemanticFrame(intent=Intent.GREET)),),
            )
        )

    # Mismatched co-referenced slot_hint.
    violations = check_frame(
        SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:see",
            arguments=(
                FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:cat", slot_hint=2)),
                FrameArgument(EdgeType.PATIENT, FrameEntity("CONCEPT:dog", slot_hint=2)),
            ),
        )
    )
    assert any("mismatched" in v for v in violations)


# ---------------------------------------------------------------------------
# 7. UTF-8 OOV byte encoder/decoder (oov.py)
# ---------------------------------------------------------------------------


def test_utf8_oov_byte_stream_contract_and_truncation_safety() -> None:
    cfg = load_model_config(ROOT, use_local_override=False)
    c_byte = cfg.structure.max_oov_bytes
    assert c_byte == 32

    assert (PAD_ID, BOS_ID, EOS_ID, UNK_ID, BYTE_VOCAB_SIZE) == (0, 256, 257, 258, 259)
    assert MAX_LATTICE_CANDIDATES == 3

    samples = ["hello", "cat", "chim cánh cụt", "đồng hồ", "zorpblax", ""]
    surf_bytes, surf_mask = encode_sequence_bytes(samples)
    assert surf_bytes.shape == (len(samples), c_byte)
    assert surf_bytes.dtype == np.int16
    assert surf_mask.shape == (len(samples),) and surf_mask.dtype == np.bool_
    assert bool(surf_mask.all())

    for idx, text in enumerate(samples):
        row = surf_bytes[idx]
        assert int(row[0]) == BOS_ID
        assert EOS_ID in row.tolist()
        assert decode_token_bytes(row) == normalize_nfc(text)

    # NFD decomposed Vietnamese normalizes to NFC losslessly.
    nfd_cat = unicodedata.normalize("NFD", "chim cánh cụt")
    assert decode_token_bytes(encode_token_bytes(nfd_cat)) == "chim cánh cụt"
    assert strip_vi_accents("đồng hồ Đẹp") == "dong ho Dep"

    # NUL byte mapped to UNK_ID (never collides with PAD_ID=0).
    nul_arr = encode_token_bytes("a\x00b")
    assert UNK_ID in nul_arr.tolist()
    assert "\ufffd" in decode_token_bytes(nul_arr)

    # Truncation safety inside a multi-byte Vietnamese character (no UnicodeDecodeError!).
    long_vi = "đồng hồ tiếng Việt rất đẹp và chim cánh cụt dễ thương"
    trunc = encode_token_bytes(long_vi, max_oov_bytes=12)
    assert trunc.shape == (12,) and trunc.dtype == np.int16
    assert int(trunc[0]) == BOS_ID and int(trunc[-1]) == EOS_ID
    decoded_trunc = decode_token_bytes(trunc)
    assert isinstance(decoded_trunc, str) and len(decoded_trunc) > 0

    # Padding & truncation on encode_sequence_bytes.
    padded_b, padded_m = encode_sequence_bytes(["a", "b"], max_surface_len=5)
    assert padded_b.shape == (5, c_byte)
    assert padded_m.tolist() == [True, True, False, False, False]
    assert np.all(padded_b[2:] == PAD_ID)

    cut_b, cut_m = encode_sequence_bytes(["a", "b", "c", "d"], max_surface_len=2)
    assert cut_b.shape == (2, c_byte) and cut_m.tolist() == [True, True]

    assert is_oov_token(()) is True
    assert is_oov_token(("x",)) is False

    # LatticeToken enforces candidate cap A <= 3.
    with pytest.raises(ValueError, match="exceeding cap"):
        LatticeToken(
            index=0,
            text="x",
            normalized="x",
            lemma_hint="x",
            pos_hint=PosTag.NOUN,
            particle_id=0,
            is_oov=False,
            candidates=tuple(object() for _ in range(4)),  # type: ignore[arg-type]
        )


# ---------------------------------------------------------------------------
# 8. EN frontend (en_surface.py)
# ---------------------------------------------------------------------------


def test_en_contractions_morphology_articles_polysemy_and_oov(seeded_store: MemoryStore) -> None:
    cfg = load_model_config(ROOT, use_local_override=False)
    morph = EnglishMorphology(store=seeded_store)
    fe = EnglishSurfaceFrontend(seeded_store, model_config=cfg)

    # Contraction expansion (ASCII apostrophe, curly apostrophe, spaced typo, keep possessive).
    assert expand_contractions("don't").lower() == "do not"
    assert expand_contractions("won't").lower() == "will not"
    assert expand_contractions("it's").lower() == "it is"
    assert expand_contractions("don t").lower() == "do not"
    assert expand_contractions("can t").lower() == "can not"
    assert expand_contractions("I’m sure they’re not").lower() == "i am sure they are not"
    assert expand_contractions("The cat's box isn't open.") == "The cat's box is not open."
    assert "'s" in tokenize_en("The cat's box.")

    # Irregular verbs, nouns, adjectives (plus ALL 94 rows in morphology_en.json).
    assert morph.inflect_verb("be", "PRES_1SG") == "am"
    assert morph.inflect_verb("be", "PRES_3SG") == "is"
    assert morph.inflect_verb("be", "PRES_PL") == "are"
    assert morph.inflect_verb("be", "PAST") == "was"
    assert morph.inflect_verb("be", "PAST_PL") == "were"
    assert morph.inflect_verb("be", "PAST_PART") == "been"
    assert morph.inflect_verb("be", "PROG") == "being"
    assert morph.inflect_verb("eat", "PAST") == "ate"
    assert morph.inflect_verb("eat", "PAST_PART") == "eaten"
    assert morph.inflect_verb("go", "PAST") == "went"
    assert morph.inflect_verb("go", "PAST_PART") == "gone"
    assert morph.inflect_verb("run", "PAST") == "ran"
    assert morph.inflect_verb("run", "PROG") == "running"
    assert morph.inflect_noun("child", plural=True) == "children"
    assert morph.inflect_noun("mouse", plural=True) == "mice"
    assert morph.inflect_noun("fish", plural=True) == "fish"
    assert morph.inflect_noun("box", plural=True) == "boxes"
    assert morph.inflect_noun("leaf", plural=True) == "leaves"

    assert any(lem == "eat" and "PAST" in tags for lem, tags in morph.lemmatize("ate"))
    assert any(lem == "eat" and "PAST_PART" in tags for lem, tags in morph.lemmatize("eaten"))
    assert any(lem == "go" and "PAST" in tags for lem, tags in morph.lemmatize("went"))
    assert any(lem == "go" and "PAST_PART" in tags for lem, tags in morph.lemmatize("gone"))
    assert any(lem == "run" and "PAST" in tags for lem, tags in morph.lemmatize("ran"))
    assert any(lem == "child" and "PLURAL" in tags for lem, tags in morph.lemmatize("children"))
    assert any(lem == "mouse" and "PLURAL" in tags for lem, tags in morph.lemmatize("mice"))
    assert any(lem == "good" and "COMP" in tags for lem, tags in morph.lemmatize("better"))
    assert any(lem == "good" and "SUPER" in tags for lem, tags in morph.lemmatize("best"))
    assert any(lem == "leaf" and "PLURAL" in tags for lem, tags in morph.lemmatize("leaves"))

    # Exhaustive check over every row of data/seed/morphology_en.json.
    morph_rows = json.loads((SEED_DIR / "morphology_en.json").read_text(encoding="utf-8"))
    for row in morph_rows:
        lemma, pos, tag, infl = row["lemma"], row["pos"], row["form_tag"], row["inflected"]
        if pos == "VERB":
            assert morph.inflect_verb(lemma, tag) == infl
        elif pos == "NOUN" and tag == "PLURAL":
            assert morph.inflect_noun(lemma, plural=True) == infl
        assert any(lem == lemma for lem, _ in morph.lemmatize(infl)), f"Failed lemmatize({infl!r}) -> {lemma!r}"

    # Regular spelling rules.
    assert morph.inflect_verb("carry", "PRES_3SG") == "carries"
    assert morph.inflect_verb("carry", "PAST") == "carried"
    assert morph.inflect_verb("stop", "PAST") == "stopped"
    assert morph.inflect_verb("stop", "PROG") == "stopping"
    assert morph.inflect_verb("make", "PROG") == "making"
    assert morph.inflect_verb("watch", "PRES_3SG") == "watches"
    assert morph.inflect_verb("lie", "PROG") == "lying"
    assert morph.inflect_verb("open", "PAST") == "opened"
    assert any(lem == "carry" for lem, _ in morph.lemmatize("carries"))
    assert any(lem == "carry" for lem, _ in morph.lemmatize("carried"))
    assert any(lem == "stop" for lem, _ in morph.lemmatize("stopped"))
    assert any(lem == "make" for lem, _ in morph.lemmatize("making"))

    # Indefinite articles a/an + exceptions.
    assert morph.choose_indefinite_article("apple") == "an"
    assert morph.choose_indefinite_article("hour") == "an"
    assert morph.choose_indefinite_article("honest") == "an"
    assert morph.choose_indefinite_article("university") == "a"
    assert morph.choose_indefinite_article("user") == "a"
    assert morph.choose_indefinite_article("uniform") == "a"
    assert morph.choose_indefinite_article("one") == "a"
    assert morph.choose_indefinite_article("european") == "a"
    assert morph.choose_indefinite_article("cat") == "a"

    # Soft Lattice preserves polysemy with A <= 3 (even when caller requests max_candidates=10).
    for word, expected_senses in (
        ("run", {"CONCEPT:run", "CONCEPT:execute"}),
        ("bat", {"CONCEPT:bat_animal", "CONCEPT:bat_stick"}),
        ("bank", {"CONCEPT:bank_building", "CONCEPT:river_bank"}),
        ("light", {"CONCEPT:light_noun", "CONCEPT:light_weight", "CONCEPT:bright"}),
    ):
        an = fe.analyze(word, max_candidates=10)
        assert len(an.tokens) == 1
        tok = an.tokens[0]
        assert 2 <= len(tok.candidates) <= MAX_LATTICE_CANDIDATES
        assert expected_senses.issubset({c.concept_id for c in tok.candidates})

    # OOV nonce word flagged cleanly with lossless UTF-8 byte encoding (no <UNK> loss).
    oov_an = fe.analyze("The zorpblax ate an apple.")
    assert oov_an.surf_bytes.shape[1] == cfg.structure.max_oov_bytes
    assert oov_an.cand_closed_ids.shape == (len(oov_an.tokens), 4)
    assert oov_an.cand_closed_ids.dtype == np.int32
    z_tok = next(t for t in oov_an.tokens if t.normalized == "zorpblax")
    assert z_tok.is_oov is True
    assert z_tok.pos_hint == PosTag.OOV
    assert int(oov_an.cand_closed_ids[z_tok.index, 3]) == 1
    assert decode_token_bytes(oov_an.surf_bytes[z_tok.index]) == "zorpblax"
    # Irregular verb "ate" in the same sentence resolves to CONCEPT:eat.
    ate_tok = next(t for t in oov_an.tokens if t.normalized == "ate")
    assert "CONCEPT:eat" in {c.concept_id for c in ate_tok.candidates}

    # build_cand_concept_vecs returns [L, A, d_c] float32.
    d_c = cfg.presets["bin-base"].concept_vec_dim
    vec_map = {"CONCEPT:apple": np.full((d_c,), 0.5, dtype=np.float32)}
    cvecs = oov_an.build_cand_concept_vecs(vec_map.get, concept_vec_dim=d_c)
    assert cvecs.shape == (len(oov_an.tokens), MAX_LATTICE_CANDIDATES, d_c)
    assert cvecs.dtype == np.float32
    apple_idx = next(t.index for t in oov_an.tokens if t.normalized == "apple")
    assert np.allclose(cvecs[apple_idx, 0], 0.5)

    # Wrapper extraction must NOT empty a single-word sentence.
    core_single, wrp_single = fe.extract_wrappers("Please.")
    assert core_single == "Please." and wrp_single == ()


# ---------------------------------------------------------------------------
# 9. VI frontend (vi_surface.py)
# ---------------------------------------------------------------------------


def test_vi_nfc_unaccented_homonyms_overlapping_compounds_hints_and_wrappers(
    seeded_store: MemoryStore,
) -> None:
    cfg = load_model_config(ROOT, use_local_override=False)
    fe = VietnameseSurfaceFrontend(seeded_store, model_config=cfg)

    # Unicode NFD -> NFC yields IDENTICAL analysis to composed NFC!
    nfc_sent = "Dạ, con mèo ở trong cái hộp đỏ ạ."
    nfd_sent = unicodedata.normalize("NFD", nfc_sent)
    assert nfc_sent != nfd_sent
    assert normalize_vi(nfd_sent) == normalize_vi(nfc_sent)
    assert tokenize_vi(nfd_sent) == tokenize_vi(nfc_sent)

    an_nfc = fe.analyze(nfc_sent)
    an_nfd = fe.analyze(nfd_sent)
    assert unicodedata.is_normalized("NFC", an_nfd.normalized_text)
    assert unicodedata.is_normalized("NFC", an_nfd.core_text)
    assert an_nfd.normalized_text == an_nfc.normalized_text
    assert an_nfd.core_text == an_nfc.core_text
    assert an_nfd.wrappers == an_nfc.wrappers
    assert an_nfd.tokens == an_nfc.tokens
    assert an_nfd.spans == an_nfc.spans
    assert an_nfd.cand_concept_ids == an_nfc.cand_concept_ids
    np.testing.assert_array_equal(an_nfd.surf_bytes, an_nfc.surf_bytes)
    np.testing.assert_array_equal(an_nfd.cand_closed_ids, an_nfc.cand_closed_ids)
    assert [w.wrapper_id for w in an_nfc.wrappers] == ["vi_wrap_da_a"]
    assert an_nfc.core_text == "con mèo ở trong cái hộp đỏ."

    # Lightweight unaccented fallback ("con meo o dau" finds CONCEPT:cat).
    an_plain = fe.analyze("con meo o dau")
    meo_tok = an_plain.tokens[1]
    assert any(c.concept_id == "CONCEPT:cat" and c.match_kind == "no_accent" for c in meo_tok.candidates)
    an_hs_plain = fe.analyze("hoc sinh")
    assert "CONCEPT:student" in _all_lattice_concepts(an_hs_plain)

    # Soft Lattice preserves VI homonyms (A <= 3).
    for word, expected_senses in (
        ("đá", {"CONCEPT:stone", "CONCEPT:ice", "CONCEPT:kick"}),
        ("đường", {"CONCEPT:road", "CONCEPT:sugar"}),
        ("bàn", {"CONCEPT:table", "CONCEPT:discuss"}),
    ):
        an_h = fe.analyze(word)
        assert len(an_h.tokens) == 1
        cands = an_h.tokens[0].candidates
        assert len(cands) <= MAX_LATTICE_CANDIDATES
        assert expected_senses.issubset({c.concept_id for c in cands})

    # Overlapping compounds: "học sinh học" retains BOTH (0,2,"học sinh") AND (1,3,"sinh học")!
    an_ov = fe.analyze("học sinh học")
    assert len(an_ov.tokens) == 3
    span_triples = {(s.start, s.end, s.surface) for s in an_ov.spans}
    assert (0, 2, "học sinh") in span_triples
    assert (1, 3, "sinh học") in span_triples
    assert (0, 1, "học") in span_triples
    assert (1, 2, "sinh") in span_triples
    assert (2, 3, "học") in span_triples

    for tok in an_ov.tokens:
        assert len(tok.candidates) <= MAX_LATTICE_CANDIDATES
    assert {"CONCEPT:student", "CONCEPT:study"}.issubset({c.concept_id for c in an_ov.tokens[0].candidates})
    assert {"CONCEPT:student", "CONCEPT:biology"}.issubset({c.concept_id for c in an_ov.tokens[1].candidates})
    assert {"CONCEPT:biology", "CONCEPT:study"}.issubset({c.concept_id for c in an_ov.tokens[2].candidates})

    # Second overlapping compound check: "cửa sổ tay" -> (0,2,"cửa sổ") & (1,3,"sổ tay").
    an_ov2 = fe.analyze("cửa sổ tay")
    ov2_spans = {(s.start, s.end, s.surface) for s in an_ov2.spans}
    assert (0, 2, "cửa sổ") in ov2_spans and (1, 3, "sổ tay") in ov2_spans

    # Function-word / particle hints (tense, negation, classifier, quantifier, intensifier, topic).
    an_hints = fe.analyze("Những con mèo thì đã không rất nhỏ chưa sẽ đang cái")
    by_tok = {t.normalized: t.particle_id for t in an_hints.tokens}
    assert by_tok["đã"] == int(ParticleHint.TENSE_PAST)
    assert by_tok["đang"] == int(ParticleHint.ASPECT_PROG)
    assert by_tok["sẽ"] == int(ParticleHint.TENSE_FUT)
    assert by_tok["không"] == int(ParticleHint.NEG)
    assert by_tok["chưa"] == int(ParticleHint.NEG_PERF)
    assert by_tok["con"] == int(ParticleHint.CLASSIFIER)
    assert by_tok["cái"] == int(ParticleHint.CLASSIFIER)
    assert by_tok["những"] == int(ParticleHint.QUANTIFIER)
    assert by_tok["rất"] == int(ParticleHint.INTENSIFIER)
    assert by_tok["thì"] == int(ParticleHint.TOPIC_MARKER)

    # Pragmatic Wrapper extraction across all listed VI particles (preserving core text & punct).
    wrapper_cases = [
        ("Dạ, con mèo ở đây.", "con mèo ở đây.", "dạ", ""),
        ("Con mèo ở đây à?", "Con mèo ở đây?", "", "à"),
        ("Con mèo ở đây ạ.", "Con mèo ở đây.", "", "ạ"),
        ("Con mèo ở đây nhé.", "Con mèo ở đây.", "", "nhé"),
        ("Con mèo ở đây nhỉ?", "Con mèo ở đây?", "", "nhỉ"),
        ("Con mèo ở đây đấy.", "Con mèo ở đây.", "", "đấy"),
        ("Con mèo ở đây chứ.", "Con mèo ở đây.", "", "chứ"),
        ("Con mèo ở đây thôi.", "Con mèo ở đây.", "", "thôi"),
        ("Con mèo ở đây hả?", "Con mèo ở đây?", "", "hả"),
        ("Dạ, con mèo ở đây ạ.", "con mèo ở đây.", "dạ", "ạ"),
    ]
    for raw, expected_core, exp_pref, exp_suff in wrapper_cases:
        core, wrps = fe.extract_wrappers(raw)
        assert core == expected_core, f"For {raw!r}: got core={core!r}"
        assert len(wrps) == 1, f"For {raw!r}: got wrappers={wrps!r}"
        assert wrps[0].prefix_text == exp_pref
        assert wrps[0].suffix_text == exp_suff


# ---------------------------------------------------------------------------
# 10. Neural-First static & runtime audit test
# ---------------------------------------------------------------------------


def test_neural_first_frontend_static_audit() -> None:
    # SurfaceAnalysis MUST NOT carry intent, predicate, semantic roles, frame, graph, or coref.
    sa_fields = {f.name for f in dataclasses.fields(SurfaceAnalysis)}
    forbidden_fields = {
        "intent",
        "predicate",
        "role",
        "roles",
        "frame",
        "semantic_frame",
        "graph",
        "bin_graph",
        "coref",
        "coreference",
        "arguments",
    }
    assert sa_fields.isdisjoint(forbidden_fields), f"Forbidden fields on SurfaceAnalysis: {sa_fields & forbidden_fields}"

    # Inspect AST & methods of EnglishSurfaceFrontend and VietnameseSurfaceFrontend.
    forbidden_symbols = {
        "Intent",
        "SemanticFrame",
        "BinGraph",
        "FrameArgument",
        "FrameEntity",
        "SubClause",
        "GraphNode",
        "GraphEdge",
        "EdgeType",
    }
    forbidden_method_prefixes = (
        "parse",
        "predict_intent",
        "classify_intent",
        "assign_role",
        "extract_frame",
        "extract_graph",
        "resolve_coref",
        "to_frame",
        "to_bin_graph",
    )

    # Build map of module-level functions across all split frontend modules so we audit
    # EVERY module-level helper transitively reachable from either frontend (not just class bodies).
    module_trees = {
        rel: ast.parse((ROOT / rel).read_text(encoding="utf-8"))
        for rel in (
            "src/representation/en_surface.py",
            "src/representation/vi_surface.py",
            "src/representation/surface_common.py",
            "src/representation/en_morphology.py",
        )
    }
    all_top_funcs: dict[str, ast.FunctionDef] = {}
    for tree in module_trees.values():
        for node in tree.body:
            if isinstance(node, ast.FunctionDef):
                all_top_funcs[node.name] = node

    # Explicitly also verify the public top-level frontend helpers.
    seed_helpers: set[str] = {
        "expand_contractions",
        "tokenize_en",
        "normalize_vi",
        "tokenize_vi",
        "extract_pragmatic_wrappers",
        "select_diverse_token_candidates",
    }

    for rel_path, cls_name, cls_obj in (
        ("src/representation/en_surface.py", "EnglishSurfaceFrontend", EnglishSurfaceFrontend),
        ("src/representation/vi_surface.py", "VietnameseSurfaceFrontend", VietnameseSurfaceFrontend),
    ):
        for name, _ in inspect.getmembers(cls_obj, predicate=inspect.isfunction):
            assert not name.startswith(forbidden_method_prefixes), (
                f"Neural-First violation: forbidden frontend method {cls_name}.{name}"
            )

        tree = module_trees[rel_path]
        cls_node = next(
            n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name
        )
        referenced_names = {n.id for n in ast.walk(cls_node) if isinstance(n, ast.Name)}
        leaked = referenced_names & forbidden_symbols
        assert not leaked, f"Neural-First violation: {cls_name} references {sorted(leaked)}"
        seed_helpers.update(referenced_names & set(all_top_funcs))

    # Transitively walk every module-level helper reachable from the frontends.
    visited_funcs: set[str] = set()
    queue = sorted(seed_helpers)
    while queue:
        fname = queue.pop()
        if fname in visited_funcs or fname not in all_top_funcs:
            continue
        visited_funcs.add(fname)
        fnode = all_top_funcs[fname]
        assert not fname.startswith(forbidden_method_prefixes), (
            f"Neural-First violation: forbidden frontend helper function {fname}"
        )
        refs = {n.id for n in ast.walk(fnode) if isinstance(n, ast.Name)}
        leaked = refs & forbidden_symbols
        assert not leaked, f"Neural-First violation: helper {fname}() references {sorted(leaked)}"
        for callee in sorted(refs & set(all_top_funcs) - visited_funcs):
            queue.append(callee)
    assert {"extract_pragmatic_wrappers", "select_diverse_token_candidates", "expand_contractions", "normalize_vi"}.issubset(
        visited_funcs
    )


# ---------------------------------------------------------------------------
# 11. Full round-trip realization over ALL seed constructions (EN + VI)
# ---------------------------------------------------------------------------


def test_full_roundtrip_over_all_seed_constructions_and_wrappers(seeded_store: MemoryStore) -> None:
    # Unified SurfaceRealizer identity across module exports.
    assert en_surface_mod.SurfaceRealizer is SurfaceRealizer
    assert vi_surface_mod.SurfaceRealizer is SurfaceRealizer

    cfg = load_model_config(ROOT, use_local_override=False)
    m = cfg.structure.max_entity_slots
    rng = random.Random(314)

    realizer = SurfaceRealizer(seeded_store)
    en_fe = EnglishSurfaceFrontend(seeded_store, model_config=cfg)
    vi_fe = VietnameseSurfaceFrontend(seeded_store, model_config=cfg)

    all_en = json.loads((SEED_DIR / "constructions_en.json").read_text(encoding="utf-8"))
    all_vi = json.loads((SEED_DIR / "constructions_vi.json").read_text(encoding="utf-8"))
    assert len(all_en) >= 18 and len(all_vi) >= 18

    for lang, cx_list, frontend in ((Lang.EN, all_en, en_fe), (Lang.VI, all_vi, vi_fe)):
        for cx in cx_list:
            cx_id = str(cx["construction_id"])
            frame, expected_concepts = _build_frame_for_construction(cx, lang)
            graph = frame.to_bin_graph()
            perm = _random_perm_map([n.slot_id for n in graph.nodes], m, rng)
            graph_perm = _shuffle_graph(permute_slots(graph, perm), rng)

            text_from_frame = realizer.realize(frame, lang=lang, construction_id=cx_id)
            text_from_graph = realizer.realize(graph, lang=lang, construction_id=cx_id)
            text_from_perm = realizer.realize(graph_perm, lang=lang, construction_id=cx_id)

            assert text_from_frame == text_from_graph == text_from_perm, (
                f"{cx_id}: frame/graph/permuted realizations diverged: "
                f"{text_from_frame!r} vs {text_from_graph!r} vs {text_from_perm!r}"
            )
            assert text_from_frame.strip(), f"{cx_id}: empty realization"
            assert unicodedata.is_normalized("NFC", text_from_frame), f"{cx_id}: not NFC"
            for bad_tok in ("{", "}", "[", "]", "CONCEPT:", "FUNC:"):
                assert bad_tok not in text_from_frame, f"{cx_id}: unresolved token {bad_tok!r} in {text_from_frame!r}"

            expected_punct = str(cx["frame_template"].get("punctuation", ""))
            if expected_punct:
                assert text_from_frame.endswith(expected_punct), (
                    f"{cx_id}: expected trailing {expected_punct!r}, got {text_from_frame!r}"
                )

            # Automatic construction selection also yields non-empty grammatical output.
            auto_cx = realizer.select_construction(frame, lang)
            assert auto_cx["intent"] == cx["intent"]
            auto_text = realizer.realize(frame, lang=lang)
            assert auto_text.strip() and "{" not in auto_text

            # Re-analyze realized text via Soft Surface frontend: every content concept appears in lattice!
            analysis = frontend.analyze(text_from_frame)
            lattice_concepts = _all_lattice_concepts(analysis)
            missing = sorted(expected_concepts - lattice_concepts)
            assert not missing, (
                f"{cx_id} ({text_from_frame!r}): missing concepts in Soft Lattice: {missing}"
            )
            for tok in analysis.tokens:
                assert len(tok.candidates) <= MAX_LATTICE_CANDIDATES

    # Optional `?` slots present vs omitted (and requires_role literals omitted cleanly).
    en_full = SemanticFrame(
        intent=Intent.ASSERT,
        predicate="CONCEPT:go",
        arguments=(
            FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:dog", modifiers=int(ModifierFlag.DEF))),
            FrameArgument(EdgeType.SOURCE, FrameEntity("CONCEPT:garden", modifiers=int(ModifierFlag.DEF))),
            FrameArgument(EdgeType.GOAL, FrameEntity("CONCEPT:kitchen", modifiers=int(ModifierFlag.DEF))),
        ),
        target_lang=Lang.EN,
    )
    en_min = SemanticFrame(
        intent=Intent.ASSERT,
        predicate="CONCEPT:go",
        arguments=(
            FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:dog", modifiers=int(ModifierFlag.DEF))),
        ),
        target_lang=Lang.EN,
    )
    txt_full = realizer.realize(en_full, lang=Lang.EN, construction_id="en_assert_action")
    txt_min = realizer.realize(en_min, lang=Lang.EN, construction_id="en_assert_action")
    assert "from" in txt_full and "to" in txt_full
    assert "from" not in txt_min and "to" not in txt_min and "in" not in txt_min

    # VI optional pro-drop ([AGENT]? and [THEME]? omitted cleanly) + PRO_DROP flag.
    vi_prodrop = SemanticFrame(
        intent=Intent.ASSERT,
        predicate="CONCEPT:eat",
        predicate_modifiers=int(ModifierFlag.NEG | ModifierFlag.PERF),
        target_lang=Lang.VI,
    )
    vi_prodrop_txt = realizer.realize(vi_prodrop, lang=Lang.VI, construction_id="vi_assert_action")
    assert vi_prodrop_txt == "Chưa ăn."

    vi_prodrop_loc = SemanticFrame(
        intent=Intent.ASK_WH,
        predicate="CONCEPT:at_in",
        arguments=(
            FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.PRO_DROP))),
            FrameArgument(EdgeType.LOCATION, FrameEntity(kind=NodeKind.QUERY_VAR, is_query=True)),
        ),
        target_lang=Lang.VI,
    )
    assert realizer.realize(vi_prodrop_loc, lang=Lang.VI, construction_id="vi_ask_wh_location") == "Ở đâu?"

    # VI topic-comment constructions (explicit TOPIC + "thì", and optional TOPIC on copula omitted).
    vi_topic_loc = SemanticFrame(
        intent=Intent.ASSERT,
        predicate="CONCEPT:at_in",
        arguments=(
            FrameArgument(EdgeType.TOPIC, FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.DEF))),
            FrameArgument(EdgeType.LOCATION, FrameEntity("CONCEPT:kitchen", modifiers=int(ModifierFlag.DEF))),
        ),
        target_lang=Lang.VI,
    )
    assert realizer.select_construction(vi_topic_loc, Lang.VI)["construction_id"] == "vi_topic_location"
    topic_txt = realizer.realize(vi_topic_loc, lang=Lang.VI)
    assert "thì" in topic_txt and "mèo" in topic_txt and "bếp" in topic_txt

    vi_cop_no_topic = SemanticFrame(
        intent=Intent.ASSERT,
        predicate="CONCEPT:be",
        arguments=(
            FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:apple", modifiers=int(ModifierFlag.DEF))),
            FrameArgument(EdgeType.HAS_PROP, FrameEntity("CONCEPT:red", kind=NodeKind.PROPERTY)),
        ),
        target_lang=Lang.VI,
    )
    cop_txt = realizer.realize(vi_cop_no_topic, lang=Lang.VI, construction_id="vi_assert_copula")
    assert "thì" not in cop_txt and "là" not in cop_txt and "đỏ" in cop_txt

    # Attach & re-extract EVERY single pragmatic wrapper in data/seed/pragmatic_wrappers.json!
    base_vi_frame = SemanticFrame(
        intent=Intent.ASSERT,
        predicate="CONCEPT:at_in",
        arguments=(
            FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.DEF))),
            FrameArgument(
                EdgeType.LOCATION,
                FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.DEF), properties=("CONCEPT:red",)),
            ),
        ),
        target_lang=Lang.VI,
    )
    base_en_frame = dataclasses.replace(base_vi_frame, target_lang=Lang.EN)
    core_vi = realizer.realize(base_vi_frame, lang=Lang.VI, attach_wrappers=False)
    core_en = realizer.realize(base_en_frame, lang=Lang.EN, attach_wrappers=False)

    all_wrappers = json.loads((SEED_DIR / "pragmatic_wrappers.json").read_text(encoding="utf-8"))
    for wrp in all_wrappers:
        wid = str(wrp["wrapper_id"])
        wlang = Lang[str(wrp["lang"])]
        frame = base_vi_frame if wlang == Lang.VI else base_en_frame
        expected_core = core_vi if wlang == Lang.VI else core_en
        frontend = vi_fe if wlang == Lang.VI else en_fe

        wrapped = realizer.realize(frame, lang=wlang, wrapper_ids=[wid])
        assert wrapped != expected_core, f"Wrapper {wid} had no effect on {expected_core!r}"
        extracted_core, extracted_wrps = frontend.extract_wrappers(wrapped)
        assert [w.wrapper_id for w in extracted_wrps] == [wid], (
            f"Wrapper {wid} round-trip failed on {wrapped!r}: got {extracted_wrps!r}"
        )
        assert extracted_core.lower() == expected_core.lower()

    # Cross-lingual symmetry: one shared BinGraph realizes cleanly in both EN and VI and recovers core concepts.
    shared_graph = base_vi_frame.to_bin_graph()
    out_en = realizer.realize(shared_graph, lang=Lang.EN)
    out_vi = realizer.realize(shared_graph, lang=Lang.VI)
    shared_concepts = {"CONCEPT:cat", "CONCEPT:box", "CONCEPT:red", "CONCEPT:at_in"}
    assert shared_concepts.issubset(_all_lattice_concepts(en_fe.analyze(out_en)))
    assert shared_concepts.issubset(_all_lattice_concepts(vi_fe.analyze(out_vi)))


# ---------------------------------------------------------------------------
# 12. Gói A audit regressions: Graph / Frames / OOV (C6, C7, M14, M15, M17)
# ---------------------------------------------------------------------------


def test_goi_a_graph_frames_oov_regressions() -> None:
    # M17: Phase-3 CPG positional edges & CODE_INTENTS (+ EdgeType.LOCKED_BY = 61).
    assert len(EdgeType) == 62 <= 63
    cpg_new = {
        EdgeType.NEXT_SIBLING,
        EdgeType.ARG_0,
        EdgeType.ARG_1,
        EdgeType.ARG_2,
        EdgeType.ARG_3,
    }
    assert cpg_new.issubset(CODE_EDGE_TYPES)
    assert CODE_INTENTS == frozenset({Intent.CODE_QUERY, Intent.CODE_PATCH, Intent.CODE_EXPLAIN})

    # C6: graphs_isomorphic() solves hard multi-component regular graphs in milliseconds (no hang!).
    def _directed_cycles(lengths: list[int]) -> BinGraph:
        nodes: list[GraphNode] = []
        edges: list[GraphEdge] = []
        off = 0
        for ln in lengths:
            for i in range(ln):
                nodes.append(GraphNode(off + i, NodeKind.ENTITY, "CONCEPT:box"))
                edges.append(GraphEdge(off + i, off + ((i + 1) % ln), EdgeType.AT_NEAR))
            off += ln
        return BinGraph(Domain.NL, Intent.ASSERT, tuple(nodes), tuple(edges))

    g_8c3_c6 = _directed_cycles([3] * 8 + [6])  # n=30
    g_10c3 = _directed_cycles([3] * 10)  # n=30
    t0 = time.perf_counter()
    assert not graphs_isomorphic(g_8c3_c6, g_10c3)
    dt_30_ms = (time.perf_counter() - t0) * 1000.0
    assert dt_30_ms < 250.0, f"(k-1)*C3+C6 vs (k+1)*C3 (n=30) took {dt_30_ms:.1f} ms"

    rng = random.Random(42)
    perm_30 = _random_perm_map(list(range(30)), 32, rng)
    assert graphs_isomorphic(g_8c3_c6, _shuffle_graph(permute_slots(g_8c3_c6, perm_30), rng))

    def _clique_plus_cycles(k_size: int, cycles: list[int]) -> BinGraph:
        nodes: list[GraphNode] = [GraphNode(i, NodeKind.ENTITY, "CONCEPT:box") for i in range(k_size)]
        edges: list[GraphEdge] = [
            GraphEdge(i, j, EdgeType.AT_NEAR)
            for i in range(k_size)
            for j in range(k_size)
            if i != j
        ]
        off = k_size
        for ln in cycles:
            for i in range(ln):
                nodes.append(GraphNode(off + i, NodeKind.ENTITY, "CONCEPT:box"))
                edges.append(GraphEdge(off + i, off + ((i + 1) % ln), EdgeType.AT_NEAR))
            off += ln
        return BinGraph(Domain.NL, Intent.ASSERT, tuple(nodes), tuple(edges))

    g_k10_c12 = _clique_plus_cycles(10, [12])  # n=22
    g_k10_2c6 = _clique_plus_cycles(10, [6, 6])  # n=22
    t1 = time.perf_counter()
    assert not graphs_isomorphic(g_k10_c12, g_k10_2c6)
    dt_22_ms = (time.perf_counter() - t1) * 1000.0
    assert dt_22_ms < 250.0, f"K10+C12 vs K10+2*C6 (n=22) took {dt_22_ms:.1f} ms"

    # check_pragmatics=True is order-insensitive; dangling edge raises ValueError (not KeyError).
    p_a = BinGraph(Domain.NL, Intent.GREET, (), (), pragmatic_tags=("polite", "casual"))
    p_b = BinGraph(Domain.NL, Intent.GREET, (), (), pragmatic_tags=("casual", "polite"))
    assert graphs_isomorphic(p_a, p_b, check_pragmatics=True)
    dangling = BinGraph(
        Domain.NL,
        Intent.ASSERT,
        (GraphNode(0, NodeKind.ENTITY, "CONCEPT:cat"),),
        (GraphEdge(0, 9, EdgeType.AT_IN),),
    )
    with pytest.raises(ValueError):
        graphs_isomorphic(dangling, dangling)

    # C7: E_type order invariance (min edge_type) + E_mask lossless parallel-edge round-trip.
    g_e1 = BinGraph(
        Domain.NL,
        Intent.ASSERT,
        (
            GraphNode(0, NodeKind.ENTITY, "CONCEPT:cat"),
            GraphNode(1, NodeKind.ENTITY, "CONCEPT:box"),
        ),
        (
            GraphEdge(0, 1, EdgeType.AT_NEAR),
            GraphEdge(0, 1, EdgeType.AT_IN),
            GraphEdge(0, 1, EdgeType.PART_OF),
        ),
    )
    g_e2 = dataclasses.replace(g_e1, edges=tuple(reversed(g_e1.edges)))
    t_e1 = g_e1.to_tensors()
    t_e2 = g_e2.to_tensors()
    np.testing.assert_array_equal(t_e1["E_type"], t_e2["E_type"])
    np.testing.assert_array_equal(t_e1["E_mask"], t_e2["E_mask"])
    assert int(t_e1["E_type"][0, 1]) == min(int(EdgeType.AT_NEAR), int(EdgeType.AT_IN), int(EdgeType.PART_OF))
    assert t_e1["E_mask"].dtype == np.int64

    # Reconstruct strictly from E_mask (strip edge_index & edge_attr).
    t_mask_only = {k: v for k, v in t_e1.items() if k not in {"edge_index", "edge_attr"}}
    rebuilt_mask = BinGraph.from_tensors(
        t_mask_only,
        concept_ids={0: "CONCEPT:cat", 1: "CONCEPT:box"},
    )
    assert graphs_isomorphic(g_e1, rebuilt_mask)
    assert len(rebuilt_mask.edges) == 3

    # M14: Active NodeKind.PAD rejected in BOTH validate_bin_graph() and check_frame().
    with pytest.raises(ValueError):
        validate_bin_graph(
            BinGraph(Domain.NL, Intent.ASSERT, (GraphNode(0, NodeKind.PAD, "CONCEPT:cat"),), ())
        )
    pad_violations = check_frame(
        SemanticFrame(
            Intent.ASSERT,
            predicate="CONCEPT:be",
            arguments=(FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:cat", kind=NodeKind.PAD)),),
        )
    )
    assert pad_violations

    # M15: QUERY_VAR automatically populates query_slots & decodes is_query=True.
    qv_frame = SemanticFrame(
        Intent.ASK_WH,
        predicate="CONCEPT:at_in",
        arguments=(
            FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:cat")),
            FrameArgument(EdgeType.LOCATION, FrameEntity(kind=NodeKind.QUERY_VAR, is_query=False)),
        ),
    )
    qv_g = qv_frame.to_bin_graph()
    assert len(qv_g.query_slots) == 1
    qv_back = SemanticFrame.from_bin_graph(qv_g)
    loc_back = qv_back.get_arg(EdgeType.LOCATION)
    assert loc_back is not None and loc_back.is_query is True and loc_back.kind == NodeKind.QUERY_VAR

    # M15: Symmetric shared entity permutation invariance across sub-clauses.
    sym_a = FrameEntity("CONCEPT:box", slot_hint=1)
    sym_b = FrameEntity("CONCEPT:box", slot_hint=2)
    sym_frame = SemanticFrame(
        Intent.ASSERT,
        predicate="CONCEPT:put",
        arguments=(
            FrameArgument(EdgeType.THEME, sym_a),
            FrameArgument(EdgeType.LOCATION, sym_b),
        ),
        sub_clauses=(
            SubClause(
                EdgeType.AND,
                SemanticFrame(
                    Intent.ASSERT,
                    predicate="CONCEPT:open",
                    arguments=(FrameArgument(EdgeType.PATIENT, sym_a),),
                ),
            ),
            SubClause(
                EdgeType.AND,
                SemanticFrame(
                    Intent.ASSERT,
                    predicate="CONCEPT:close",
                    arguments=(FrameArgument(EdgeType.PATIENT, sym_b),),
                ),
            ),
        ),
    )
    sym_g = sym_frame.to_bin_graph()
    sym_canon = SemanticFrame.from_bin_graph(sym_g)
    sym_slots = [n.slot_id for n in sym_g.nodes]
    for _ in range(10):
        sp = _random_perm_map(sym_slots, 32, rng)
        assert SemanticFrame.from_bin_graph(_shuffle_graph(permute_slots(sym_g, sp), rng)) == sym_canon

    # M15: Shared slot_hint validates nested child hints even on repeat, and invalid kind does not crash.
    bad_kind_v = check_frame(
        SemanticFrame(
            Intent.ASSERT,
            predicate="CONCEPT:be",
            arguments=(
                FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:cat", kind="BAD_KIND", slot_hint=1)),  # type: ignore[arg-type]
                FrameArgument(EdgeType.TOPIC, FrameEntity("CONCEPT:cat", kind="BAD_KIND", slot_hint=1)),  # type: ignore[arg-type]
            ),
        )
    )
    assert bad_kind_v
    bad_child_hint_v = check_frame(
        SemanticFrame(
            Intent.ASSERT,
            predicate="CONCEPT:see",
            arguments=(
                FrameArgument(
                    EdgeType.AGENT,
                    FrameEntity(
                        "CONCEPT:cat",
                        slot_hint=1,
                        possessor=FrameEntity("CONCEPT:child", slot_hint=2),
                    ),
                ),
                FrameArgument(
                    EdgeType.PATIENT,
                    FrameEntity(
                        "CONCEPT:cat",
                        slot_hint=1,
                        possessor=FrameEntity("CONCEPT:child", slot_hint=999),
                    ),
                ),
            ),
        )
    )
    assert bad_child_hint_v

    # M15: CODE intents and CODE_EDGE_TYPES rejected in NL check_frame().
    assert check_frame(SemanticFrame(Intent.CODE_QUERY, predicate="CONCEPT:be"))
    assert check_frame(
        SemanticFrame(
            Intent.ASSERT,
            predicate="CONCEPT:be",
            arguments=(FrameArgument(EdgeType.AST_CHILD, FrameEntity("CONCEPT:cat")),),
        )
    )

    # M15: from_bin_graph(max_entity_slots=64), predicate_literal_value & metadata, empty vs bare,
    # bare entity-only TEACH_WORD, and DAG/shared sub-clause rejection.
    hi_g = BinGraph(
        Domain.NL,
        Intent.ASSERT,
        (
            GraphNode(50, NodeKind.EVENT_PRED, "CONCEPT:be", literal_value="raw_pred", metadata=(("k", "v"),)),
            GraphNode(60, NodeKind.ENTITY, "CONCEPT:cat"),
        ),
        (GraphEdge(50, 60, EdgeType.THEME),),
    )
    hi_f = SemanticFrame.from_bin_graph(hi_g, max_entity_slots=64)
    assert hi_f.predicate_literal_value == "raw_pred"
    assert hi_f.predicate_metadata == (("k", "v"),)
    assert graphs_isomorphic(hi_g, hi_f.to_bin_graph(max_entity_slots=64))

    empty_g = BinGraph(Domain.NL, Intent.GREET, (), ())
    assert SemanticFrame.from_bin_graph(empty_g).intent == Intent.GREET

    teach_g = BinGraph(
        Domain.NL,
        Intent.TEACH_WORD,
        (
            GraphNode(0, NodeKind.ENTITY, "CONCEPT:penguin"),
            GraphNode(1, NodeKind.ENTITY, "CONCEPT:bird"),
        ),
        (GraphEdge(0, 1, EdgeType.IS_A),),
    )
    teach_f = SemanticFrame.from_bin_graph(teach_g)
    assert teach_f.get_arg(EdgeType.THEME) is not None
    assert teach_f.get_arg(EdgeType.IS_A) is not None

    dag_sub = BinGraph(
        Domain.NL,
        Intent.ASSERT,
        (
            GraphNode(0, NodeKind.EVENT_PRED, "CONCEPT:go"),
            GraphNode(1, NodeKind.EVENT_PRED, "CONCEPT:eat"),
            GraphNode(2, NodeKind.EVENT_PRED, "CONCEPT:sleep"),
        ),
        (
            GraphEdge(0, 1, EdgeType.AND),
            GraphEdge(0, 2, EdgeType.AND),
            GraphEdge(1, 2, EdgeType.THEN),
        ),
    )
    with pytest.raises(ValueError):
        SemanticFrame.from_bin_graph(dag_sub)

    # Empty whitespace quantity literal is NOT collapsed into leaf quantity.
    blank_qty_g = BinGraph(
        Domain.NL,
        Intent.ASSERT,
        (
            GraphNode(0, NodeKind.EVENT_PRED, "CONCEPT:see"),
            GraphNode(1, NodeKind.ENTITY, "CONCEPT:cat"),
            GraphNode(2, NodeKind.QUANTITY, None, literal_value=""),
        ),
        (GraphEdge(0, 1, EdgeType.THEME), GraphEdge(1, 2, EdgeType.QUANTITY)),
    )
    blank_qty_f = SemanticFrame.from_bin_graph(blank_qty_g)
    cat_ent = blank_qty_f.get_arg(EdgeType.THEME)
    assert cat_ent is not None and cat_ent.quantity is None

    # oov.py: build_cand_concept_vecs(return_mask=True) separates None pad vs zero-init Wake concept.
    sb, sm = encode_sequence_bytes(["w0", "w1"], max_surface_len=3)
    toks = (
        LatticeToken(0, "w0", "w0", "w0", PosTag.NOUN, 0, False, ()),
        LatticeToken(1, "w1", "w1", "w1", PosTag.NOUN, 0, True, ()),
    )
    sa = SurfaceAnalysis(
        lang=Lang.EN,
        raw_text="w0 w1",
        normalized_text="w0 w1",
        core_text="w0 w1",
        wrappers=(),
        tokens=toks,
        spans=(),
        surf_bytes=sb,
        surf_mask=sm,
        cand_closed_ids=np.zeros((3, 4), dtype=np.int32),
        cand_concept_ids=(
            ("CONCEPT:wake_zero", None, None),
            (None, None, None),
            (None, None, None),
        ),
    )
    vecs_only = sa.build_cand_concept_vecs(lambda _: np.zeros(8, dtype=np.float32), concept_vec_dim=8)
    assert isinstance(vecs_only, np.ndarray) and vecs_only.shape == (3, 3, 8)
    vecs, cmask = sa.build_cand_concept_vecs(
        lambda _: None, concept_vec_dim=8, return_mask=True
    )
    assert vecs.shape == (3, 3, 8) and cmask.shape == (3, 3) and cmask.dtype == np.bool_
    assert bool(cmask[0, 0]) is True and bool(cmask[0, 1]) is False and bool(cmask[1, 0]) is False

    # decode_token_bytes: mid-stream invalid UTF-8 replaced with U+FFFD, trailing truncation dropped cleanly.
    mid_bad = np.array([BOS_ID, ord("a"), 0xFF, ord("b"), EOS_ID], dtype=np.int16)
    assert decode_token_bytes(mid_bad) == "a\ufffdb"
    trail_trunc = np.array([BOS_ID, ord("a"), 0xE1, 0xBB, EOS_ID], dtype=np.int16)
    assert decode_token_bytes(trail_trunc) == "a"

    # SurfaceAnalysis.__post_init__ enforces int(surf_mask.sum()) == len(tokens).
    with pytest.raises(ValueError):
        SurfaceAnalysis(
            lang=Lang.EN,
            raw_text="w0",
            normalized_text="w0",
            core_text="w0",
            wrappers=(),
            tokens=(toks[0],),
            spans=(),
            surf_bytes=sb,
            surf_mask=sm,  # sum=2 != len(tokens)=1
            cand_closed_ids=np.zeros((3, 4), dtype=np.int32),
            cand_concept_ids=((None, None, None),) * 3,
        )


# ---------------------------------------------------------------------------
# 13. Gói A audit regressions: Surface Frontends (C5, C17, M11, M12, M13)
# ---------------------------------------------------------------------------


def test_goi_a_surface_frontend_regressions(seeded_store: MemoryStore) -> None:
    cfg = load_model_config(ROOT, use_local_override=False)
    en_fe = EnglishSurfaceFrontend(seeded_store, model_config=cfg)
    vi_fe = VietnameseSurfaceFrontend(seeded_store, model_config=cfg)
    morph = EnglishMorphology(store=seeded_store)

    # C5: accented VI OOV words stay is_oov=True (oov_flag=1) and particle_id==0!
    for oov_word in ("chợ", "bán", "cà", "cả", "méo", "má", "đà"):
        an = vi_fe.analyze(oov_word)
        assert len(an.tokens) == 1
        t = an.tokens[0]
        assert t.is_oov is True, f"Accented OOV {oov_word!r} falsely matched {t.candidates!r}"
        assert int(an.cand_closed_ids[0, 3]) == 1
        assert t.particle_id == 0, f"Accented OOV {oov_word!r} got non-zero particle_id={t.particle_id}"

    # C5: unaccented "con cho" surfaces CONCEPT:dog, accented "Tôi cho bạn sách." keeps exact 'cho'.
    an_unacc = vi_fe.analyze("con cho")
    assert "CONCEPT:dog" in {c.concept_id for c in an_unacc.tokens[1].candidates}
    assert len(an_unacc.tokens[1].candidates) <= MAX_LATTICE_CANDIDATES

    an_acc_cho = vi_fe.analyze("Tôi cho bạn sách.")
    cho_tok = an_acc_cho.tokens[1]
    assert "CONCEPT:dog" not in {c.concept_id for c in cho_tok.candidates}
    assert all(c.match_kind == "exact" for c in cho_tok.candidates)

    # C5: particle_id never copied from no_accent match ("da meo").
    assert vi_fe.analyze("da meo").tokens[0].particle_id == 0

    # C17: 100% of seed function_tags in lexicon_en & lexicon_vi map in FUNCTION_TAG_TO_PARTICLE_ID.
    lex_en = json.loads((SEED_DIR / "lexicon_en.json").read_text(encoding="utf-8"))
    lex_vi = json.loads((SEED_DIR / "lexicon_vi.json").read_text(encoding="utf-8"))
    en_tags = {
        str(r.get("morph_features", {}).get("function_tag"))
        for r in lex_en
        if r.get("morph_features", {}).get("function_tag")
    }
    vi_tags = {
        str(r.get("features", {}).get("function_tag"))
        for r in lex_vi
        if r.get("features", {}).get("function_tag")
    }
    unmapped = sorted((en_tags | vi_tags) - set(FUNCTION_TAG_TO_PARTICLE_ID))
    assert not unmapped, f"Unmapped seed function_tags: {unmapped}"

    # Multi-syllable "có thể" gets non-zero ParticleHint.MODAL.
    an_co_the = vi_fe.analyze("Con chim có thể bay.")
    co_tok = an_co_the.tokens[2]
    the_tok = an_co_the.tokens[3]
    assert co_tok.particle_id == int(ParticleHint.MODAL)
    assert the_tok.particle_id == int(ParticleHint.MODAL)

    # M11: expand_contractions guards & morphological hints.
    assert expand_contractions("we re-read the book.") == "we re-read the book."
    assert expand_contractions("Don T went home.") == "Don T went home."
    assert expand_contractions("don t go") == "do not go"
    assert expand_contractions("Don t go") == "Do not go"
    assert expand_contractions("cannot") == "can not"
    assert expand_contractions("It's been raining.") == "It has been raining."
    assert expand_contractions("I'd eaten already.") == "I had eaten already."
    assert expand_contractions("I'd go home.") == "I would go home."
    assert expand_contractions("They ain't ready.") == "They are not ready."
    assert expand_contractions("He ain't ready.") == "He is not ready."

    # M12: "toes" never matches FUNC:prep_to; improved regular stems & vowel guard.
    an_toes = en_fe.analyze("toes")
    assert an_toes.tokens[0].is_oov is True
    assert "FUNC:prep_to" not in {c.concept_id for c in an_toes.tokens[0].candidates}
    assert any(lem == "agree" for lem, _ in morph.lemmatize("agreed"))
    assert any(lem == "die" for lem, _ in morph.lemmatize("dies"))
    assert any(lem == "shoe" for lem, _ in morph.lemmatize("shoes"))
    for word, bad_stem in (("bring", "br"), ("thing", "th"), ("shed", "sh")):
        assert all(lem != bad_stem for lem, _ in morph.lemmatize(word))

    # M13: wrapper false-positive guards (MUST NOT strip content words/compounds!).
    for vi_raw in (
        "Cái hộp ở đấy.",
        "Dạ dày bị đau.",
        "Vâng lời mẹ.",
        "Đúng như vậy.",
        "Họ đã thôi.",
    ):
        core, wrps = vi_fe.extract_wrappers(vi_raw)
        assert core == vi_raw and wrps == (), f"False wrapper strip on {vi_raw!r}: {core!r}, {wrps!r}"

    for en_raw in ("Well water tastes fresh.", "Well done!", "Please the teacher.", "They try to please."):
        core, wrps = en_fe.extract_wrappers(en_raw)
        assert core == en_raw and wrps == (), f"False wrapper strip on {en_raw!r}: {core!r}, {wrps!r}"

    # M13: suffix "ơi" & multi-wrapper extract -> re-attach order preservation.
    core_oi, wrps_oi = vi_fe.extract_wrappers("Bác ơi!")
    assert core_oi == "Bác!" and [w.wrapper_id for w in wrps_oi] == ["vi_wrap_oi"]

    multi_raw = "Dạ, vâng, con mèo ở đây ạ."
    m_core, m_wrps = vi_fe.extract_wrappers(multi_raw)
    assert m_core == "con mèo ở đây."
    assert [w.wrapper_id for w in m_wrps] == ["vi_wrap_da_a", "vi_wrap_vang"]
    reattached = en_surface_mod.attach_pragmatic_wrappers_text(
        m_core,
        [
            {
                "position": w.position,
                "prefix_text": w.prefix_text,
                "suffix_text": w.suffix_text,
            }
            for w in m_wrps
        ],
        Lang.VI,
    )
    assert reattached == multi_raw


# ---------------------------------------------------------------------------
# 14. Gói A audit regressions: Realizer & Seed Morphology (C8–C15, M16)
# ---------------------------------------------------------------------------


def test_goi_a_realizer_and_seed_regressions(seeded_store: MemoryStore) -> None:
    realizer = SurfaceRealizer(seeded_store)
    morph = EnglishMorphology(store=seeded_store)

    # C8: PAST_PART present for irregular verbs (incl. previously missing 7 + mean/begin/lay/quit/bear).
    for lemma, expected_pp in (
        ("buy", "bought"),
        ("find", "found"),
        ("make", "made"),
        ("read", "read"),
        ("sit", "sat"),
        ("sleep", "slept"),
        ("teach", "taught"),
        ("mean", "meant"),
        ("begin", "begun"),
        ("lay", "laid"),
        ("quit", "quit"),
        ("bear", "born"),
    ):
        assert morph.inflect_verb(lemma, "PAST_PART") == expected_pp

    # C15: EN nominative vs accusative pronoun case.
    def _poss(subj: str, obj: str) -> str:
        f = SemanticFrame(
            Intent.ASSERT,
            predicate="CONCEPT:have",
            arguments=(
                FrameArgument(EdgeType.POSSESSOR, FrameEntity(subj)),
                FrameArgument(
                    EdgeType.THEME,
                    FrameEntity(
                        obj,
                        modifiers=int(ModifierFlag.INDEF) if obj == "CONCEPT:book" else 0,
                    ),
                ),
            ),
            target_lang=Lang.EN,
        )
        return realizer.realize(f, lang=Lang.EN)

    assert _poss("CONCEPT:speaker", "CONCEPT:book") == "I have a book."
    assert _poss("CONCEPT:third_sg_m", "CONCEPT:book") == "He has a book."
    assert _poss("CONCEPT:speaker", "CONCEPT:third_sg_f") == "I have her."

    f_put_him = SemanticFrame(
        Intent.ASSERT,
        predicate="CONCEPT:put",
        arguments=(
            FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:speaker")),
            FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:third_sg_m")),
            FrameArgument(EdgeType.LOCATION, FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.DEF))),
        ),
        target_lang=Lang.EN,
    )
    assert realizer.realize(f_put_him, lang=Lang.EN) == "I put him in the box."

    # C9: vi_assert_exist.
    f_exist = SemanticFrame(
        Intent.ASSERT,
        predicate="CONCEPT:exist",
        arguments=(
            FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.INDEF))),
            FrameArgument(EdgeType.LOCATION, FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.DEF))),
        ),
        target_lang=Lang.VI,
    )
    assert realizer.select_construction(f_exist, Lang.VI)["construction_id"] == "vi_assert_exist"
    exist_vi = realizer.realize(f_exist, lang=Lang.VI)
    assert "có" in exist_vi and "mèo" in exist_vi and "hộp" in exist_vi

    # C10: EN topic-comment (never falls back to en_assert_because / "Ins because.").
    f_topic = SemanticFrame(
        Intent.ASSERT,
        predicate="CONCEPT:at_in",
        arguments=(
            FrameArgument(EdgeType.TOPIC, FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.DEF))),
            FrameArgument(EdgeType.LOCATION, FrameEntity("CONCEPT:kitchen", modifiers=int(ModifierFlag.DEF))),
        ),
        target_lang=Lang.EN,
    )
    assert realizer.select_construction(f_topic, Lang.EN)["construction_id"] == "en_topic_location"
    topic_en = realizer.realize(f_topic, lang=Lang.EN)
    assert "because" not in topic_en.lower() and "cat" in topic_en.lower() and "kitchen" in topic_en.lower()

    # C11: NEG preserved on teach_fact, correct_fact, and ASK_YN (EN & VI).
    f_teach_neg = SemanticFrame(
        Intent.TEACH_FACT,
        predicate="CONCEPT:be",
        predicate_modifiers=int(ModifierFlag.NEG),
        arguments=(
            FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:penguin", modifiers=int(ModifierFlag.INDEF))),
            FrameArgument(EdgeType.IS_A, FrameEntity("CONCEPT:fish", modifiers=int(ModifierFlag.INDEF))),
        ),
    )
    assert "not" in realizer.realize(f_teach_neg, lang=Lang.EN).lower()
    teach_vi = realizer.realize(f_teach_neg, lang=Lang.VI).lower()
    assert "không phải là" in teach_vi and "phải phải" not in teach_vi

    f_corr_neg = SemanticFrame(
        Intent.CORRECT,
        predicate="CONCEPT:be",
        predicate_modifiers=int(ModifierFlag.NEG),
        arguments=(
            FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:apple", modifiers=int(ModifierFlag.DEF))),
            FrameArgument(EdgeType.VALUE, FrameEntity("CONCEPT:red", kind=NodeKind.PROPERTY)),
        ),
    )
    assert "not" in realizer.realize(f_corr_neg, lang=Lang.EN).lower()
    assert "không" in realizer.realize(f_corr_neg, lang=Lang.VI).lower()

    f_yn_state_neg = SemanticFrame(
        Intent.ASK_YN,
        predicate="CONCEPT:at_in",
        predicate_modifiers=int(ModifierFlag.NEG),
        arguments=(
            FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.DEF))),
            FrameArgument(EdgeType.LOCATION, FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.DEF))),
        ),
    )
    yn_en = realizer.realize(f_yn_state_neg, lang=Lang.EN)
    assert yn_en == "Is the cat not in the box?"

    f_yn_act_neg = SemanticFrame(
        Intent.ASK_YN,
        predicate="CONCEPT:eat",
        predicate_modifiers=int(ModifierFlag.NEG),
        arguments=(FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.DEF))),),
    )
    assert realizer.realize(f_yn_act_neg, lang=Lang.EN) == "Does the cat not eat?"
    yn_vi_neg = realizer.realize(f_yn_act_neg, lang=Lang.VI).lower()
    assert "không" in yn_vi_neg and "có không" not in yn_vi_neg

    # C12 & C13: VI ASK_YN order & modal+NEG scope ("không thể bay", "không muốn ăn").
    f_cant_fly = SemanticFrame(
        Intent.ASSERT,
        predicate="CONCEPT:fly",
        predicate_modifiers=int(ModifierFlag.CAN | ModifierFlag.NEG),
        arguments=(FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:penguin", modifiers=int(ModifierFlag.INDEF))),),
    )
    cant_fly_vi = realizer.realize(f_cant_fly, lang=Lang.VI).lower()
    assert "không thể bay" in cant_fly_vi and "có thể không" not in cant_fly_vi

    f_no_want = SemanticFrame(
        Intent.ASSERT,
        predicate="CONCEPT:eat",
        predicate_modifiers=int(ModifierFlag.WANT | ModifierFlag.NEG),
        arguments=(
            FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.DEF))),
            FrameArgument(EdgeType.PATIENT, FrameEntity("CONCEPT:fish", modifiers=int(ModifierFlag.DEF))),
        ),
    )
    no_want_vi = realizer.realize(f_no_want, lang=Lang.VI).lower()
    assert "không muốn ăn" in no_want_vi and "muốn không" not in no_want_vi

    f_yn_past_loc = SemanticFrame(
        Intent.ASK_YN,
        predicate="CONCEPT:at_in",
        predicate_modifiers=int(ModifierFlag.PAST),
        arguments=(
            FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.DEF))),
            FrameArgument(EdgeType.LOCATION, FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.DEF))),
        ),
    )
    yn_vi_past = realizer.realize(f_yn_past_loc, lang=Lang.VI).lower()
    assert "có ở đã" not in yn_vi_past and "đã có" not in yn_vi_past

    # C14: take + SOURCE uses from / từ (dedicated take_source construction).
    f_take = SemanticFrame(
        Intent.ASSERT,
        predicate="CONCEPT:take",
        predicate_modifiers=int(ModifierFlag.PAST),
        arguments=(
            FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:student", modifiers=int(ModifierFlag.DEF))),
            FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:apple", modifiers=int(ModifierFlag.DEF))),
            FrameArgument(EdgeType.SOURCE, FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.DEF))),
        ),
    )
    assert realizer.select_construction(f_take, Lang.EN)["construction_id"] == "en_assert_take_source"
    assert realizer.select_construction(f_take, Lang.VI)["construction_id"] == "vi_assert_take_source"
    assert "from" in realizer.realize(f_take, lang=Lang.EN).lower()
    assert "từ" in realizer.realize(f_take, lang=Lang.VI).lower()

    # M16: EN complex tense/aspect (ASK_YN+FUT, FUT+PERF, PAST+PERF+PROG) & countable: false.
    f_yn_fut = SemanticFrame(
        Intent.ASK_YN,
        predicate="CONCEPT:at_in",
        predicate_modifiers=int(ModifierFlag.FUT),
        arguments=(
            FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.DEF))),
            FrameArgument(EdgeType.LOCATION, FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.DEF))),
        ),
    )
    assert realizer.realize(f_yn_fut, lang=Lang.EN) == "Will the cat be in the box?"

    f_fut_perf = SemanticFrame(
        Intent.ASSERT,
        predicate="CONCEPT:eat",
        predicate_modifiers=int(ModifierFlag.FUT | ModifierFlag.PERF),
        arguments=(FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.DEF))),),
    )
    assert "will have eaten" in realizer.realize(f_fut_perf, lang=Lang.EN).lower()

    f_past_pp = SemanticFrame(
        Intent.ASSERT,
        predicate="CONCEPT:eat",
        predicate_modifiers=int(ModifierFlag.PAST | ModifierFlag.PERF | ModifierFlag.PROG),
        arguments=(FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.DEF))),),
    )
    assert "had been eating" in realizer.realize(f_past_pp, lang=Lang.EN).lower()

    # Uncountable nouns omit "a/an" and plural "-s".
    for mass_cid, word in (("CONCEPT:water", "water"), ("CONCEPT:rice", "rice")):
        f_mass = SemanticFrame(
            Intent.ASSERT,
            predicate="CONCEPT:have",
            arguments=(
                FrameArgument(EdgeType.POSSESSOR, FrameEntity("CONCEPT:speaker")),
                FrameArgument(
                    EdgeType.THEME,
                    FrameEntity(mass_cid, modifiers=int(ModifierFlag.INDEF | ModifierFlag.PLURAL)),
                ),
            ),
        )
        out = realizer.realize(f_mass, lang=Lang.EN)
        assert out == f"I have {word}.", f"Uncountable {mass_cid} rendered as {out!r}"

    # Proper noun capitalization preserved under prefix wrapper & sub-clauses.
    f_nam = SemanticFrame(
        Intent.ASSERT,
        predicate="CONCEPT:read",
        arguments=(
            FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:person", literal_value="Nam")),
            FrameArgument(EdgeType.PATIENT, FrameEntity("CONCEPT:book", modifiers=int(ModifierFlag.DEF))),
        ),
        sub_clauses=(
            SubClause(
                EdgeType.AND,
                SemanticFrame(
                    Intent.ASSERT,
                    predicate="CONCEPT:sleep",
                    arguments=(
                        FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:person", literal_value="Lan")),
                    ),
                ),
            ),
        ),
    )
    nam_vi = realizer.realize(f_nam, lang=Lang.VI, wrapper_ids=["vi_wrap_da_a"])
    assert "Nam" in nam_vi and "Lan" in nam_vi

    # attach_wrappers=False respected even when wrapper_ids is passed.
    no_wrap = realizer.realize(f_nam, lang=Lang.VI, wrapper_ids=["vi_wrap_da_a"], attach_wrappers=False)
    assert not no_wrap.startswith("Dạ") and not no_wrap.endswith("ạ.")

    # All 4 coordination connectors (AND, OR, BUT, THEN) realize cleanly in EN & VI.
    for conn in (EdgeType.AND, EdgeType.OR, EdgeType.BUT, EdgeType.THEN):
        fc = SemanticFrame(
            Intent.ASSERT,
            predicate="CONCEPT:run",
            arguments=(FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:dog", modifiers=int(ModifierFlag.DEF))),),
            sub_clauses=(
                SubClause(
                    conn,
                    SemanticFrame(
                        Intent.ASSERT,
                        predicate="CONCEPT:sleep",
                        arguments=(
                            FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.DEF))),
                        ),
                    ),
                ),
            ),
        )
        for lg in (Lang.EN, Lang.VI):
            txt = realizer.realize(fc, lang=lg)
            assert txt.strip() and "{" not in txt

    # Falsy lang=Lang.UNKNOWN raises ValueError (no silent EN fallback).
    with pytest.raises(ValueError):
        realizer.realize(f_exist, lang=Lang.UNKNOWN)


# ---------------------------------------------------------------------------
# 15. M2-readiness seed patch regressions (numerals 0..10, không thể, QA CxG)
# ---------------------------------------------------------------------------


def test_m2_seed_patch_readiness(seeded_store: MemoryStore) -> None:
    cfg = load_model_config(ROOT, use_local_override=False)
    en_fe = EnglishSurfaceFrontend(seeded_store, model_config=cfg)
    vi_fe = VietnameseSurfaceFrontend(seeded_store, model_config=cfg)
    realizer = SurfaceRealizer(seeded_store)

    # 1. Full numeral coverage 0..10 in concepts + EN/VI lexicons.
    numerals = (
        ("CONCEPT:zero", "zero", "không"),
        ("CONCEPT:one", "one", "một"),
        ("CONCEPT:two", "two", "hai"),
        ("CONCEPT:three", "three", "ba"),
        ("CONCEPT:four", "four", "bốn"),
        ("CONCEPT:five", "five", "năm"),
        ("CONCEPT:six", "six", "sáu"),
        ("CONCEPT:seven", "seven", "bảy"),
        ("CONCEPT:eight", "eight", "tám"),
        ("CONCEPT:nine", "nine", "chín"),
        ("CONCEPT:ten", "ten", "mười"),
    )
    for cid, en_w, vi_w in numerals:
        c_row = seeded_store.get_concept(cid)
        assert c_row is not None and c_row["onto_type"] == "QUANTITY"
        assert cid in _all_lattice_concepts(en_fe.analyze(en_w))
        assert cid in _all_lattice_concepts(vi_fe.analyze(vi_w))

    # VI "không" keeps FUNC:neg ranked #1 ahead of CONCEPT:zero (#2) and retains NEG hint.
    an_khong = vi_fe.analyze("không")
    k_tok = an_khong.tokens[0]
    assert k_tok.is_oov is False
    assert k_tok.particle_id == int(ParticleHint.NEG)
    assert [c.concept_id for c in k_tok.candidates[:2]] == ["FUNC:neg", "CONCEPT:zero"]

    # 2. VI "không thể" round-trips with zero OOV and preserves NEG + MODAL particle hints.
    f_cant_open = SemanticFrame(
        Intent.ASSERT,
        predicate="CONCEPT:open",
        predicate_modifiers=int(ModifierFlag.CAN | ModifierFlag.NEG),
        arguments=(
            FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:student", modifiers=int(ModifierFlag.DEF))),
            FrameArgument(EdgeType.PATIENT, FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.DEF))),
        ),
    )
    cant_vi = realizer.realize(f_cant_open, lang=Lang.VI)
    assert cant_vi == "Người học sinh không thể mở cái hộp."
    an_cant = vi_fe.analyze(cant_vi)
    assert [t.text for t in an_cant.tokens if t.is_oov] == []
    assert "FUNC:modal_can_neg" in _all_lattice_concepts(an_cant)
    the_tok = next(t for t in an_cant.tokens if t.normalized == "thể")
    assert the_tok.particle_id == int(ParticleHint.MODAL)
    neg_tok = next(t for t in an_cant.tokens if t.normalized == "không")
    assert neg_tok.particle_id == int(ParticleHint.NEG)

    # 3a. put_transfer preserves GOAL slot in both EN ("into") and VI ("vào") without dropping it.
    f_put_goal = SemanticFrame(
        Intent.ASSERT,
        predicate="CONCEPT:put",
        arguments=(
            FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:student", modifiers=int(ModifierFlag.DEF))),
            FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:key", modifiers=int(ModifierFlag.DEF))),
            FrameArgument(EdgeType.GOAL, FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.DEF))),
        ),
    )
    assert realizer.select_construction(f_put_goal, Lang.EN)["construction_id"] == "en_assert_put_transfer"
    assert realizer.select_construction(f_put_goal, Lang.VI)["construction_id"] == "vi_assert_put_transfer"
    put_en = realizer.realize(f_put_goal, lang=Lang.EN)
    put_vi = realizer.realize(f_put_goal, lang=Lang.VI)
    assert put_en == "The student puts the key into the box."
    assert put_vi == "Người học sinh đặt cái chìa khóa vào cái hộp."
    assert not [t.text for t in en_fe.analyze(put_en).tokens if t.is_oov]
    assert not [t.text for t in vi_fe.analyze(put_vi).tokens if t.is_oov]

    # 3b. vi_ask_wh_theme realizes spatial preposition dynamically (not hardcoded "trong").
    for pred, en_prep, vi_prep in (
        ("CONCEPT:at_in", "in", "Trong"),
        ("CONCEPT:at_on", "on", "Trên"),
        ("CONCEPT:at_under", "under", "Dưới"),
        ("CONCEPT:at_near", "near", "Gần"),
        ("CONCEPT:at_beside", "beside", "Cạnh"),
    ):
        f_wh_theme = SemanticFrame(
            Intent.ASK_WH,
            predicate=pred,
            arguments=(
                FrameArgument(EdgeType.THEME, FrameEntity(kind=NodeKind.QUERY_VAR, is_query=True)),
                FrameArgument(EdgeType.LOCATION, FrameEntity("CONCEPT:table", modifiers=int(ModifierFlag.DEF))),
            ),
        )
        assert realizer.realize(f_wh_theme, lang=Lang.EN) == f"What is {en_prep} the table?"
        assert realizer.realize(f_wh_theme, lang=Lang.VI) == f"{vi_prep} cái bàn có cái gì?"

    f_wh_theme_neg = SemanticFrame(
        Intent.ASK_WH,
        predicate="CONCEPT:at_on",
        predicate_modifiers=int(ModifierFlag.NEG),
        arguments=(
            FrameArgument(EdgeType.THEME, FrameEntity(kind=NodeKind.QUERY_VAR, is_query=True)),
            FrameArgument(EdgeType.LOCATION, FrameEntity("CONCEPT:table", modifiers=int(ModifierFlag.DEF))),
        ),
    )
    assert realizer.realize(f_wh_theme_neg, lang=Lang.VI) == "Trên cái bàn không có cái gì?"

    # 4. Five new ASK_YN / ASK_WH construction pairs auto-select cleanly with zero OOV.
    qa_cases = (
        (
            SemanticFrame(
                Intent.ASK_YN,
                predicate="CONCEPT:exist",
                arguments=(
                    FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:apple", modifiers=int(ModifierFlag.INDEF))),
                    FrameArgument(EdgeType.LOCATION, FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.DEF))),
                ),
            ),
            "en_ask_yn_exist",
            "Is there an apple in the box?",
            "vi_ask_yn_exist",
            "Trong cái hộp có một quả táo không?",
        ),
        (
            SemanticFrame(
                Intent.ASK_YN,
                predicate="CONCEPT:have",
                arguments=(
                    FrameArgument(EdgeType.POSSESSOR, FrameEntity("CONCEPT:student", modifiers=int(ModifierFlag.DEF))),
                    FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:key", modifiers=int(ModifierFlag.DEF))),
                ),
            ),
            "en_ask_yn_possession",
            "Does the student have the key?",
            "vi_ask_yn_possession",
            "Người học sinh có cái chìa khóa không?",
        ),
        (
            SemanticFrame(
                Intent.ASK_WH,
                predicate="CONCEPT:be",
                arguments=(
                    FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.DEF))),
                    FrameArgument(EdgeType.HAS_PROP, FrameEntity(kind=NodeKind.QUERY_VAR, is_query=True)),
                ),
            ),
            "en_ask_wh_property",
            "How is the box?",
            "vi_ask_wh_property",
            "Cái hộp như thế nào?",
        ),
        (
            SemanticFrame(
                Intent.ASK_WH,
                predicate="CONCEPT:be",
                arguments=(
                    FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.INDEF))),
                    FrameArgument(EdgeType.IS_A, FrameEntity(kind=NodeKind.QUERY_VAR, is_query=True)),
                ),
            ),
            "en_ask_wh_isa",
            "What is a cat?",
            "vi_ask_wh_isa",
            "Một con mèo là gì?",
        ),
        (
            SemanticFrame(
                Intent.ASK_WH,
                predicate="CONCEPT:have",
                arguments=(
                    FrameArgument(EdgeType.POSSESSOR, FrameEntity(kind=NodeKind.QUERY_VAR, is_query=True)),
                    FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:key", modifiers=int(ModifierFlag.DEF))),
                ),
            ),
            "en_ask_wh_possessor",
            "Who has the key?",
            "vi_ask_wh_possessor",
            "Ai có cái chìa khóa?",
        ),
    )
    for frame, exp_en_cx, exp_en_txt, exp_vi_cx, exp_vi_txt in qa_cases:
        assert realizer.select_construction(frame, Lang.EN)["construction_id"] == exp_en_cx
        assert realizer.select_construction(frame, Lang.VI)["construction_id"] == exp_vi_cx
        got_en = realizer.realize(frame, lang=Lang.EN)
        got_vi = realizer.realize(frame, lang=Lang.VI)
        assert got_en == exp_en_txt
        assert got_vi == exp_vi_txt
        assert not [t.text for t in en_fe.analyze(got_en).tokens if t.is_oov], got_en
        assert not [t.text for t in vi_fe.analyze(got_vi).tokens if t.is_oov], got_vi

    # Zero OOV across all seed construction example sentences (EN & VI).
    for fname, fe, key in (
        ("constructions_en.json", en_fe, "example_en"),
        ("constructions_vi.json", vi_fe, "example_vi"),
    ):
        for cx in json.loads((SEED_DIR / fname).read_text(encoding="utf-8")):
            ex = str(cx["frame_template"].get(key, ""))
            oovs = [t.text for t in fe.analyze(ex).tokens if t.is_oov]
            assert not oovs, f"{cx['construction_id']} example {ex!r} has OOV tokens: {oovs}"


def test_wave1_locked_by_and_dense_isomorphism_speed() -> None:
    """Verify EdgeType.LOCKED_BY=61 bitmask roundtrip and fast dense 32-node isomorphism."""
    import time

    assert int(EdgeType.LOCKED_BY) == 61
    assert len(EdgeType) == 62
    assert EdgeType.LOCKED_BY not in CODE_EDGE_TYPES
    assert max(int(e) for e in EdgeType) < 63

    g_lock = BinGraph(
        domain=Domain.NL,
        intent=Intent.ASSERT,
        nodes=(
            GraphNode(0, NodeKind.ENTITY, "CONCEPT:box"),
            GraphNode(1, NodeKind.ENTITY, "CONCEPT:key"),
        ),
        edges=(GraphEdge(0, 1, EdgeType.LOCKED_BY),),
    )
    tensors = g_lock.to_tensors(max_entity_slots=4)
    assert int(tensors["E_mask"][0, 1]) == (1 << 61)
    assert int(tensors["E_mask"][0, 1]) > 0
    g_back = BinGraph.from_tensors(
        {
            "node_mask": tensors["node_mask"],
            "node_kind": tensors["node_kind"],
            "node_modifier_bits": tensors["node_modifier_bits"],
            "E_mask": tensors["E_mask"],
            "query_mask": tensors["query_mask"],
            "root_meta": tensors["root_meta"],
        },
        concept_ids={0: "CONCEPT:box", 1: "CONCEPT:key"},
    )
    assert graphs_isomorphic(g_lock, g_back)

    def _mk_undir(n: int, pairs: list[tuple[int, int]]) -> BinGraph:
        nodes = tuple(GraphNode(i, NodeKind.ENTITY, "CONCEPT:node") for i in range(n))
        edges: list[GraphEdge] = []
        for u, v in pairs:
            edges.append(GraphEdge(u, v, EdgeType.AND))
            edges.append(GraphEdge(v, u, EdgeType.AND))
        return BinGraph(Domain.NL, Intent.ASSERT, nodes, tuple(edges))

    rook_pairs = [
        (i, j)
        for i in range(16)
        for j in range(i + 1, 16)
        if divmod(i, 4)[0] == divmod(j, 4)[0] or divmod(i, 4)[1] == divmod(j, 4)[1]
    ]
    shrik_diffs = {(0, 1), (0, 3), (1, 0), (3, 0), (1, 1), (3, 3)}
    shrik_pairs = [
        (i, j)
        for i in range(16)
        for j in range(i + 1, 16)
        if ((j // 4 - i // 4) % 4, (j % 4 - i % 4) % 4) in shrik_diffs
    ]
    g_rook = _mk_undir(16, rook_pairs)
    g_shrik = _mk_undir(16, shrik_pairs)

    def _join(a: BinGraph, b: BinGraph) -> BinGraph:
        off = len(a.nodes)
        nodes = a.nodes + tuple(
            GraphNode(nd.slot_id + off, nd.kind, nd.concept_id) for nd in b.nodes
        )
        edges = list(a.edges) + [
            GraphEdge(e.src + off, e.dst + off, e.edge_type) for e in b.edges
        ]
        for i in range(off):
            for j in range(off, off + len(b.nodes)):
                edges.append(GraphEdge(i, j, EdgeType.AND))
                edges.append(GraphEdge(j, i, EdgeType.AND))
        return BinGraph(Domain.NL, Intent.ASSERT, nodes, tuple(edges))

    rr = _join(g_rook, g_rook)
    rs = _join(g_rook, g_shrik)
    perm = list(range(32))
    perm.reverse()
    rr_perm = permute_slots(rr, dict(enumerate(perm)), max_entity_slots=32)
    rs_perm = permute_slots(rs, dict(enumerate(perm)), max_entity_slots=32)

    t0 = time.perf_counter()
    assert not graphs_isomorphic(g_rook, g_shrik)
    assert not graphs_isomorphic(rr, rs_perm)
    assert graphs_isomorphic(rr, rr_perm)
    elapsed_s = time.perf_counter() - t0
    assert elapsed_s < 1.0, f"Dense 32-node isomorphism regressed to {elapsed_s:.3f}s"


def test_wave1_check_frame_hardening() -> None:
    """Verify cycle guards, strict tuple validation, and connector-role EVENT_PRED rejection."""
    # 1. Cyclic SemanticFrame must not hit RecursionError
    f_cyc = SemanticFrame(intent=Intent.ASSERT, predicate="CONCEPT:run")
    object.__setattr__(f_cyc, "sub_clauses", (SubClause(EdgeType.AND, f_cyc),))
    viols = check_frame(f_cyc)
    assert any("cyclic" in v.lower() for v in viols), viols
    with pytest.raises(ValueError, match="[Cc]yclic"):
        f_cyc.depth()

    # 2. Strict tuple checks on pragmatic_tags / arguments / sub_clauses
    f_str_tag = SemanticFrame(
        intent=Intent.ASSERT,
        predicate="CONCEPT:run",
        pragmatic_tags="polite",  # type: ignore[arg-type]
    )
    assert any("pragmatic_tags" in v for v in check_frame(f_str_tag))
    f_bad_args = SemanticFrame(
        intent=Intent.ASSERT,
        arguments=123,  # type: ignore[arg-type]
    )
    assert any("arguments" in v for v in check_frame(f_bad_args))
    f_bad_subs = SemanticFrame(
        intent=Intent.ASSERT,
        sub_clauses=123,  # type: ignore[arg-type]
    )
    assert any("sub_clauses" in v for v in check_frame(f_bad_subs))

    # 3. Clause-connector role targeting EVENT_PRED / CLAUSE must use sub_clauses
    for kind in (NodeKind.EVENT_PRED, NodeKind.CLAUSE):
        f_bad_conn = SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:eat",
            arguments=(FrameArgument(EdgeType.AND, FrameEntity("CONCEPT:sleep", kind=kind)),),
        )
        conn_viols = check_frame(f_bad_conn)
        assert any("sub_clauses" in v for v in conn_viols), conn_viols


def test_wave1_modals_morphology_numbers_readonly_and_cache(tmp_path: pathlib.Path) -> None:
    """Verify stacked EN modals, comma numbers, morphology fixes, readonly arrays, and caching."""
    import collections

    base_db = tmp_path / "base.db"
    user_db = tmp_path / "user.db"
    with MemoryStore(base_db, user_db) as store:
        store.load_seed_dir(SEED_DIR)
        realizer = SurfaceRealizer(store)
        en_fe = EnglishSurfaceFrontend(store)

        # 1. Stacked modals (FUT | CAN -> "will be able to", FUT | MUST -> "will have to")
        base_args = (
            FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:child", modifiers=int(ModifierFlag.DEF))),
            FrameArgument(EdgeType.PATIENT, FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.DEF))),
        )
        f_fc = SemanticFrame(
            Intent.ASSERT,
            predicate="CONCEPT:open",
            predicate_modifiers=int(ModifierFlag.FUT | ModifierFlag.CAN),
            arguments=base_args,
        )
        assert realizer.realize(f_fc, lang=Lang.EN) == "The child will be able to open the box."
        assert realizer.realize(f_fc, lang=Lang.VI) == "Đứa trẻ sẽ có thể mở cái hộp."

        f_fc_neg = SemanticFrame(
            Intent.ASSERT,
            predicate="CONCEPT:open",
            predicate_modifiers=int(ModifierFlag.FUT | ModifierFlag.CAN | ModifierFlag.NEG),
            arguments=base_args,
        )
        assert (
            realizer.realize(f_fc_neg, lang=Lang.EN)
            == "The child will not be able to open the box."
        )

        f_fc_yn = SemanticFrame(
            Intent.ASK_YN,
            predicate="CONCEPT:open",
            predicate_modifiers=int(ModifierFlag.FUT | ModifierFlag.CAN),
            arguments=base_args,
        )
        assert realizer.realize(f_fc_yn, lang=Lang.EN) == "Will the child be able to open the box?"

        f_fm = SemanticFrame(
            Intent.ASSERT,
            predicate="CONCEPT:open",
            predicate_modifiers=int(ModifierFlag.FUT | ModifierFlag.MUST),
            arguments=base_args,
        )
        assert realizer.realize(f_fm, lang=Lang.EN) == "The child will have to open the box."

        # 2. Comma-formatted EN numbers tagged as PosTag.NUM (not OOV)
        sa_num = en_fe.analyze("There are 1,000 cats.")
        num_tok = next(t for t in sa_num.tokens if t.text == "1,000")
        assert num_tok.pos_hint == PosTag.NUM
        assert num_tok.is_oov is False

        # 3. Read-only NumPy arrays on SurfaceAnalysis
        assert sa_num.surf_bytes.flags.writeable is False
        assert sa_num.surf_mask.flags.writeable is False
        assert sa_num.cand_closed_ids.flags.writeable is False
        with pytest.raises(ValueError):
            sa_num.surf_bytes[0, 0] = 0

        # 4. Morphology fixes (quizzes -> quiz, no duplicate box when store=None)
        morph = EnglishMorphology(store=None)
        assert morph.lemmatize("quizzes")[0][0] == "quiz"
        box_lemmas = [lem for lem, _ in morph.lemmatize("boxes")]
        assert box_lemmas == ["box"]

        # 5. Epoch-stamped cache hit & invalidation on knowledge mutation
        class _CountingEpochProxy:
            def __init__(self, inner: MemoryStore) -> None:
                self._inner = inner
                self.epoch = 1
                self.calls: collections.Counter[str] = collections.Counter()

            @property
            def knowledge_epoch(self) -> Any:
                base_ep = getattr(self._inner, "knowledge_epoch", None)
                return (self.epoch, base_ep)

            def __getattr__(self, name: str) -> Any:
                attr = getattr(self._inner, name)
                if callable(attr):

                    def _wrap(*args: Any, **kwargs: Any) -> Any:
                        self.calls[name] += 1
                        return attr(*args, **kwargs)

                    return _wrap
                return attr

        proxy = _CountingEpochProxy(store)
        en_fe_p = EnglishSurfaceFrontend(proxy)  # type: ignore[arg-type]
        rz_p = SurfaceRealizer(proxy)  # type: ignore[arg-type]

        # Cold analyze: at most 1 irregular lookup per unique word (7 unique words here!)
        en_fe_p.analyze("The small cat is in the red box.")
        assert proxy.calls["lookup_irregular_lemma"] == 7
        proxy.calls.clear()
        # Warm repeat: 0 SQLite lookups!
        en_fe_p.analyze("The small cat is in the red box.")
        assert sum(proxy.calls.values()) == 0

        f_plain = SemanticFrame(
            Intent.ASSERT,
            predicate="CONCEPT:at_in",
            arguments=(
                FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.DEF))),
                FrameArgument(EdgeType.LOCATION, FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.DEF))),
            ),
        )
        rz_p.realize(f_plain, lang=Lang.EN)
        # Early return skips get_pragmatic_wrappers completely when no wrappers requested
        assert proxy.calls["get_pragmatic_wrappers"] == 0
        proxy.calls.clear()
        # Warm realize: 0 SQLite lookups!
        rz_p.realize(f_plain, lang=Lang.EN)
        assert sum(proxy.calls.values()) == 0

        # Mutate knowledge epoch -> cache invalidates immediately and re-queries
        proxy.epoch = 2
        rz_p.realize(f_plain, lang=Lang.EN)
        assert proxy.calls["get_constructions"] == 1

        # Also test live MemoryStore mutation invalidation when store exposes knowledge_epoch
        if hasattr(store, "knowledge_epoch"):
            assert en_fe.analyze("quxblor").tokens[0].is_oov is True
            store.upsert_concept("CONCEPT:quxblor_test", onto_type="OBJECT", gloss_en="quxblor")
            store.upsert_lexicon_en(
                surface="quxblor",
                lemma="quxblor",
                pos="NOUN",
                concept_id="CONCEPT:quxblor_test",
                status="VERIFIED",
            )
            after_an = en_fe.analyze("quxblor")
            assert after_an.tokens[0].is_oov is False
            assert after_an.tokens[0].candidates[0].concept_id == "CONCEPT:quxblor_test"

    # 6. Module split hygiene: zero imports from en_surface inside vi_surface.py
    vi_tree = ast.parse((ROOT / "src/representation/vi_surface.py").read_text(encoding="utf-8"))
    for node in ast.walk(vi_tree):
        if isinstance(node, ast.ImportFrom) and node.module:
            assert "en_surface" not in node.module, f"Unexpected import from {node.module}"
    assert en_surface_mod.SurfaceRealizer is SurfaceRealizer
    assert vi_surface_mod.SurfaceRealizer is SurfaceRealizer


def test_wave1_rp06_rp07_rp09_surface_regressions(seeded_store: MemoryStore) -> None:
    """Regressions for RP-06 (en_ask_yn_exist), RP-07 (EN/VI aux/modal/passive/neg), RP-09 (fallback/relations)."""
    realizer = SurfaceRealizer(seeded_store)
    vi_fe = VietnameseSurfaceFrontend(seeded_store)
    cat = FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.DEF))
    apple = FrameEntity("CONCEPT:apple", modifiers=int(ModifierFlag.INDEF))
    box = FrameEntity("CONCEPT:box", modifiers=int(ModifierFlag.DEF))

    # RP-06: inverted existential there-be questions with modals, NEG, and PERF.
    for mods, expected in (
        (int(ModifierFlag.FUT), "Will there be an apple in the box?"),
        (int(ModifierFlag.FUT | ModifierFlag.NEG), "Will there not be an apple in the box?"),
        (int(ModifierFlag.CAN), "Can there be an apple in the box?"),
        (int(ModifierFlag.CAN | ModifierFlag.NEG), "Can there not be an apple in the box?"),
        (int(ModifierFlag.PERF), "Has there been an apple in the box?"),
        (int(ModifierFlag.FUT | ModifierFlag.PERF), "Will there have been an apple in the box?"),
    ):
        f_ex = SemanticFrame(
            Intent.ASK_YN,
            predicate="CONCEPT:exist",
            predicate_modifiers=mods,
            arguments=(FrameArgument(EdgeType.THEME, apple), FrameArgument(EdgeType.LOCATION, box)),
        )
        assert realizer.realize(f_ex, lang=Lang.EN, construction_id="en_ask_yn_exist") == expected

    # RP-07 (EN): en_do_not + CONCEPT:be, COMMAND before PROG|PASSIVE, PAST|CAN, PAST|MUST, WANT|NEG, aux be + PERF.
    f_be_neg = SemanticFrame(
        Intent.ASSERT,
        predicate="CONCEPT:be",
        predicate_modifiers=int(ModifierFlag.NEG),
        arguments=(FrameArgument(EdgeType.AGENT, cat),),
    )
    be_neg_txt = realizer.realize(f_be_neg, lang=Lang.EN, construction_id="en_assert_action")
    assert be_neg_txt == "The cat is not."

    f_cmd_prog_neg = SemanticFrame(
        Intent.COMMAND,
        predicate="CONCEPT:run",
        predicate_modifiers=int(ModifierFlag.PROG | ModifierFlag.NEG),
    )
    assert realizer.realize(f_cmd_prog_neg, lang=Lang.EN, construction_id="en_command_action").startswith("Do not ")

    f_cmd_be_neg = SemanticFrame(
        Intent.COMMAND,
        predicate="CONCEPT:be",
        predicate_modifiers=int(ModifierFlag.NEG),
    )
    assert realizer.realize(f_cmd_be_neg, lang=Lang.EN, construction_id="en_command_action") == "Do not be!"

    assert realizer.realize(
        SemanticFrame(
            Intent.ASSERT,
            predicate="CONCEPT:eat",
            predicate_modifiers=int(ModifierFlag.PAST | ModifierFlag.CAN),
            arguments=(FrameArgument(EdgeType.AGENT, cat),),
        ),
        lang=Lang.EN,
    ) == "The cat could eat."
    assert realizer.realize(
        SemanticFrame(
            Intent.ASSERT,
            predicate="CONCEPT:eat",
            predicate_modifiers=int(ModifierFlag.PAST | ModifierFlag.CAN | ModifierFlag.NEG),
            arguments=(FrameArgument(EdgeType.AGENT, cat),),
        ),
        lang=Lang.EN,
    ) == "The cat could not eat."
    assert realizer.realize(
        SemanticFrame(
            Intent.ASSERT,
            predicate="CONCEPT:eat",
            predicate_modifiers=int(ModifierFlag.PAST | ModifierFlag.MUST),
            arguments=(FrameArgument(EdgeType.AGENT, cat),),
        ),
        lang=Lang.EN,
    ) == "The cat had to eat."
    assert realizer.realize(
        SemanticFrame(
            Intent.ASSERT,
            predicate="CONCEPT:eat",
            predicate_modifiers=int(ModifierFlag.PAST | ModifierFlag.MUST | ModifierFlag.NEG),
            arguments=(FrameArgument(EdgeType.AGENT, cat),),
        ),
        lang=Lang.EN,
    ) == "The cat did not have to eat."

    # WANT|NEG with aux_type=modal and no adjacent neg element sets aux_emitted_kind="modal".
    no_neg_cx = {
        "lang": "EN",
        "intent": "ASSERT",
        "pattern": [
            {"kind": "slot", "role": "AGENT", "pos": "NP", "optional": False},
            {"kind": "aux", "aux_type": "modal", "agree_role": "AGENT", "optional": True},
            {"kind": "pred", "pos": "VERB", "agree_role": "AGENT", "form": "finite", "optional": False},
        ],
        "frame_template": {"punctuation": "."},
    }
    f_want_neg = SemanticFrame(
        Intent.ASSERT,
        predicate="CONCEPT:eat",
        predicate_modifiers=int(ModifierFlag.WANT | ModifierFlag.NEG),
        arguments=(FrameArgument(EdgeType.AGENT, cat),),
    )
    assert realizer.realize(f_want_neg, lang=Lang.EN, construction=no_neg_cx) == "The cat does not want to eat."

    for mods, expected in (
        (int(ModifierFlag.PERF), "The cat has been in the box."),
        (int(ModifierFlag.PAST | ModifierFlag.PERF), "The cat had been in the box."),
        (int(ModifierFlag.FUT | ModifierFlag.PERF), "The cat will have been in the box."),
    ):
        f_loc_perf = SemanticFrame(
            Intent.ASSERT,
            predicate="CONCEPT:at_in",
            predicate_modifiers=mods,
            arguments=(FrameArgument(EdgeType.THEME, cat), FrameArgument(EdgeType.LOCATION, box)),
        )
        assert realizer.realize(f_loc_perf, lang=Lang.EN) == expected

    # RP-07 (VI): PASSIVE marker "bị", stacked modals, optional PREP skip guard, negated YN "có".
    f_vi_pass = SemanticFrame(
        Intent.ASSERT,
        predicate="CONCEPT:open",
        predicate_modifiers=int(ModifierFlag.PASSIVE),
        arguments=(FrameArgument(EdgeType.AGENT, box),),
    )
    vi_pass_txt = realizer.realize(f_vi_pass, lang=Lang.VI, construction_id="vi_assert_action")
    assert vi_pass_txt == "Cái hộp bị mở."
    assert not [t.text for t in vi_fe.analyze(vi_pass_txt).tokens if t.is_oov]

    f_vi_stack = SemanticFrame(
        Intent.ASSERT,
        predicate="CONCEPT:eat",
        predicate_modifiers=int(ModifierFlag.MUST | ModifierFlag.CAN),
        arguments=(FrameArgument(EdgeType.AGENT, cat),),
    )
    assert "phải có thể ăn" in realizer.realize(f_vi_stack, lang=Lang.VI).lower()
    f_vi_stack_neg = SemanticFrame(
        Intent.ASSERT,
        predicate="CONCEPT:eat",
        predicate_modifiers=int(ModifierFlag.CAN | ModifierFlag.WANT | ModifierFlag.NEG),
        arguments=(FrameArgument(EdgeType.AGENT, cat),),
    )
    assert "không thể muốn ăn" in realizer.realize(f_vi_stack_neg, lang=Lang.VI).lower()

    f_vi_qty_no_loc = SemanticFrame(
        Intent.ASK_WH,
        predicate="CONCEPT:be",
        predicate_modifiers=int(ModifierFlag.PAST | ModifierFlag.NEG),
        arguments=(
            FrameArgument(EdgeType.QUANTITY, FrameEntity(kind=NodeKind.QUERY_VAR, is_query=True)),
            FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:apple", modifiers=int(ModifierFlag.PLURAL))),
        ),
    )
    qty_txt = realizer.realize(f_vi_qty_no_loc, lang=Lang.VI, construction_id="vi_ask_wh_quantity")
    assert "đã" not in qty_txt.lower() and "không" not in qty_txt.lower()

    f_vi_yn_perf_neg = SemanticFrame(
        Intent.ASK_YN,
        predicate="CONCEPT:eat",
        predicate_modifiers=int(ModifierFlag.PERF | ModifierFlag.NEG),
        arguments=(FrameArgument(EdgeType.AGENT, cat),),
    )
    yn_perf_vi = realizer.realize(f_vi_yn_perf_neg, lang=Lang.VI).lower()
    assert "có chưa" not in yn_perf_vi and "chưa ăn" in yn_perf_vi and yn_perf_vi.endswith("phải không?")

    f_vi_yn_past_neg = SemanticFrame(
        Intent.ASK_YN,
        predicate="CONCEPT:eat",
        predicate_modifiers=int(ModifierFlag.PAST | ModifierFlag.NEG),
        arguments=(FrameArgument(EdgeType.AGENT, cat),),
    )
    yn_past_vi = realizer.realize(f_vi_yn_past_neg, lang=Lang.VI).lower()
    assert "có đã không" not in yn_past_vi and "đã không ăn" in yn_past_vi and yn_past_vi.endswith("phải không?")

    # RP-09: VI fallback preserves THEME & skips PRO_DROP AGENT, EN fallback preserves reflexives, pronouns keep relations.
    student = FrameEntity("CONCEPT:student", modifiers=int(ModifierFlag.DEF))
    book = FrameEntity("CONCEPT:book", modifiers=int(ModifierFlag.DEF))
    vi_fb = realizer.vi._fallback_tokens(
        SemanticFrame(
            Intent.ASSERT,
            predicate="CONCEPT:read",
            arguments=(FrameArgument(EdgeType.AGENT, student), FrameArgument(EdgeType.THEME, book)),
        ),
        realizer,
    )
    vi_fb_joined = " ".join(vi_fb).lower()
    assert "học sinh" in vi_fb_joined and "sách" in vi_fb_joined

    vi_fb_pd = realizer.vi._fallback_tokens(
        SemanticFrame(
            Intent.ASSERT,
            predicate="CONCEPT:eat",
            arguments=(
                FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:cat", modifiers=int(ModifierFlag.PRO_DROP))),
                FrameArgument(EdgeType.THEME, apple),
            ),
        ),
        realizer,
    )
    assert any("táo" in tok.lower() for tok in vi_fb_pd)

    shared_he = FrameEntity("CONCEPT:third_sg_m")
    en_fb = realizer.en._fallback_tokens(
        SemanticFrame(
            Intent.ASSERT,
            predicate="CONCEPT:see",
            arguments=(FrameArgument(EdgeType.AGENT, shared_he), FrameArgument(EdgeType.PATIENT, shared_he)),
        ),
        realizer,
    )
    assert en_fb == ["he", "sees", "him"]

    kitchen = FrameEntity("CONCEPT:kitchen", modifiers=int(ModifierFlag.DEF))
    pron_rel = FrameEntity("CONCEPT:speaker", relations=((EdgeType.AT_IN, kitchen),))
    assert realizer.en.render_np(pron_rel, is_subject=True) == "I in the kitchen"
    assert realizer.en.render_np(pron_rel, is_subject=False) == "me in the kitchen"
    vi_pron_rel = realizer.vi.render_np(pron_rel).lower()
    assert "tôi" in vi_pron_rel and "trong" in vi_pron_rel and "bếp" in vi_pron_rel

    # Unmapped non-query clause argument preserved without OOV preposition.
    f_instr = SemanticFrame(
        Intent.ASSERT,
        predicate="CONCEPT:eat",
        arguments=(
            FrameArgument(EdgeType.AGENT, student),
            FrameArgument(EdgeType.PATIENT, FrameEntity("CONCEPT:bread", modifiers=int(ModifierFlag.DEF))),
            FrameArgument(EdgeType.INSTRUMENT, FrameEntity("CONCEPT:knife", modifiers=int(ModifierFlag.DEF))),
        ),
    )
    assert realizer.realize(f_instr, lang=Lang.EN) == "The student eats the bread with the knife."

    f_vi_yn_put = SemanticFrame(
        Intent.ASK_YN,
        predicate="CONCEPT:put",
        arguments=(
            FrameArgument(EdgeType.AGENT, student),
            FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:key", modifiers=int(ModifierFlag.DEF))),
        ),
    )
    vi_yn_put = realizer.realize(f_vi_yn_put, lang=Lang.VI).lower()
    assert "chìa khóa" in vi_yn_put and vi_yn_put.endswith("không?")
