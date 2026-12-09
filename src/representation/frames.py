"""Lossless EN-VI `SemanticFrame` domain view over `BinGraph`.

Provides friendly natural-language clause/entity dataclasses with a 100% lossless
bijection ``SemanticFrame <-> BinGraph`` (invariant to arbitrary ``permute_slots()``
on the underlying ``BinGraph``) plus structural and morphosyntactic validation.
"""

from __future__ import annotations

import json
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntFlag
from typing import Any

from src.config import get_default_model_config
from src.representation.graph import (
    CLAUSE_CONNECTOR_EDGES,
    CODE_EDGE_TYPES,
    CODE_INTENTS,
    VALID_MODIFIER_MASK,
    BinGraph,
    Domain,
    EdgeType,
    GraphEdge,
    GraphNode,
    Intent,
    Lang,
    ModifierFlag,
    NodeKind,
    is_arbitrary_var_name,
    validate_bin_graph,
)
from src.utils import is_strict_int, parse_bool, parse_enum, parse_metadata

# Internal lightweight metadata keys used only on sub-clause roots when sub-clause
# root metadata differs from parent / default; stripped cleanly in from_bin_graph().
_META_SUB_INTENT = "_sub_intent"
_META_SUB_TARGET_LANG = "_sub_target_lang"
_META_SUB_SOURCE_LANG = "_sub_source_lang"
_META_SUB_NUANCE_REF = "_sub_nuance_vec_ref"
_META_SUB_PRAGMATIC_TAGS = "_sub_pragmatic_tags"
_RESERVED_SUB_META_KEYS = frozenset(
    {
        _META_SUB_INTENT,
        _META_SUB_TARGET_LANG,
        _META_SUB_SOURCE_LANG,
        _META_SUB_NUANCE_REF,
        _META_SUB_PRAGMATIC_TAGS,
    }
)

_TENSE_FLAGS: tuple[ModifierFlag, ...] = (
    ModifierFlag.PAST,
    ModifierFlag.PRES,
    ModifierFlag.FUT,
)


def _default_max_entity_slots() -> int:
    return get_default_model_config().structure.max_entity_slots


def _default_max_frame_depth() -> int:
    return get_default_model_config().structure.max_frame_depth


_is_strict_int = is_strict_int
_parse_bool = parse_bool
_parse_enum = parse_enum
_parse_metadata = parse_metadata


# ---------------------------------------------------------------------------
# Dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FrameEntity:
    """Participant, attribute, literal, quantity, or nested relational entity in a frame."""

    concept_id: str | None = None
    kind: NodeKind = NodeKind.ENTITY
    modifiers: int = 0
    properties: tuple[str, ...] = ()
    quantity: str | None = None
    possessor: FrameEntity | None = None
    relations: tuple[tuple[EdgeType, FrameEntity], ...] = ()
    literal_value: str | None = None
    is_query: bool = False
    slot_hint: int | None = None
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.modifiers, IntFlag):
            object.__setattr__(self, "modifiers", int(self.modifiers))

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, FrameEntity):
            return NotImplemented
        return _entities_equal(self, other, set())

    def __hash__(self) -> int:
        return _entity_hash(self, {})

    def has_query(self, _visited: set[int] | None = None) -> bool:
        """Return True if this entity or any nested child carries a query marker."""
        visited = set() if _visited is None else _visited
        obj_id = id(self)
        if obj_id in visited:
            return False
        visited.add(obj_id)
        if self.is_query or self.kind == NodeKind.QUERY_VAR:
            return True
        if self.possessor is not None and self.possessor.has_query(visited):
            return True
        return any(child.has_query(visited) for _, child in self.relations)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-serializable dict."""
        return {
            "concept_id": self.concept_id,
            "kind": self.kind.name,
            "modifiers": int(self.modifiers),
            "properties": list(self.properties),
            "quantity": self.quantity,
            "possessor": self.possessor.to_dict() if self.possessor is not None else None,
            "relations": [[rel.name, child.to_dict()] for rel, child in self.relations],
            "literal_value": self.literal_value,
            "is_query": self.is_query,
            "slot_hint": self.slot_hint,
            "metadata": [[k, v] for k, v in self.metadata],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FrameEntity:
        """Deserialize a ``FrameEntity`` from a mapping produced by :meth:`to_dict`."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping for FrameEntity, got {type(data).__name__}")
        props_raw = data.get("properties", ())
        if isinstance(props_raw, (str, bytes)) or not isinstance(props_raw, Sequence):
            raise ValueError("FrameEntity.properties must be a sequence of strings")
        rels_raw = data.get("relations", ())
        if isinstance(rels_raw, (str, bytes)) or not isinstance(rels_raw, Sequence):
            raise ValueError("FrameEntity.relations must be a sequence of [edge_type, entity] pairs")
        relations: list[tuple[EdgeType, FrameEntity]] = []
        for idx, item in enumerate(rels_raw):
            if (
                not isinstance(item, Sequence)
                or isinstance(item, (str, bytes))
                or len(item) != 2
            ):
                raise ValueError(f"FrameEntity.relations[{idx}] must be a 2-element pair")
            relations.append(
                (
                    _parse_enum(EdgeType, item[0], f"relations[{idx}].edge_type"),
                    cls.from_dict(item[1]),
                )
            )
        poss_raw = data.get("possessor")
        return cls(
            concept_id=data.get("concept_id"),
            kind=_parse_enum(NodeKind, data.get("kind", NodeKind.ENTITY), "FrameEntity.kind"),
            modifiers=data.get("modifiers", 0),
            properties=tuple(props_raw),
            quantity=data.get("quantity"),
            possessor=None if poss_raw is None else cls.from_dict(poss_raw),
            relations=tuple(relations),
            literal_value=data.get("literal_value"),
            is_query=_parse_bool(data.get("is_query", False), "FrameEntity.is_query"),
            slot_hint=data.get("slot_hint"),
            metadata=_parse_metadata(data.get("metadata", ()), "FrameEntity.metadata"),
        )


@dataclass(frozen=True)
class FrameArgument:
    """Role-labeled participant attached to a clause predicate."""

    role: EdgeType
    entity: FrameEntity

    def to_dict(self) -> dict[str, Any]:
        return {"role": self.role.name, "entity": self.entity.to_dict()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> FrameArgument:
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping for FrameArgument, got {type(data).__name__}")
        if "entity" not in data:
            raise ValueError("FrameArgument missing required key 'entity'")
        return cls(
            role=_parse_enum(EdgeType, data.get("role"), "FrameArgument.role"),
            entity=FrameEntity.from_dict(data["entity"]),
        )


@dataclass(frozen=True)
class SubClause:
    """Nested clause linked to a parent clause by a discourse/logic connector."""

    connector: EdgeType
    frame: SemanticFrame

    def to_dict(self) -> dict[str, Any]:
        return {"connector": self.connector.name, "frame": self.frame.to_dict()}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SubClause:
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping for SubClause, got {type(data).__name__}")
        if "frame" not in data:
            raise ValueError("SubClause missing required key 'frame'")
        return cls(
            connector=_parse_enum(EdgeType, data.get("connector"), "SubClause.connector"),
            frame=SemanticFrame.from_dict(data["frame"]),
        )


@dataclass(frozen=True)
class SemanticFrame:
    """Natural-language EN-VI clause view that maps losslessly to and from ``BinGraph``."""

    intent: Intent
    predicate: str | None = None
    predicate_modifiers: int = 0
    predicate_is_query: bool = False
    predicate_slot_hint: int | None = None
    arguments: tuple[FrameArgument, ...] = ()
    sub_clauses: tuple[SubClause, ...] = ()
    target_lang: Lang | None = None
    source_lang: Lang | None = None
    nuance_vec_ref: int | None = None
    pragmatic_tags: tuple[str, ...] = ()
    predicate_literal_value: str | None = None
    predicate_metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.predicate_modifiers, IntFlag):
            object.__setattr__(self, "predicate_modifiers", int(self.predicate_modifiers))

    def get_arg(self, role: EdgeType) -> FrameEntity | None:
        """Return the first entity bound to *role*, or ``None`` if absent."""
        for arg in self.arguments:
            if arg.role == role:
                return arg.entity
        return None

    def get_args(self, role: EdgeType) -> tuple[FrameEntity, ...]:
        """Return all entities bound to *role* in order."""
        return tuple(arg.entity for arg in self.arguments if arg.role == role)

    def role_map(self) -> dict[EdgeType, FrameEntity]:
        """Return a mapping from each argument ``role`` to its first bound ``FrameEntity``."""
        out: dict[EdgeType, FrameEntity] = {}
        for arg in self.arguments:
            if arg.role not in out:
                out[arg.role] = arg.entity
        return out

    def depth(self) -> int:
        """Return total nested clause depth (1 for a single clause without sub-clauses)."""
        return frame_depth(self)

    def has_query(self) -> bool:
        """Return True if this clause or any nested entity/sub-clause carries a query marker."""
        if self.predicate_is_query:
            return True
        if any(arg.entity.has_query() for arg in self.arguments):
            return True
        return any(sub.frame.has_query() for sub in self.sub_clauses)

    def validate(
        self,
        *,
        max_entity_slots: int | None = None,
        max_frame_depth: int | None = None,
    ) -> None:
        """Validate this frame, raising ``ValueError`` if any constraint is violated."""
        validate_frame(
            self,
            max_entity_slots=max_entity_slots,
            max_frame_depth=max_frame_depth,
        )

    def to_bin_graph(
        self,
        max_entity_slots: int | None = None,
        max_frame_depth: int | None = None,
    ) -> BinGraph:
        """Encode this ``SemanticFrame`` losslessly into a ``Domain.NL`` ``BinGraph``."""
        m = _default_max_entity_slots() if max_entity_slots is None else max_entity_slots
        d_max = _default_max_frame_depth() if max_frame_depth is None else max_frame_depth
        validate_frame(self, max_entity_slots=m, max_frame_depth=d_max)

        reserved: set[int] = set()
        _collect_slot_hints(self, reserved)

        next_free = 0

        def _alloc(hint: int | None) -> int:
            nonlocal next_free
            if hint is not None:
                return hint
            while next_free in reserved:
                next_free += 1
            sid = next_free
            reserved.add(sid)
            next_free += 1
            return sid

        nodes: list[GraphNode] = []
        edges: list[GraphEdge] = []
        query_slots: list[int] = []
        query_seen: set[int] = set()
        encoded_shared: dict[int, tuple[int, tuple[Any, ...]]] = {}
        sig_memo: _EntityKeyMemo = {}
        sig_intern: _EntityKeyIntern = {}

        def _mark_query(sid: int) -> None:
            if sid not in query_seen:
                query_seen.add(sid)
                query_slots.append(sid)

        def _encode_entity(entity: FrameEntity) -> int:
            if entity.slot_hint is not None:
                sig = _entity_canonical_signature(entity, _memo=sig_memo, _intern=sig_intern)
                existing = encoded_shared.get(entity.slot_hint)
                if existing is not None:
                    existing_sid, existing_sig = existing
                    if existing_sig != sig:
                        raise ValueError(
                            f"Co-referenced slot_hint {entity.slot_hint} has mismatched attributes"
                        )
                    return existing_sid
                sid = _alloc(entity.slot_hint)
                encoded_shared[entity.slot_hint] = (sid, sig)
            else:
                sid = _alloc(None)

            nodes.append(
                GraphNode(
                    slot_id=sid,
                    kind=entity.kind,
                    concept_id=entity.concept_id,
                    modifiers=int(entity.modifiers),
                    literal_value=entity.literal_value,
                    metadata=entity.metadata,
                )
            )
            if entity.is_query or entity.kind == NodeKind.QUERY_VAR:
                _mark_query(sid)

            for prop in entity.properties:
                prop_sid = _alloc(None)
                nodes.append(
                    GraphNode(
                        slot_id=prop_sid,
                        kind=NodeKind.PROPERTY,
                        concept_id=prop,
                    )
                )
                edges.append(GraphEdge(src=sid, dst=prop_sid, edge_type=EdgeType.HAS_PROP))

            if entity.quantity is not None:
                qty_sid = _alloc(None)
                nodes.append(
                    GraphNode(
                        slot_id=qty_sid,
                        kind=NodeKind.QUANTITY,
                        concept_id=None,
                        literal_value=entity.quantity,
                    )
                )
                edges.append(GraphEdge(src=sid, dst=qty_sid, edge_type=EdgeType.QUANTITY))

            if entity.possessor is not None:
                poss_sid = _encode_entity(entity.possessor)
                edges.append(GraphEdge(src=sid, dst=poss_sid, edge_type=EdgeType.POSSESSOR))

            for rel_edge, child in entity.relations:
                child_sid = _encode_entity(child)
                edges.append(GraphEdge(src=sid, dst=child_sid, edge_type=rel_edge))

            return sid

        def _encode_clause(clause: SemanticFrame, parent_intent: Intent | None) -> int:
            is_bare = (
                clause.predicate is None
                and not clause.arguments
                and not clause.sub_clauses
                and int(clause.predicate_modifiers) == 0
                and not clause.predicate_is_query
            )
            root_kind = NodeKind.CLAUSE if is_bare else NodeKind.EVENT_PRED
            root_sid = _alloc(clause.predicate_slot_hint)

            meta: list[tuple[str, str]] = list(clause.predicate_metadata)
            if parent_intent is not None:
                if clause.intent != parent_intent:
                    meta.append((_META_SUB_INTENT, clause.intent.name))
                if clause.target_lang is not None:
                    meta.append((_META_SUB_TARGET_LANG, clause.target_lang.name))
                if clause.source_lang is not None:
                    meta.append((_META_SUB_SOURCE_LANG, clause.source_lang.name))
                if clause.nuance_vec_ref is not None:
                    meta.append((_META_SUB_NUANCE_REF, str(clause.nuance_vec_ref)))
                if clause.pragmatic_tags:
                    meta.append(
                        (_META_SUB_PRAGMATIC_TAGS, json.dumps(list(clause.pragmatic_tags)))
                    )

            nodes.append(
                GraphNode(
                    slot_id=root_sid,
                    kind=root_kind,
                    concept_id=clause.predicate,
                    modifiers=int(clause.predicate_modifiers),
                    literal_value=clause.predicate_literal_value,
                    metadata=tuple(meta),
                )
            )
            if clause.predicate_is_query:
                _mark_query(root_sid)

            for arg in clause.arguments:
                arg_sid = _encode_entity(arg.entity)
                edges.append(GraphEdge(src=root_sid, dst=arg_sid, edge_type=arg.role))

            for sub in clause.sub_clauses:
                sub_sid = _encode_clause(sub.frame, parent_intent=clause.intent)
                edges.append(GraphEdge(src=root_sid, dst=sub_sid, edge_type=sub.connector))

            return root_sid

        _encode_clause(self, parent_intent=None)

        graph = BinGraph(
            domain=Domain.NL,
            intent=self.intent,
            nodes=tuple(nodes),
            edges=tuple(edges),
            query_slots=tuple(query_slots),
            target_lang=self.target_lang,
            nuance_vec_ref=self.nuance_vec_ref,
            source_lang=self.source_lang,
            pragmatic_tags=self.pragmatic_tags,
        )
        validate_bin_graph(graph, max_entity_slots=m)
        return graph

    @classmethod
    def from_bin_graph(
        cls,
        graph: BinGraph,
        max_frame_depth: int | None = None,
        max_entity_slots: int | None = None,
    ) -> SemanticFrame:
        """Reconstruct a canonical ``SemanticFrame`` losslessly from a ``Domain.NL`` ``BinGraph``.

        Invariant to arbitrary ``slot_id`` permutations and node/edge reorderings (uses global
        lexicographic 1-WL neighborhood colors plus post-canonicalization sibling sorting).

        Strict bijection holds for all ``BinGraph``s produced by :meth:`to_bin_graph`. Direct
        NL ``BinGraph``s without a clause root — empty 0-node graphs, bare ``EVENT_PRED(None)``
        nodes, or single-root bare entity graphs such as ``TEACH_WORD(ENTITY --IS_A--> ENTITY)``
        — are canonically projected into an idempotent ``SemanticFrame`` (i.e.
        ``from_bin_graph(f.to_bin_graph()) == f``). Shared/DAG sub-clauses with ``in_degree > 1``
        raise ``ValueError`` instead of silently duplicating nodes.
        """
        validate_bin_graph(graph, max_entity_slots=max_entity_slots)
        if graph.domain != Domain.NL:
            raise ValueError(
                f"SemanticFrame only supports Domain.NL BinGraph, got {graph.domain.name}"
            )
        if graph.intent in CODE_INTENTS:
            raise ValueError(
                f"SemanticFrame only supports NL intents, got {graph.intent.name}"
            )
        for edge in graph.edges:
            if edge.edge_type in CODE_EDGE_TYPES:
                raise ValueError(
                    f"SemanticFrame does not support code edge type {edge.edge_type.name}"
                )

        d_max = _default_max_frame_depth() if max_frame_depth is None else max_frame_depth
        if not _is_strict_int(d_max) or d_max < 1:
            raise ValueError(f"max_frame_depth must be an integer >= 1, got {d_max!r}")

        if not graph.nodes:
            return cls(
                intent=graph.intent,
                target_lang=graph.target_lang,
                source_lang=graph.source_lang,
                nuance_vec_ref=graph.nuance_vec_ref,
                pragmatic_tags=graph.pragmatic_tags,
            )

        node_by_slot = graph.node_map()
        out_edges: dict[int, list[GraphEdge]] = defaultdict(list)
        in_edges: dict[int, list[GraphEdge]] = defaultdict(list)
        for edge in graph.edges:
            out_edges[edge.src].append(edge)
            in_edges[edge.dst].append(edge)

        query_set = set(graph.query_slots)
        wl_colors = _canonical_wl_colors(node_by_slot, out_edges, in_edges, query_set)

        clause_kinds = (NodeKind.EVENT_PRED, NodeKind.CLAUSE)
        clause_nodes = [n.slot_id for n in graph.nodes if n.kind in clause_kinds]
        entity_only_root: int | None = None
        root_sid: int = -1

        if not clause_nodes:
            entity_roots = [n.slot_id for n in graph.nodes if len(in_edges[n.slot_id]) == 0]
            if len(entity_roots) == 1:
                entity_only_root = entity_roots[0]
            else:
                raise ValueError(
                    "Cannot uniquely identify root in entity-only BinGraph "
                    f"(candidates={sorted(entity_roots)})"
                )
        else:
            root_candidates = [sid for sid in clause_nodes if len(in_edges[sid]) == 0]
            if len(root_candidates) != 1:
                raise ValueError(
                    "Cannot uniquely identify main clause root in BinGraph "
                    f"(candidates={sorted(root_candidates)})"
                )
            root_sid = root_candidates[0]

        visited_slots: set[int] = set()
        entity_cache: dict[int, FrameEntity] = {}
        active_entities: set[int] = set()
        active_clauses: set[int] = set()
        decoded_clauses: set[int] = set()
        shared_hint_map: dict[int, int] = {}

        def _is_leaf_property(dst: int) -> bool:
            dn = node_by_slot[dst]
            return (
                dn.kind == NodeKind.PROPERTY
                and dn.concept_id is not None
                and int(dn.modifiers) == 0
                and dn.literal_value is None
                and not dn.metadata
                and dst not in query_set
                and len(out_edges[dst]) == 0
                and len(in_edges[dst]) == 1
            )

        def _is_leaf_quantity(dst: int) -> bool:
            dn = node_by_slot[dst]
            return (
                dn.kind == NodeKind.QUANTITY
                and dn.concept_id is None
                and dn.literal_value is not None
                and dn.literal_value.strip() != ""
                and int(dn.modifiers) == 0
                and not dn.metadata
                and dst not in query_set
                and len(out_edges[dst]) == 0
                and len(in_edges[dst]) == 1
            )

        decode_sort_memo: _EntityKeyMemo = {}
        decode_sort_intern: _EntityKeyIntern = {}

        def _decode_entity(sid: int) -> FrameEntity:
            if sid == root_sid or sid in active_clauses or sid in decoded_clauses:
                raise ValueError(
                    f"Shared/DAG clause node at slot {sid} is also referenced as an entity"
                )
            if sid in active_entities:
                raise ValueError(f"Cycle detected while decoding entity at slot {sid}")
            if sid in entity_cache:
                return entity_cache[sid]

            active_entities.add(sid)
            visited_slots.add(sid)
            node = node_by_slot[sid]

            props: list[str] = []
            qty_candidates: list[str] = []
            poss_items: list[tuple[int, FrameEntity]] = []
            rel_items: list[tuple[EdgeType, int, FrameEntity]] = []

            for edge in out_edges[sid]:
                dst = edge.dst
                if edge.edge_type == EdgeType.HAS_PROP and _is_leaf_property(dst):
                    visited_slots.add(dst)
                    prop_cid = node_by_slot[dst].concept_id
                    assert prop_cid is not None
                    props.append(prop_cid)
                elif edge.edge_type == EdgeType.QUANTITY and _is_leaf_quantity(dst):
                    visited_slots.add(dst)
                    qty_val = node_by_slot[dst].literal_value
                    assert qty_val is not None
                    qty_candidates.append(qty_val)
                elif edge.edge_type == EdgeType.POSSESSOR:
                    poss_items.append((wl_colors[dst], _decode_entity(dst)))
                else:
                    rel_items.append((edge.edge_type, wl_colors[dst], _decode_entity(dst)))

            props.sort()
            qty_candidates.sort()
            quantity: str | None = None
            if qty_candidates:
                quantity = qty_candidates[0]
                for extra_qty in qty_candidates[1:]:
                    rel_items.append(
                        (
                            EdgeType.QUANTITY,
                            -1,
                            FrameEntity(kind=NodeKind.QUANTITY, literal_value=extra_qty),
                        )
                    )

            poss_items.sort(
                key=lambda item: (
                    item[0],
                    _entity_sort_key(item[1], _memo=decode_sort_memo, _intern=decode_sort_intern),
                )
            )
            possessor: FrameEntity | None = None
            if poss_items:
                possessor = poss_items[0][1]
                for extra_col, extra_poss in poss_items[1:]:
                    rel_items.append((EdgeType.POSSESSOR, extra_col, extra_poss))

            rel_items.sort(
                key=lambda item: (
                    int(item[0]),
                    item[1],
                    _entity_sort_key(item[2], _memo=decode_sort_memo, _intern=decode_sort_intern),
                )
            )
            rels = [(edge_t, child) for edge_t, _, child in rel_items]

            is_shared = len(in_edges[sid]) > 1
            # Placeholder raw slot_id replaced below with canonical permutation-invariant IDs
            entity = FrameEntity(
                concept_id=node.concept_id,
                kind=node.kind,
                modifiers=int(node.modifiers),
                properties=tuple(props),
                quantity=quantity,
                possessor=possessor,
                relations=tuple(rels),
                literal_value=node.literal_value,
                is_query=(sid in query_set or node.kind == NodeKind.QUERY_VAR),
                slot_hint=sid if is_shared else None,
                metadata=node.metadata,
            )
            active_entities.remove(sid)
            entity_cache[sid] = entity
            return entity

        def _decode_clause(sid: int, parent_intent: Intent | None, cur_depth: int) -> SemanticFrame:
            if cur_depth > d_max:
                raise ValueError(f"Clause depth {cur_depth} exceeds max_frame_depth={d_max}")
            if sid in active_clauses:
                raise ValueError(f"Cycle detected while decoding clause at slot {sid}")
            if parent_intent is not None and (
                sid in decoded_clauses or sid in entity_cache or len(in_edges[sid]) > 1
            ):
                raise ValueError(
                    f"Shared/DAG sub-clause at slot {sid} (in_degree={len(in_edges[sid])}) "
                    "cannot be decoded without duplicating nodes"
                )
            active_clauses.add(sid)
            decoded_clauses.add(sid)
            visited_slots.add(sid)
            node = node_by_slot[sid]

            user_meta = tuple(
                (k, v) for k, v in node.metadata if k not in _RESERVED_SUB_META_KEYS
            )

            if parent_intent is None:
                c_intent = graph.intent
                c_tlang = graph.target_lang
                c_slang = graph.source_lang
                c_nuance = graph.nuance_vec_ref
                c_tags = graph.pragmatic_tags
            else:
                meta_dict = dict(node.metadata)
                raw_sub_intent = meta_dict.get(_META_SUB_INTENT)
                c_intent = (
                    parent_intent
                    if raw_sub_intent is None
                    else _parse_enum(Intent, raw_sub_intent, _META_SUB_INTENT)
                )
                if c_intent in CODE_INTENTS:
                    raise ValueError(
                        f"SemanticFrame sub-clause only supports NL intents, got {c_intent.name}"
                    )
                raw_tlang = meta_dict.get(_META_SUB_TARGET_LANG)
                c_tlang = (
                    None
                    if raw_tlang is None
                    else _parse_enum(Lang, raw_tlang, _META_SUB_TARGET_LANG)
                )
                raw_slang = meta_dict.get(_META_SUB_SOURCE_LANG)
                c_slang = (
                    None
                    if raw_slang is None
                    else _parse_enum(Lang, raw_slang, _META_SUB_SOURCE_LANG)
                )
                raw_nuance = meta_dict.get(_META_SUB_NUANCE_REF)
                if raw_nuance is None:
                    c_nuance = None
                else:
                    try:
                        c_nuance = int(raw_nuance)
                    except ValueError as exc:
                        raise ValueError(
                            f"Invalid {_META_SUB_NUANCE_REF} metadata value: {raw_nuance!r}"
                        ) from exc
                    if c_nuance < 0:
                        raise ValueError(
                            f"{_META_SUB_NUANCE_REF} must be >= 0, got {c_nuance}"
                        )
                raw_tags = meta_dict.get(_META_SUB_PRAGMATIC_TAGS)
                if raw_tags is None:
                    c_tags: tuple[str, ...] = ()
                else:
                    try:
                        parsed_tags = json.loads(raw_tags)
                    except json.JSONDecodeError as exc:
                        raise ValueError(
                            f"Invalid {_META_SUB_PRAGMATIC_TAGS} JSON: {raw_tags!r}"
                        ) from exc
                    if not isinstance(parsed_tags, list) or not all(
                        isinstance(t, str) and t.strip() for t in parsed_tags
                    ):
                        raise ValueError(
                            f"{_META_SUB_PRAGMATIC_TAGS} must decode to a list of non-empty strings"
                        )
                    c_tags = tuple(parsed_tags)

            arg_items: list[tuple[int, FrameArgument]] = []
            sub_items: list[tuple[int, SubClause]] = []
            for edge in out_edges[sid]:
                dst_node = node_by_slot[edge.dst]
                if edge.edge_type in CLAUSE_CONNECTOR_EDGES and dst_node.kind in clause_kinds:
                    sub_items.append(
                        (
                            wl_colors[edge.dst],
                            SubClause(
                                connector=edge.edge_type,
                                frame=_decode_clause(edge.dst, c_intent, cur_depth + 1),
                            ),
                        )
                    )
                else:
                    arg_items.append(
                        (
                            wl_colors[edge.dst],
                            FrameArgument(role=edge.edge_type, entity=_decode_entity(edge.dst)),
                        )
                    )

            arg_items.sort(
                key=lambda item: (
                    int(item[1].role),
                    item[0],
                    _entity_sort_key(
                        item[1].entity, _memo=decode_sort_memo, _intern=decode_sort_intern
                    ),
                )
            )
            sub_items.sort(
                key=lambda item: (
                    int(item[1].connector),
                    item[0],
                    _frame_sort_key(
                        item[1].frame, _memo=decode_sort_memo, _intern=decode_sort_intern
                    ),
                )
            )

            active_clauses.remove(sid)
            return cls(
                intent=c_intent,
                predicate=node.concept_id,
                predicate_modifiers=int(node.modifiers),
                predicate_is_query=(sid in query_set),
                predicate_slot_hint=None,
                arguments=tuple(arg for _, arg in arg_items),
                sub_clauses=tuple(sub for _, sub in sub_items),
                target_lang=c_tlang,
                source_lang=c_slang,
                nuance_vec_ref=c_nuance,
                pragmatic_tags=c_tags,
                predicate_literal_value=node.literal_value,
                predicate_metadata=user_meta,
            )

        raw_entity_only_theme: FrameArgument | None = None
        if entity_only_root is not None:
            # Canonical projection for bare entity-only graphs (e.g. TEACH_WORD: ENTITY --IS_A--> ENTITY)
            eroot = entity_only_root
            visited_slots.add(eroot)
            enode = node_by_slot[eroot]
            e_props: list[str] = []
            e_qtys: list[str] = []
            e_poss_items: list[tuple[int, FrameEntity]] = []
            promoted_args: list[tuple[int, FrameArgument]] = []

            for edge in out_edges[eroot]:
                dst = edge.dst
                if edge.edge_type == EdgeType.HAS_PROP and _is_leaf_property(dst):
                    visited_slots.add(dst)
                    prop_cid = node_by_slot[dst].concept_id
                    assert prop_cid is not None
                    e_props.append(prop_cid)
                elif edge.edge_type == EdgeType.QUANTITY and _is_leaf_quantity(dst):
                    visited_slots.add(dst)
                    qty_val = node_by_slot[dst].literal_value
                    assert qty_val is not None
                    e_qtys.append(qty_val)
                elif edge.edge_type == EdgeType.POSSESSOR:
                    e_poss_items.append((wl_colors[dst], _decode_entity(dst)))
                else:
                    promoted_args.append(
                        (
                            wl_colors[dst],
                            FrameArgument(role=edge.edge_type, entity=_decode_entity(dst)),
                        )
                    )

            e_props.sort()
            e_qtys.sort()
            e_qty: str | None = e_qtys[0] if e_qtys else None
            for extra_qty in e_qtys[1:]:
                promoted_args.append(
                    (
                        -1,
                        FrameArgument(
                            role=EdgeType.QUANTITY,
                            entity=FrameEntity(kind=NodeKind.QUANTITY, literal_value=extra_qty),
                        ),
                    )
                )
            e_poss_items.sort(
                key=lambda item: (
                    item[0],
                    _entity_sort_key(item[1], _memo=decode_sort_memo, _intern=decode_sort_intern),
                )
            )
            e_poss: FrameEntity | None = e_poss_items[0][1] if e_poss_items else None
            for extra_col, extra_poss in e_poss_items[1:]:
                promoted_args.append(
                    (extra_col, FrameArgument(role=EdgeType.POSSESSOR, entity=extra_poss))
                )

            theme_ent = FrameEntity(
                concept_id=enode.concept_id,
                kind=enode.kind,
                modifiers=int(enode.modifiers),
                properties=tuple(e_props),
                quantity=e_qty,
                possessor=e_poss,
                literal_value=enode.literal_value,
                is_query=(eroot in query_set or enode.kind == NodeKind.QUERY_VAR),
                slot_hint=None,
                metadata=enode.metadata,
            )
            raw_entity_only_theme = FrameArgument(role=EdgeType.THEME, entity=theme_ent)
            promoted_args.append((wl_colors[eroot], raw_entity_only_theme))
            promoted_args.sort(
                key=lambda item: (
                    int(item[1].role),
                    item[0],
                    _entity_sort_key(
                        item[1].entity, _memo=decode_sort_memo, _intern=decode_sort_intern
                    ),
                )
            )
            raw_frame = cls(
                intent=graph.intent,
                predicate=None,
                arguments=tuple(arg for _, arg in promoted_args),
                target_lang=graph.target_lang,
                source_lang=graph.source_lang,
                nuance_vec_ref=graph.nuance_vec_ref,
                pragmatic_tags=graph.pragmatic_tags,
            )
            check_root_label = eroot
        else:
            raw_frame = _decode_clause(root_sid, parent_intent=None, cur_depth=1)
            check_root_label = root_sid

        unreachable = sorted(set(node_by_slot.keys()) - visited_slots)
        if unreachable:
            raise ValueError(
                f"BinGraph contains unreachable node(s) from root slot {check_root_label}: "
                f"{unreachable}"
            )

        # Canonicalize shared entity slot_hints to 0, 1, ... in deterministic traversal order,
        # then re-sort sibling tuples (including pooling primary possessor with extra POSSESSOR
        # edges) using canonical slot_hints. Memoized per entity object to stay linear on DAGs.
        canon_entity_cache: dict[int, FrameEntity] = {}
        canon_sort_memo: _EntityKeyMemo = {}
        canon_sort_intern: _EntityKeyIntern = {}

        def _canon_ent_key(entity: FrameEntity) -> tuple[Any, ...]:
            return _entity_sort_key(
                entity,
                include_slot_hint=True,
                _memo=canon_sort_memo,
                _intern=canon_sort_intern,
            )

        def _canonicalize_entity(ent: FrameEntity) -> FrameEntity:
            ent_id = id(ent)
            cached = canon_entity_cache.get(ent_id)
            if cached is not None:
                return cached
            raw_hint = ent.slot_hint
            new_hint: int | None = None
            if raw_hint is not None:
                if raw_hint not in shared_hint_map:
                    shared_hint_map[raw_hint] = len(shared_hint_map)
                new_hint = shared_hint_map[raw_hint]
            poss_pool: list[FrameEntity] = []
            rel_list: list[tuple[EdgeType, FrameEntity]] = []
            if ent.possessor is not None:
                poss_pool.append(_canonicalize_entity(ent.possessor))
            for rel, child in ent.relations:
                c_child = _canonicalize_entity(child)
                if rel == EdgeType.POSSESSOR:
                    poss_pool.append(c_child)
                else:
                    rel_list.append((rel, c_child))
            new_poss: FrameEntity | None = None
            if poss_pool:
                poss_pool.sort(key=_canon_ent_key)
                new_poss = poss_pool[0]
                for extra_poss in poss_pool[1:]:
                    rel_list.append((EdgeType.POSSESSOR, extra_poss))
            rel_list.sort(key=lambda pair: (int(pair[0]), _canon_ent_key(pair[1])))
            new_rels = tuple(rel_list)
            rels_unchanged = len(new_rels) == len(ent.relations) and all(
                r1 == r2 and c1 is c2
                for (r1, c1), (r2, c2) in zip(new_rels, ent.relations, strict=True)
            )
            if new_hint == ent.slot_hint and new_poss is ent.possessor and rels_unchanged:
                result = ent
            else:
                result = FrameEntity(
                    concept_id=ent.concept_id,
                    kind=ent.kind,
                    modifiers=ent.modifiers,
                    properties=ent.properties,
                    quantity=ent.quantity,
                    possessor=new_poss,
                    relations=new_rels,
                    literal_value=ent.literal_value,
                    is_query=ent.is_query,
                    slot_hint=new_hint,
                    metadata=ent.metadata,
                )
            canon_entity_cache[ent_id] = result
            return result

        def _canonicalize_frame(fr: SemanticFrame) -> SemanticFrame:
            mapped_args: list[tuple[bool, FrameArgument]] = [
                (
                    raw_entity_only_theme is not None and a is raw_entity_only_theme,
                    FrameArgument(role=a.role, entity=_canonicalize_entity(a.entity)),
                )
                for a in fr.arguments
            ]
            if raw_entity_only_theme is not None and fr is raw_frame:
                poss_pool_root: list[FrameEntity] = []
                other_args: list[FrameArgument] = []
                theme_root: FrameEntity | None = None
                for is_root_theme, arg in mapped_args:
                    if is_root_theme:
                        theme_root = arg.entity
                        if theme_root.possessor is not None:
                            poss_pool_root.append(theme_root.possessor)
                    elif arg.role == EdgeType.POSSESSOR:
                        poss_pool_root.append(arg.entity)
                    else:
                        other_args.append(arg)
                if theme_root is not None:
                    new_root_poss: FrameEntity | None = None
                    if poss_pool_root:
                        poss_pool_root.sort(key=_canon_ent_key)
                        new_root_poss = poss_pool_root[0]
                        for extra_poss in poss_pool_root[1:]:
                            other_args.append(
                                FrameArgument(role=EdgeType.POSSESSOR, entity=extra_poss)
                            )
                    if new_root_poss is not theme_root.possessor:
                        theme_root = FrameEntity(
                            concept_id=theme_root.concept_id,
                            kind=theme_root.kind,
                            modifiers=theme_root.modifiers,
                            properties=theme_root.properties,
                            quantity=theme_root.quantity,
                            possessor=new_root_poss,
                            relations=theme_root.relations,
                            literal_value=theme_root.literal_value,
                            is_query=theme_root.is_query,
                            slot_hint=theme_root.slot_hint,
                            metadata=theme_root.metadata,
                        )
                    other_args.append(FrameArgument(role=EdgeType.THEME, entity=theme_root))
                    arg_list = other_args
                else:
                    arg_list = [arg for _, arg in mapped_args]
            else:
                arg_list = [arg for _, arg in mapped_args]
            new_args = tuple(sorted(arg_list, key=lambda a: (int(a.role), _canon_ent_key(a.entity))))
            new_subs = tuple(
                sorted(
                    (
                        SubClause(connector=s.connector, frame=_canonicalize_frame(s.frame))
                        for s in fr.sub_clauses
                    ),
                    key=lambda s: (
                        int(s.connector),
                        _frame_sort_key(
                            s.frame,
                            include_slot_hint=True,
                            _memo=canon_sort_memo,
                            _intern=canon_sort_intern,
                        ),
                    ),
                )
            )
            return cls(
                intent=fr.intent,
                predicate=fr.predicate,
                predicate_modifiers=fr.predicate_modifiers,
                predicate_is_query=fr.predicate_is_query,
                predicate_slot_hint=fr.predicate_slot_hint,
                arguments=new_args,
                sub_clauses=new_subs,
                target_lang=fr.target_lang,
                source_lang=fr.source_lang,
                nuance_vec_ref=fr.nuance_vec_ref,
                pragmatic_tags=fr.pragmatic_tags,
                predicate_literal_value=fr.predicate_literal_value,
                predicate_metadata=fr.predicate_metadata,
            )

        return _canonicalize_frame(raw_frame)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a 100% lossless, JSON-serializable dict."""
        return {
            "intent": self.intent.name,
            "predicate": self.predicate,
            "predicate_modifiers": int(self.predicate_modifiers),
            "predicate_is_query": self.predicate_is_query,
            "predicate_slot_hint": self.predicate_slot_hint,
            "arguments": [arg.to_dict() for arg in self.arguments],
            "sub_clauses": [sub.to_dict() for sub in self.sub_clauses],
            "target_lang": self.target_lang.name if self.target_lang is not None else None,
            "source_lang": self.source_lang.name if self.source_lang is not None else None,
            "nuance_vec_ref": self.nuance_vec_ref,
            "pragmatic_tags": list(self.pragmatic_tags),
            "predicate_literal_value": self.predicate_literal_value,
            "predicate_metadata": [[k, v] for k, v in self.predicate_metadata],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> SemanticFrame:
        """Deserialize a ``SemanticFrame`` from a mapping produced by :meth:`to_dict`."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping for SemanticFrame, got {type(data).__name__}")
        args_raw = data.get("arguments", ())
        if isinstance(args_raw, (str, bytes)) or not isinstance(args_raw, Sequence):
            raise ValueError("SemanticFrame.arguments must be a sequence")
        subs_raw = data.get("sub_clauses", ())
        if isinstance(subs_raw, (str, bytes)) or not isinstance(subs_raw, Sequence):
            raise ValueError("SemanticFrame.sub_clauses must be a sequence")
        tags_raw = data.get("pragmatic_tags", ())
        if isinstance(tags_raw, (str, bytes)) or not isinstance(tags_raw, Sequence):
            raise ValueError("SemanticFrame.pragmatic_tags must be a sequence of strings")

        raw_tlang = data.get("target_lang")
        raw_slang = data.get("source_lang")
        return cls(
            intent=_parse_enum(Intent, data.get("intent"), "SemanticFrame.intent"),
            predicate=data.get("predicate"),
            predicate_modifiers=data.get("predicate_modifiers", 0),
            predicate_is_query=_parse_bool(
                data.get("predicate_is_query", False), "SemanticFrame.predicate_is_query"
            ),
            predicate_slot_hint=data.get("predicate_slot_hint"),
            arguments=tuple(FrameArgument.from_dict(a) for a in args_raw),
            sub_clauses=tuple(SubClause.from_dict(s) for s in subs_raw),
            target_lang=None if raw_tlang is None else _parse_enum(Lang, raw_tlang, "target_lang"),
            source_lang=None if raw_slang is None else _parse_enum(Lang, raw_slang, "source_lang"),
            nuance_vec_ref=data.get("nuance_vec_ref"),
            pragmatic_tags=tuple(tags_raw),
            predicate_literal_value=data.get("predicate_literal_value"),
            predicate_metadata=_parse_metadata(
                data.get("predicate_metadata", ()), "SemanticFrame.predicate_metadata"
            ),
        )


# ---------------------------------------------------------------------------
# Internal canonical comparison, WL colors & sort keys (slot-ID independent)
# ---------------------------------------------------------------------------


def _canonical_wl_colors(
    node_by_slot: Mapping[int, GraphNode],
    out_edges: Mapping[int, Sequence[GraphEdge]],
    in_edges: Mapping[int, Sequence[GraphEdge]],
    query_set: set[int],
) -> dict[int, int]:
    """Compute slot-ID- and order-independent global 1-WL colors via sorted compression."""
    raw: dict[int, tuple[Any, ...]] = {}
    for sid, node in node_by_slot.items():
        raw[sid] = (
            int(node.kind),
            node.concept_id is not None,
            "" if node.concept_id is None else node.concept_id,
            int(node.modifiers),
            node.literal_value is not None,
            "" if node.literal_value is None else node.literal_value,
            tuple(sorted(node.metadata)),
            bool(sid in query_set or node.kind == NodeKind.QUERY_VAR),
        )
    uniq = sorted(set(raw.values()))
    rank = {key: idx for idx, key in enumerate(uniq)}
    colors = {sid: rank[key] for sid, key in raw.items()}

    n = len(node_by_slot)
    prev_count = len(uniq)
    for _ in range(n):
        step: dict[int, tuple[Any, ...]] = {}
        for sid in node_by_slot:
            o_sig = tuple(sorted((int(e.edge_type), colors[e.dst]) for e in out_edges[sid]))
            i_sig = tuple(sorted((int(e.edge_type), colors[e.src]) for e in in_edges[sid]))
            step[sid] = (colors[sid], o_sig, i_sig)
        uniq_step = sorted(set(step.values()))
        rank_step = {key: idx for idx, key in enumerate(uniq_step)}
        colors = {sid: rank_step[key] for sid, key in step.items()}
        if len(uniq_step) == prev_count or len(uniq_step) == n:
            break
        prev_count = len(uniq_step)
    return colors


_EntityKeyMemo = dict[int, tuple[int, tuple[Any, ...]]]
_EntityKeyIntern = dict[tuple[Any, ...], tuple[int, tuple[Any, ...]]]


def _entities_equal(a: FrameEntity, b: FrameEntity, eq_memo: set[tuple[int, int]]) -> bool:
    if a is b:
        return True
    pair = (id(a), id(b))
    if pair in eq_memo:
        return True
    if (
        a.concept_id != b.concept_id
        or a.kind != b.kind
        or a.modifiers != b.modifiers
        or a.properties != b.properties
        or a.quantity != b.quantity
        or a.literal_value != b.literal_value
        or a.is_query != b.is_query
        or a.slot_hint != b.slot_hint
        or a.metadata != b.metadata
        or len(a.relations) != len(b.relations)
    ):
        return False
    if (a.possessor is None) != (b.possessor is None):
        return False
    if a.possessor is not None and b.possessor is not None:
        if not _entities_equal(a.possessor, b.possessor, eq_memo):
            return False
    for (ra, ca), (rb, cb) in zip(a.relations, b.relations, strict=True):
        if ra != rb or not _entities_equal(ca, cb, eq_memo):
            return False
    eq_memo.add(pair)
    return True


def _entity_hash(entity: FrameEntity, memo: dict[int, int]) -> int:
    obj_id = id(entity)
    cached = memo.get(obj_id)
    if cached is not None:
        return cached
    poss_h = None if entity.possessor is None else _entity_hash(entity.possessor, memo)
    rels_h = tuple((rel, _entity_hash(child, memo)) for rel, child in entity.relations)
    h = hash(
        (
            entity.concept_id,
            entity.kind,
            entity.modifiers,
            entity.properties,
            entity.quantity,
            poss_h,
            rels_h,
            entity.literal_value,
            entity.is_query,
            entity.slot_hint,
            entity.metadata,
        )
    )
    memo[obj_id] = h
    return h


def _entity_canonical_sig_entry(
    entity: FrameEntity,
    *,
    memo: _EntityKeyMemo,
    intern: _EntityKeyIntern,
) -> tuple[int, tuple[Any, ...]]:
    obj_id = id(entity)
    cached = memo.get(obj_id)
    if cached is not None:
        return cached
    if entity.possessor is None:
        poss_id = -1
        poss_sig: tuple[Any, ...] = (0,)
    else:
        poss_id, p_sig = _entity_canonical_sig_entry(entity.possessor, memo=memo, intern=intern)
        poss_sig = (1, p_sig)
    rel_entries = [
        (int(rel), *_entity_canonical_sig_entry(child, memo=memo, intern=intern))
        for rel, child in entity.relations
    ]
    rel_entries.sort(key=lambda item: (item[0], item[2]))
    rel_ids = tuple((rel_i, c_uid) for rel_i, c_uid, _ in rel_entries)
    rel_sigs = tuple((rel_i, c_sig) for rel_i, _, c_sig in rel_entries)
    head = (
        int(entity.kind),
        (0,) if entity.concept_id is None else (1, entity.concept_id),
        int(entity.modifiers),
        (0,) if entity.literal_value is None else (1, entity.literal_value),
        bool(entity.is_query),
        (0,) if entity.slot_hint is None else (1, entity.slot_hint),
        tuple(sorted(entity.metadata)),
        tuple(sorted(entity.properties)),
        (0,) if entity.quantity is None else (1, entity.quantity),
    )
    flat = (*head, poss_id, rel_ids)
    entry = intern.get(flat)
    if entry is None:
        entry = (len(intern), (*head, poss_sig, rel_sigs))
        intern[flat] = entry
    memo[obj_id] = entry
    return entry


def _entity_canonical_signature(
    entity: FrameEntity,
    *,
    _memo: _EntityKeyMemo | None = None,
    _intern: _EntityKeyIntern | None = None,
) -> tuple[Any, ...]:
    memo: _EntityKeyMemo = {} if _memo is None else _memo
    intern: _EntityKeyIntern = {} if _intern is None else _intern
    return _entity_canonical_sig_entry(entity, memo=memo, intern=intern)[1]


def _entity_sort_key_entry(
    entity: FrameEntity,
    *,
    include_slot_hint: bool,
    memo: _EntityKeyMemo,
    intern: _EntityKeyIntern,
) -> tuple[int, tuple[Any, ...]]:
    obj_id = id(entity)
    cached = memo.get(obj_id)
    if cached is not None:
        return cached
    if entity.possessor is None:
        poss_id = -1
        poss_key: tuple[Any, ...] = ()
    else:
        poss_id, p_key = _entity_sort_key_entry(
            entity.possessor,
            include_slot_hint=include_slot_hint,
            memo=memo,
            intern=intern,
        )
        poss_key = (1, p_key)
    rel_ids: list[tuple[int, int]] = []
    rel_keys: list[tuple[int, tuple[Any, ...]]] = []
    for rel, child in entity.relations:
        c_uid, c_key = _entity_sort_key_entry(
            child,
            include_slot_hint=include_slot_hint,
            memo=memo,
            intern=intern,
        )
        rel_i = int(rel)
        rel_ids.append((rel_i, c_uid))
        rel_keys.append((rel_i, c_key))
    head = (
        int(entity.kind),
        "" if entity.concept_id is None else entity.concept_id,
        entity.concept_id is not None,
        int(entity.modifiers),
        "" if entity.literal_value is None else entity.literal_value,
        entity.literal_value is not None,
        bool(entity.is_query),
        (-1 if entity.slot_hint is None else int(entity.slot_hint)) if include_slot_hint else -1,
        tuple(sorted(entity.metadata)),
        tuple(sorted(entity.properties)),
        "" if entity.quantity is None else entity.quantity,
        entity.quantity is not None,
    )
    flat = (*head, poss_id, tuple(rel_ids))
    entry = intern.get(flat)
    if entry is None:
        entry = (len(intern), (*head, poss_key, tuple(rel_keys)))
        intern[flat] = entry
    memo[obj_id] = entry
    return entry


def _entity_sort_key(
    entity: FrameEntity,
    *,
    include_slot_hint: bool = False,
    _memo: _EntityKeyMemo | None = None,
    _intern: _EntityKeyIntern | None = None,
) -> tuple[Any, ...]:
    memo: _EntityKeyMemo = {} if _memo is None else _memo
    intern: _EntityKeyIntern = {} if _intern is None else _intern
    return _entity_sort_key_entry(
        entity, include_slot_hint=include_slot_hint, memo=memo, intern=intern
    )[1]


def _frame_sort_key(
    frame: SemanticFrame,
    *,
    include_slot_hint: bool = False,
    _memo: _EntityKeyMemo | None = None,
    _intern: _EntityKeyIntern | None = None,
) -> tuple[Any, ...]:
    memo: _EntityKeyMemo = {} if _memo is None else _memo
    intern: _EntityKeyIntern = {} if _intern is None else _intern
    return (
        int(frame.intent),
        "" if frame.predicate is None else frame.predicate,
        frame.predicate is not None,
        int(frame.predicate_modifiers),
        bool(frame.predicate_is_query),
        "" if frame.predicate_literal_value is None else frame.predicate_literal_value,
        frame.predicate_literal_value is not None,
        tuple(sorted(frame.predicate_metadata)),
        tuple(
            (
                int(a.role),
                _entity_sort_key(
                    a.entity, include_slot_hint=include_slot_hint, _memo=memo, _intern=intern
                ),
            )
            for a in frame.arguments
        ),
        tuple(
            (
                int(s.connector),
                _frame_sort_key(
                    s.frame, include_slot_hint=include_slot_hint, _memo=memo, _intern=intern
                ),
            )
            for s in frame.sub_clauses
        ),
        -1 if frame.target_lang is None else int(frame.target_lang),
        -1 if frame.source_lang is None else int(frame.source_lang),
        -1 if frame.nuance_vec_ref is None else int(frame.nuance_vec_ref),
        frame.pragmatic_tags,
    )


def _collect_slot_hints(
    frame: SemanticFrame, out: set[int], _visited: set[int] | None = None
) -> None:
    visited = set() if _visited is None else _visited
    if frame.predicate_slot_hint is not None:
        out.add(frame.predicate_slot_hint)

    def _walk_entity(entity: FrameEntity) -> None:
        obj_id = id(entity)
        if obj_id in visited:
            return
        visited.add(obj_id)
        if entity.slot_hint is not None:
            out.add(entity.slot_hint)
        if entity.possessor is not None:
            _walk_entity(entity.possessor)
        for _, child in entity.relations:
            _walk_entity(child)

    for arg in frame.arguments:
        _walk_entity(arg.entity)
    for sub in frame.sub_clauses:
        _collect_slot_hints(sub.frame, out, visited)


# ---------------------------------------------------------------------------
# Public validation API
# ---------------------------------------------------------------------------


def frame_depth(frame: SemanticFrame, *, _seen: set[int] | None = None) -> int:
    """Return nested clause depth of *frame* (1 for a clause with no sub-clauses)."""
    active = set() if _seen is None else _seen
    fid = id(frame)
    if fid in active:
        raise ValueError("Cyclic SemanticFrame sub_clauses reference detected")
    if not frame.sub_clauses:
        return 1
    active.add(fid)
    try:
        return 1 + max(frame_depth(sub.frame, _seen=active) for sub in frame.sub_clauses)
    finally:
        active.remove(fid)


def _safe_has_query_entity(entity: Any, seen: set[int]) -> bool:
    if not isinstance(entity, FrameEntity) or id(entity) in seen:
        return False
    seen.add(id(entity))
    if entity.is_query is True or entity.kind == NodeKind.QUERY_VAR:
        return True
    if entity.possessor is not None and _safe_has_query_entity(entity.possessor, seen):
        return True
    if isinstance(entity.relations, tuple):
        for pair in entity.relations:
            if isinstance(pair, tuple) and len(pair) == 2 and _safe_has_query_entity(pair[1], seen):
                return True
    return False


def _safe_has_query(clause: Any, _seen_clauses: set[int] | None = None) -> bool:
    if not isinstance(clause, SemanticFrame):
        return False
    active = set() if _seen_clauses is None else _seen_clauses
    cid = id(clause)
    if cid in active:
        return False
    active.add(cid)
    try:
        if clause.predicate_is_query is True:
            return True
        seen: set[int] = set()
        if isinstance(clause.arguments, tuple):
            for arg in clause.arguments:
                if isinstance(arg, FrameArgument) and _safe_has_query_entity(arg.entity, seen):
                    return True
        if isinstance(clause.sub_clauses, tuple):
            for sub in clause.sub_clauses:
                if isinstance(sub, SubClause) and _safe_has_query(sub.frame, active):
                    return True
        return False
    finally:
        active.remove(cid)


def _check_modifiers(mods: Any, label: str, violations: list[str]) -> None:
    if not _is_strict_int(mods) or mods < 0:
        violations.append(f"{label}: modifiers must be int >= 0, got {mods!r}")
        return
    if (mods & ~VALID_MODIFIER_MASK) != 0:
        violations.append(
            f"{label}: modifiers {mods:#x} has unknown bits outside {VALID_MODIFIER_MASK:#x}"
        )
    active_tenses = [t.name for t in _TENSE_FLAGS if mods & t.value]
    if len(active_tenses) > 1:
        violations.append(f"{label}: mutually exclusive tense flags {active_tenses}")
    if (mods & ModifierFlag.DEF.value) and (mods & ModifierFlag.INDEF.value):
        violations.append(f"{label}: mutually exclusive DEF and INDEF flags")
    if (mods & ModifierFlag.PROXIMAL.value) and (mods & ModifierFlag.DISTAL.value):
        violations.append(f"{label}: mutually exclusive PROXIMAL and DISTAL flags")


def check_frame(
    frame: SemanticFrame,
    *,
    max_entity_slots: int | None = None,
    max_frame_depth: int | None = None,
) -> list[str]:
    """Return a list of all constraint violations on *frame* (empty list if valid)."""
    if not isinstance(frame, SemanticFrame):
        return [f"Expected SemanticFrame, got {type(frame).__name__}"]

    m = _default_max_entity_slots() if max_entity_slots is None else max_entity_slots
    d_max = _default_max_frame_depth() if max_frame_depth is None else max_frame_depth
    violations: list[str] = []

    if not _is_strict_int(m) or m < 1:
        violations.append(f"max_entity_slots must be int >= 1, got {m!r}")
        m = 1
    if not _is_strict_int(d_max) or d_max < 1:
        violations.append(f"max_frame_depth must be int >= 1, got {d_max!r}")
        d_max = 1

    clause_hints: set[int] = set()
    shared_entities: dict[int, tuple[Any, ...]] = {}
    validated_entities: dict[int, tuple[int | None, bool, int]] = {}
    sig_memo: _EntityKeyMemo = {}
    sig_intern: _EntityKeyIntern = {}
    active_entity_ids: set[int] = set()
    active_clause_ids: set[int] = set()
    node_count = 0

    def _validate_entity(
        entity: Any, path: str, *, count_nodes: bool = True
    ) -> tuple[int | None, bool, int]:
        nonlocal node_count
        if not isinstance(entity, FrameEntity):
            violations.append(f"{path}: expected FrameEntity, got {type(entity).__name__}")
            return None, False, 0

        ent_obj_id = id(entity)
        if ent_obj_id in active_entity_ids:
            violations.append(f"{path}: cyclic FrameEntity object reference")
            return None, False, 0
        cached_val = validated_entities.get(ent_obj_id)
        if cached_val is not None:
            c_hint, c_ok, c_repeat_nodes = cached_val
            if count_nodes and c_repeat_nodes > 0:
                node_count += c_repeat_nodes
            return c_hint, c_ok, c_repeat_nodes
        active_entity_ids.add(ent_obj_id)

        sig_safe = True
        if not isinstance(entity.kind, NodeKind):
            violations.append(f"{path}: invalid NodeKind {entity.kind!r}")
            sig_safe = False
        elif entity.kind == NodeKind.PAD:
            violations.append(f"{path}: FrameEntity cannot use NodeKind.PAD")

        mods_before = len(violations)
        _check_modifiers(entity.modifiers, path, violations)
        if len(violations) > mods_before and not _is_strict_int(entity.modifiers):
            sig_safe = False

        if not isinstance(entity.is_query, bool):
            violations.append(f"{path}: is_query must be a bool, got {entity.is_query!r}")
            sig_safe = False

        if entity.concept_id is not None:
            if not isinstance(entity.concept_id, str) or not entity.concept_id.strip():
                violations.append(f"{path}: concept_id must be non-empty when set")
                sig_safe = False
            elif is_arbitrary_var_name(entity.concept_id):
                violations.append(
                    f"{path}: concept_id {entity.concept_id!r} violates ReCOGS "
                    "anti-arbitrary-variable-numbering guard"
                )

        if entity.literal_value is not None and not isinstance(entity.literal_value, str):
            violations.append(f"{path}: literal_value must be str or None")
            sig_safe = False

        if entity.quantity is not None and (
            not isinstance(entity.quantity, str) or not entity.quantity.strip()
        ):
            violations.append(f"{path}: quantity must be a non-empty string when set")
            sig_safe = False

        if not isinstance(entity.properties, tuple):
            violations.append(
                f"{path}: properties must be a tuple of strings, "
                f"got {type(entity.properties).__name__}"
            )
            sig_safe = False
            prop_count = 0
        else:
            prop_count = len(entity.properties)
            for p_idx, prop in enumerate(entity.properties):
                if not isinstance(prop, str) or not prop.strip():
                    violations.append(f"{path}.properties[{p_idx}]: must be a non-empty string")
                    sig_safe = False
                elif is_arbitrary_var_name(prop):
                    violations.append(
                        f"{path}.properties[{p_idx}]: {prop!r} violates ReCOGS "
                        "anti-arbitrary-variable-numbering guard"
                    )

        if not isinstance(entity.metadata, tuple):
            violations.append(
                f"{path}: metadata must be a tuple of (str, str) pairs, "
                f"got {type(entity.metadata).__name__}"
            )
            sig_safe = False
        else:
            for m_idx, pair in enumerate(entity.metadata):
                if (
                    not isinstance(pair, tuple)
                    or len(pair) != 2
                    or not isinstance(pair[0], str)
                    or not isinstance(pair[1], str)
                ):
                    violations.append(f"{path}.metadata[{m_idx}]: must be a (str, str) tuple")
                    sig_safe = False
                elif pair[0] in _RESERVED_SUB_META_KEYS:
                    violations.append(
                        f"{path}.metadata[{m_idx}]: reserved metadata key {pair[0]!r}"
                    )

        hint = entity.slot_hint
        valid_hint: int | None = None
        is_repeat = False
        if hint is not None:
            if not _is_strict_int(hint) or not (0 <= hint < m):
                violations.append(f"{path}: slot_hint {hint!r} out of range [0, {m})")
            else:
                valid_hint = hint
                if hint in clause_hints:
                    violations.append(
                        f"{path}: slot_hint {hint} collides with a clause predicate_slot_hint"
                    )
                if hint in shared_entities:
                    is_repeat = True

        # Always recurse into children (even for repeated parent slot_hints!) so invalid
        # child slot_hints, colliding child hints, or bad types are never bypassed.
        should_count = count_nodes and not is_repeat
        self_nodes = 1 + prop_count + (1 if entity.quantity is not None else 0)
        unhinted_child_nodes = 0
        if should_count:
            node_count += self_nodes

        seen_child_edges: set[tuple[EdgeType, int]] = set()
        if entity.possessor is not None:
            poss_hint, poss_ok, poss_repeat = _validate_entity(
                entity.possessor, f"{path}.possessor", count_nodes=should_count
            )
            unhinted_child_nodes = min(unhinted_child_nodes + poss_repeat, m + 1)
            if not poss_ok:
                sig_safe = False
            if poss_hint is not None:
                seen_child_edges.add((EdgeType.POSSESSOR, poss_hint))

        if not isinstance(entity.relations, tuple):
            violations.append(
                f"{path}: relations must be a tuple of (EdgeType, FrameEntity) pairs, "
                f"got {type(entity.relations).__name__}"
            )
            sig_safe = False
        else:
            for r_idx, pair in enumerate(entity.relations):
                if not isinstance(pair, tuple) or len(pair) != 2:
                    violations.append(
                        f"{path}.relations[{r_idx}]: must be a (EdgeType, FrameEntity) tuple"
                    )
                    sig_safe = False
                    continue
                rel_edge, child = pair
                if not isinstance(rel_edge, EdgeType) or rel_edge == EdgeType.NO_EDGE:
                    violations.append(f"{path}.relations[{r_idx}]: invalid edge_type {rel_edge!r}")
                    sig_safe = False
                elif rel_edge in CODE_EDGE_TYPES:
                    violations.append(
                        f"{path}.relations[{r_idx}]: NL SemanticFrame cannot use code edge type "
                        f"{rel_edge.name}"
                    )
                child_hint, child_ok, child_repeat = _validate_entity(
                    child, f"{path}.relations[{r_idx}]", count_nodes=should_count
                )
                unhinted_child_nodes = min(unhinted_child_nodes + child_repeat, m + 1)
                if not child_ok:
                    sig_safe = False
                if child_hint is not None and isinstance(rel_edge, EdgeType):
                    key = (rel_edge, child_hint)
                    if key in seen_child_edges:
                        violations.append(
                            f"{path}.relations[{r_idx}]: duplicate edge "
                            f"({rel_edge.name} -> slot_hint {child_hint})"
                        )
                    seen_child_edges.add(key)

        if valid_hint is not None and sig_safe:
            sig = _entity_canonical_signature(entity, _memo=sig_memo, _intern=sig_intern)
            prev = shared_entities.get(valid_hint)
            if prev is not None:
                if prev != sig:
                    violations.append(
                        f"{path}: co-referenced slot_hint {valid_hint} has mismatched attributes"
                    )
            else:
                shared_entities[valid_hint] = sig

        repeat_nodes = 0 if valid_hint is not None else min(self_nodes + unhinted_child_nodes, m + 1)
        validated_entities[ent_obj_id] = (valid_hint, sig_safe, repeat_nodes)
        active_entity_ids.remove(ent_obj_id)
        return valid_hint, sig_safe, repeat_nodes

    def _validate_clause(clause: Any, cur_depth: int, path: str) -> None:
        nonlocal node_count
        if not isinstance(clause, SemanticFrame):
            violations.append(f"{path}: expected SemanticFrame, got {type(clause).__name__}")
            return

        clause_obj_id = id(clause)
        if clause_obj_id in active_clause_ids:
            violations.append(f"{path}: cyclic SemanticFrame object reference")
            return
        if cur_depth > d_max:
            violations.append(f"{path}: clause depth {cur_depth} exceeds max_frame_depth={d_max}")
            return

        active_clause_ids.add(clause_obj_id)
        try:
            _validate_clause_body(clause, cur_depth, path)
        finally:
            active_clause_ids.remove(clause_obj_id)

    def _validate_clause_body(clause: SemanticFrame, cur_depth: int, path: str) -> None:
        nonlocal node_count

        if not isinstance(clause.intent, Intent):
            violations.append(f"{path}: invalid intent {clause.intent!r}")
        elif clause.intent in CODE_INTENTS:
            violations.append(
                f"{path}: NL SemanticFrame cannot use code intent {clause.intent.name}"
            )
        if clause.target_lang is not None and not isinstance(clause.target_lang, Lang):
            violations.append(f"{path}: invalid target_lang {clause.target_lang!r}")
        if clause.source_lang is not None and not isinstance(clause.source_lang, Lang):
            violations.append(f"{path}: invalid source_lang {clause.source_lang!r}")
        if clause.nuance_vec_ref is not None and (
            not _is_strict_int(clause.nuance_vec_ref) or clause.nuance_vec_ref < 0
        ):
            violations.append(
                f"{path}: nuance_vec_ref must be None or int >= 0, got {clause.nuance_vec_ref!r}"
            )
        if not isinstance(clause.predicate_is_query, bool):
            violations.append(
                f"{path}: predicate_is_query must be a bool, got {clause.predicate_is_query!r}"
            )
        if clause.predicate_literal_value is not None and not isinstance(
            clause.predicate_literal_value, str
        ):
            violations.append(f"{path}: predicate_literal_value must be str or None")
        if not isinstance(clause.predicate_metadata, tuple):
            violations.append(
                f"{path}: predicate_metadata must be a tuple of (str, str) pairs, "
                f"got {type(clause.predicate_metadata).__name__}"
            )
        else:
            for m_idx, pair in enumerate(clause.predicate_metadata):
                if (
                    not isinstance(pair, tuple)
                    or len(pair) != 2
                    or not isinstance(pair[0], str)
                    or not isinstance(pair[1], str)
                ):
                    violations.append(
                        f"{path}.predicate_metadata[{m_idx}]: must be a (str, str) tuple"
                    )
                elif pair[0] in _RESERVED_SUB_META_KEYS:
                    violations.append(
                        f"{path}.predicate_metadata[{m_idx}]: reserved metadata key {pair[0]!r}"
                    )
        if not isinstance(clause.pragmatic_tags, tuple):
            violations.append(
                f"{path}: pragmatic_tags must be a tuple of non-empty strings, "
                f"got {type(clause.pragmatic_tags).__name__}"
            )
        else:
            for t_idx, tag in enumerate(clause.pragmatic_tags):
                if not isinstance(tag, str) or not tag.strip():
                    violations.append(
                        f"{path}.pragmatic_tags[{t_idx}]: must be a non-empty string"
                    )

        if clause.predicate is not None:
            if not isinstance(clause.predicate, str) or not clause.predicate.strip():
                violations.append(f"{path}: predicate must be non-empty when set")
            elif is_arbitrary_var_name(clause.predicate):
                violations.append(
                    f"{path}: predicate {clause.predicate!r} violates ReCOGS "
                    "anti-arbitrary-variable-numbering guard"
                )

        _check_modifiers(clause.predicate_modifiers, f"{path}.predicate", violations)

        if clause.predicate_slot_hint is not None:
            ph = clause.predicate_slot_hint
            if not _is_strict_int(ph) or not (0 <= ph < m):
                violations.append(f"{path}: predicate_slot_hint {ph!r} out of range [0, {m})")
            elif ph in clause_hints or ph in shared_entities:
                violations.append(f"{path}: duplicate/colliding predicate_slot_hint {ph}")
            else:
                clause_hints.add(ph)

        if clause.intent == Intent.ASK_WH and not _safe_has_query(clause):
            violations.append(f"{path}: Intent.ASK_WH requires at least one query marker")

        node_count += 1

        seen_arg_edges: set[tuple[EdgeType, int]] = set()
        if not isinstance(clause.arguments, tuple):
            violations.append(
                f"{path}: arguments must be a tuple of FrameArgument, "
                f"got {type(clause.arguments).__name__}"
            )
        else:
            for a_idx, arg in enumerate(clause.arguments):
                if not isinstance(arg, FrameArgument):
                    violations.append(
                        f"{path}.arguments[{a_idx}]: expected FrameArgument, "
                        f"got {type(arg).__name__}"
                    )
                    continue
                if not isinstance(arg.role, EdgeType) or arg.role == EdgeType.NO_EDGE:
                    violations.append(f"{path}.arguments[{a_idx}]: invalid role {arg.role!r}")
                elif arg.role in CODE_EDGE_TYPES:
                    violations.append(
                        f"{path}.arguments[{a_idx}]: NL SemanticFrame cannot use code edge type "
                        f"{arg.role.name}"
                    )
                elif (
                    arg.role in CLAUSE_CONNECTOR_EDGES
                    and isinstance(arg.entity, FrameEntity)
                    and arg.entity.kind in {NodeKind.EVENT_PRED, NodeKind.CLAUSE}
                ):
                    violations.append(
                        f"{path}.arguments[{a_idx}]: clause-connector role {arg.role.name} "
                        f"with {arg.entity.kind.name} entity must be encoded in sub_clauses"
                    )
                ent_hint, _, _ = _validate_entity(arg.entity, f"{path}.arguments[{a_idx}]")
                if ent_hint is not None and isinstance(arg.role, EdgeType):
                    key = (arg.role, ent_hint)
                    if key in seen_arg_edges:
                        violations.append(
                            f"{path}.arguments[{a_idx}]: duplicate edge "
                            f"({arg.role.name} -> slot_hint {ent_hint})"
                        )
                    seen_arg_edges.add(key)

        if not isinstance(clause.sub_clauses, tuple):
            violations.append(
                f"{path}: sub_clauses must be a tuple of SubClause, "
                f"got {type(clause.sub_clauses).__name__}"
            )
        else:
            for s_idx, sub in enumerate(clause.sub_clauses):
                if not isinstance(sub, SubClause):
                    violations.append(
                        f"{path}.sub_clauses[{s_idx}]: expected SubClause, "
                        f"got {type(sub).__name__}"
                    )
                    continue
                if (
                    not isinstance(sub.connector, EdgeType)
                    or sub.connector not in CLAUSE_CONNECTOR_EDGES
                ):
                    violations.append(
                        f"{path}.sub_clauses[{s_idx}]: connector {sub.connector!r} must be in "
                        "CLAUSE_CONNECTOR_EDGES"
                    )
                _validate_clause(sub.frame, cur_depth + 1, f"{path}.sub_clauses[{s_idx}]")

    _validate_clause(frame, cur_depth=1, path="root")

    if node_count > m:
        violations.append(f"Total encoded node count {node_count} exceeds max_entity_slots={m}")

    return violations


def validate_frame(
    frame: SemanticFrame,
    *,
    max_entity_slots: int | None = None,
    max_frame_depth: int | None = None,
) -> None:
    """Validate *frame* and raise ``ValueError`` if any violation is found."""
    violations = check_frame(
        frame,
        max_entity_slots=max_entity_slots,
        max_frame_depth=max_frame_depth,
    )
    if violations:
        raise ValueError("Invalid SemanticFrame:\n- " + "\n- ".join(violations))


__all__ = [
    "FrameArgument",
    "FrameEntity",
    "SemanticFrame",
    "SubClause",
    "check_frame",
    "frame_depth",
    "validate_frame",
]
