"""Closed-vocabulary Enums and unified typed relational graph (`BinGraph`) for bin.

Single source of truth for closed-class vocabulary sizes (no duplicated counts in YAML),
ReCOGS-style anti-arbitrary-variable-numbering validation, lossless dict/tensor
serialization, slot permutation, and exact graph isomorphism.
"""

from __future__ import annotations

import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum, IntFlag
from typing import Any

import numpy as np

from src.config import get_default_model_config
from src.utils import is_strict_int, parse_enum, parse_metadata

# ---------------------------------------------------------------------------
# Cached defaults derived from configs/model.yaml via src/config.py
# ---------------------------------------------------------------------------


def _default_max_entity_slots() -> int:
    return get_default_model_config().structure.max_entity_slots


def _default_concept_vec_dim() -> int:
    cfg = get_default_model_config()
    return cfg.presets[cfg.active.preset].concept_vec_dim


# ---------------------------------------------------------------------------
# Closed-vocabulary Enums (deterministic ints starting at 0)
# ---------------------------------------------------------------------------


class Domain(IntEnum):
    """Execution / reasoning domain represented by a BinGraph."""

    NL = 0
    CODE = 1


class Lang(IntEnum):
    """Surface language tag for EN-VI bilingual symmetry."""

    UNKNOWN = 0
    EN = 1
    VI = 2
    NEUTRAL = 3


class Intent(IntEnum):
    """Communicative or code-reasoning root intent."""

    ASSERT = 0
    ASK_WH = 1
    ASK_YN = 2
    COMMAND = 3
    TEACH_WORD = 4
    TEACH_FACT = 5
    CORRECT = 6
    TRANSLATE = 7
    CLARIFY = 8
    ABSTAIN = 9
    GREET = 10
    ACK = 11
    CODE_QUERY = 12
    CODE_PATCH = 13
    CODE_EXPLAIN = 14


CODE_INTENTS: frozenset[Intent] = frozenset(
    {
        Intent.CODE_QUERY,
        Intent.CODE_PATCH,
        Intent.CODE_EXPLAIN,
    }
)


class NodeKind(IntEnum):
    """Typed node category shared by NL SemanticFrame and Phase-3 Code Property Graph."""

    PAD = 0
    ENTITY = 1
    EVENT_PRED = 2
    PROPERTY = 3
    LITERAL = 4
    CLAUSE = 5
    QUANTITY = 6
    QUERY_VAR = 7
    CONCEPT_REF = 8
    SYMBOL_CODE = 9
    AST_NODE = 10
    TYPE_CODE = 11
    SCOPE_CODE = 12


class EdgeType(IntEnum):
    """Typed directed edge vocabulary covering NL relations and Phase-3 CPG edges."""

    NO_EDGE = 0

    # NL hierarchy & spatial containment
    IS_A = 1
    PART_OF = 2
    AT_IN = 3
    AT_ON = 4
    AT_NEAR = 5
    AT_UNDER = 6
    AT_BESIDE = 7
    SUB_CLAUSE = 8

    # NL semantic roles
    AGENT = 9
    THEME = 10
    PATIENT = 11
    EXPERIENCER = 12
    LOCATION = 13
    SOURCE = 14
    GOAL = 15
    RECIPIENT = 16
    INSTRUMENT = 17
    BENEFICIARY = 18
    POSSESSOR = 19
    TOPIC = 20

    # NL logic & discourse
    BECAUSE = 21
    IF_THEN = 22
    THEN = 23
    AND = 24
    OR = 25
    BUT = 26
    COMPARE = 27
    EQUALS = 28
    OPPOSITE_OF = 29
    TRANSLATION_OF = 30

    # NL attributes & predication
    HAS_PROP = 31
    QUANTITY = 32
    VALUE = 33
    MODIFIES = 34
    PREDICATE = 35

    # Phase-3 Code Property Graph (AST + CFG + PDG/DFG)
    AST_CHILD = 36
    IN_SCOPE = 37
    SUBTYPE_OF = 38
    IN_MODULE = 39
    ARG = 40
    CALLS = 41
    READS = 42
    WRITES = 43
    RETURNS = 44
    ASSIGNS = 45
    CFG_NEXT = 46
    CFG_TRUE = 47
    CFG_FALSE = 48
    LOOP_BACK = 49
    RAISES = 50
    HAS_TYPE = 51
    DIFF_DEL = 52
    DIFF_ADD = 53
    DATA_DEP = 54
    CTRL_DEP = 55
    NEXT_SIBLING = 56
    ARG_0 = 57
    ARG_1 = 58
    ARG_2 = 59
    ARG_3 = 60

    # NL / World container lock relation (appended at 61 to preserve enum IDs 0..60)
    LOCKED_BY = 61


if max(int(edge) for edge in EdgeType) >= 63:
    raise RuntimeError(
        f"Max EdgeType value {max(int(edge) for edge in EdgeType)} exceeds "
        "63-bit signed int64 E_mask capacity"
    )


CLAUSE_CONNECTOR_EDGES: frozenset[EdgeType] = frozenset(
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

CODE_EDGE_TYPES: frozenset[EdgeType] = frozenset(
    {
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
        EdgeType.NEXT_SIBLING,
        EdgeType.ARG_0,
        EdgeType.ARG_1,
        EdgeType.ARG_2,
        EdgeType.ARG_3,
    }
)


class ModifierFlag(IntFlag):
    """Closed-class bitmask flags for NL morphosyntax and Phase-3 code attributes."""

    NONE = 0

    # NL flags (bits 0..19)
    NEG = 1 << 0
    PAST = 1 << 1
    PRES = 1 << 2
    FUT = 1 << 3
    PROG = 1 << 4
    PERF = 1 << 5
    CAN = 1 << 6
    MUST = 1 << 7
    WANT = 1 << 8
    SHOULD = 1 << 9
    DEF = 1 << 10
    INDEF = 1 << 11
    PLURAL = 1 << 12
    PROXIMAL = 1 << 13
    DISTAL = 1 << 14
    PASSIVE = 1 << 15
    QUESTION = 1 << 16
    IMPERATIVE = 1 << 17
    POLITE = 1 << 18
    PRO_DROP = 1 << 19

    # Phase-3 Code flags (bits 20..26)
    ASYNC = 1 << 20
    STATIC = 1 << 21
    OPTIONAL = 1 << 22
    NULLABLE = 1 << 23
    PURE = 1 << 24
    MUTABLE = 1 << 25
    FAILING = 1 << 26


MODIFIER_FLAG_BITS: tuple[ModifierFlag, ...] = tuple(
    flag for flag in ModifierFlag if flag.value != 0 and (flag.value & (flag.value - 1)) == 0
)
NUM_MODIFIER_BITS: int = len(MODIFIER_FLAG_BITS)
VALID_MODIFIER_MASK: int = (1 << NUM_MODIFIER_BITS) - 1


class PosTag(IntEnum):
    """Surface lexical part-of-speech hint tag."""

    PAD = 0
    NOUN = 1
    PROPN = 2
    VERB = 3
    ADJ = 4
    ADV = 5
    PRON = 6
    DET = 7
    ADP = 8
    AUX = 9
    PART = 10
    CLF = 11
    NUM = 12
    CONJ = 13
    INTJ = 14
    PUNCT = 15
    WH = 16
    OOV = 17


def closed_vocab_sizes() -> dict[str, int]:
    """Return exact closed-class vocabulary sizes derived directly from Python Enums."""
    return {
        "Domain": len(Domain),
        "Lang": len(Lang),
        "Intent": len(Intent),
        "NodeKind": len(NodeKind),
        "EdgeType": len(EdgeType),
        "ModifierFlag": NUM_MODIFIER_BITS,
        "PosTag": len(PosTag),
    }


# ---------------------------------------------------------------------------
# ReCOGS anti-arbitrary-variable-numbering guard
# ---------------------------------------------------------------------------

_ARBITRARY_VAR_RE = re.compile(r"^(?:x|var|v|e)_?\d+$", re.IGNORECASE)


def is_arbitrary_var_name(name: str) -> bool:
    """Return True if *name* looks like a sequential dummy variable (e.g. x_0, var_3, CONCEPT:x_1).

    Follows the ReCOGS (Wu et al., 2023) design rule: forbid arbitrary numbered logical-form
    variables while allowing legitimate concept identifiers like ``CONCEPT:cat``,
    ``FUNC:neg``, or ``CONCEPT:third_sg_m``.
    """
    if not isinstance(name, str):
        return False
    stripped = name.strip()
    if not stripped:
        return False
    if _ARBITRARY_VAR_RE.match(stripped):
        return True
    if ":" in stripped:
        suffix = stripped.rsplit(":", 1)[-1].strip()
        if suffix and _ARBITRARY_VAR_RE.match(suffix):
            return True
    return False


# ---------------------------------------------------------------------------
# Internal parsing / validation helpers
# ---------------------------------------------------------------------------


_is_strict_int = is_strict_int
_parse_enum = parse_enum


def _to_numpy(arr: Any) -> np.ndarray:
    if isinstance(arr, np.ndarray):
        return arr
    if hasattr(arr, "detach") and hasattr(arr, "cpu") and hasattr(arr, "numpy"):
        return arr.detach().cpu().numpy()
    return np.asarray(arr)


# ---------------------------------------------------------------------------
# Core graph dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class GraphNode:
    """Single node occupying a local turn slot ``0 .. M-1`` inside a ``BinGraph``."""

    slot_id: int
    kind: NodeKind
    concept_id: str | None = None
    modifiers: int = 0
    literal_value: str | None = None
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        if isinstance(self.modifiers, IntFlag):
            object.__setattr__(self, "modifiers", int(self.modifiers))


@dataclass(frozen=True)
class GraphEdge:
    """Typed directed edge ``src -> dst`` between active slot IDs in a ``BinGraph``."""

    src: int
    dst: int
    edge_type: EdgeType


@dataclass(frozen=True)
class BinGraph:
    """Unified typed relational graph shared across EN-VI NL and Phase-3 Code."""

    domain: Domain
    intent: Intent
    nodes: tuple[GraphNode, ...]
    edges: tuple[GraphEdge, ...]
    query_slots: tuple[int, ...] = ()
    target_lang: Lang | None = None
    nuance_vec_ref: int | None = None
    source_lang: Lang | None = None
    pragmatic_tags: tuple[str, ...] = ()

    def validate(self, *, max_entity_slots: int | None = None) -> None:
        """Validate structural, slot-bound, and ReCOGS invariants."""
        validate_bin_graph(self, max_entity_slots=max_entity_slots)

    def node_map(self) -> dict[int, GraphNode]:
        """Return mapping from ``slot_id`` to ``GraphNode``."""
        return {node.slot_id: node for node in self.nodes}

    def get_node(self, slot_id: int) -> GraphNode | None:
        """Return the ``GraphNode`` at ``slot_id``, or ``None`` if absent."""
        for node in self.nodes:
            if node.slot_id == slot_id:
                return node
        return None

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a 100% lossless, JSON-serializable dict (no arbitrary var labels)."""
        return {
            "domain": self.domain.name,
            "intent": self.intent.name,
            "target_lang": self.target_lang.name if self.target_lang is not None else None,
            "source_lang": self.source_lang.name if self.source_lang is not None else None,
            "nuance_vec_ref": self.nuance_vec_ref,
            "pragmatic_tags": list(self.pragmatic_tags),
            "query_slots": list(self.query_slots),
            "nodes": [
                {
                    "slot_id": node.slot_id,
                    "kind": node.kind.name,
                    "concept_id": node.concept_id,
                    "modifiers": int(node.modifiers),
                    "literal_value": node.literal_value,
                    "metadata": [[k, v] for k, v in node.metadata],
                }
                for node in self.nodes
            ],
            "edges": [
                {
                    "src": edge.src,
                    "dst": edge.dst,
                    "edge_type": edge.edge_type.name,
                }
                for edge in self.edges
            ],
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        max_entity_slots: int | None = None,
    ) -> BinGraph:
        """Deserialize a ``BinGraph`` from a mapping produced by :meth:`to_dict`."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping for BinGraph, got {type(data).__name__}")

        domain = _parse_enum(Domain, data.get("domain"), "domain")
        intent = _parse_enum(Intent, data.get("intent"), "intent")

        raw_target_lang = data.get("target_lang")
        target_lang = (
            None if raw_target_lang is None else _parse_enum(Lang, raw_target_lang, "target_lang")
        )
        raw_source_lang = data.get("source_lang")
        source_lang = (
            None if raw_source_lang is None else _parse_enum(Lang, raw_source_lang, "source_lang")
        )
        nuance_vec_ref = data.get("nuance_vec_ref")
        pragmatic_tags_raw = data.get("pragmatic_tags", ())
        if isinstance(pragmatic_tags_raw, (str, bytes)) or not isinstance(
            pragmatic_tags_raw, Sequence
        ):
            raise ValueError("'pragmatic_tags' must be a sequence of strings")
        pragmatic_tags = tuple(pragmatic_tags_raw)

        query_slots_raw = data.get("query_slots", ())
        if isinstance(query_slots_raw, (str, bytes)) or not isinstance(query_slots_raw, Sequence):
            raise ValueError("'query_slots' must be a sequence of slot IDs")
        query_slots = tuple(query_slots_raw)

        nodes_raw = data.get("nodes")
        if not isinstance(nodes_raw, Sequence) or isinstance(nodes_raw, (str, bytes)):
            raise ValueError("'nodes' must be a sequence of node mappings")
        nodes: list[GraphNode] = []
        for idx, item in enumerate(nodes_raw):
            if not isinstance(item, Mapping):
                raise ValueError(f"nodes[{idx}] must be a mapping")
            meta = parse_metadata(item.get("metadata", ()), f"nodes[{idx}].metadata")
            if "slot_id" not in item:
                raise ValueError(f"nodes[{idx}] missing required key 'slot_id'")
            nodes.append(
                GraphNode(
                    slot_id=item["slot_id"],
                    kind=_parse_enum(NodeKind, item.get("kind"), f"nodes[{idx}].kind"),
                    concept_id=item.get("concept_id"),
                    modifiers=item.get("modifiers", 0),
                    literal_value=item.get("literal_value"),
                    metadata=meta,
                )
            )

        edges_raw = data.get("edges")
        if not isinstance(edges_raw, Sequence) or isinstance(edges_raw, (str, bytes)):
            raise ValueError("'edges' must be a sequence of edge mappings")
        edges: list[GraphEdge] = []
        for idx, item in enumerate(edges_raw):
            if not isinstance(item, Mapping):
                raise ValueError(f"edges[{idx}] must be a mapping")
            if "src" not in item or "dst" not in item:
                raise ValueError(f"edges[{idx}] missing required key 'src' or 'dst'")
            edges.append(
                GraphEdge(
                    src=item["src"],
                    dst=item["dst"],
                    edge_type=_parse_enum(
                        EdgeType, item.get("edge_type"), f"edges[{idx}].edge_type"
                    ),
                )
            )

        graph = cls(
            domain=domain,
            intent=intent,
            nodes=tuple(nodes),
            edges=tuple(edges),
            query_slots=query_slots,
            target_lang=target_lang,
            nuance_vec_ref=nuance_vec_ref,
            source_lang=source_lang,
            pragmatic_tags=pragmatic_tags,
        )
        validate_bin_graph(graph, max_entity_slots=max_entity_slots)
        return graph

    def to_tensors(
        self,
        *,
        max_entity_slots: int | None = None,
        concept_vec_lookup: Callable[[str], np.ndarray | Sequence[float] | None] | None = None,
        concept_vec_dim: int | None = None,
        as_torch: bool = False,
    ) -> dict[str, Any]:
        """Serialize to fixed-slot NumPy (or PyTorch) tensors per §4.2 Tensor Contract."""
        m = _default_max_entity_slots() if max_entity_slots is None else max_entity_slots
        d_c = _default_concept_vec_dim() if concept_vec_dim is None else concept_vec_dim
        if not _is_strict_int(d_c) or d_c < 1:
            raise ValueError(f"concept_vec_dim must be >= 1, got {d_c!r}")

        validate_bin_graph(self, max_entity_slots=m)

        node_mask = np.zeros((m,), dtype=np.bool_)
        node_kind = np.zeros((m,), dtype=np.int16)
        node_modifiers = np.zeros((m, NUM_MODIFIER_BITS), dtype=np.bool_)
        node_modifier_bits = np.zeros((m,), dtype=np.int64)
        e_type = np.zeros((m, m), dtype=np.int16)
        e_mask = np.zeros((m, m), dtype=np.int64)
        query_mask = np.zeros((m,), dtype=np.bool_)
        concept_vecs = np.zeros((m, d_c), dtype=np.float32)

        for node in self.nodes:
            sid = node.slot_id
            mods = int(node.modifiers)
            node_mask[sid] = True
            node_kind[sid] = int(node.kind)
            node_modifier_bits[sid] = mods
            if mods:
                for bit_idx, flag in enumerate(MODIFIER_FLAG_BITS):
                    if mods & flag.value:
                        node_modifiers[sid, bit_idx] = True
            if node.concept_id is not None and concept_vec_lookup is not None:
                raw_vec = concept_vec_lookup(node.concept_id)
                if raw_vec is not None:
                    vec = np.asarray(raw_vec, dtype=np.float32)
                    if vec.shape != (d_c,):
                        raise ValueError(
                            f"Concept vector for {node.concept_id!r} has shape {vec.shape}, "
                            f"expected ({d_c},)"
                        )
                    if not np.all(np.isfinite(vec)):
                        raise ValueError(
                            f"Concept vector for {node.concept_id!r} contains NaN or Inf"
                        )
                    concept_vecs[sid] = vec

        num_edges = len(self.edges)
        edge_index = np.zeros((2, num_edges), dtype=np.int16)
        edge_attr = np.zeros((num_edges,), dtype=np.int16)
        for idx, edge in enumerate(self.edges):
            edge_index[0, idx] = edge.src
            edge_index[1, idx] = edge.dst
            et = int(edge.edge_type)
            edge_attr[idx] = et
            cur_et = int(e_type[edge.src, edge.dst])
            if cur_et == 0 or et < cur_et:
                e_type[edge.src, edge.dst] = et
            e_mask[edge.src, edge.dst] |= np.int64(1) << np.int64(et)

        for q_slot in self.query_slots:
            query_mask[q_slot] = True

        root_meta = np.array(
            [
                int(self.domain),
                int(self.intent),
                int(self.target_lang) if self.target_lang is not None else -1,
                int(self.source_lang) if self.source_lang is not None else -1,
                int(self.nuance_vec_ref) if self.nuance_vec_ref is not None else -1,
            ],
            dtype=np.int32,
        )

        out: dict[str, Any] = {
            "node_mask": node_mask,
            "node_kind": node_kind,
            "node_modifiers": node_modifiers,
            "node_modifier_bits": node_modifier_bits,
            "E_type": e_type,
            "E_mask": e_mask,
            "edge_index": edge_index,
            "edge_attr": edge_attr,
            "query_mask": query_mask,
            "concept_vecs": concept_vecs,
            "root_meta": root_meta,
        }
        if as_torch:
            import torch

            return {k: torch.from_numpy(v) for k, v in out.items()}
        return out

    @classmethod
    def from_tensors(
        cls,
        tensors: Mapping[str, Any],
        *,
        concept_ids: Mapping[int, str | None] | None = None,
        literal_values: Mapping[int, str | None] | None = None,
        metadata: Mapping[int, tuple[tuple[str, str], ...]] | None = None,
        pragmatic_tags: tuple[str, ...] = (),
    ) -> BinGraph:
        """Reconstruct a ``BinGraph`` from a tensor dict produced by :meth:`to_tensors`."""
        node_mask = _to_numpy(tensors["node_mask"]).astype(np.bool_, copy=False)
        node_kind = _to_numpy(tensors["node_kind"])
        query_mask = _to_numpy(tensors["query_mask"]).astype(np.bool_, copy=False)
        root_meta = _to_numpy(tensors["root_meta"])

        if node_mask.ndim != 1:
            raise ValueError(f"Expected 1D node_mask, got shape {node_mask.shape}")
        m = int(node_mask.shape[0])
        if node_kind.shape != (m,) or query_mask.shape != (m,):
            raise ValueError("node_kind and query_mask shapes must match node_mask")
        if root_meta.shape != (5,):
            raise ValueError(f"Expected root_meta shape (5,), got {root_meta.shape}")

        mod_bits_arr = (
            _to_numpy(tensors["node_modifier_bits"]) if "node_modifier_bits" in tensors else None
        )
        if mod_bits_arr is not None and mod_bits_arr.shape != (m,):
            raise ValueError(
                f"Expected node_modifier_bits shape ({m},), got {mod_bits_arr.shape}"
            )
        mod_flags_arr = (
            _to_numpy(tensors["node_modifiers"]).astype(np.bool_, copy=False)
            if "node_modifiers" in tensors
            else None
        )
        if mod_flags_arr is not None and mod_flags_arr.shape != (m, NUM_MODIFIER_BITS):
            raise ValueError(
                f"Expected node_modifiers shape ({m}, {NUM_MODIFIER_BITS}), "
                f"got {mod_flags_arr.shape}"
            )

        nodes: list[GraphNode] = []
        for sid in range(m):
            if not bool(node_mask[sid]):
                continue
            if mod_bits_arr is not None:
                mods = int(mod_bits_arr[sid])
            elif mod_flags_arr is not None:
                mods = 0
                for bit_idx, flag in enumerate(MODIFIER_FLAG_BITS):
                    if bool(mod_flags_arr[sid, bit_idx]):
                        mods |= flag.value
            else:
                mods = 0
            nodes.append(
                GraphNode(
                    slot_id=sid,
                    kind=NodeKind(int(node_kind[sid])),
                    concept_id=concept_ids.get(sid) if concept_ids is not None else None,
                    modifiers=mods,
                    literal_value=literal_values.get(sid) if literal_values is not None else None,
                    metadata=metadata.get(sid, ()) if metadata is not None else (),
                )
            )

        edges: list[GraphEdge] = []
        if "edge_index" in tensors and "edge_attr" in tensors:
            edge_index = _to_numpy(tensors["edge_index"])
            edge_attr = _to_numpy(tensors["edge_attr"])
            if edge_index.ndim != 2 or edge_index.shape[0] != 2:
                raise ValueError(f"Expected edge_index shape (2, E), got {edge_index.shape}")
            if edge_attr.shape != (edge_index.shape[1],):
                raise ValueError("edge_attr length must match edge_index.shape[1]")
            for idx in range(int(edge_attr.shape[0])):
                edges.append(
                    GraphEdge(
                        src=int(edge_index[0, idx]),
                        dst=int(edge_index[1, idx]),
                        edge_type=EdgeType(int(edge_attr[idx])),
                    )
                )
        elif "E_mask" in tensors:
            e_mask = _to_numpy(tensors["E_mask"])
            if e_mask.shape != (m, m):
                raise ValueError(f"Expected E_mask shape ({m}, {m}), got {e_mask.shape}")
            srcs, dsts = np.nonzero(e_mask)
            for s, d in zip(srcs.tolist(), dsts.tolist(), strict=True):
                bits = int(e_mask[s, d])
                if bits < 0:
                    raise ValueError(f"Invalid negative E_mask[{s}, {d}]={bits}")
                if bits & 1:
                    raise ValueError(f"E_mask[{s}, {d}] sets reserved bit 0 (EdgeType.NO_EDGE)")
                while bits:
                    lsb = bits & -bits
                    et_val = lsb.bit_length() - 1
                    edges.append(GraphEdge(src=s, dst=d, edge_type=EdgeType(et_val)))
                    bits ^= lsb
        elif "E_type" in tensors:
            e_type = _to_numpy(tensors["E_type"])
            if e_type.shape != (m, m):
                raise ValueError(f"Expected E_type shape ({m}, {m}), got {e_type.shape}")
            srcs, dsts = np.nonzero(e_type)
            for s, d in zip(srcs.tolist(), dsts.tolist(), strict=True):
                edges.append(GraphEdge(src=s, dst=d, edge_type=EdgeType(int(e_type[s, d]))))
        else:
            raise ValueError(
                "Missing edge representation: expected edge_index+edge_attr, E_mask, or E_type"
            )

        query_slots = tuple(sid for sid in range(m) if bool(query_mask[sid]))
        raw_tlang = int(root_meta[2])
        raw_slang = int(root_meta[3])
        raw_nuance = int(root_meta[4])
        if raw_tlang < -1:
            raise ValueError(f"Invalid target_lang sentinel in root_meta: {raw_tlang}")
        if raw_slang < -1:
            raise ValueError(f"Invalid source_lang sentinel in root_meta: {raw_slang}")
        if raw_nuance < -1:
            raise ValueError(f"Invalid nuance_vec_ref sentinel in root_meta: {raw_nuance}")

        graph = cls(
            domain=Domain(int(root_meta[0])),
            intent=Intent(int(root_meta[1])),
            nodes=tuple(nodes),
            edges=tuple(edges),
            query_slots=query_slots,
            target_lang=None if raw_tlang == -1 else Lang(raw_tlang),
            source_lang=None if raw_slang == -1 else Lang(raw_slang),
            nuance_vec_ref=None if raw_nuance == -1 else raw_nuance,
            pragmatic_tags=pragmatic_tags,
        )
        validate_bin_graph(graph, max_entity_slots=m)
        return graph


# ---------------------------------------------------------------------------
# Validation
# ---------------------------------------------------------------------------


def validate_bin_graph(graph: BinGraph, *, max_entity_slots: int | None = None) -> None:
    """Validate *graph* strictly; raises ``ValueError`` on any violated invariant."""
    if not isinstance(graph, BinGraph):
        raise ValueError(f"Expected BinGraph instance, got {type(graph).__name__}")

    m = _default_max_entity_slots() if max_entity_slots is None else max_entity_slots
    if not _is_strict_int(m) or m < 1:
        raise ValueError(f"max_entity_slots must be an integer >= 1, got {m!r}")

    if not isinstance(graph.domain, Domain):
        raise ValueError(f"Invalid domain: {graph.domain!r}")
    if not isinstance(graph.intent, Intent):
        raise ValueError(f"Invalid intent: {graph.intent!r}")
    if graph.target_lang is not None and not isinstance(graph.target_lang, Lang):
        raise ValueError(f"Invalid target_lang: {graph.target_lang!r}")
    if graph.source_lang is not None and not isinstance(graph.source_lang, Lang):
        raise ValueError(f"Invalid source_lang: {graph.source_lang!r}")
    if graph.nuance_vec_ref is not None and (
        not _is_strict_int(graph.nuance_vec_ref) or graph.nuance_vec_ref < 0
    ):
        raise ValueError(f"nuance_vec_ref must be None or int >= 0, got {graph.nuance_vec_ref!r}")
    for tag in graph.pragmatic_tags:
        if not isinstance(tag, str) or not tag.strip():
            raise ValueError(f"pragmatic_tags entries must be non-empty strings, got {tag!r}")

    if len(graph.nodes) > m:
        raise ValueError(f"Node count {len(graph.nodes)} exceeds max_entity_slots={m}")

    seen_slots: set[int] = set()
    for node in graph.nodes:
        if not isinstance(node, GraphNode):
            raise ValueError(f"Expected GraphNode, got {type(node).__name__}")
        if not _is_strict_int(node.slot_id):
            raise ValueError(f"Node slot_id must be an int, got {node.slot_id!r}")
        if not (0 <= node.slot_id < m):
            raise ValueError(f"Node slot_id {node.slot_id} out of range [0, {m})")
        if node.slot_id in seen_slots:
            raise ValueError(f"Duplicate node slot_id: {node.slot_id}")
        seen_slots.add(node.slot_id)

        if not isinstance(node.kind, NodeKind):
            raise ValueError(f"Slot {node.slot_id}: invalid NodeKind {node.kind!r}")
        if node.kind == NodeKind.PAD:
            raise ValueError(f"Slot {node.slot_id}: active node cannot use NodeKind.PAD")
        if not _is_strict_int(node.modifiers) or node.modifiers < 0:
            raise ValueError(f"Slot {node.slot_id}: modifiers must be int >= 0, got {node.modifiers!r}")
        if (node.modifiers & ~VALID_MODIFIER_MASK) != 0:
            raise ValueError(
                f"Slot {node.slot_id}: modifiers {node.modifiers:#x} contains bits outside "
                f"ModifierFlag mask {VALID_MODIFIER_MASK:#x}"
            )
        if node.concept_id is not None:
            if not isinstance(node.concept_id, str) or not node.concept_id.strip():
                raise ValueError(f"Slot {node.slot_id}: concept_id must be non-empty when set")
            if is_arbitrary_var_name(node.concept_id):
                raise ValueError(
                    f"Slot {node.slot_id}: concept_id {node.concept_id!r} violates ReCOGS "
                    "anti-arbitrary-variable-numbering guard"
                )
        if node.literal_value is not None and not isinstance(node.literal_value, str):
            raise ValueError(
                f"Slot {node.slot_id}: literal_value must be str or None, "
                f"got {type(node.literal_value).__name__}"
            )
        for pair in node.metadata:
            if (
                not isinstance(pair, tuple)
                or len(pair) != 2
                or not isinstance(pair[0], str)
                or not isinstance(pair[1], str)
            ):
                raise ValueError(
                    f"Slot {node.slot_id}: metadata entries must be (str, str) tuples, got {pair!r}"
                )

    seen_edges: set[tuple[int, int, EdgeType]] = set()
    for edge in graph.edges:
        if not isinstance(edge, GraphEdge):
            raise ValueError(f"Expected GraphEdge, got {type(edge).__name__}")
        if not _is_strict_int(edge.src) or edge.src not in seen_slots:
            raise ValueError(f"Edge src slot {edge.src!r} does not exist in graph nodes")
        if not _is_strict_int(edge.dst) or edge.dst not in seen_slots:
            raise ValueError(f"Edge dst slot {edge.dst!r} does not exist in graph nodes")
        if not isinstance(edge.edge_type, EdgeType):
            raise ValueError(f"Invalid edge_type: {edge.edge_type!r}")
        if edge.edge_type == EdgeType.NO_EDGE:
            raise ValueError(f"Edge ({edge.src} -> {edge.dst}) cannot use EdgeType.NO_EDGE")
        triple = (edge.src, edge.dst, edge.edge_type)
        if triple in seen_edges:
            raise ValueError(f"Duplicate edge triple: ({edge.src}, {edge.dst}, {edge.edge_type.name})")
        seen_edges.add(triple)

    seen_queries: set[int] = set()
    for q_slot in graph.query_slots:
        if not _is_strict_int(q_slot) or q_slot not in seen_slots:
            raise ValueError(f"query_slot {q_slot!r} does not exist in graph nodes")
        if q_slot in seen_queries:
            raise ValueError(f"Duplicate query_slot: {q_slot}")
        seen_queries.add(q_slot)


# ---------------------------------------------------------------------------
# Slot permutation & exact graph isomorphism
# ---------------------------------------------------------------------------


def permute_slots(
    graph: BinGraph,
    mapping: Mapping[int, int],
    *,
    max_entity_slots: int | None = None,
) -> BinGraph:
    """Return a new ``BinGraph`` with all active ``slot_id``s remapped by *mapping*."""
    m = _default_max_entity_slots() if max_entity_slots is None else max_entity_slots
    validate_bin_graph(graph, max_entity_slots=m)

    new_slots: set[int] = set()
    for node in graph.nodes:
        if node.slot_id not in mapping:
            raise ValueError(f"Slot permutation mapping missing active slot_id {node.slot_id}")
        dst = mapping[node.slot_id]
        if not _is_strict_int(dst) or not (0 <= dst < m):
            raise ValueError(
                f"Mapped slot_id {dst!r} for slot {node.slot_id} out of range [0, {m})"
            )
        if dst in new_slots:
            raise ValueError(f"Slot permutation mapping is not injective: duplicate target {dst}")
        new_slots.add(dst)

    remapped_nodes = tuple(
        GraphNode(
            slot_id=mapping[node.slot_id],
            kind=node.kind,
            concept_id=node.concept_id,
            modifiers=node.modifiers,
            literal_value=node.literal_value,
            metadata=node.metadata,
        )
        for node in graph.nodes
    )
    remapped_edges = tuple(
        GraphEdge(
            src=mapping[edge.src],
            dst=mapping[edge.dst],
            edge_type=edge.edge_type,
        )
        for edge in graph.edges
    )
    remapped_queries = tuple(mapping[q] for q in graph.query_slots)

    out = BinGraph(
        domain=graph.domain,
        intent=graph.intent,
        nodes=remapped_nodes,
        edges=remapped_edges,
        query_slots=remapped_queries,
        target_lang=graph.target_lang,
        nuance_vec_ref=graph.nuance_vec_ref,
        source_lang=graph.source_lang,
        pragmatic_tags=graph.pragmatic_tags,
    )
    validate_bin_graph(out, max_entity_slots=m)
    return out


_EdgeMultiset = tuple[tuple[int, int], ...]


def _build_adj(
    graph: BinGraph,
) -> tuple[
    dict[int, dict[int, _EdgeMultiset]],
    dict[int, dict[int, _EdgeMultiset]],
    dict[int, _EdgeMultiset],
    dict[int, _EdgeMultiset],
]:
    node_slots: set[int] = set()
    for node in graph.nodes:
        if node.slot_id in node_slots:
            raise ValueError(f"Duplicate node slot_id in BinGraph: {node.slot_id}")
        node_slots.add(node.slot_id)

    out_raw: dict[int, dict[int, Counter[int]]] = {sid: defaultdict(Counter) for sid in node_slots}
    in_raw: dict[int, dict[int, Counter[int]]] = {sid: defaultdict(Counter) for sid in node_slots}
    out_deg: dict[int, Counter[int]] = {sid: Counter() for sid in node_slots}
    in_deg: dict[int, Counter[int]] = {sid: Counter() for sid in node_slots}

    for edge in graph.edges:
        if edge.src not in node_slots:
            raise ValueError(f"Dangling edge src slot {edge.src!r} does not exist in graph nodes")
        if edge.dst not in node_slots:
            raise ValueError(f"Dangling edge dst slot {edge.dst!r} does not exist in graph nodes")
        et = int(edge.edge_type)
        out_raw[edge.src][edge.dst][et] += 1
        in_raw[edge.dst][edge.src][et] += 1
        out_deg[edge.src][et] += 1
        in_deg[edge.dst][et] += 1

    adj_out = {
        u: {v: tuple(sorted(cnt.items())) for v, cnt in nbrs.items()}
        for u, nbrs in out_raw.items()
    }
    adj_in = {
        u: {v: tuple(sorted(cnt.items())) for v, cnt in nbrs.items()}
        for u, nbrs in in_raw.items()
    }
    out_counts = {u: tuple(sorted(cnt.items())) for u, cnt in out_deg.items()}
    in_counts = {u: tuple(sorted(cnt.items())) for u, cnt in in_deg.items()}
    return adj_out, adj_in, out_counts, in_counts


def _weakly_connected_components(
    nodes: Sequence[int],
    adj_out: dict[int, dict[int, _EdgeMultiset]],
    adj_in: dict[int, dict[int, _EdgeMultiset]],
) -> list[list[int]]:
    node_set = set(nodes)
    visited: set[int] = set()
    comps: list[list[int]] = []
    for start in nodes:
        if start in visited:
            continue
        comp: list[int] = []
        stack = [start]
        visited.add(start)
        while stack:
            cur = stack.pop()
            comp.append(cur)
            for nb in adj_out[cur]:
                if nb in node_set and nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
            for nb in adj_in[cur]:
                if nb in node_set and nb not in visited:
                    visited.add(nb)
                    stack.append(nb)
        comps.append(comp)
    return comps


def _refine_pair_colors(
    nodes1: Sequence[int],
    nodes2: Sequence[int],
    c1: dict[int, int],
    c2: dict[int, int],
    adj1_out: dict[int, dict[int, _EdgeMultiset]],
    adj1_in: dict[int, dict[int, _EdgeMultiset]],
    adj2_out: dict[int, dict[int, _EdgeMultiset]],
    adj2_in: dict[int, dict[int, _EdgeMultiset]],
) -> tuple[dict[int, int], dict[int, int]] | None:
    """Run synchronized 1-WL color refinement on two induced subgraphs until stable."""
    n = len(nodes1)
    if n == 0:
        return {}, {}
    set1 = set(nodes1)
    set2 = set(nodes2)
    cur1 = {u: c1[u] for u in nodes1}
    cur2 = {v: c2[v] for v in nodes2}
    prev_num_colors = len(set(cur1.values()))
    if Counter(cur1.values()) != Counter(cur2.values()):
        return None

    for _ in range(n):
        palette: dict[Any, int] = {}
        next1: dict[int, int] = {}
        for u in nodes1:
            out_sig = tuple(sorted((cur1[nb], et) for nb, et in adj1_out[u].items() if nb in set1))
            in_sig = tuple(sorted((cur1[nb], et) for nb, et in adj1_in[u].items() if nb in set1))
            key = (cur1[u], out_sig, in_sig)
            col = palette.get(key)
            if col is None:
                col = len(palette)
                palette[key] = col
            next1[u] = col

        next2: dict[int, int] = {}
        for v in nodes2:
            out_sig = tuple(sorted((cur2[nb], et) for nb, et in adj2_out[v].items() if nb in set2))
            in_sig = tuple(sorted((cur2[nb], et) for nb, et in adj2_in[v].items() if nb in set2))
            key = (cur2[v], out_sig, in_sig)
            col = palette.get(key)
            if col is None:
                return None
            next2[v] = col

        if Counter(next1.values()) != Counter(next2.values()):
            return None
        cur1, cur2 = next1, next2
        num_colors = len(palette)
        if num_colors == prev_num_colors or num_colors == n:
            break
        prev_num_colors = num_colors

    return cur1, cur2


def _are_structural_twins(
    v1: int,
    v2: int,
    node_set: set[int],
    adj_out: dict[int, dict[int, _EdgeMultiset]],
    adj_in: dict[int, dict[int, _EdgeMultiset]],
) -> bool:
    """Return True iff transposition ``(v1 v2)`` is an automorphism of the induced subgraph."""
    out1 = adj_out[v1]
    out2 = adj_out[v2]
    in1 = adj_in[v1]
    in2 = adj_in[v2]
    if out1.get(v1, ()) != out2.get(v2, ()):
        return False
    if out1.get(v2, ()) != out2.get(v1, ()):
        return False
    for w in out1.keys() | out2.keys():
        if w == v1 or w == v2 or w not in node_set:
            continue
        if out1.get(w, ()) != out2.get(w, ()):
            return False
    for w in in1.keys() | in2.keys():
        if w == v1 or w == v2 or w not in node_set:
            continue
        if in1.get(w, ()) != in2.get(w, ()):
            return False
    return True


def _component_signature(
    comp: Sequence[int],
    colors: dict[int, int],
    adj_out: dict[int, dict[int, _EdgeMultiset]],
) -> tuple[Any, ...]:
    comp_set = set(comp)
    node_hist = tuple(sorted(Counter(colors[u] for u in comp).items()))
    edge_hist_cnt: Counter[tuple[int, int, _EdgeMultiset]] = Counter()
    edge_total = 0
    for u in comp:
        cu = colors[u]
        for v, et in adj_out[u].items():
            if v in comp_set:
                edge_hist_cnt[(cu, colors[v], et)] += 1
                edge_total += sum(cnt for _, cnt in et)
    return (len(comp), edge_total, node_hist, tuple(sorted(edge_hist_cnt.items())))


def _ego_refine_pair(
    nodes1: Sequence[int],
    nodes2: Sequence[int],
    rc1: dict[int, int],
    rc2: dict[int, int],
    adj1_out: dict[int, dict[int, _EdgeMultiset]],
    adj1_in: dict[int, dict[int, _EdgeMultiset]],
    adj2_out: dict[int, dict[int, _EdgeMultiset]],
    adj2_in: dict[int, dict[int, _EdgeMultiset]],
) -> tuple[dict[int, int], dict[int, int], bool] | None:
    """Exact isomorphism-invariant 1-hop ego-graph WCC refinement for 1-WL-regular stalling.

    Returns ``(new_c1, new_c2, did_split)`` or ``None`` if vertex ego invariants prove
    the two colored induced subgraphs are non-isomorphic (e.g. Rook(4,4) vs Shrikhande).
    """
    set1 = set(nodes1)
    set2 = set(nodes2)

    def _nbr_wcc_sig(
        nbrs: list[int],
        colors: dict[int, int],
        a_out: dict[int, dict[int, _EdgeMultiset]],
        a_in: dict[int, dict[int, _EdgeMultiset]],
    ) -> tuple[Any, ...]:
        if len(nbrs) <= 1:
            return (len(nbrs),)
        comps = _weakly_connected_components(nbrs, a_out, a_in)
        comp_sigs = sorted(_component_signature(c, colors, a_out) for c in comps)
        return (len(nbrs), tuple(comp_sigs))

    def _ego_key(
        u: int,
        vset: set[int],
        colors: dict[int, int],
        a_out: dict[int, dict[int, _EdgeMultiset]],
        a_in: dict[int, dict[int, _EdgeMultiset]],
    ) -> tuple[Any, ...]:
        out_nbrs = [w for w in a_out[u] if w != u and w in vset]
        in_nbrs = [w for w in a_in[u] if w != u and w in vset]
        return (
            colors[u],
            _nbr_wcc_sig(out_nbrs, colors, a_out, a_in),
            _nbr_wcc_sig(in_nbrs, colors, a_out, a_in),
        )

    old_count = len(set(rc1.values()))
    palette: dict[Any, int] = {}
    new1: dict[int, int] = {}
    for u in nodes1:
        k = _ego_key(u, set1, rc1, adj1_out, adj1_in)
        col = palette.get(k)
        if col is None:
            col = len(palette)
            palette[k] = col
        new1[u] = col

    new2: dict[int, int] = {}
    for v in nodes2:
        k = _ego_key(v, set2, rc2, adj2_out, adj2_in)
        col = palette.get(k)
        if col is None:
            return None
        new2[v] = col

    if Counter(new1.values()) != Counter(new2.values()):
        return None
    return new1, new2, len(palette) > old_count


def _try_complement_dense_pair(
    nodes1: Sequence[int],
    nodes2: Sequence[int],
    adj1_out: dict[int, dict[int, _EdgeMultiset]],
    adj2_out: dict[int, dict[int, _EdgeMultiset]],
) -> (
    tuple[
        dict[int, dict[int, _EdgeMultiset]],
        dict[int, dict[int, _EdgeMultiset]],
        dict[int, dict[int, _EdgeMultiset]],
        dict[int, dict[int, _EdgeMultiset]],
    ]
    | bool
    | None
):
    """If one off-diagonal edge multiset exceeds 50% of ordered pairs, swap it with ``()``.

    This bijection on off-diagonal edge labels preserves exact isomorphism while strictly
    reducing edge count and disconnecting dense graph joins (e.g. ``K_32``, ``join(R, S)``).
    Returns ``False`` on immediate count mismatch, ``None`` if not dense, or complemented
    ``(c1_out, c1_in, c2_out, c2_in)``.
    """
    n = len(nodes1)
    total_pairs = n * (n - 1)
    if n < 4 or total_pairs == 0:
        return None

    set1 = set(nodes1)
    label_counts1: Counter[_EdgeMultiset] = Counter()
    for u in nodes1:
        for v, et in adj1_out[u].items():
            if v != u and v in set1:
                label_counts1[et] += 1
    if not label_counts1:
        return None
    dom_et, dom_cnt1 = label_counts1.most_common(1)[0]
    if dom_cnt1 * 2 <= total_pairs:
        return None

    set2 = set(nodes2)
    dom_cnt2 = 0
    for u in nodes2:
        for v, et in adj2_out[u].items():
            if v != u and v in set2 and et == dom_et:
                dom_cnt2 += 1
    if dom_cnt2 != dom_cnt1:
        return False

    def _build_comp(
        nodes: Sequence[int],
        a_out: dict[int, dict[int, _EdgeMultiset]],
    ) -> tuple[dict[int, dict[int, _EdgeMultiset]], dict[int, dict[int, _EdgeMultiset]]]:
        c_out: dict[int, dict[int, _EdgeMultiset]] = {u: {} for u in nodes}
        c_in: dict[int, dict[int, _EdgeMultiset]] = {u: {} for u in nodes}
        for u in nodes:
            src_map = a_out[u]
            loop = src_map.get(u)
            if loop:
                c_out[u][u] = loop
                c_in[u][u] = loop
            for v in nodes:
                if v == u:
                    continue
                et = src_map.get(v)
                if et is None:
                    c_out[u][v] = dom_et
                    c_in[v][u] = dom_et
                elif et != dom_et:
                    c_out[u][v] = et
                    c_in[v][u] = et
        return c_out, c_in

    c1_out, c1_in = _build_comp(nodes1, adj1_out)
    c2_out, c2_in = _build_comp(nodes2, adj2_out)
    return c1_out, c1_in, c2_out, c2_in


def _subgraphs_isomorphic(
    nodes1: Sequence[int],
    nodes2: Sequence[int],
    c1: dict[int, int],
    c2: dict[int, int],
    adj1_out: dict[int, dict[int, _EdgeMultiset]],
    adj1_in: dict[int, dict[int, _EdgeMultiset]],
    adj2_out: dict[int, dict[int, _EdgeMultiset]],
    adj2_in: dict[int, dict[int, _EdgeMultiset]],
) -> bool:
    """Exact colored induced-subgraph isomorphism via 1-WL + WCC splitting + twin pruning."""
    if len(nodes1) != len(nodes2):
        return False
    if not nodes1:
        return True

    refined = _refine_pair_colors(nodes1, nodes2, c1, c2, adj1_out, adj1_in, adj2_out, adj2_in)
    if refined is None:
        return False
    rc1, rc2 = refined

    buckets1: dict[int, list[int]] = defaultdict(list)
    buckets2: dict[int, list[int]] = defaultdict(list)
    for u in nodes1:
        buckets1[rc1[u]].append(u)
    for v in nodes2:
        buckets2[rc2[v]].append(v)

    # Verify induced edges among all singleton-color vertices and strip them off.
    # Because (rc1, rc2) is a 1-WL fixed point, edges between remaining non-singleton
    # vertices and fixed singletons are already uniquely encoded in rc1 / rc2.
    fixed_map: dict[int, int] = {}
    rem1: list[int] = []
    rem2: list[int] = []
    for col, us in buckets1.items():
        vs = buckets2[col]
        if len(us) == 1:
            u, v = us[0], vs[0]
            if adj1_out[u].get(u, ()) != adj2_out[v].get(v, ()):
                return False
            fixed_map[u] = v
        else:
            rem1.extend(us)
            rem2.extend(vs)

    if fixed_map:
        for u, v in fixed_map.items():
            v_out = adj2_out[v]
            for u2, et in adj1_out[u].items():
                v2 = fixed_map.get(u2)
                if v2 is not None and v_out.get(v2, ()) != et:
                    return False
        fixed_rev = {v: u for u, v in fixed_map.items()}
        for v, u in fixed_rev.items():
            u_out = adj1_out[u]
            for v2, et in adj2_out[v].items():
                u2 = fixed_rev.get(v2)
                if u2 is not None and u_out.get(u2, ()) != et:
                    return False

    if not rem1:
        return True

    # Decompose remaining unmapped subgraph into weakly connected components.
    comps1 = _weakly_connected_components(rem1, adj1_out, adj1_in)
    comps2 = _weakly_connected_components(rem2, adj2_out, adj2_in)
    if len(comps1) != len(comps2):
        return False

    if len(comps1) > 1:
        sig_buckets1: dict[tuple[Any, ...], list[list[int]]] = defaultdict(list)
        sig_buckets2: dict[tuple[Any, ...], list[list[int]]] = defaultdict(list)
        for comp in comps1:
            sig_buckets1[_component_signature(comp, rc1, adj1_out)].append(comp)
        for comp in comps2:
            sig_buckets2[_component_signature(comp, rc2, adj2_out)].append(comp)
        if sig_buckets1.keys() != sig_buckets2.keys():
            return False
        for sig, list1 in sig_buckets1.items():
            list2 = sig_buckets2[sig]
            if len(list1) != len(list2):
                return False
            if len(list1) == 1:
                if not _subgraphs_isomorphic(
                    list1[0], list2[0], rc1, rc2, adj1_out, adj1_in, adj2_out, adj2_in
                ):
                    return False
            else:
                # Partition g1's components into isomorphism classes to avoid k! matching.
                reps: list[list[int]] = []
                counts: list[int] = []
                for c_item in list1:
                    matched_idx = -1
                    for r_idx, rep in enumerate(reps):
                        if _subgraphs_isomorphic(
                            c_item, rep, rc1, rc1, adj1_out, adj1_in, adj1_out, adj1_in
                        ):
                            matched_idx = r_idx
                            break
                    if matched_idx >= 0:
                        counts[matched_idx] += 1
                    else:
                        reps.append(c_item)
                        counts.append(1)

                for c_item2 in list2:
                    matched_idx = -1
                    for r_idx, rep in enumerate(reps):
                        if counts[r_idx] > 0 and _subgraphs_isomorphic(
                            rep, c_item2, rc1, rc2, adj1_out, adj1_in, adj2_out, adj2_in
                        ):
                            matched_idx = r_idx
                            break
                    if matched_idx < 0:
                        return False
                    counts[matched_idx] -= 1
        return True

    # Single connected remaining component:
    # (a) Complement-switch dense components (strictly decreases off-diagonal edge count
    #     and exposes disconnected components in graph joins like K_32 / join(Rook, Shrikhande)).
    comp_res = _try_complement_dense_pair(rem1, rem2, adj1_out, adj2_out)
    if comp_res is False:
        return False
    if comp_res is not None:
        c1_out, c1_in, c2_out, c2_in = comp_res
        return _subgraphs_isomorphic(rem1, rem2, rc1, rc2, c1_out, c1_in, c2_out, c2_in)

    # (b) Exact 1-hop ego-graph WCC refinement breaks strongly regular 1-WL ties immediately.
    if len(rem1) >= 6:
        ego = _ego_refine_pair(rem1, rem2, rc1, rc2, adj1_out, adj1_in, adj2_out, adj2_in)
        if ego is None:
            return False
        ec1, ec2, did_split = ego
        if did_split:
            return _subgraphs_isomorphic(
                rem1, rem2, ec1, ec2, adj1_out, adj1_in, adj2_out, adj2_in
            )

    # (c) Individualize one vertex from smallest non-singleton color class (MRV, tie-broken
    #     by highest induced degree) with exact twin/orbit pruning.
    rem1_set = set(rem1)
    rem2_set = set(rem2)
    rem_buckets1: dict[int, list[int]] = defaultdict(list)
    rem_buckets2: dict[int, list[int]] = defaultdict(list)
    for u in rem1:
        rem_buckets1[rc1[u]].append(u)
    for v in rem2:
        rem_buckets2[rc2[v]].append(v)

    target_col = min(
        rem_buckets1.keys(),
        key=lambda col: (
            len(rem_buckets1[col]),
            -(
                sum(1 for nb in adj1_out[rem_buckets1[col][0]] if nb in rem1_set)
                + sum(1 for nb in adj1_in[rem_buckets1[col][0]] if nb in rem1_set)
            ),
        ),
    )
    u_pick = rem_buckets1[target_col][0]
    candidates = rem_buckets2[target_col]
    fresh_color = max(rc1.values()) + 1

    # Collapse exact structural twins (both false twins and true clique twins) in candidates.
    unique_cands: list[int] = []
    for v in candidates:
        if any(_are_structural_twins(v, prev, rem2_set, adj2_out, adj2_in) for prev in unique_cands):
            continue
        unique_cands.append(v)

    branch_c1 = {u: rc1[u] for u in rem1}
    branch_c1[u_pick] = fresh_color
    for v_pick in unique_cands:
        branch_c2 = {v: rc2[v] for v in rem2}
        branch_c2[v_pick] = fresh_color
        if _subgraphs_isomorphic(
            rem1, rem2, branch_c1, branch_c2, adj1_out, adj1_in, adj2_out, adj2_in
        ):
            return True
    return False


def graphs_isomorphic(
    g1: BinGraph,
    g2: BinGraph,
    *,
    check_lang: bool = False,
    check_pragmatics: bool = False,
) -> bool:
    """Exact directed typed graph isomorphism invariant to slot IDs and node/edge ordering.

    Uses weakly connected component decomposition (including recursive splitting after fixing
    singleton classes), synchronized incremental 1-WL color refinement, MRV individualization,
    and exact structural-twin orbit pruning. Handles empty graphs, self-loops, multi-edges,
    and large symmetric/regular graphs within ``M <= 32`` in milliseconds.
    """
    if g1.domain != g2.domain or g1.intent != g2.intent:
        return False
    if (
        len(g1.nodes) != len(g2.nodes)
        or len(g1.edges) != len(g2.edges)
        or len(g1.query_slots) != len(g2.query_slots)
    ):
        return False
    if check_lang and (g1.target_lang != g2.target_lang or g1.source_lang != g2.source_lang):
        return False
    if check_pragmatics and (
        g1.nuance_vec_ref != g2.nuance_vec_ref
        or Counter(g1.pragmatic_tags) != Counter(g2.pragmatic_tags)
    ):
        return False
    if not g1.nodes:
        return True

    adj1_out, adj1_in, out1_cnt, in1_cnt = _build_adj(g1)
    adj2_out, adj2_in, out2_cnt, in2_cnt = _build_adj(g2)
    q1 = set(g1.query_slots)
    q2 = set(g2.query_slots)

    def _base_sig(
        node: GraphNode,
        qset: set[int],
        adj_out: dict[int, dict[int, _EdgeMultiset]],
        in_cnt: dict[int, _EdgeMultiset],
        out_cnt: dict[int, _EdgeMultiset],
    ) -> tuple[Any, ...]:
        sid = node.slot_id
        return (
            int(node.kind),
            node.concept_id,
            int(node.modifiers),
            node.literal_value,
            tuple(sorted(node.metadata)),
            sid in qset,
            adj_out[sid].get(sid, ()),
            in_cnt[sid],
            out_cnt[sid],
        )

    palette: dict[Any, int] = {}
    c1: dict[int, int] = {}
    for node in g1.nodes:
        sig = _base_sig(node, q1, adj1_out, in1_cnt, out1_cnt)
        col = palette.get(sig)
        if col is None:
            col = len(palette)
            palette[sig] = col
        c1[node.slot_id] = col

    c2: dict[int, int] = {}
    for node in g2.nodes:
        sig = _base_sig(node, q2, adj2_out, in2_cnt, out2_cnt)
        col = palette.get(sig)
        if col is None:
            return False
        c2[node.slot_id] = col

    if Counter(c1.values()) != Counter(c2.values()):
        return False

    nodes1 = [node.slot_id for node in g1.nodes]
    nodes2 = [node.slot_id for node in g2.nodes]
    return _subgraphs_isomorphic(nodes1, nodes2, c1, c2, adj1_out, adj1_in, adj2_out, adj2_in)


__all__ = [
    "BinGraph",
    "CLAUSE_CONNECTOR_EDGES",
    "CODE_EDGE_TYPES",
    "CODE_INTENTS",
    "Domain",
    "EdgeType",
    "GraphEdge",
    "GraphNode",
    "Intent",
    "Lang",
    "MODIFIER_FLAG_BITS",
    "ModifierFlag",
    "NUM_MODIFIER_BITS",
    "NodeKind",
    "PosTag",
    "VALID_MODIFIER_MASK",
    "closed_vocab_sizes",
    "graphs_isomorphic",
    "is_arbitrary_var_name",
    "permute_slots",
    "validate_bin_graph",
]
