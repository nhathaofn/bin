"""Immutable Mini-World dataclasses and deterministic embedding helpers."""

from __future__ import annotations

import hashlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Any

import numpy as np

from src.config import ModelConfig, get_default_model_config
from src.env.interface import ActionRejection
from src.env.world.ontology import (
    SPATIAL_REL_NAMES,
    EntityKind,
    SpatialRel,
    _validate_identifier,
)
from src.memory.store import MemoryStore, pack_embed
from src.representation.frames import SemanticFrame
from src.representation.graph import BinGraph
from src.utils import freeze_value, is_strict_int, unfreeze_value

if TYPE_CHECKING:
    from src.env.world import MiniWorld

__all__ = [
    "HopChain",
    "HopStep",
    "MultiHopScenario",
    "TickRecord",
    "WorldEntity",
    "WorldEvent",
    "WorldFact",
    "compute_entity_embed",
    "compute_fact_embed",
    "compute_query_embed",
]


def _deterministic_seed_u64(key: str) -> int:
    digest = hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest()
    return int.from_bytes(digest, "little", signed=False)


def _unit_vector_for_key(key: str, dim: int) -> np.ndarray:
    """Return a cross-process deterministic L2-normalized float32 vector for *key*."""
    if not is_strict_int(dim) or dim <= 0:
        raise ValueError(f"Embedding dim must be an int > 0, got {dim!r}")
    gen = np.random.Generator(np.random.PCG64(_deterministic_seed_u64(key)))
    vec = gen.standard_normal(dim, dtype=np.float32)
    norm = float(np.linalg.norm(vec))
    if norm <= 0.0:
        vec[0] = 1.0
        return vec
    return (vec / norm).astype(np.float32, copy=False)


def _default_embed_dim(model_config: ModelConfig | None = None) -> int:
    cfg = get_default_model_config() if model_config is None else model_config
    return int(cfg.presets[cfg.active.preset].concept_vec_dim)


def compute_entity_embed(
    entity_id: str,
    *,
    concept_id: str | None = None,
    dim: int | None = None,
    model_config: ModelConfig | None = None,
) -> np.ndarray:
    """Compute a deterministic unit-norm embedding for an entity or concept."""
    d = _default_embed_dim(model_config) if dim is None else int(dim)
    base = _unit_vector_for_key(f"ENT|{entity_id}", d)
    if concept_id is not None and concept_id != entity_id:
        vec = 0.75 * base + 0.25 * _unit_vector_for_key(f"ENT|{concept_id}", d)
        norm = float(np.linalg.norm(vec))
        return (vec / norm).astype(np.float32, copy=False) if norm > 0.0 else base
    return base


def compute_fact_embed(
    src_id: str,
    rel_type: str,
    dst_id: str,
    *,
    dim: int | None = None,
    model_config: ModelConfig | None = None,
) -> np.ndarray:
    """Compute a deterministic unit-norm embedding for a ``(src, rel, dst)`` fact triple."""
    d = _default_embed_dim(model_config) if dim is None else int(dim)
    u_src = _unit_vector_for_key(f"ENT|{src_id}", d)
    u_rel = _unit_vector_for_key(f"REL|{rel_type.upper()}", d)
    u_dst = _unit_vector_for_key(f"ENT|{dst_id}", d)
    vec = 0.45 * u_src + 0.35 * u_rel + 0.20 * u_dst
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32, copy=False) if norm > 0.0 else u_src


def compute_query_embed(
    entity_id: str,
    rel_type: str | None = None,
    *,
    dim: int | None = None,
    model_config: ModelConfig | None = None,
) -> np.ndarray:
    """Compute a deterministic unit-norm query vector aligned with :func:`compute_fact_embed`."""
    d = _default_embed_dim(model_config) if dim is None else int(dim)
    u_ent = _unit_vector_for_key(f"ENT|{entity_id}", d)
    if rel_type is None:
        return u_ent
    rel_up = rel_type.strip().upper()
    if rel_up == "LOCATION":
        rel_up = "AT_IN"
    elif rel_up in {"OWNER", "HELD_BY"}:
        rel_up = "POSSESSOR"
    elif rel_up in {"COLOR", "SIZE", "STATE"}:
        rel_up = "HAS_PROP"
    u_rel = _unit_vector_for_key(f"REL|{rel_up}", d)
    vec = 0.40 * u_ent + 0.60 * u_rel
    norm = float(np.linalg.norm(vec))
    return (vec / norm).astype(np.float32, copy=False) if norm > 0.0 else u_ent


def _encode_embed_matrix(mat: np.ndarray, dtype: str) -> list[bytes]:
    """Encode a 2D finite ``float32`` matrix ``(N, D)`` into compact per-row BLOBs."""
    if mat.shape[0] == 0:
        return []
    if dtype == "float16":
        casted = np.ascontiguousarray(mat, dtype="<f2")
        if not np.all(np.isfinite(casted)):
            raise ValueError("Distractor embeddings overflow float16 range")
        return [casted[i].tobytes() for i in range(casted.shape[0])]
    if dtype == "float32":
        casted32 = np.ascontiguousarray(mat, dtype="<f4")
        return [casted32[i].tobytes() for i in range(casted32.shape[0])]
    dim = int(mat.shape[1])
    return [pack_embed(mat[i], dim=dim, dtype=dtype) for i in range(mat.shape[0])]


@dataclass(frozen=True)
class WorldEntity:
    """Immutable snapshot of a single room, container, surface, item, or agent."""

    entity_id: str
    kind: EntityKind
    concept_id: str
    proper_name: str | None = None
    location_id: str | None = None
    location_rel: str = SpatialRel.AT_IN.value
    held_by: str | None = None
    color: str | None = None
    size: str | None = None
    properties: tuple[str, ...] = ()
    quantity: int = 1
    edible: bool = False
    portable: bool = True
    openable: bool = False
    is_open: bool = True
    lockable: bool = False
    is_locked: bool = False
    key_id: str | None = None
    locked_by: str | None = None
    owner_id: str | None = None
    created_tick: int = 0
    updated_tick: int = 0
    metadata: tuple[tuple[str, str], ...] = ()

    def __post_init__(self) -> None:
        _validate_identifier(self.entity_id, "WorldEntity.entity_id")
        _validate_identifier(self.concept_id, "WorldEntity.concept_id")
        if isinstance(self.kind, str) and not isinstance(self.kind, EntityKind):
            object.__setattr__(self, "kind", EntityKind(self.kind))
        if isinstance(self.location_rel, SpatialRel):
            object.__setattr__(self, "location_rel", self.location_rel.value)
        if self.location_rel not in SPATIAL_REL_NAMES:
            raise ValueError(
                f"Invalid location_rel {self.location_rel!r}; "
                f"expected one of {sorted(SPATIAL_REL_NAMES)}"
            )
        if not is_strict_int(self.quantity) or self.quantity < 0:
            raise ValueError(f"WorldEntity.quantity must be int >= 0, got {self.quantity!r}")
        if self.location_id is not None and self.held_by is not None:
            raise ValueError(
                f"WorldEntity {self.entity_id!r} cannot have both location_id and held_by set"
            )
        if self.is_locked and self.is_open:
            raise ValueError(f"WorldEntity {self.entity_id!r} cannot be both locked and open")
        for prop in self.properties:
            _validate_identifier(prop, "WorldEntity.properties[]")
        if self.color is not None:
            _validate_identifier(self.color, "WorldEntity.color")
        if self.size is not None:
            _validate_identifier(self.size, "WorldEntity.size")

    @property
    def state_concept(self) -> str | None:
        """Canonical dynamic container state concept, or ``None`` if not openable/lockable."""
        if not self.openable and not self.lockable:
            return None
        if self.is_locked:
            return "CONCEPT:locked"
        return "CONCEPT:open_adj" if self.is_open else "CONCEPT:closed_adj"

    @property
    def intrinsic_properties(self) -> tuple[str, ...]:
        """Deduplicated intrinsic ``HAS_PROP`` concepts in stable ``(size, color, *props)`` order."""
        out: list[str] = []
        for prop in (self.size, self.color, *self.properties):
            if prop is not None and prop not in out:
                out.append(prop)
        return tuple(out)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-serializable dictionary."""
        return {
            "entity_id": self.entity_id,
            "kind": self.kind.value,
            "concept_id": self.concept_id,
            "proper_name": self.proper_name,
            "location_id": self.location_id,
            "location_rel": self.location_rel,
            "held_by": self.held_by,
            "color": self.color,
            "size": self.size,
            "properties": list(self.properties),
            "quantity": self.quantity,
            "edible": self.edible,
            "portable": self.portable,
            "openable": self.openable,
            "is_open": self.is_open,
            "lockable": self.lockable,
            "is_locked": self.is_locked,
            "key_id": self.key_id,
            "locked_by": self.locked_by,
            "owner_id": self.owner_id,
            "created_tick": self.created_tick,
            "updated_tick": self.updated_tick,
            "metadata": [[k, v] for k, v in self.metadata],
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> WorldEntity:
        """Deserialize from a mapping produced by :meth:`to_dict`."""
        meta = tuple((str(k), str(v)) for k, v in data.get("metadata", ()))
        return cls(
            entity_id=str(data["entity_id"]),
            kind=EntityKind(str(data["kind"])),
            concept_id=str(data["concept_id"]),
            proper_name=data.get("proper_name"),
            location_id=data.get("location_id"),
            location_rel=str(data.get("location_rel", SpatialRel.AT_IN.value)),
            held_by=data.get("held_by"),
            color=data.get("color"),
            size=data.get("size"),
            properties=tuple(str(p) for p in data.get("properties", ())),
            quantity=int(data.get("quantity", 1)),
            edible=bool(data.get("edible", False)),
            portable=bool(data.get("portable", True)),
            openable=bool(data.get("openable", False)),
            is_open=bool(data.get("is_open", True)),
            lockable=bool(data.get("lockable", False)),
            is_locked=bool(data.get("is_locked", False)),
            key_id=data.get("key_id"),
            locked_by=data.get("locked_by"),
            owner_id=data.get("owner_id"),
            created_tick=int(data.get("created_tick", 0)),
            updated_tick=int(data.get("updated_tick", 0)),
            metadata=meta,
        )


@dataclass(frozen=True)
class WorldFact:
    """Single ground-truth ``DEFINITIONAL`` or ``TRANSIENT`` fact derived from world state."""

    src_id: str
    rel_type: str
    dst_id: str
    fact_kind: str  # "TRANSIENT" | "DEFINITIONAL"
    valid_from_tick: int = 0
    valid_to_tick: int | None = None
    polarity: int = 1
    confidence: float = 1.0
    exclusive: bool | None = None
    fact_id: int | None = None
    metadata: tuple[tuple[str, str], ...] = ()

    @property
    def key(self) -> tuple[str, str, str, str]:
        """Stable lookup key ``(src_id, rel_type, dst_id, fact_kind)``."""
        return (self.src_id, self.rel_type, self.dst_id, self.fact_kind)

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-serializable dictionary."""
        return {
            "src_id": self.src_id,
            "rel_type": self.rel_type,
            "dst_id": self.dst_id,
            "fact_kind": self.fact_kind,
            "valid_from_tick": self.valid_from_tick,
            "valid_to_tick": self.valid_to_tick,
            "polarity": self.polarity,
            "confidence": float(self.confidence),
            "exclusive": self.exclusive,
            "fact_id": self.fact_id,
            "metadata": dict(self.metadata),
        }


@dataclass(frozen=True)
class TickRecord:
    """Immutable audit record of an accepted or rejected action attempt.

    Mapping fields (`args`, `before`, `after`, `state_delta`) are defensively frozen
    as `MappingProxyType` in `__post_init__` and materialized to plain `dict`s by `to_dict()`.
    """

    seq: int
    prev_tick: int
    tick: int
    action_cmd: str
    agent_id: str | None
    args: Mapping[str, Any] = field(default_factory=dict)
    accepted: bool = True
    rejection: ActionRejection | None = None
    before: Mapping[str, Any] = field(default_factory=dict)
    after: Mapping[str, Any] = field(default_factory=dict)
    state_delta: Mapping[str, Any] = field(default_factory=dict)
    event_frame: SemanticFrame | None = None

    def __post_init__(self) -> None:
        for fname in ("args", "before", "after", "state_delta"):
            object.__setattr__(self, fname, freeze_value(getattr(self, fname)))

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a fresh, JSON-serializable dictionary with mutable plain dicts."""
        return {
            "seq": self.seq,
            "prev_tick": self.prev_tick,
            "tick": self.tick,
            "action_cmd": self.action_cmd,
            "agent_id": self.agent_id,
            "args": unfreeze_value(self.args),
            "accepted": self.accepted,
            "rejection": self.rejection.to_dict() if self.rejection is not None else None,
            "before": unfreeze_value(self.before),
            "after": unfreeze_value(self.after),
            "state_delta": unfreeze_value(self.state_delta),
            "event_frame": self.event_frame.to_dict() if self.event_frame is not None else None,
        }


WorldEvent = TickRecord


@dataclass(frozen=True)
class HopStep:
    """Single directed reasoning hop inside a ground-truth :class:`HopChain`."""

    hop_index: int
    src_id: str
    rel_type: str
    dst_id: str
    fact_kind: str
    valid_from_tick: int
    fact_id: int | None = None
    src_concept_id: str | None = None
    dst_concept_id: str | None = None
    src_props: tuple[str, ...] = ()
    dst_props: tuple[str, ...] = ()

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-serializable dictionary."""
        return {
            "hop_index": self.hop_index,
            "src_id": self.src_id,
            "rel_type": self.rel_type,
            "dst_id": self.dst_id,
            "fact_kind": self.fact_kind,
            "valid_from_tick": self.valid_from_tick,
            "fact_id": self.fact_id,
        }


@dataclass(frozen=True)
class HopChain:
    """Ground-truth multi-hop derivation trace for ``depth_sup`` and ``ActiveRetrievalHead``."""

    query_entity: str
    query_rel: str
    target_entity: str | None
    answer_id: str | None
    answer_value: str | int | bool | None
    hops: tuple[HopStep, ...]
    depth: int
    bridge_entities: tuple[str, ...]
    bridge_relations: tuple[str, ...]
    fact_ids: tuple[int, ...]
    known: bool

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-serializable dictionary (compatible with ``Feedback.hop_chain``)."""
        return {
            "query_entity": self.query_entity,
            "query_rel": self.query_rel,
            "target_entity": self.target_entity,
            "answer_id": self.answer_id,
            "answer_value": self.answer_value,
            "hops": [h.to_dict() for h in self.hops],
            "depth": self.depth,
            "bridge_entities": list(self.bridge_entities),
            "bridge_relations": list(self.bridge_relations),
            "fact_ids": list(self.fact_ids),
            "known": self.known,
        }


@dataclass(frozen=True)
class MultiHopScenario:
    """Ready-to-use 1–4 hop Mini-World scenario paired with neutral frames & BinGraphs."""

    world: MiniWorld
    query_entity: str
    query_rel: str
    target_entity: str
    chain: HopChain
    query_frame: SemanticFrame
    query_graph: BinGraph
    answer_frame: SemanticFrame
    answer_graph: BinGraph
    scenario_type: str

    def sync_to_store(
        self,
        store: MemoryStore,
        *,
        include_embeds: bool = True,
        include_ontology_facts: bool | None = None,
    ) -> MultiHopScenario:
        """Sync the underlying world into *store* and return an updated scenario with DB ``fact_ids``."""
        use_onto = (
            self.scenario_type in {"ontology", "property"}
            if include_ontology_facts is None
            else include_ontology_facts
        )
        self.world.sync_to_store(
            store,
            include_embeds=include_embeds,
            include_ontology_facts=use_onto,
        )
        updated_chain = self.world.reattach_fact_ids(self.chain)
        return replace(self, chain=updated_chain)


def _unknown_chain(
    query_entity: str,
    query_rel: str,
    *,
    target_entity: str | None = None,
) -> HopChain:
    return HopChain(
        query_entity=query_entity,
        query_rel=query_rel,
        target_entity=target_entity,
        answer_id=None,
        answer_value=None,
        hops=(),
        depth=0,
        bridge_entities=(),
        bridge_relations=(),
        fact_ids=(),
        known=False,
    )


def _make_chain(
    *,
    query_entity: str,
    query_rel: str,
    steps: Sequence[HopStep],
    answer_id: str | None,
    answer_value: str | int | bool | None,
    target_entity: str | None = None,
    known: bool = True,
) -> HopChain:
    hops_t = tuple(steps)
    bridges = tuple(step.dst_id for step in hops_t[:-1])
    rels = tuple(step.rel_type for step in hops_t)
    fids = tuple(step.fact_id for step in hops_t if step.fact_id is not None)
    return HopChain(
        query_entity=query_entity,
        query_rel=query_rel,
        target_entity=answer_id if target_entity is None else target_entity,
        answer_id=answer_id,
        answer_value=answer_value,
        hops=hops_t,
        depth=len(hops_t),
        bridge_entities=bridges,
        bridge_relations=rels,
        fact_ids=fids,
        known=known,
    )
