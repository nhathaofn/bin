"""Modular grounded Mini-World package for Milestone M2."""

from __future__ import annotations

import random
from collections import deque
from collections.abc import Collection, Mapping, Sequence
from typing import Any

import numpy as np

from src.config import (
    ModelConfig,
    RetrievalConfig,
    RewardsConfig,
    RuntimeConfig,
    StructureConfig,
    get_default_model_config,
)
from src.env.interface import EnvironmentInterface, Observation
from src.env.world.actions import _WorldActionsMixin
from src.env.world.frames_export import _WorldFramesExportMixin
from src.env.world.models import (
    HopChain,
    HopStep,
    MultiHopScenario,
    TickRecord,
    WorldEntity,
    WorldEvent,
    WorldFact,
    compute_entity_embed,
    compute_fact_embed,
    compute_query_embed,
)
from src.env.world.ontology import (
    _INSTANCE_SUFFIXES,
    AVAILABLE_ACTIONS,
    CORE_ACTIONS,
    HEAVY_CONTAINER_CONCEPTS,
    HELPER_ACTIONS,
    LOCKABLE_CONTAINER_CONCEPTS,
    OPENABLE_CONTAINER_CONCEPTS,
    PORTABLE_CONTAINER_CONCEPTS,
    SEED_AGENT_CONCEPTS,
    SEED_AGENT_NAMES,
    SEED_ANIMALS,
    SEED_COLORS,
    SEED_CONTAINER_STATES,
    SEED_CONTAINERS,
    SEED_EDIBLE_ITEMS,
    SEED_EXTRA_LOCATIONS,
    SEED_FIXED_ITEMS,
    SEED_NUMERALS_0_10,
    SEED_PORTABLE_ITEMS,
    SEED_ROOMS,
    SEED_SIZES,
    SEED_SURFACES,
    SPATIAL_REL_NAMES,
    SPATIAL_REL_TO_CONCEPT,
    SPATIAL_REL_TO_EDGE,
    UNCOUNTABLE_CONCEPTS,
    EntityKind,
    SpatialRel,
    _concept_slug,
    _load_seed_ontology,
    _validate_identifier,
)
from src.env.world.queries import _WorldQueriesMixin
from src.env.world.scenarios import create_multihop_scenario, retrieve_multihop_facts
from src.env.world.store_sync import inject_distractor_facts, sync_to_store_impl
from src.memory.store import MemoryStore
from src.representation.frames import SemanticFrame
from src.representation.graph import Domain, Lang
from src.utils import is_strict_int, unfreeze_value


class MiniWorld(
    _WorldActionsMixin,
    _WorldQueriesMixin,
    _WorldFramesExportMixin,
    EnvironmentInterface,
):
    """100% deterministic, seed-grounded NL simulation world for symbol grounding & multi-hop QA."""

    def __init__(
        self,
        seed: int | None = None,
        *,
        model_config: ModelConfig | None = None,
        auto_populate: bool = True,
        episode_prefix: str = "mini_world",
        apply_step_cost: bool = False,
        room_adjacency: Mapping[str, Collection[str]] | None = None,
        max_history: int | None = None,
    ) -> None:
        self._model_config: ModelConfig = (
            get_default_model_config() if model_config is None else model_config
        )
        self._structure_cfg: StructureConfig = self._model_config.structure
        self._retrieval_cfg: RetrievalConfig = self._model_config.memory.retrieval
        self._rewards_cfg: RewardsConfig = self._model_config.rewards
        self._runtime_cfg: RuntimeConfig = self._model_config.runtime

        resolved_seed = int(self._runtime_cfg.seed if seed is None else seed)
        self._seed: int = resolved_seed
        self._auto_populate: bool = bool(auto_populate)
        self._episode_prefix: str = str(episode_prefix).strip() or "mini_world"
        self._apply_step_cost: bool = bool(apply_step_cost)
        self._room_adjacency_template: dict[str, frozenset[str]] | None = (
            {str(k): frozenset(str(x) for x in v) for k, v in room_adjacency.items()}
            if room_adjacency is not None
            else None
        )
        self._room_adjacency: dict[str, frozenset[str]] | None = None

        self._ontology: dict[str, dict[str, Any]] = _load_seed_ontology()
        if max_history is not None and (not is_strict_int(max_history) or max_history < 0):
            raise ValueError(f"max_history must be None or int >= 0, got {max_history!r}")
        self._max_history: int | None = max_history
        self._rng: random.Random = random.Random(resolved_seed)

        self._tick: int = 0
        self._done: bool = False
        self._episode_id: str = f"{self._episode_prefix}_s{resolved_seed}"
        self._store_source: str = f"mini_world:{self._episode_id}"
        self._entities: dict[str, WorldEntity] = {}
        self._active_agent_id: str | None = None
        self._history: deque[TickRecord] = deque(maxlen=self._max_history)
        self._history_seq: int = 0
        self._fact_ticks: dict[tuple[str, str, str, str], int] = {}
        self._fact_id_map: dict[tuple[str, str, str, str], int] = {}
        self._last_state_delta: dict[str, Any] = {}
        self._last_frame: SemanticFrame | None = None
        self._last_text: str = ""
        self._pending_query: tuple[str, str, str | None] | None = None
        self._name_counters: dict[str, int] = {}

        self.reset(seed=resolved_seed)

    # -- EnvironmentInterface properties ------------------------------------

    @property
    def domain(self) -> Domain:
        return Domain.NL

    @property
    def tick(self) -> int:
        return self._tick

    @property
    def seed(self) -> int:
        return self._seed

    @property
    def episode_id(self) -> str:
        return self._episode_id

    @property
    def done(self) -> bool:
        return self._done

    @property
    def model_config(self) -> ModelConfig:
        return self._model_config

    @property
    def active_agent_id(self) -> str | None:
        return self._active_agent_id

    @active_agent_id.setter
    def active_agent_id(self, agent_id: str | None) -> None:
        if agent_id is not None:
            ent = self._entities.get(agent_id)
            if ent is None or ent.kind != EntityKind.AGENT:
                raise ValueError(f"Unknown agent_id: {agent_id!r}")
        self._active_agent_id = agent_id

    @property
    def entities(self) -> dict[str, WorldEntity]:
        """Shallow copy mapping ``entity_id -> WorldEntity`` (all entries are frozen)."""
        return dict(self._entities)

    @property
    def rooms(self) -> tuple[str, ...]:
        return tuple(eid for eid, e in self._entities.items() if e.kind == EntityKind.ROOM)

    @property
    def agents(self) -> tuple[str, ...]:
        return tuple(eid for eid, e in self._entities.items() if e.kind == EntityKind.AGENT)

    @property
    def containers(self) -> tuple[str, ...]:
        return tuple(eid for eid, e in self._entities.items() if e.kind == EntityKind.CONTAINER)

    @property
    def surfaces(self) -> tuple[str, ...]:
        return tuple(eid for eid, e in self._entities.items() if e.kind == EntityKind.SURFACE)

    @property
    def items(self) -> tuple[str, ...]:
        return tuple(eid for eid, e in self._entities.items() if e.kind == EntityKind.ITEM)

    @property
    def max_history(self) -> int | None:
        """Optional ring-buffer cap on recorded :class:`TickRecord` history."""
        return self._max_history

    @property
    def history(self) -> tuple[TickRecord, ...]:
        """All recorded action attempts (both accepted and rejected)."""
        return tuple(self._history)

    @property
    def accepted_history(self) -> tuple[TickRecord, ...]:
        """Only accepted state-transition records."""
        return tuple(rec for rec in self._history if rec.accepted)

    @property
    def fact_id_map(self) -> dict[tuple[str, str, str, str], int]:
        """Copy of cached ``(src_id, rel_type, dst_id, fact_kind) -> sqlite fact_id``."""
        return dict(self._fact_id_map)

    def get_entity(self, entity_id: str) -> WorldEntity | None:
        """Return immutable :class:`WorldEntity` for *entity_id*, or ``None`` if absent."""
        return self._entities.get(entity_id)

    def get_inventory(self, agent_id: str | None = None) -> tuple[WorldEntity, ...]:
        """Return all entities directly held by *agent_id* (defaults to active agent)."""
        aid = self._active_agent_id if agent_id is None else agent_id
        if aid is None or aid not in self._entities:
            return ()
        return tuple(
            e for e in self._entities.values() if e.held_by == aid and e.quantity > 0
        )

    def all_entity_and_concept_ids(self) -> set[str]:
        """Return all entity IDs and referenced concept IDs in this world."""
        ids: set[str] = set(self._entities.keys())
        for ent in self._entities.values():
            ids.add(ent.concept_id)
            if ent.color is not None:
                ids.add(ent.color)
            if ent.size is not None:
                ids.add(ent.size)
            ids.update(ent.properties)
            if ent.state_concept is not None:
                ids.add(ent.state_concept)
        return ids

    # -- Deterministic ID generation & population ---------------------------

    def _next_entity_id(self, base_slug: str, *, color: str | None = None) -> str:
        """Generate a unique, meaningful, ReCOGS-safe ``ENTITY:...`` identifier."""
        parts = [base_slug]
        if color is not None:
            parts.append(_concept_slug(color).replace("_color", ""))
        stem = "_".join(parts)
        idx = self._name_counters.get(stem, 0)
        while True:
            suffix = (
                _INSTANCE_SUFFIXES[idx]
                if idx < len(_INSTANCE_SUFFIXES)
                else f"inst_{idx + 1:04d}"
            )
            candidate = f"ENTITY:{stem}_{suffix}"
            idx += 1
            if candidate not in self._entities:
                self._name_counters[stem] = idx
                return _validate_identifier(candidate)

    def reset(self, seed: int | None = None) -> Observation:
        """Reset all world state deterministically from *seed* and return initial observation."""
        resolved_seed = self._seed if seed is None else int(seed)
        self._seed = resolved_seed
        self._rng = random.Random(resolved_seed)

        self._tick = 0
        self._done = False
        self._episode_id = f"{self._episode_prefix}_s{resolved_seed}"
        self._store_source = f"mini_world:{self._episode_id}"
        self._entities = {}
        self._active_agent_id = None
        self._history = deque(maxlen=self._max_history)
        self._history_seq = 0
        self._fact_ticks = {}
        self._fact_id_map = {}
        self._last_state_delta = {}
        self._last_frame = None
        self._last_text = ""
        self._pending_query = None
        self._name_counters = {}
        self._room_adjacency = (
            dict(self._room_adjacency_template)
            if self._room_adjacency_template is not None
            else None
        )

        if self._auto_populate:
            self._populate_default_world()
            self._refresh_fact_ticks()

        return self.observe()

    def _populate_default_world(self) -> None:
        """Build a rich, deterministic household world grounded in ``data/seed/concepts.json``."""
        # Rooms: 4 core rooms + 1 deterministic extra location
        extra_loc = self._rng.choice(SEED_EXTRA_LOCATIONS)
        room_concepts = (*SEED_ROOMS, extra_loc)
        room_ids: list[str] = []
        for r_cid in room_concepts:
            rid = f"ENTITY:room_{_concept_slug(r_cid)}"
            self.add_room(rid, concept_id=r_cid)
            room_ids.append(rid)

        kitchen_id = "ENTITY:room_kitchen"
        bedroom_id = "ENTITY:room_bedroom"
        living_id = "ENTITY:room_living_room"

        # Named agents (3 deterministic agents across rooms)
        picked_names = self._rng.sample(SEED_AGENT_NAMES, k=3)
        picked_roles = self._rng.sample(
            ("CONCEPT:student", "CONCEPT:teacher", "CONCEPT:friend", "CONCEPT:doctor"),
            k=3,
        )
        agent_rooms = [kitchen_id, bedroom_id, living_id]
        self._rng.shuffle(agent_rooms)
        agent_ids: list[str] = []
        for name, role_cid, start_room in zip(picked_names, picked_roles, agent_rooms, strict=True):
            aid = f"ENTITY:agent_{name.lower()}"
            self.add_agent(aid, proper_name=name, concept_id=role_cid, room_id=start_room)
            agent_ids.append(aid)
        self._active_agent_id = agent_ids[0]
        primary_room = self._entities[self._active_agent_id].location_id or kitchen_id
        other_rooms = [r for r in room_ids if r != primary_room]

        # Furniture surfaces (AT_ON)
        table_color = self._rng.choice(("CONCEPT:brown", "CONCEPT:white", "CONCEPT:black"))
        table_id = self.add_surface(
            self._next_entity_id("table", color=table_color),
            concept_id="CONCEPT:dining_table",
            room_id=kitchen_id,
            color=table_color,
            size="CONCEPT:big",
        )
        bed_color = self._rng.choice(("CONCEPT:white", "CONCEPT:blue", "CONCEPT:green"))
        self.add_surface(
            self._next_entity_id("bed", color=bed_color),
            concept_id="CONCEPT:bed",
            room_id=bedroom_id,
            color=bed_color,
            size="CONCEPT:big",
        )
        chair_color = self._rng.choice(SEED_COLORS)
        self.add_surface(
            self._next_entity_id("chair", color=chair_color),
            concept_id="CONCEPT:chair",
            room_id=living_id,
            color=chair_color,
        )

        # Containers with distinct colors supporting nested 2-, 3-, 4-hop chains
        c_colors = self._rng.sample(SEED_COLORS, k=6)
        cabinet_id = self.add_container(
            self._next_entity_id("cabinet", color=c_colors[0]),
            concept_id="CONCEPT:cabinet",
            location_id=primary_room,
            color=c_colors[0],
            size="CONCEPT:big",
            portable=False,
            openable=True,
            is_open=True,
            lockable=True,
            is_locked=False,
        )
        bag_id = self.add_container(
            self._next_entity_id("bag", color=c_colors[1]),
            concept_id="CONCEPT:bag",
            location_id=cabinet_id,
            color=c_colors[1],
            size="CONCEPT:small",
            portable=True,
            openable=True,
            is_open=True,
        )
        inner_box_id = self.add_container(
            self._next_entity_id("box", color=c_colors[2]),
            concept_id="CONCEPT:box",
            location_id=bag_id,
            color=c_colors[2],
            size="CONCEPT:small",
            portable=True,
            openable=True,
            is_open=True,
            lockable=True,
        )
        closed_box_id = self.add_container(
            self._next_entity_id("box", color=c_colors[3]),
            concept_id="CONCEPT:box",
            location_id=primary_room,
            color=c_colors[3],
            portable=True,
            openable=True,
            is_open=False,
            lockable=True,
        )
        bowl_id = self.add_container(
            self._next_entity_id("bowl", color=c_colors[4]),
            concept_id="CONCEPT:bowl",
            location_id=table_id,
            location_rel=SpatialRel.AT_ON.value,
            color=c_colors[4],
            portable=True,
            openable=False,
            is_open=True,
        )
        key_for_lock_id = self.add_item(
            self._next_entity_id("key", color="CONCEPT:yellow"),
            concept_id="CONCEPT:key",
            location_id=inner_box_id,
            color="CONCEPT:yellow",
            size="CONCEPT:small",
            portable=True,
            edible=False,
            quantity=1,
        )
        self.add_container(
            self._next_entity_id("fridge", color=c_colors[5]),
            concept_id="CONCEPT:fridge",
            location_id=kitchen_id,
            color=c_colors[5],
            size="CONCEPT:big",
            portable=False,
            openable=True,
            is_open=False,
            lockable=True,
            is_locked=True,
            key_id=key_for_lock_id,
            locked_by=agent_ids[1],
            owner_id=agent_ids[1],
        )

        # Edible items with quantities >= 2
        apple_qty = self._rng.randint(2, 5)
        apple_color = self._rng.choice(("CONCEPT:red", "CONCEPT:green"))
        self.add_item(
            self._next_entity_id("apple", color=apple_color),
            concept_id="CONCEPT:apple",
            location_id=bowl_id,
            color=apple_color,
            size="CONCEPT:small",
            portable=True,
            edible=True,
            quantity=apple_qty,
        )
        bread_qty = self._rng.randint(2, 4)
        self.add_item(
            self._next_entity_id("bread", color="CONCEPT:brown"),
            concept_id="CONCEPT:bread",
            location_id=primary_room,
            color="CONCEPT:brown",
            portable=True,
            edible=True,
            quantity=bread_qty,
        )
        # Item tucked inside the closed box
        self.add_item(
            self._next_entity_id("pen", color=self._rng.choice(SEED_COLORS)),
            concept_id="CONCEPT:pen",
            location_id=closed_box_id,
            size="CONCEPT:small",
            portable=True,
            edible=False,
            quantity=1,
        )
        # Portable items held by agent & placed in another room
        book_color = self._rng.choice(SEED_COLORS)
        self.add_item(
            self._next_entity_id("book", color=book_color),
            concept_id="CONCEPT:book",
            held_by=self._active_agent_id,
            owner_id=self._active_agent_id,
            color=book_color,
            portable=True,
            edible=False,
            quantity=1,
        )
        remote_room = other_rooms[0]
        ball_color = self._rng.choice(SEED_COLORS)
        self.add_item(
            self._next_entity_id("ball", color=ball_color),
            concept_id="CONCEPT:ball",
            location_id=remote_room,
            color=ball_color,
            size="CONCEPT:small",
            portable=True,
            edible=False,
            quantity=self._rng.randint(1, 3),
        )
        # Non-portable fixture item & household animal
        self.add_item(
            self._next_entity_id("lamp", color="CONCEPT:white"),
            concept_id="CONCEPT:lamp",
            location_id=living_id,
            color="CONCEPT:white",
            portable=False,
            edible=False,
            quantity=1,
        )
        animal_cid = self._rng.choice(("CONCEPT:cat", "CONCEPT:dog"))
        animal_color = self._rng.choice(("CONCEPT:white", "CONCEPT:black", "CONCEPT:brown"))
        self.add_item(
            self._next_entity_id(_concept_slug(animal_cid), color=animal_color),
            concept_id=animal_cid,
            location_id=other_rooms[-1],
            color=animal_color,
            size="CONCEPT:small",
            portable=False,
            edible=False,
            quantity=1,
        )

    # -- Entity builders (for custom worlds & scenario factories) -----------

    def _register_entity(self, entity: WorldEntity) -> str:
        if entity.entity_id in self._entities:
            raise ValueError(f"Duplicate entity_id: {entity.entity_id!r}")
        if entity.location_id is not None and entity.location_id not in self._entities:
            raise ValueError(
                f"Entity {entity.entity_id!r} references missing location_id {entity.location_id!r}"
            )
        if entity.held_by is not None:
            holder = self._entities.get(entity.held_by)
            if holder is None or holder.kind != EntityKind.AGENT:
                raise ValueError(
                    f"Entity {entity.entity_id!r} references invalid held_by {entity.held_by!r}"
                )
        self._entities[entity.entity_id] = entity
        self._record_entity_fact_ticks(entity, self._tick)
        return entity.entity_id

    def add_room(
        self,
        entity_id: str,
        *,
        concept_id: str = "CONCEPT:room",
        color: str | None = None,
        size: str | None = None,
        properties: Sequence[str] = (),
        location_id: str | None = None,
        metadata: Sequence[tuple[str, str]] = (),
    ) -> str:
        """Add a room/location entity to the world."""
        return self._register_entity(
            WorldEntity(
                entity_id=entity_id,
                kind=EntityKind.ROOM,
                concept_id=concept_id,
                location_id=location_id,
                color=color,
                size=size,
                properties=tuple(properties),
                quantity=1,
                edible=False,
                portable=False,
                openable=False,
                is_open=True,
                lockable=False,
                is_locked=False,
                created_tick=self._tick,
                updated_tick=self._tick,
                metadata=tuple(metadata),
            )
        )

    def add_agent(
        self,
        entity_id: str,
        *,
        proper_name: str,
        concept_id: str = "CONCEPT:person",
        room_id: str | None = None,
        properties: Sequence[str] = (),
        set_active: bool = False,
        metadata: Sequence[tuple[str, str]] = (),
    ) -> str:
        """Add a named agent (proper name stored in ``proper_name`` -> ``literal_value``)."""
        if not isinstance(proper_name, str) or not proper_name.strip():
            raise ValueError("Agent proper_name must be a non-empty string")
        eid = self._register_entity(
            WorldEntity(
                entity_id=entity_id,
                kind=EntityKind.AGENT,
                concept_id=concept_id,
                proper_name=proper_name.strip(),
                location_id=room_id,
                location_rel=SpatialRel.AT_IN.value,
                properties=tuple(properties),
                quantity=1,
                edible=False,
                portable=False,
                openable=False,
                is_open=True,
                lockable=False,
                is_locked=False,
                created_tick=self._tick,
                updated_tick=self._tick,
                metadata=tuple(metadata),
            )
        )
        if set_active or self._active_agent_id is None:
            self._active_agent_id = eid
        return eid

    def add_surface(
        self,
        entity_id: str,
        *,
        concept_id: str = "CONCEPT:table",
        room_id: str | None = None,
        color: str | None = None,
        size: str | None = None,
        properties: Sequence[str] = (),
        portable: bool = False,
        owner_id: str | None = None,
        metadata: Sequence[tuple[str, str]] = (),
    ) -> str:
        """Add a furniture surface (supports ``AT_ON``, ``AT_UNDER``, ``AT_NEAR``, ``AT_BESIDE``)."""
        return self._register_entity(
            WorldEntity(
                entity_id=entity_id,
                kind=EntityKind.SURFACE,
                concept_id=concept_id,
                location_id=room_id,
                location_rel=SpatialRel.AT_IN.value,
                color=color,
                size=size,
                properties=tuple(properties),
                quantity=1,
                edible=False,
                portable=portable,
                openable=False,
                is_open=True,
                lockable=False,
                is_locked=False,
                owner_id=owner_id,
                created_tick=self._tick,
                updated_tick=self._tick,
                metadata=tuple(metadata),
            )
        )

    def add_container(
        self,
        entity_id: str,
        *,
        concept_id: str = "CONCEPT:box",
        location_id: str | None = None,
        location_rel: str = SpatialRel.AT_IN.value,
        held_by: str | None = None,
        color: str | None = None,
        size: str | None = None,
        properties: Sequence[str] = (),
        portable: bool | None = None,
        openable: bool | None = None,
        is_open: bool | None = None,
        lockable: bool | None = None,
        is_locked: bool = False,
        key_id: str | None = None,
        locked_by: str | None = None,
        owner_id: str | None = None,
        metadata: Sequence[tuple[str, str]] = (),
    ) -> str:
        """Add an openable/lockable container entity."""
        is_openable = (
            concept_id in OPENABLE_CONTAINER_CONCEPTS if openable is None else bool(openable)
        )
        is_lockable = (
            (concept_id in LOCKABLE_CONTAINER_CONCEPTS or is_locked or key_id is not None)
            if lockable is None
            else bool(lockable)
        )
        if is_locked and not is_lockable:
            raise ValueError(f"Container {entity_id!r} cannot be is_locked=True when lockable=False")
        if is_locked:
            resolved_open = False
            is_openable = True
        elif not is_openable:
            resolved_open = True
        else:
            resolved_open = True if is_open is None else bool(is_open)
        is_portable = (
            concept_id not in HEAVY_CONTAINER_CONCEPTS if portable is None else bool(portable)
        )
        return self._register_entity(
            WorldEntity(
                entity_id=entity_id,
                kind=EntityKind.CONTAINER,
                concept_id=concept_id,
                location_id=location_id,
                location_rel=location_rel,
                held_by=held_by,
                color=color,
                size=size,
                properties=tuple(properties),
                quantity=1,
                edible=False,
                portable=is_portable,
                openable=is_openable,
                is_open=resolved_open,
                lockable=is_lockable,
                is_locked=bool(is_locked),
                key_id=key_id,
                locked_by=locked_by if is_locked else None,
                owner_id=owner_id,
                created_tick=self._tick,
                updated_tick=self._tick,
                metadata=tuple(metadata),
            )
        )

    def add_item(
        self,
        entity_id: str,
        *,
        concept_id: str = "CONCEPT:object",
        location_id: str | None = None,
        location_rel: str = SpatialRel.AT_IN.value,
        held_by: str | None = None,
        color: str | None = None,
        size: str | None = None,
        properties: Sequence[str] = (),
        quantity: int = 1,
        edible: bool | None = None,
        portable: bool | None = None,
        owner_id: str | None = None,
        proper_name: str | None = None,
        metadata: Sequence[tuple[str, str]] = (),
    ) -> str:
        """Add an object, food item, device, fixture, or animal entity."""
        is_edible = (concept_id in SEED_EDIBLE_ITEMS) if edible is None else bool(edible)
        is_portable = (
            (concept_id not in SEED_FIXED_ITEMS and concept_id not in SEED_ANIMALS)
            if portable is None
            else bool(portable)
        )
        return self._register_entity(
            WorldEntity(
                entity_id=entity_id,
                kind=EntityKind.ITEM,
                concept_id=concept_id,
                proper_name=proper_name,
                location_id=location_id,
                location_rel=location_rel,
                held_by=held_by,
                color=color,
                size=size,
                properties=tuple(properties),
                quantity=quantity,
                edible=is_edible,
                portable=is_portable,
                openable=False,
                is_open=True,
                lockable=False,
                is_locked=False,
                owner_id=owner_id,
                created_tick=self._tick,
                updated_tick=self._tick,
                metadata=tuple(metadata),
            )
        )

    def build_chain(
        self,
        *,
        hops: int = 3,
        item_concept: str = "CONCEPT:key",
        room_id: str | None = None,
        container_concepts: Sequence[str] | None = None,
        item_color: str | None = None,
        via_agent_id: str | None = None,
        all_open: bool = True,
        locked_outer: bool = False,
        locked_by: str | None = None,
        key_id: str | None = None,
    ) -> HopChain:
        """Construct a clean 1–4 hop containment (or ownership+containment) chain in-place.

        When *via_agent_id* is provided and ``hops >= 2``, the outermost container (or the item
        itself when ``hops == 2``) is held by that agent, yielding a mixed
        ``AT_IN* -> POSSESSOR -> AT_IN`` multi-hop chain ending in the agent's room.
        """
        if not is_strict_int(hops) or not (1 <= hops <= 4):
            raise ValueError(f"hops must be an int in [1, 4], got {hops!r}")

        if via_agent_id is not None:
            agent = self._entities.get(via_agent_id)
            if agent is None or agent.kind != EntityKind.AGENT:
                raise ValueError(f"Unknown via_agent_id: {via_agent_id!r}")
            if agent.location_id is None:
                raise ValueError(f"Agent {via_agent_id!r} must be placed in a room")
            if hops < 2:
                raise ValueError("Ownership+containment chain with via_agent_id requires hops >= 2")
            n_containers = hops - 2
            anchor_id: str | None = None
        else:
            if room_id is None:
                if self.rooms:
                    anchor_id = self.rooms[0]
                else:
                    anchor_id = self.add_room("ENTITY:room_kitchen", concept_id="CONCEPT:kitchen")
            else:
                room = self._entities.get(room_id)
                if room is None or room.kind != EntityKind.ROOM:
                    raise ValueError(f"Unknown room_id: {room_id!r}")
                anchor_id = room_id
            n_containers = hops - 1

        default_pool = (
            list(container_concepts)
            if container_concepts is not None
            else list(
                self._rng.sample(
                    ("CONCEPT:cabinet", "CONCEPT:bag", "CONCEPT:box", "CONCEPT:bowl", "CONCEPT:bottle"),
                    k=max(n_containers, 1),
                )
            )
        )
        if len(default_pool) < n_containers:
            raise ValueError(
                f"Need at least {n_containers} container_concepts for hops={hops}, "
                f"got {len(default_pool)}"
            )
        colors = list(self._rng.sample(SEED_COLORS, k=min(len(SEED_COLORS), n_containers + 1)))

        parent_loc: str | None = anchor_id
        parent_held_by: str | None = via_agent_id if n_containers > 0 else None
        for idx in range(n_containers):
            c_cid = default_pool[idx]
            c_col = colors[idx % len(colors)]
            is_outer = idx == 0
            c_locked = bool(locked_outer and is_outer)
            c_open = False if c_locked else bool(all_open)
            c_portable = True if via_agent_id is not None else (c_cid not in HEAVY_CONTAINER_CONCEPTS)
            cid = self.add_container(
                self._next_entity_id(_concept_slug(c_cid), color=c_col),
                concept_id=c_cid,
                location_id=parent_loc if parent_held_by is None else None,
                held_by=parent_held_by,
                color=c_col,
                size="CONCEPT:small" if idx == n_containers - 1 and n_containers > 1 else None,
                portable=c_portable,
                openable=True if (c_locked or not all_open) else None,
                is_open=c_open,
                lockable=True if c_locked else None,
                is_locked=c_locked,
                locked_by=locked_by if c_locked else None,
                key_id=key_id if c_locked else None,
            )
            parent_loc = cid
            parent_held_by = None

        i_col = item_color if item_color is not None else colors[-1]
        item_id = self.add_item(
            self._next_entity_id(_concept_slug(item_concept), color=i_col),
            concept_id=item_concept,
            location_id=parent_loc if (via_agent_id is None or n_containers > 0) else None,
            held_by=via_agent_id if (via_agent_id is not None and n_containers == 0) else None,
            color=i_col,
            size="CONCEPT:small",
            portable=True,
            quantity=1,
        )
        return self.query_location(item_id, transitive=True)


    def set_pending_query(
        self, entity_id: str, rel_type: str = "AT_IN", *, target_entity: str | None = None
    ) -> Observation:
        """Attach a pending QA prompt to the environment for interactive ``step()`` episodes."""
        self._pending_query = (entity_id, rel_type, target_entity)
        q_frame = self.query_to_frame(entity_id, rel_type, target_entity=target_entity)
        self._last_frame = q_frame
        self._last_state_delta = {"pending_query": {"entity_id": entity_id, "rel_type": rel_type}}
        return self.observe()

    def observe(self) -> Observation:
        """Return current observation without mutating world state."""
        graph = (
            self._last_frame.to_bin_graph(
                max_entity_slots=self._structure_cfg.max_entity_slots,
                max_frame_depth=self._structure_cfg.max_frame_depth,
            )
            if self._last_frame is not None
            else None
        )
        agent_loc = (
            self._entities[self._active_agent_id].location_id
            if self._active_agent_id is not None and self._active_agent_id in self._entities
            else None
        )
        obs = Observation(
            text=self._last_text,
            lang=Lang.NEUTRAL,
            domain=Domain.NL,
            tick=self._tick,
            episode_id=self._episode_id,
            graph=graph,
            frame=self._last_frame,
            state_delta=unfreeze_value(self._last_state_delta),
            available_actions=AVAILABLE_ACTIONS,
            done=self._done,
            metadata={
                "seed": self._seed,
                "active_agent_id": self._active_agent_id,
                "active_agent_room": agent_loc,
                "num_entities": len(self._entities),
                "num_rooms": len(self.rooms),
                "history_len": len(self._history),
            },
        )
        obs.validate(
            max_entity_slots=self._structure_cfg.max_entity_slots,
            max_frame_depth=self._structure_cfg.max_frame_depth,
        )
        return obs


    # -- MemoryStore sync, distractor injection & embedding wrappers --------

    def sync_to_store(
        self,
        store: MemoryStore,
        *,
        include_embeds: bool = True,
        include_ontology_facts: bool = False,
        embed_dim: int | None = None,
    ) -> dict[tuple[str, str, str, str], int]:
        """Idempotently sync entity concepts + DEFINITIONAL & active TRANSIENT facts into *store*."""
        return sync_to_store_impl(
            self,
            store,
            include_embeds=include_embeds,
            include_ontology_facts=include_ontology_facts,
            embed_dim=embed_dim,
        )

    def inject_distractor_facts(
        self,
        store: MemoryStore,
        count: int = 1000,
        *,
        seed: int | None = None,
        embed_dim: int | None = None,
        exclude_ids: Collection[str] = (),
        include_embeds: bool = True,
        register_concepts: bool = True,
        prefix: str = "distractor",
    ) -> list[int]:
        """Inject *count* disjoint distractor facts avoiding all entities/concepts in this world."""
        merged_exclude = self.all_entity_and_concept_ids() | set(exclude_ids)
        resolved_seed = (self._seed * 1_000_003 + 97) if seed is None else int(seed)
        return inject_distractor_facts(
            store,
            count=count,
            seed=resolved_seed,
            embed_dim=embed_dim,
            exclude_ids=merged_exclude,
            include_embeds=include_embeds,
            register_concepts=register_concepts,
            prefix=prefix,
        )

    def compute_fact_embed(
        self, fact: WorldFact, *, dim: int | None = None
    ) -> np.ndarray:
        """Compute deterministic normalized embedding for *fact* using this world's config dim."""
        return compute_fact_embed(
            fact.src_id,
            fact.rel_type,
            fact.dst_id,
            dim=dim,
            model_config=self._model_config,
        )

    def compute_query_embed(
        self,
        entity_id: str,
        rel_type: str | None = None,
        *,
        dim: int | None = None,
    ) -> np.ndarray:
        """Compute deterministic normalized query vector aligned with :meth:`sync_to_store`."""
        return compute_query_embed(
            entity_id,
            rel_type=rel_type,
            dim=dim,
            model_config=self._model_config,
        )


__all__ = [
    "AVAILABLE_ACTIONS",
    "CORE_ACTIONS",
    "EntityKind",
    "HEAVY_CONTAINER_CONCEPTS",
    "HELPER_ACTIONS",
    "HopChain",
    "HopStep",
    "LOCKABLE_CONTAINER_CONCEPTS",
    "MiniWorld",
    "MultiHopScenario",
    "OPENABLE_CONTAINER_CONCEPTS",
    "PORTABLE_CONTAINER_CONCEPTS",
    "SEED_AGENT_CONCEPTS",
    "SEED_AGENT_NAMES",
    "SEED_ANIMALS",
    "SEED_COLORS",
    "SEED_CONTAINERS",
    "SEED_CONTAINER_STATES",
    "SEED_EDIBLE_ITEMS",
    "SEED_EXTRA_LOCATIONS",
    "SEED_FIXED_ITEMS",
    "SEED_NUMERALS_0_10",
    "SEED_PORTABLE_ITEMS",
    "SEED_ROOMS",
    "SEED_SIZES",
    "SEED_SURFACES",
    "SPATIAL_REL_NAMES",
    "SPATIAL_REL_TO_CONCEPT",
    "SPATIAL_REL_TO_EDGE",
    "SpatialRel",
    "TickRecord",
    "UNCOUNTABLE_CONCEPTS",
    "WorldEntity",
    "WorldEvent",
    "WorldFact",
    "compute_entity_embed",
    "compute_fact_embed",
    "compute_query_embed",
    "create_multihop_scenario",
    "inject_distractor_facts",
    "retrieve_multihop_facts",
]
