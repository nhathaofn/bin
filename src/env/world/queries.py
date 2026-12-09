"""Fact derivation and transitive multi-hop query mixin for :class:`MiniWorld`."""

from __future__ import annotations

from collections import defaultdict, deque
from collections.abc import Mapping
from dataclasses import replace

from src.env.world.models import (
    HopChain,
    HopStep,
    WorldEntity,
    WorldFact,
    _make_chain,
    _unknown_chain,
)
from src.env.world.ontology import (
    SPATIAL_REL_NAMES,
    EntityKind,
    SpatialRel,
    _quantity_to_token,
)

__all__ = ["_WorldQueriesMixin", "_build_children_map"]


def _build_children_map(
    entities: Mapping[str, WorldEntity],
) -> tuple[dict[str, list[WorldEntity]], dict[str, list[WorldEntity]]]:
    """Build O(V) sorted parent -> children indexes for location and inventory traversal."""
    by_loc: dict[str, list[WorldEntity]] = defaultdict(list)
    by_holder: dict[str, list[WorldEntity]] = defaultdict(list)
    for eid in sorted(entities):
        ent = entities[eid]
        if ent.location_id is not None:
            by_loc[ent.location_id].append(ent)
        if ent.held_by is not None:
            by_holder[ent.held_by].append(ent)
    return by_loc, by_holder


class _WorldQueriesMixin:
    """Mixin implementing ground-truth fact extraction and 1-4 hop queries."""

    def _entity_raw_facts(self, ent: WorldEntity) -> list[WorldFact]:
        """Compute canonical DEFINITIONAL + active TRANSIENT facts for *ent*."""
        facts: list[WorldFact] = []
        isa_meta: list[tuple[str, str]] = [("kind", ent.kind.value)]
        if ent.proper_name is not None:
            isa_meta.append(("proper_name", ent.proper_name))
        if ent.kind == EntityKind.ITEM:
            isa_meta.append(("edible", "true" if ent.edible else "false"))
            isa_meta.append(("portable", "true" if ent.portable else "false"))
        elif ent.kind == EntityKind.CONTAINER:
            isa_meta.append(("openable", "true" if ent.openable else "false"))
            isa_meta.append(("lockable", "true" if ent.lockable else "false"))
            isa_meta.append(("portable", "true" if ent.portable else "false"))
            if ent.key_id is not None:
                isa_meta.append(("key_id", ent.key_id))

        # DEFINITIONAL facts
        facts.append(
            WorldFact(
                src_id=ent.entity_id,
                rel_type="IS_A",
                dst_id=ent.concept_id,
                fact_kind="DEFINITIONAL",
                valid_from_tick=ent.created_tick,
                exclusive=True,
                metadata=tuple(isa_meta),
            )
        )
        for prop in ent.intrinsic_properties:
            facts.append(
                WorldFact(
                    src_id=ent.entity_id,
                    rel_type="HAS_PROP",
                    dst_id=prop,
                    fact_kind="DEFINITIONAL",
                    valid_from_tick=ent.created_tick,
                    exclusive=False,
                )
            )

        # TRANSIENT spatial containment / placement
        if ent.location_id is not None and (ent.kind != EntityKind.ITEM or ent.quantity > 0):
            facts.append(
                WorldFact(
                    src_id=ent.entity_id,
                    rel_type=ent.location_rel,
                    dst_id=ent.location_id,
                    fact_kind="TRANSIENT",
                    valid_from_tick=ent.updated_tick,
                    exclusive=True,
                )
            )

        # TRANSIENT possession (active holder takes precedence over static owner_id)
        possessor = ent.held_by if ent.held_by is not None else ent.owner_id
        if possessor is not None and (ent.kind != EntityKind.ITEM or ent.quantity > 0):
            p_meta = (("held", "true" if ent.held_by is not None else "false"),)
            facts.append(
                WorldFact(
                    src_id=ent.entity_id,
                    rel_type="POSSESSOR",
                    dst_id=possessor,
                    fact_kind="TRANSIENT",
                    valid_from_tick=ent.updated_tick,
                    exclusive=True,
                    metadata=p_meta,
                )
            )

        # TRANSIENT container state (explicit exclusive=True overrides MULTI_VALUED HAS_PROP)
        st = ent.state_concept
        if st is not None:
            st_meta: list[tuple[str, str]] = []
            if ent.key_id is not None:
                st_meta.append(("key_id", ent.key_id))
            if ent.is_locked and ent.locked_by is not None:
                st_meta.append(("locked_by", ent.locked_by))
            facts.append(
                WorldFact(
                    src_id=ent.entity_id,
                    rel_type="HAS_PROP",
                    dst_id=st,
                    fact_kind="TRANSIENT",
                    valid_from_tick=ent.updated_tick,
                    exclusive=True,
                    metadata=tuple(st_meta),
                )
            )

        # TRANSIENT explicit locker edge (only when locked with recorded locker)
        if ent.is_locked and ent.locked_by is not None:
            facts.append(
                WorldFact(
                    src_id=ent.entity_id,
                    rel_type="LOCKED_BY",
                    dst_id=ent.locked_by,
                    fact_kind="TRANSIENT",
                    valid_from_tick=ent.updated_tick,
                    exclusive=True,
                )
            )

        # TRANSIENT item quantity
        if ent.kind == EntityKind.ITEM:
            facts.append(
                WorldFact(
                    src_id=ent.entity_id,
                    rel_type="QUANTITY",
                    dst_id=_quantity_to_token(ent.quantity),
                    fact_kind="TRANSIENT",
                    valid_from_tick=ent.updated_tick,
                    exclusive=True,
                    metadata=(("quantity", str(ent.quantity)),),
                )
            )

        return facts

    def _ontology_facts_for_world(self) -> list[WorldFact]:
        """Collect seed ``IS_A`` & ``HAS_PROP`` ontology facts reachable from current world entities."""
        out: list[WorldFact] = []
        seen_concepts: set[str] = set()
        seen_keys: set[tuple[str, str, str, str]] = set()
        queue: deque[str] = deque(sorted({e.concept_id for e in self._entities.values()}))
        while queue:
            cid = queue.popleft()
            if cid in seen_concepts:
                continue
            seen_concepts.add(cid)
            info = self._ontology.get(cid)
            if info is None:
                continue
            parent = info.get("parent_id")
            if parent is not None:
                k = (cid, "IS_A", parent, "DEFINITIONAL")
                if k not in seen_keys:
                    seen_keys.add(k)
                    out.append(
                        WorldFact(
                            src_id=cid,
                            rel_type="IS_A",
                            dst_id=parent,
                            fact_kind="DEFINITIONAL",
                            valid_from_tick=0,
                            exclusive=True,
                            fact_id=self._fact_id_map.get(k),
                        )
                    )
                if parent not in seen_concepts:
                    queue.append(parent)
            for prop in info.get("default_props", ()):
                k = (cid, "HAS_PROP", prop, "DEFINITIONAL")
                if k not in seen_keys:
                    seen_keys.add(k)
                    out.append(
                        WorldFact(
                            src_id=cid,
                            rel_type="HAS_PROP",
                            dst_id=prop,
                            fact_kind="DEFINITIONAL",
                            valid_from_tick=0,
                            exclusive=False,
                            fact_id=self._fact_id_map.get(k),
                        )
                    )
        return out

    def _record_entity_fact_ticks(self, ent: WorldEntity, tick: int) -> None:
        for f in self._entity_raw_facts(ent):
            self._fact_ticks.setdefault(f.key, tick)

    def _refresh_fact_ticks(self) -> None:
        """Preserve original ``valid_from_tick`` for unchanged facts; stamp newly active ones."""
        active_keys: set[tuple[str, str, str, str]] = set()
        for ent in self._entities.values():
            for f in self._entity_raw_facts(ent):
                active_keys.add(f.key)
                if f.key not in self._fact_ticks:
                    self._fact_ticks[f.key] = self._tick
        # Drop expired keys so re-entering a previous state later receives the fresh tick.
        stale = [k for k in self._fact_ticks if k not in active_keys]
        for k in stale:
            del self._fact_ticks[k]
            self._fact_id_map.pop(k, None)

    def get_active_facts(
        self,
        *,
        fact_kind: str | None = None,
        include_ontology: bool = False,
    ) -> tuple[WorldFact, ...]:
        """Return all active ground-truth :class:`WorldFact` rows sorted deterministically."""
        if fact_kind is not None and fact_kind not in {"TRANSIENT", "DEFINITIONAL"}:
            raise ValueError(f"Invalid fact_kind {fact_kind!r}")
        rows: list[WorldFact] = []
        for eid in sorted(self._entities):
            for raw in self._entity_raw_facts(self._entities[eid]):
                if fact_kind is not None and raw.fact_kind != fact_kind:
                    continue
                vfrom = self._fact_ticks.get(raw.key, raw.valid_from_tick)
                fid = self._fact_id_map.get(raw.key)
                rows.append(replace(raw, valid_from_tick=vfrom, fact_id=fid))
        if include_ontology and (fact_kind is None or fact_kind == "DEFINITIONAL"):
            rows.extend(self._ontology_facts_for_world())
        return tuple(rows)

    def _step_from_triple(
        self,
        hop_index: int,
        src_id: str,
        rel_type: str,
        dst_id: str,
        fact_kind: str,
        default_tick: int = 0,
    ) -> HopStep:
        key = (src_id, rel_type, dst_id, fact_kind)
        src_ent = self._entities.get(src_id)
        dst_ent = self._entities.get(dst_id)
        return HopStep(
            hop_index=hop_index,
            src_id=src_id,
            rel_type=rel_type,
            dst_id=dst_id,
            fact_kind=fact_kind,
            valid_from_tick=self._fact_ticks.get(key, default_tick),
            fact_id=self._fact_id_map.get(key),
            src_concept_id=src_ent.concept_id if src_ent is not None else None,
            dst_concept_id=dst_ent.concept_id if dst_ent is not None else None,
            src_props=tuple(sorted(src_ent.intrinsic_properties)) if src_ent is not None else (),
            dst_props=tuple(sorted(dst_ent.intrinsic_properties)) if dst_ent is not None else (),
        )

    def reattach_fact_ids(self, chain: HopChain) -> HopChain:
        """Return a copy of *chain* populated with the latest synced SQLite ``fact_id``s."""
        if not chain.known or not chain.hops:
            return chain
        new_hops = tuple(
            replace(
                h,
                fact_id=self._fact_id_map.get((h.src_id, h.rel_type, h.dst_id, h.fact_kind)),
            )
            for h in chain.hops
        )
        new_fids = tuple(h.fact_id for h in new_hops if h.fact_id is not None)
        return replace(chain, hops=new_hops, fact_ids=new_fids)

    # -- Multi-hop & UNKNOWN queries ----------------------------------------

    def query_location(
        self,
        entity_id: str,
        *,
        transitive: bool = True,
        target_entity: str | None = None,
        max_hops: int | None = None,
    ) -> HopChain:
        """Query immediate (1-hop) or transitive (2–4+ hop) spatial/holder location chain."""
        ent = self._entities.get(entity_id)
        if ent is None:
            return _unknown_chain(entity_id, "AT_IN", target_entity=target_entity)
        if ent.kind == EntityKind.ITEM and ent.quantity <= 0:
            return _unknown_chain(entity_id, "AT_IN", target_entity=target_entity)

        limit = 1 if not transitive else (16 if max_hops is None else max(1, int(max_hops)))
        steps: list[HopStep] = []
        visited: set[str] = {entity_id}
        cur = ent

        while len(steps) < limit:
            if cur.held_by is not None:
                nxt_id = cur.held_by
                rel = "POSSESSOR"
            elif cur.location_id is not None:
                nxt_id = cur.location_id
                rel = cur.location_rel
            else:
                break
            if nxt_id in visited:
                break
            visited.add(nxt_id)
            steps.append(
                self._step_from_triple(
                    len(steps),
                    cur.entity_id,
                    rel,
                    nxt_id,
                    "TRANSIENT",
                    default_tick=cur.updated_tick,
                )
            )
            if target_entity is not None and nxt_id == target_entity:
                break
            nxt = self._entities.get(nxt_id)
            if nxt is None or (nxt.kind == EntityKind.ROOM and nxt.location_id is None):
                break
            cur = nxt

        if not steps:
            return _unknown_chain(entity_id, "AT_IN", target_entity=target_entity)

        final_id = steps[-1].dst_id
        final_ent = self._entities.get(final_id)
        if final_ent is not None:
            ans_val: str = final_ent.proper_name or final_ent.concept_id
        else:
            ans_val = final_id
        q_rel = steps[0].rel_type if len(steps) == 1 and steps[0].rel_type in SPATIAL_REL_NAMES else "AT_IN"
        return _make_chain(
            query_entity=entity_id,
            query_rel=q_rel,
            steps=steps,
            answer_id=final_id,
            answer_value=ans_val,
            target_entity=final_id if target_entity is None else target_entity,
            known=True,
        )

    def query_is_in(self, entity_id: str, candidate_location_id: str) -> HopChain:
        """Boolean transitive containment check (returns ``known=False`` if entity is unknown/unplaced)."""
        if candidate_location_id not in self._entities:
            return _unknown_chain(entity_id, "AT_IN", target_entity=candidate_location_id)
        chain = self.query_location(
            entity_id, transitive=True, target_entity=candidate_location_id
        )
        if not chain.known:
            return _unknown_chain(entity_id, "AT_IN", target_entity=candidate_location_id)
        is_member = any(h.dst_id == candidate_location_id for h in chain.hops)
        return replace(
            chain,
            target_entity=candidate_location_id,
            answer_id=candidate_location_id if is_member else chain.answer_id,
            answer_value=is_member,
        )

    def query_owner(
        self,
        entity_id: str,
        *,
        transitive: bool = True,
        max_hops: int = 8,
    ) -> HopChain:
        """Query who holds or owns *entity_id* (optionally climbing enclosing containers)."""
        ent = self._entities.get(entity_id)
        if ent is None or (ent.kind == EntityKind.ITEM and ent.quantity <= 0):
            return _unknown_chain(entity_id, "POSSESSOR")

        steps: list[HopStep] = []
        visited: set[str] = {entity_id}
        cur = ent

        while len(steps) < max(1, int(max_hops)):
            owner = cur.held_by if cur.held_by is not None else cur.owner_id
            if owner is not None:
                steps.append(
                    self._step_from_triple(
                        len(steps),
                        cur.entity_id,
                        "POSSESSOR",
                        owner,
                        "TRANSIENT",
                        default_tick=cur.updated_tick,
                    )
                )
                owner_ent = self._entities.get(owner)
                ans_val = owner_ent.proper_name if (owner_ent and owner_ent.proper_name) else owner
                return _make_chain(
                    query_entity=entity_id,
                    query_rel="POSSESSOR",
                    steps=steps,
                    answer_id=owner,
                    answer_value=ans_val,
                    known=True,
                )
            if not transitive or cur.location_id is None:
                break
            nxt_id = cur.location_id
            if nxt_id in visited:
                break
            visited.add(nxt_id)
            steps.append(
                self._step_from_triple(
                    len(steps),
                    cur.entity_id,
                    cur.location_rel,
                    nxt_id,
                    "TRANSIENT",
                    default_tick=cur.updated_tick,
                )
            )
            nxt = self._entities.get(nxt_id)
            if nxt is None:
                break
            cur = nxt

        return _unknown_chain(entity_id, "POSSESSOR")

    def query_locked_by(
        self,
        entity_id: str,
        *,
        transitive: bool = True,
        max_hops: int = 8,
    ) -> HopChain:
        """Query which agent locked *entity_id* or an enclosing container."""
        ent = self._entities.get(entity_id)
        if ent is None:
            return _unknown_chain(entity_id, "LOCKED_BY")

        steps: list[HopStep] = []
        visited: set[str] = {entity_id}
        cur = ent

        while len(steps) < max(1, int(max_hops)):
            if cur.is_locked and cur.locked_by is not None:
                steps.append(
                    self._step_from_triple(
                        len(steps),
                        cur.entity_id,
                        "LOCKED_BY",
                        cur.locked_by,
                        "TRANSIENT",
                        default_tick=cur.updated_tick,
                    )
                )
                locker_ent = self._entities.get(cur.locked_by)
                ans_val = (
                    locker_ent.proper_name
                    if (locker_ent and locker_ent.proper_name)
                    else cur.locked_by
                )
                return _make_chain(
                    query_entity=entity_id,
                    query_rel="LOCKED_BY",
                    steps=steps,
                    answer_id=cur.locked_by,
                    answer_value=ans_val,
                    known=True,
                )
            if not transitive or cur.location_id is None:
                break
            nxt_id = cur.location_id
            if nxt_id in visited:
                break
            visited.add(nxt_id)
            steps.append(
                self._step_from_triple(
                    len(steps),
                    cur.entity_id,
                    cur.location_rel,
                    nxt_id,
                    "TRANSIENT",
                    default_tick=cur.updated_tick,
                )
            )
            nxt = self._entities.get(nxt_id)
            if nxt is None:
                break
            cur = nxt

        return _unknown_chain(entity_id, "LOCKED_BY")

    def query_isa(
        self,
        entity_or_concept_id: str,
        *,
        target_concept: str | None = None,
        depth: int | None = None,
        transitive: bool = True,
        max_hops: int = 4,
    ) -> HopChain:
        """Query 1–4 hop taxonomic ``IS_A`` chain over world instance + seed ontology."""
        steps: list[HopStep] = []
        visited: set[str] = {entity_or_concept_id}
        ent = self._entities.get(entity_or_concept_id)
        if ent is not None:
            steps.append(
                self._step_from_triple(
                    0,
                    ent.entity_id,
                    "IS_A",
                    ent.concept_id,
                    "DEFINITIONAL",
                    default_tick=ent.created_tick,
                )
            )
            cur_cid: str | None = ent.concept_id
            visited.add(ent.concept_id)
            if target_concept is not None and ent.concept_id == target_concept:
                return _make_chain(
                    query_entity=entity_or_concept_id,
                    query_rel="IS_A",
                    steps=steps,
                    answer_id=ent.concept_id,
                    answer_value=ent.concept_id,
                    target_entity=target_concept,
                    known=True,
                )
            if not transitive or depth == 1:
                if target_concept is not None and ent.concept_id != target_concept:
                    return _unknown_chain(entity_or_concept_id, "IS_A", target_entity=target_concept)
                return _make_chain(
                    query_entity=entity_or_concept_id,
                    query_rel="IS_A",
                    steps=steps,
                    answer_id=ent.concept_id,
                    answer_value=ent.concept_id,
                    known=True,
                )
        elif entity_or_concept_id in self._ontology:
            cur_cid = entity_or_concept_id
        else:
            return _unknown_chain(entity_or_concept_id, "IS_A", target_entity=target_concept)

        hop_cap = int(depth) if depth is not None else max(1, int(max_hops))
        while cur_cid is not None and len(steps) < hop_cap:
            info = self._ontology.get(cur_cid)
            if info is None:
                break
            parent = info.get("parent_id")
            if parent is None or parent in visited:
                break
            visited.add(parent)
            steps.append(
                self._step_from_triple(
                    len(steps),
                    cur_cid,
                    "IS_A",
                    parent,
                    "DEFINITIONAL",
                    default_tick=0,
                )
            )
            cur_cid = parent
            if target_concept is not None and parent == target_concept:
                return _make_chain(
                    query_entity=entity_or_concept_id,
                    query_rel="IS_A",
                    steps=steps,
                    answer_id=parent,
                    answer_value=parent,
                    target_entity=target_concept,
                    known=True,
                )

        if target_concept is not None:
            return _unknown_chain(entity_or_concept_id, "IS_A", target_entity=target_concept)
        if not steps or (depth is not None and len(steps) < depth):
            return _unknown_chain(entity_or_concept_id, "IS_A")

        final_cid = steps[-1].dst_id
        return _make_chain(
            query_entity=entity_or_concept_id,
            query_rel="IS_A",
            steps=steps,
            answer_id=final_cid,
            answer_value=final_cid,
            known=True,
        )

    def query_property(
        self,
        entity_id: str,
        prop_kind: str | None = None,
        *,
        prop_concept: str | None = None,
        inherit: bool = True,
        max_hops: int = 4,
    ) -> HopChain:
        """Query direct or ontology-inherited ``HAS_PROP`` (``color``, ``size``, ``state``, or specific concept)."""
        ent = self._entities.get(entity_id)
        if ent is None:
            return _unknown_chain(entity_id, "HAS_PROP", target_entity=prop_concept)

        if prop_kind is not None:
            pk = prop_kind.strip().lower()
            if pk == "color":
                if ent.color is None:
                    return _unknown_chain(entity_id, "COLOR")
                step = self._step_from_triple(
                    0, entity_id, "HAS_PROP", ent.color, "DEFINITIONAL", ent.created_tick
                )
                return _make_chain(
                    query_entity=entity_id,
                    query_rel="HAS_PROP",
                    steps=(step,),
                    answer_id=ent.color,
                    answer_value=ent.color,
                    known=True,
                )
            if pk == "size":
                if ent.size is None:
                    return _unknown_chain(entity_id, "SIZE")
                step = self._step_from_triple(
                    0, entity_id, "HAS_PROP", ent.size, "DEFINITIONAL", ent.created_tick
                )
                return _make_chain(
                    query_entity=entity_id,
                    query_rel="HAS_PROP",
                    steps=(step,),
                    answer_id=ent.size,
                    answer_value=ent.size,
                    known=True,
                )
            if pk == "state":
                st = ent.state_concept
                if st is None:
                    return _unknown_chain(entity_id, "STATE")
                step = self._step_from_triple(
                    0, entity_id, "HAS_PROP", st, "TRANSIENT", ent.updated_tick
                )
                return _make_chain(
                    query_entity=entity_id,
                    query_rel="HAS_PROP",
                    steps=(step,),
                    answer_id=st,
                    answer_value=st,
                    known=True,
                )
            return _unknown_chain(entity_id, "HAS_PROP")

        # Direct property match
        if prop_concept is not None:
            if prop_concept in ent.intrinsic_properties:
                step = self._step_from_triple(
                    0, entity_id, "HAS_PROP", prop_concept, "DEFINITIONAL", ent.created_tick
                )
                return _make_chain(
                    query_entity=entity_id,
                    query_rel="HAS_PROP",
                    steps=(step,),
                    answer_id=prop_concept,
                    answer_value=prop_concept,
                    target_entity=prop_concept,
                    known=True,
                )
            if ent.state_concept == prop_concept:
                step = self._step_from_triple(
                    0, entity_id, "HAS_PROP", prop_concept, "TRANSIENT", ent.updated_tick
                )
                return _make_chain(
                    query_entity=entity_id,
                    query_rel="HAS_PROP",
                    steps=(step,),
                    answer_id=prop_concept,
                    answer_value=prop_concept,
                    target_entity=prop_concept,
                    known=True,
                )
            if not inherit:
                return _unknown_chain(entity_id, "HAS_PROP", target_entity=prop_concept)

            # Climb IS_A chain searching for inherited default_props (2..max_hops)
            steps = [
                self._step_from_triple(
                    0, entity_id, "IS_A", ent.concept_id, "DEFINITIONAL", ent.created_tick
                )
            ]
            cur_cid: str | None = ent.concept_id
            visited: set[str] = {entity_id, ent.concept_id}
            while cur_cid is not None and len(steps) < max(2, int(max_hops)):
                info = self._ontology.get(cur_cid)
                if info is None:
                    break
                if prop_concept in info.get("default_props", ()):
                    steps.append(
                        self._step_from_triple(
                            len(steps), cur_cid, "HAS_PROP", prop_concept, "DEFINITIONAL", 0
                        )
                    )
                    return _make_chain(
                        query_entity=entity_id,
                        query_rel="HAS_PROP",
                        steps=steps,
                        answer_id=prop_concept,
                        answer_value=prop_concept,
                        target_entity=prop_concept,
                        known=True,
                    )
                parent = info.get("parent_id")
                if parent is None or parent in visited:
                    break
                visited.add(parent)
                steps.append(
                    self._step_from_triple(len(steps), cur_cid, "IS_A", parent, "DEFINITIONAL", 0)
                )
                cur_cid = parent
            return _unknown_chain(entity_id, "HAS_PROP", target_entity=prop_concept)

        # Unspecified property: prefer dynamic container state, then color, then size, then extra props.
        if ent.state_concept is not None:
            return self.query_property(entity_id, "state")
        if ent.color is not None:
            return self.query_property(entity_id, "color")
        if ent.size is not None:
            return self.query_property(entity_id, "size")
        if ent.properties:
            p0 = ent.properties[0]
            step = self._step_from_triple(
                0, entity_id, "HAS_PROP", p0, "DEFINITIONAL", ent.created_tick
            )
            return _make_chain(
                query_entity=entity_id,
                query_rel="HAS_PROP",
                steps=(step,),
                answer_id=p0,
                answer_value=p0,
                known=True,
            )
        return _unknown_chain(entity_id, "HAS_PROP")

    def query_quantity(self, entity_id: str) -> HopChain:
        """Query the current integer quantity of an item entity."""
        ent = self._entities.get(entity_id)
        if ent is None or ent.kind != EntityKind.ITEM:
            return _unknown_chain(entity_id, "QUANTITY")
        tok = _quantity_to_token(ent.quantity)
        step = self._step_from_triple(0, entity_id, "QUANTITY", tok, "TRANSIENT", ent.updated_tick)
        return _make_chain(
            query_entity=entity_id,
            query_rel="QUANTITY",
            steps=(step,),
            answer_id=tok,
            answer_value=ent.quantity,
            known=True,
        )

    def query_count(
        self,
        *,
        location_id: str | None = None,
        concept_id: str | None = None,
        color: str | None = None,
        size: str | None = None,
        recursive: bool = True,
        include_closed: bool = True,
    ) -> int:
        """Read-only ground-truth count helper (does not increment ``tick``)."""
        total, _ = self._compute_count(
            location_id=location_id,
            concept_id=concept_id,
            color=color,
            size=size,
            recursive=recursive,
            include_closed=include_closed,
        )
        return total

    def query_contents(
        self,
        location_id: str,
        *,
        recursive: bool = False,
        include_closed: bool = True,
    ) -> tuple[WorldEntity, ...]:
        """Return entities located inside/on *location_id* (or held by an agent)."""
        if location_id not in self._entities:
            return ()
        by_loc, by_holder = _build_children_map(self._entities)
        out: list[WorldEntity] = []
        queue: deque[str] = deque([location_id])
        visited: set[str] = {location_id}
        while queue:
            cur_id = queue.popleft()
            cur = self._entities[cur_id]
            cur_closed = (
                not include_closed
                and cur.kind == EntityKind.CONTAINER
                and (not cur.is_open or cur.is_locked)
            )
            children = (
                by_holder.get(cur_id, ())
                if cur.kind == EntityKind.AGENT
                else by_loc.get(cur_id, ())
            )
            for ent in children:
                eid = ent.entity_id
                if eid in visited:
                    continue
                if cur_closed and ent.location_rel == SpatialRel.AT_IN.value:
                    continue
                if ent.kind == EntityKind.ITEM and ent.quantity <= 0:
                    continue
                out.append(ent)
                if recursive and ent.kind in {EntityKind.CONTAINER, EntityKind.SURFACE}:
                    visited.add(eid)
                    queue.append(eid)
        return tuple(out)

    def query(
        self,
        entity_id: str,
        rel_type: str = "AT_IN",
        *,
        target_entity: str | None = None,
        transitive: bool = True,
        max_hops: int = 4,
    ) -> HopChain:
        """Unified read-only multi-hop query returning a :class:`HopChain` (``known=False`` on UNKNOWN)."""
        rel_up = str(rel_type).strip().upper()
        if rel_up in SPATIAL_REL_NAMES or rel_up == "LOCATION":
            return self.query_location(
                entity_id,
                transitive=transitive,
                target_entity=target_entity,
                max_hops=max_hops,
            )
        if rel_up in {"POSSESSOR", "OWNER", "HELD_BY"}:
            return self.query_owner(entity_id, transitive=transitive, max_hops=max_hops)
        if rel_up == "LOCKED_BY":
            return self.query_locked_by(entity_id, transitive=transitive, max_hops=max_hops)
        if rel_up == "IS_A":
            return self.query_isa(
                entity_id,
                target_concept=target_entity,
                transitive=transitive,
                max_hops=max_hops,
            )
        if rel_up == "HAS_PROP":
            return self.query_property(
                entity_id,
                prop_concept=target_entity,
                inherit=transitive,
                max_hops=max_hops,
            )
        if rel_up in {"COLOR", "SIZE", "STATE"}:
            return self.query_property(entity_id, prop_kind=rel_up.lower())
        if rel_up == "QUANTITY":
            return self.query_quantity(entity_id)
        return _unknown_chain(entity_id, rel_up, target_entity=target_entity)
