"""Language-neutral SemanticFrame / BinGraph export and snapshot mixin for :class:`MiniWorld`."""

from __future__ import annotations

from collections.abc import Collection
from dataclasses import replace
from typing import Any

from src.env.world.models import HopChain, TickRecord, WorldEntity, WorldFact
from src.env.world.ontology import (
    _NUMERAL_CONCEPT_TO_INT,
    SPATIAL_REL_NAMES,
    SPATIAL_REL_TO_CONCEPT,
    UNCOUNTABLE_CONCEPTS,
    EntityKind,
    _humanize_unknown_id,
    _token_to_quantity,
    _validate_identifier,
)
from src.representation.frames import (
    FrameArgument,
    FrameEntity,
    SemanticFrame,
    validate_frame,
)
from src.representation.graph import (
    BinGraph,
    EdgeType,
    Intent,
    Lang,
    ModifierFlag,
    NodeKind,
    validate_bin_graph,
)

__all__ = ["_WorldFramesExportMixin"]


class _WorldFramesExportMixin:
    """Mixin exporting world facts, queries, answers, and states to neutral frames & BinGraphs."""

    def entity_to_frame_entity(
        self,
        entity_or_id: WorldEntity | str,
        *,
        modifiers: int = ModifierFlag.DEF,
        include_props: bool = True,
        exclude_props: Collection[str] = (),
        include_quantity: bool = False,
        include_entity_meta: bool = False,
    ) -> FrameEntity:
        """Convert a :class:`WorldEntity`, entity ID, or seed concept ID into a :class:`FrameEntity`."""
        if isinstance(entity_or_id, WorldEntity):
            ent: WorldEntity | None = entity_or_id
            raw_id = entity_or_id.entity_id
        else:
            raw_id = str(entity_or_id)
            ent = self._entities.get(raw_id)

        excl = set(exclude_props)

        if ent is not None:
            meta: tuple[tuple[str, str], ...] = (
                (("entity_id", ent.entity_id),) if include_entity_meta else ()
            )
            if ent.kind == EntityKind.AGENT and ent.proper_name:
                return FrameEntity(
                    concept_id=ent.concept_id,
                    kind=NodeKind.ENTITY,
                    modifiers=ModifierFlag.NONE,
                    literal_value=ent.proper_name,
                    metadata=meta,
                )
            props: tuple[str, ...] = ()
            if include_props:
                props = tuple(
                    p
                    for p in (ent.size, ent.color)
                    if p is not None and p not in excl
                )
            qty_str: str | None = str(ent.quantity) if include_quantity else None
            mods = int(modifiers)
            if include_quantity:
                mods &= ~int(ModifierFlag.DEF | ModifierFlag.INDEF)
                if ent.quantity != 1 and ent.concept_id not in UNCOUNTABLE_CONCEPTS:
                    mods |= int(ModifierFlag.PLURAL)
            return FrameEntity(
                concept_id=ent.concept_id,
                kind=NodeKind.ENTITY,
                modifiers=mods,
                properties=props,
                quantity=qty_str,
                literal_value=ent.proper_name,
                metadata=meta,
            )

        # Known seed concept ID
        if raw_id.startswith("CONCEPT:"):
            _validate_identifier(raw_id, "concept_id")
            onto = self._ontology.get(raw_id)
            onto_type = onto["onto_type"] if onto is not None else "ENTITY"
            if onto_type in {"COLOR", "SIZE", "STATE", "PROPERTY"}:
                return FrameEntity(concept_id=raw_id, kind=NodeKind.PROPERTY)
            if onto_type == "QUANTITY":
                num_val = _NUMERAL_CONCEPT_TO_INT.get(raw_id)
                return FrameEntity(
                    concept_id=raw_id,
                    kind=NodeKind.QUANTITY,
                    literal_value=str(num_val) if num_val is not None else None,
                )
            c_mods = (
                ModifierFlag.NONE
                if raw_id in UNCOUNTABLE_CONCEPTS
                else int(modifiers)
            )
            return FrameEntity(concept_id=raw_id, kind=NodeKind.ENTITY, modifiers=c_mods)

        # Unregistered entity (e.g. UNKNOWN query target): keep surface clean with no raw prefix.
        return FrameEntity(
            concept_id=None,
            kind=NodeKind.ENTITY,
            modifiers=ModifierFlag.NONE,
            literal_value=_humanize_unknown_id(raw_id),
        )

    def _validate_out_frame(self, frame: SemanticFrame) -> SemanticFrame:
        validate_frame(
            frame,
            max_entity_slots=self._structure_cfg.max_entity_slots,
            max_frame_depth=self._structure_cfg.max_frame_depth,
        )
        return frame

    def _frame_to_validated_graph(self, frame: SemanticFrame) -> BinGraph:
        graph = frame.to_bin_graph(
            max_entity_slots=self._structure_cfg.max_entity_slots,
            max_frame_depth=self._structure_cfg.max_frame_depth,
        )
        validate_bin_graph(graph, max_entity_slots=self._structure_cfg.max_entity_slots)
        return graph

    def fact_to_frame(
        self,
        fact: WorldFact,
        *,
        source_lang: Lang | None = None,
        target_lang: Lang | None = None,
        include_entity_meta: bool = False,
    ) -> SemanticFrame:
        """Convert a :class:`WorldFact` to a language-neutral, validated :class:`SemanticFrame`."""
        rel = fact.rel_type.upper()
        pred_mods = ModifierFlag.NEG if fact.polarity == -1 else ModifierFlag.NONE

        if rel in SPATIAL_REL_TO_CONCEPT:
            src_fe = self.entity_to_frame_entity(
                fact.src_id, include_entity_meta=include_entity_meta
            )
            dst_fe = self.entity_to_frame_entity(
                fact.dst_id, include_entity_meta=include_entity_meta
            )
            frame = SemanticFrame(
                intent=Intent.ASSERT,
                predicate=SPATIAL_REL_TO_CONCEPT[rel],
                predicate_modifiers=pred_mods,
                arguments=(
                    FrameArgument(EdgeType.THEME, src_fe),
                    FrameArgument(EdgeType.LOCATION, dst_fe),
                ),
                source_lang=source_lang,
                target_lang=target_lang,
            )
            return self._validate_out_frame(frame)

        if rel == "POSSESSOR":
            theme_fe = self.entity_to_frame_entity(
                fact.src_id, include_entity_meta=include_entity_meta
            )
            poss_fe = self.entity_to_frame_entity(
                fact.dst_id, include_entity_meta=include_entity_meta
            )
            frame = SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:have",
                predicate_modifiers=pred_mods,
                arguments=(
                    FrameArgument(EdgeType.POSSESSOR, poss_fe),
                    FrameArgument(EdgeType.THEME, theme_fe),
                ),
                source_lang=source_lang,
                target_lang=target_lang,
            )
            return self._validate_out_frame(frame)

        if rel == "IS_A":
            src_mods = (
                ModifierFlag.DEF if fact.src_id in self._entities else ModifierFlag.INDEF
            )
            src_fe = self.entity_to_frame_entity(
                fact.src_id,
                modifiers=src_mods,
                include_entity_meta=include_entity_meta,
            )
            dst_fe = self.entity_to_frame_entity(
                fact.dst_id,
                modifiers=ModifierFlag.INDEF,
                include_entity_meta=False,
            )
            frame = SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:be",
                predicate_modifiers=pred_mods,
                arguments=(
                    FrameArgument(EdgeType.THEME, src_fe),
                    FrameArgument(EdgeType.IS_A, dst_fe),
                ),
                source_lang=source_lang,
                target_lang=target_lang,
            )
            return self._validate_out_frame(frame)

        if rel == "HAS_PROP":
            src_mods = (
                ModifierFlag.DEF if fact.src_id in self._entities else ModifierFlag.INDEF
            )
            src_fe = self.entity_to_frame_entity(
                fact.src_id,
                modifiers=src_mods,
                exclude_props=(fact.dst_id,),
                include_entity_meta=include_entity_meta,
            )
            prop_fe = FrameEntity(concept_id=fact.dst_id, kind=NodeKind.PROPERTY)
            frame = SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:be",
                predicate_modifiers=pred_mods,
                arguments=(
                    FrameArgument(EdgeType.THEME, src_fe),
                    FrameArgument(EdgeType.HAS_PROP, prop_fe),
                ),
                source_lang=source_lang,
                target_lang=target_lang,
            )
            return self._validate_out_frame(frame)

        if rel == "QUANTITY":
            qty_val = _token_to_quantity(fact.dst_id)
            qty_int = 0 if qty_val is None else qty_val
            ent = self._entities.get(fact.src_id)
            if ent is not None:
                view_ent = replace(ent, quantity=qty_int)
                theme_fe = self.entity_to_frame_entity(
                    view_ent,
                    include_quantity=True,
                    include_entity_meta=include_entity_meta,
                )
            else:
                theme_fe = FrameEntity(
                    concept_id=fact.src_id if fact.src_id.startswith("CONCEPT:") else "CONCEPT:object",
                    kind=NodeKind.ENTITY,
                    modifiers=ModifierFlag.PLURAL if qty_int != 1 else ModifierFlag.NONE,
                    quantity=str(qty_int),
                )
            args_list = [FrameArgument(EdgeType.THEME, theme_fe)]
            if ent is not None and ent.location_id is not None and ent.location_id in self._entities:
                args_list.append(
                    FrameArgument(
                        EdgeType.LOCATION,
                        self.entity_to_frame_entity(
                            self._entities[ent.location_id],
                            include_entity_meta=include_entity_meta,
                        ),
                    )
                )
            frame = SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:exist",
                predicate_modifiers=pred_mods,
                arguments=tuple(args_list),
                source_lang=source_lang,
                target_lang=target_lang,
            )
            return self._validate_out_frame(frame)

        if rel == "LOCKED_BY":
            patient_fe = self.entity_to_frame_entity(
                fact.src_id, include_entity_meta=include_entity_meta
            )
            agent_fe = self.entity_to_frame_entity(
                fact.dst_id, include_entity_meta=include_entity_meta
            )
            frame = SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:lock",
                predicate_modifiers=pred_mods,
                arguments=(
                    FrameArgument(EdgeType.AGENT, agent_fe),
                    FrameArgument(EdgeType.PATIENT, patient_fe),
                ),
                source_lang=source_lang,
                target_lang=target_lang,
            )
            return self._validate_out_frame(frame)

        raise ValueError(f"Unsupported WorldFact rel_type for SemanticFrame export: {fact.rel_type!r}")

    def fact_to_bin_graph(
        self,
        fact: WorldFact,
        *,
        source_lang: Lang | None = None,
        target_lang: Lang | None = None,
        include_entity_meta: bool = False,
    ) -> BinGraph:
        """Convert a :class:`WorldFact` to a validated, language-neutral :class:`BinGraph`."""
        return self._frame_to_validated_graph(
            self.fact_to_frame(
                fact,
                source_lang=source_lang,
                target_lang=target_lang,
                include_entity_meta=include_entity_meta,
            )
        )

    def query_to_frame(
        self,
        entity_id: str,
        rel_type: str = "AT_IN",
        *,
        target_entity: str | None = None,
        location_id: str | None = None,
        source_lang: Lang | None = None,
        target_lang: Lang | None = None,
        include_entity_meta: bool = False,
    ) -> SemanticFrame:
        """Build a language-neutral ``ASK_WH`` (or ``ASK_YN`` when *target_entity* set for check) frame."""
        rel_up = str(rel_type).strip().upper()
        qvar = FrameEntity(kind=NodeKind.QUERY_VAR, is_query=True)

        if rel_up in SPATIAL_REL_NAMES or rel_up == "LOCATION":
            pred = SPATIAL_REL_TO_CONCEPT.get(rel_up, "CONCEPT:at_in")
            theme_fe = self.entity_to_frame_entity(
                entity_id, include_entity_meta=include_entity_meta
            )
            if target_entity is not None:
                loc_fe = self.entity_to_frame_entity(
                    target_entity, include_entity_meta=include_entity_meta
                )
                return self._validate_out_frame(
                    SemanticFrame(
                        intent=Intent.ASK_YN,
                        predicate=pred,
                        arguments=(
                            FrameArgument(EdgeType.THEME, theme_fe),
                            FrameArgument(EdgeType.LOCATION, loc_fe),
                        ),
                        source_lang=source_lang,
                        target_lang=target_lang,
                    )
                )
            return self._validate_out_frame(
                SemanticFrame(
                    intent=Intent.ASK_WH,
                    predicate=pred,
                    arguments=(
                        FrameArgument(EdgeType.THEME, theme_fe),
                        FrameArgument(EdgeType.LOCATION, qvar),
                    ),
                    source_lang=source_lang,
                    target_lang=target_lang,
                )
            )

        if rel_up in {"POSSESSOR", "OWNER", "HELD_BY"}:
            theme_fe = self.entity_to_frame_entity(
                entity_id, include_entity_meta=include_entity_meta
            )
            return self._validate_out_frame(
                SemanticFrame(
                    intent=Intent.ASK_WH,
                    predicate="CONCEPT:have",
                    arguments=(
                        FrameArgument(EdgeType.POSSESSOR, qvar),
                        FrameArgument(EdgeType.THEME, theme_fe),
                    ),
                    source_lang=source_lang,
                    target_lang=target_lang,
                )
            )

        if rel_up == "LOCKED_BY":
            patient_fe = self.entity_to_frame_entity(
                entity_id, include_entity_meta=include_entity_meta
            )
            return self._validate_out_frame(
                SemanticFrame(
                    intent=Intent.ASK_WH,
                    predicate="CONCEPT:lock",
                    arguments=(
                        FrameArgument(EdgeType.AGENT, qvar),
                        FrameArgument(EdgeType.PATIENT, patient_fe),
                    ),
                    source_lang=source_lang,
                    target_lang=target_lang,
                )
            )

        if rel_up == "IS_A":
            src_mods = ModifierFlag.DEF if entity_id in self._entities else ModifierFlag.INDEF
            theme_fe = self.entity_to_frame_entity(
                entity_id, modifiers=src_mods, include_entity_meta=include_entity_meta
            )
            return self._validate_out_frame(
                SemanticFrame(
                    intent=Intent.ASK_WH,
                    predicate="CONCEPT:be",
                    arguments=(
                        FrameArgument(EdgeType.THEME, theme_fe),
                        FrameArgument(EdgeType.IS_A, qvar),
                    ),
                    source_lang=source_lang,
                    target_lang=target_lang,
                )
            )

        if rel_up in {"HAS_PROP", "COLOR", "SIZE", "STATE"}:
            ent = self._entities.get(entity_id)
            excl: list[str] = []
            if ent is not None:
                if rel_up == "COLOR" and ent.color is not None:
                    excl.append(ent.color)
                elif rel_up == "SIZE" and ent.size is not None:
                    excl.append(ent.size)
            if target_entity is not None:
                excl.append(target_entity)
            theme_fe = self.entity_to_frame_entity(
                entity_id,
                exclude_props=excl,
                include_entity_meta=include_entity_meta,
            )
            if target_entity is not None and rel_up == "HAS_PROP":
                return self._validate_out_frame(
                    SemanticFrame(
                        intent=Intent.ASK_YN,
                        predicate="CONCEPT:be",
                        arguments=(
                            FrameArgument(EdgeType.THEME, theme_fe),
                            FrameArgument(
                                EdgeType.HAS_PROP,
                                FrameEntity(concept_id=target_entity, kind=NodeKind.PROPERTY),
                            ),
                        ),
                        source_lang=source_lang,
                        target_lang=target_lang,
                    )
                )
            return self._validate_out_frame(
                SemanticFrame(
                    intent=Intent.ASK_WH,
                    predicate="CONCEPT:be",
                    arguments=(
                        FrameArgument(EdgeType.THEME, theme_fe),
                        FrameArgument(EdgeType.HAS_PROP, qvar),
                    ),
                    source_lang=source_lang,
                    target_lang=target_lang,
                )
            )

        if rel_up == "QUANTITY":
            ent = self._entities.get(entity_id)
            t_mods = (
                ModifierFlag.NONE
                if (ent is not None and ent.concept_id in UNCOUNTABLE_CONCEPTS)
                else ModifierFlag.PLURAL
            )
            theme_fe = self.entity_to_frame_entity(
                entity_id, modifiers=t_mods, include_entity_meta=include_entity_meta
            )
            loc_target = location_id
            if loc_target is None and ent is not None:
                loc_target = ent.location_id
            args_list = [
                FrameArgument(EdgeType.QUANTITY, qvar),
                FrameArgument(EdgeType.THEME, theme_fe),
            ]
            pred = "CONCEPT:exist"
            if loc_target is not None and loc_target in self._entities:
                pred = "CONCEPT:at_in"
                args_list.append(
                    FrameArgument(
                        EdgeType.LOCATION,
                        self.entity_to_frame_entity(
                            self._entities[loc_target],
                            include_entity_meta=include_entity_meta,
                        ),
                    )
                )
            return self._validate_out_frame(
                SemanticFrame(
                    intent=Intent.ASK_WH,
                    predicate=pred,
                    arguments=tuple(args_list),
                    source_lang=source_lang,
                    target_lang=target_lang,
                )
            )

        # Unknown relation -> still construct a valid ASK_WH frame whose answer maps to ABSTAIN.
        theme_fe = self.entity_to_frame_entity(
            entity_id, include_entity_meta=include_entity_meta
        )
        return self._validate_out_frame(
            SemanticFrame(
                intent=Intent.ASK_WH,
                predicate="CONCEPT:be",
                arguments=(
                    FrameArgument(EdgeType.THEME, theme_fe),
                    FrameArgument(EdgeType.HAS_PROP, qvar),
                ),
                source_lang=source_lang,
                target_lang=target_lang,
            )
        )

    def query_to_bin_graph(
        self,
        entity_id: str,
        rel_type: str = "AT_IN",
        *,
        target_entity: str | None = None,
        location_id: str | None = None,
        source_lang: Lang | None = None,
        target_lang: Lang | None = None,
        include_entity_meta: bool = False,
    ) -> BinGraph:
        """Convert a world query to a validated, language-neutral :class:`BinGraph`."""
        return self._frame_to_validated_graph(
            self.query_to_frame(
                entity_id,
                rel_type,
                target_entity=target_entity,
                location_id=location_id,
                source_lang=source_lang,
                target_lang=target_lang,
                include_entity_meta=include_entity_meta,
            )
        )

    def answer_to_frame(
        self,
        chain: HopChain,
        *,
        source_lang: Lang | None = None,
        target_lang: Lang | None = None,
        include_entity_meta: bool = False,
    ) -> SemanticFrame:
        """Convert a :class:`HopChain` into a validated answer frame (``Intent.ABSTAIN`` if unknown)."""
        if not chain.known or chain.answer_id is None:
            return self._validate_out_frame(
                SemanticFrame(
                    intent=Intent.ABSTAIN,
                    source_lang=source_lang,
                    target_lang=target_lang,
                )
            )

        rel_up = chain.query_rel.upper()
        if rel_up == "LOCATION":
            rel_up = "AT_IN"
        elif rel_up in {"OWNER", "HELD_BY"}:
            rel_up = "POSSESSOR"
        elif rel_up in {"COLOR", "SIZE", "STATE"}:
            rel_up = "HAS_PROP"

        if isinstance(chain.answer_value, bool):
            dst = chain.target_entity or chain.answer_id
            polarity = 1 if chain.answer_value else -1
            deduced = WorldFact(
                src_id=chain.query_entity,
                rel_type=rel_up if rel_up in SPATIAL_REL_NAMES else "AT_IN",
                dst_id=dst,
                fact_kind="TRANSIENT",
                valid_from_tick=self._tick,
                polarity=polarity,
            )
            return self.fact_to_frame(
                deduced,
                source_lang=source_lang,
                target_lang=target_lang,
                include_entity_meta=include_entity_meta,
            )

        fact_kind = "DEFINITIONAL" if rel_up == "IS_A" else "TRANSIENT"
        deduced = WorldFact(
            src_id=chain.query_entity,
            rel_type=rel_up,
            dst_id=chain.answer_id,
            fact_kind=fact_kind,
            valid_from_tick=self._tick,
            polarity=1,
        )
        return self.fact_to_frame(
            deduced,
            source_lang=source_lang,
            target_lang=target_lang,
            include_entity_meta=include_entity_meta,
        )

    def answer_to_bin_graph(
        self,
        chain: HopChain,
        *,
        source_lang: Lang | None = None,
        target_lang: Lang | None = None,
        include_entity_meta: bool = False,
    ) -> BinGraph:
        """Convert a :class:`HopChain` answer to a validated :class:`BinGraph`."""
        return self._frame_to_validated_graph(
            self.answer_to_frame(
                chain,
                source_lang=source_lang,
                target_lang=target_lang,
                include_entity_meta=include_entity_meta,
            )
        )

    def state_to_frames(
        self,
        *,
        fact_kind: str | None = None,
        include_ontology: bool = False,
        source_lang: Lang | None = None,
        target_lang: Lang | None = None,
        include_entity_meta: bool = False,
    ) -> tuple[SemanticFrame, ...]:
        """Export every active fact in the world as a validated :class:`SemanticFrame`."""
        return tuple(
            self.fact_to_frame(
                f,
                source_lang=source_lang,
                target_lang=target_lang,
                include_entity_meta=include_entity_meta,
            )
            for f in self.get_active_facts(
                fact_kind=fact_kind, include_ontology=include_ontology
            )
        )

    def state_to_bin_graphs(
        self,
        *,
        fact_kind: str | None = None,
        include_ontology: bool = False,
        source_lang: Lang | None = None,
        target_lang: Lang | None = None,
        include_entity_meta: bool = False,
    ) -> tuple[BinGraph, ...]:
        """Export every active fact in the world as a validated :class:`BinGraph`."""
        return tuple(
            self._frame_to_validated_graph(fr)
            for fr in self.state_to_frames(
                fact_kind=fact_kind,
                include_ontology=include_ontology,
                source_lang=source_lang,
                target_lang=target_lang,
                include_entity_meta=include_entity_meta,
            )
        )

    def event_to_frame(
        self,
        record: TickRecord,
        *,
        source_lang: Lang | None = None,
        target_lang: Lang | None = None,
    ) -> SemanticFrame | None:
        """Return the validated :class:`SemanticFrame` for an accepted :class:`TickRecord`."""
        if record.event_frame is None:
            return None
        fr = record.event_frame
        if source_lang != fr.source_lang or target_lang != fr.target_lang:
            fr = replace(fr, source_lang=source_lang, target_lang=target_lang)
        return self._validate_out_frame(fr)

    def snapshot(self) -> dict[str, Any]:
        """Return a deterministic, JSON-serializable snapshot of the complete world state."""
        return {
            "seed": self._seed,
            "episode_id": self._episode_id,
            "tick": self._tick,
            "done": self._done,
            "active_agent_id": self._active_agent_id,
            "entities": {
                eid: self._entities[eid].to_dict() for eid in sorted(self._entities)
            },
            "facts": [f.to_dict() for f in self.get_active_facts()],
            "history_len": len(self._history),
        }
