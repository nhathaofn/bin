"""Level 0-3 curriculum generation helpers and :class:`_LevelsMixin`."""

from __future__ import annotations

import random
from collections import Counter
from collections.abc import Callable, Collection, Sequence
from contextlib import nullcontext
from typing import TYPE_CHECKING, Any

from src.config import ModelConfig
from src.env.curriculum.catalogs import (
    _ACTION_SPECS,
    _ANIMATE_AGENTS,
    _COMP_ACTION_AGENTS,
    _COMP_ACTION_TRIPLES_BY_PRED,
    _COMP_CONTAINERS_IN,
    _COMP_MOD_PROPS,
    _COMP_SPATIAL_ENTITIES,
    _COMP_SURFACES_OTHER,
    _INTRANSITIVE_SPECS,
    _IRREGULAR_PLURAL_AGENTS,
    _L0_COUNT_ITEMS,
    _L0_COUNT_LOCATIONS,
    _L0_NEG_ISA_PAIRS,
    _L0_PROP_PAIRS,
    _L0_WORD_CONCEPTS,
    _MOTION_GOAL_SPECS,
    _MOTION_SOURCE_SPECS,
    _NUMERAL_CONCEPTS,
    _PROPER_NAMES,
    _SPATIAL_PREDS,
    _UNCOUNTABLE_OBJS,
    DEFAULT_UNKNOWN_BOUNDS,
    DEFAULT_VARIATION_BOUNDS,
)
from src.env.curriculum.models import (
    BilingualPair,
    ContextTurn,
    CurriculumExample,
    MLCEpisode,
    _canonical_proposition_key,
    _canonical_qa_key,
    _ComboSpec,
    _compute_bounded_quota,
    _derive_seed,
    _extract_frame_combo_triples,
)
from src.env.mini_world import (
    HopChain,
    MiniWorld,
    MultiHopScenario,
    create_multihop_scenario,
)
from src.representation.frames import FrameArgument, FrameEntity, SemanticFrame, SubClause
from src.representation.graph import EdgeType, Intent, Lang, ModifierFlag, NodeKind
from src.representation.surface_common import scoped_store_cache

if TYPE_CHECKING:
    from src.memory.store import MemoryStore


_SKIPPED_ISA_PARENTS = frozenset(
    {
        "CONCEPT:thing",
        "CONCEPT:relation",
        "CONCEPT:event",
        "CONCEPT:property",
        "CONCEPT:abstract",
    }
)
_SKIPPED_ISA_ONTO = frozenset(
    {
        "FUNCTION",
        "QUANTITY",
        "RELATION",
        "EVENT",
        "PROPERTY",
        "COLOR",
        "SIZE",
        "STATE",
    }
)
_IRREG_PLURAL_PREDS = frozenset(
    {
        "CONCEPT:eat",
        "CONCEPT:drink",
        "CONCEPT:see",
        "CONCEPT:like",
        "CONCEPT:find",
    }
)
_COLORABLE_L1_LOCS = frozenset(
    {
        "CONCEPT:box",
        "CONCEPT:bag",
        "CONCEPT:cabinet",
        "CONCEPT:table",
        "CONCEPT:chair",
    }
)
_L1_MOD_SCHEDULE: tuple[tuple[str, int], ...] = (
    ("pres_3sg", 0),
    ("pres_neg", int(ModifierFlag.NEG)),
    ("past_irreg", int(ModifierFlag.PAST)),
    ("past_neg", int(ModifierFlag.PAST | ModifierFlag.NEG)),
    ("prog_pos", int(ModifierFlag.PROG)),
    ("prog_neg", int(ModifierFlag.PROG | ModifierFlag.NEG)),
    ("fut_pos", int(ModifierFlag.FUT)),
    ("fut_neg", int(ModifierFlag.FUT | ModifierFlag.NEG)),
    ("perf_neg_chua", int(ModifierFlag.PERF | ModifierFlag.NEG)),
    ("modal_can", int(ModifierFlag.CAN)),
    ("modal_can_neg", int(ModifierFlag.CAN | ModifierFlag.NEG)),
    ("modal_must", int(ModifierFlag.MUST)),
    ("modal_should", int(ModifierFlag.SHOULD)),
    ("modal_want", int(ModifierFlag.WANT)),
)
_L1_MOD_NAME_BY_FLAG: dict[int, str] = {flag: name for name, flag in _L1_MOD_SCHEDULE}
_L1_TRANSFER_ITEMS: tuple[str, ...] = (
    "CONCEPT:key",
    "CONCEPT:book",
    "CONCEPT:apple",
    "CONCEPT:orange",
    "CONCEPT:pen",
    "CONCEPT:ball",
    "CONCEPT:cup",
    "CONCEPT:watch_obj",
)
_L1_POSS_THEMES: tuple[str, ...] = (
    "CONCEPT:key",
    "CONCEPT:book",
    "CONCEPT:watch_obj",
    "CONCEPT:bat_stick",
    "CONCEPT:glass_cup",
    "CONCEPT:scale_obj",
    "CONCEPT:card",
    "CONCEPT:phone",
)
_L1_PROP_POLY_PAIRS: tuple[tuple[str, str], ...] = (
    ("CONCEPT:box", "CONCEPT:light_weight"),
    ("CONCEPT:room", "CONCEPT:bright"),
    ("CONCEPT:ice", "CONCEPT:cold"),
    ("CONCEPT:stone", "CONCEPT:hard"),
    ("CONCEPT:sugar", "CONCEPT:sweet"),
    ("CONCEPT:copper", "CONCEPT:hard"),
    ("CONCEPT:apple", "CONCEPT:ripe"),
    ("CONCEPT:rice", "CONCEPT:cooked"),
    ("CONCEPT:bag", "CONCEPT:blue"),
    ("CONCEPT:cup", "CONCEPT:green"),
    ("CONCEPT:box", "CONCEPT:orange_color"),
    ("CONCEPT:orange", "CONCEPT:sweet"),
    ("CONCEPT:glass_mat", "CONCEPT:hard"),
    ("CONCEPT:door", "CONCEPT:open_adj"),
    ("CONCEPT:window", "CONCEPT:closed_adj"),
    ("CONCEPT:table", "CONCEPT:clean_adj"),
    ("CONCEPT:school", "CONCEPT:near_adj"),
)
_ST_ROOMS: tuple[str, ...] = (
    "CONCEPT:kitchen",
    "CONCEPT:bedroom",
    "CONCEPT:living_room",
    "CONCEPT:bathroom",
    "CONCEPT:garden",
    "CONCEPT:house",
    "CONCEPT:school",
    "CONCEPT:library",
)
_ST_ITEMS: tuple[str, ...] = (
    "CONCEPT:key",
    "CONCEPT:book",
    "CONCEPT:notebook",
    "CONCEPT:pen",
    "CONCEPT:ball",
    "CONCEPT:watch_obj",
    "CONCEPT:phone",
    "CONCEPT:lamp",
    "CONCEPT:cup",
    "CONCEPT:bowl",
    "CONCEPT:card",
    "CONCEPT:knife",
    "CONCEPT:clock",
    "CONCEPT:bottle",
)
_ST_COLORS: tuple[str, ...] = (
    "CONCEPT:red",
    "CONCEPT:blue",
    "CONCEPT:green",
    "CONCEPT:yellow",
    "CONCEPT:white",
    "CONCEPT:black",
    "CONCEPT:brown",
    "CONCEPT:orange_color",
)
_ST_CONT_COLORS: tuple[str, ...] = (
    "CONCEPT:red",
    "CONCEPT:blue",
    "CONCEPT:green",
    "CONCEPT:yellow",
    "CONCEPT:white",
    "CONCEPT:brown",
)
_UNK_ITEMS: tuple[str, ...] = (
    "CONCEPT:key",
    "CONCEPT:watch_obj",
    "CONCEPT:phone",
    "CONCEPT:lamp",
    "CONCEPT:notebook",
    "CONCEPT:pocket_notebook",
    "CONCEPT:scale_obj",
    "CONCEPT:clock",
    "CONCEPT:knife",
    "CONCEPT:card",
    "CONCEPT:pen",
    "CONCEPT:ball",
    "CONCEPT:car",
    "CONCEPT:computer",
    "CONCEPT:bottle",
    "CONCEPT:bowl",
    "CONCEPT:cat",
    "CONCEPT:bird",
    "CONCEPT:penguin",
    "CONCEPT:wolf",
)
_MH_CONFIGS: tuple[tuple[str, int], ...] = (
    ("spatial", 2),
    ("spatial", 3),
    ("spatial", 4),
    ("ownership", 2),
    ("ownership", 3),
    ("ownership", 4),
    ("ontology", 2),
    ("ontology", 3),
    ("ontology", 4),
    ("locked", 2),
    ("locked", 3),
    ("locked", 4),
    ("property", 2),
    ("property", 3),
)
_BECAUSE_REASONS: tuple[tuple[str, str], ...] = (
    ("CONCEPT:day", "CONCEPT:hot"),
    ("CONCEPT:night", "CONCEPT:cold"),
    ("CONCEPT:night", "CONCEPT:dark"),
    ("CONCEPT:room", "CONCEPT:warm"),
    ("CONCEPT:room", "CONCEPT:dirty"),
    ("CONCEPT:room", "CONCEPT:bright"),
    ("CONCEPT:apple", "CONCEPT:sweet"),
    ("CONCEPT:apple", "CONCEPT:ripe"),
    ("CONCEPT:orange", "CONCEPT:sweet"),
    ("CONCEPT:water", "CONCEPT:cold"),
    ("CONCEPT:box", "CONCEPT:heavy"),
    ("CONCEPT:box", "CONCEPT:empty"),
    ("CONCEPT:box", "CONCEPT:open_adj"),
    ("CONCEPT:door", "CONCEPT:locked"),
)
_BECAUSE_ACTIONS: tuple[tuple[str, str], ...] = (
    ("CONCEPT:drink", "CONCEPT:water"),
    ("CONCEPT:drink", "CONCEPT:milk"),
    ("CONCEPT:eat", "CONCEPT:apple"),
    ("CONCEPT:eat", "CONCEPT:orange"),
    ("CONCEPT:clean", "CONCEPT:room"),
    ("CONCEPT:open", "CONCEPT:window"),
    ("CONCEPT:close", "CONCEPT:door"),
    ("CONCEPT:find", "CONCEPT:key"),
)
_IF_CONDS: tuple[tuple[str, str], ...] = (
    ("CONCEPT:box", "CONCEPT:open_adj"),
    ("CONCEPT:bag", "CONCEPT:open_adj"),
    ("CONCEPT:cabinet", "CONCEPT:open_adj"),
    ("CONCEPT:door", "CONCEPT:open_adj"),
    ("CONCEPT:window", "CONCEPT:open_adj"),
    ("CONCEPT:fridge", "CONCEPT:open_adj"),
    ("CONCEPT:box", "CONCEPT:empty"),
    ("CONCEPT:apple", "CONCEPT:ripe"),
    ("CONCEPT:rice", "CONCEPT:cooked"),
    ("CONCEPT:day", "CONCEPT:hot"),
    ("CONCEPT:night", "CONCEPT:cold"),
    ("CONCEPT:room", "CONCEPT:dirty"),
)
_IF_ACTIONS: tuple[tuple[str, str], ...] = (
    ("CONCEPT:take", "CONCEPT:key"),
    ("CONCEPT:take", "CONCEPT:book"),
    ("CONCEPT:find", "CONCEPT:watch_obj"),
    ("CONCEPT:eat", "CONCEPT:apple"),
    ("CONCEPT:eat", "CONCEPT:rice"),
    ("CONCEPT:drink", "CONCEPT:water"),
    ("CONCEPT:clean", "CONCEPT:room"),
    ("CONCEPT:close", "CONCEPT:door"),
    ("CONCEPT:close", "CONCEPT:window"),
)


def _make_multihop_sync_hook(
    *,
    world_seed: int,
    hops: int,
    scenario_type: str,
    model_config: ModelConfig,
    distractor_count: int,
    distractor_seed: int,
    query_entity_override: str | None = None,
    query_rel_override: str | None = None,
) -> Callable[[MemoryStore], HopChain]:
    """Build a lightweight deterministic closure syncing a MiniWorld scenario into a store."""

    def _sync(store: MemoryStore) -> HopChain:
        sc = create_multihop_scenario(
            world_seed,
            hops=hops,
            scenario_type=scenario_type,
            model_config=model_config,
        )
        synced = sc.sync_to_store(store, include_embeds=True)
        if distractor_count > 0:
            synced.world.inject_distractor_facts(
                store,
                count=distractor_count,
                seed=distractor_seed,
                prefix=f"distractor_{world_seed}",
            )
        if query_entity_override is not None and query_rel_override is not None:
            raw_chain = synced.world.query(query_entity_override, query_rel_override)
            return synced.world.reattach_fact_ids(raw_chain)
        return synced.chain

    return _sync


def _build_state_tracking_world(
    world_seed: int,
    pattern_idx: int,
    model_config: ModelConfig,
) -> tuple[MiniWorld, str, str, list[str]]:
    """Build and execute a deterministic multi-turn MiniWorld script across all 8 core actions."""
    rng = random.Random(world_seed)
    w = MiniWorld(seed=world_seed, model_config=model_config, auto_populate=False)

    room_a_cid, room_b_cid = rng.sample(_ST_ROOMS, k=2)
    room_a = f"ENTITY:room_start_{world_seed}"
    room_b = f"ENTITY:room_dest_{world_seed}"
    w.add_room(room_a, concept_id=room_a_cid)
    w.add_room(room_b, concept_id=room_b_cid)

    agent_a_name, agent_b_name = rng.sample(_PROPER_NAMES, k=2)
    agent_a = f"ENTITY:agent_primary_{world_seed}"
    agent_b = f"ENTITY:agent_partner_{world_seed}"
    w.add_agent(agent_a, proper_name=agent_a_name, room_id=room_a, set_active=True)
    w.add_agent(agent_b, proper_name=agent_b_name, room_id=room_b)

    cont_a_cid = rng.choice(("CONCEPT:box", "CONCEPT:bag", "CONCEPT:cabinet"))
    cont_b_cid = rng.choice(("CONCEPT:box", "CONCEPT:bag", "CONCEPT:cabinet"))
    color_a, color_b = rng.sample(_ST_CONT_COLORS, k=2)
    cont_a = f"ENTITY:container_alpha_{world_seed}"
    cont_b = f"ENTITY:container_beta_{world_seed}"
    w.add_container(cont_a, concept_id=cont_a_cid, location_id=room_a, color=color_a, is_open=False)
    w.add_container(cont_b, concept_id=cont_b_cid, location_id=room_b, color=color_b, is_open=True)

    item_cid = rng.choice(_ST_ITEMS)
    item_color = rng.choice(_ST_COLORS)
    item_size = rng.choice(("CONCEPT:small", "CONCEPT:big", None))
    item_id = f"ENTITY:item_target_{world_seed}"
    w.add_item(
        item_id,
        concept_id=item_cid,
        location_id=cont_a,
        color=item_color,
        size=item_size,
        portable=True,
    )

    food_cid = rng.choice(("CONCEPT:apple", "CONCEPT:orange"))
    food_color = (
        rng.choice(("CONCEPT:red", "CONCEPT:green", "CONCEPT:yellow", None))
        if food_cid == "CONCEPT:apple"
        else rng.choice(("CONCEPT:orange_color", "CONCEPT:green", None))
    )
    init_qty = rng.randint(2, 10)
    eat_qty = rng.randint(1, init_qty - 1)
    food_id = f"ENTITY:food_stack_{world_seed}"
    w.add_item(
        food_id,
        concept_id=food_cid,
        location_id=room_a,
        color=food_color,
        quantity=init_qty,
        edible=True,
        portable=True,
    )

    actions_used: list[str] = []
    mode = pattern_idx % 4

    def _must(fb: Any, label: str) -> None:
        if not fb.accepted:
            raise RuntimeError(
                f"State-tracking step {label} unexpectedly rejected: {fb.rejection}"
            )
        actions_used.append(label)

    if mode == 0:
        _must(w.open(cont_a, agent_id=agent_a), "open")
        _must(w.take(item_id, agent_id=agent_a), "take")
        _must(w.close(cont_a, agent_id=agent_a), "close")
        _must(w.move(room_b, agent_id=agent_a), "move")
        _must(w.put(item_id, cont_b, agent_id=agent_a), "put")
        return w, item_id, "AT_IN", actions_used

    if mode == 1:
        _must(w.open(cont_a, agent_id=agent_a), "open")
        _must(w.take(item_id, agent_id=agent_a), "take")
        _must(w.move(room_b, agent_id=agent_a), "move")
        _must(w.give(item_id, agent_b, agent_id=agent_a), "give")
        return w, item_id, "POSSESSOR", actions_used

    if mode == 2:
        _must(w.take(food_id, agent_id=agent_a), "take")
        _must(w.eat(food_id, agent_id=agent_a, quantity=eat_qty), "eat")
        _must(w.put(food_id, room_a, agent_id=agent_a), "put")
        _must(w.count(location_id=room_a, concept_id=food_cid, agent_id=agent_a), "count")
        return w, food_id, "QUANTITY", actions_used

    take_fb = w.take(food_id, agent_id=agent_a, quantity=1)
    _must(take_fb, "take")
    taken_id = str(take_fb.info.get("state_delta", {}).get("taken") or food_id)
    _must(w.eat(taken_id, agent_id=agent_a, quantity=1), "eat")
    _must(w.open(cont_a, agent_id=agent_a), "open")
    _must(w.take(item_id, agent_id=agent_a), "take")
    _must(w.close(cont_a, agent_id=agent_a), "close")
    _must(w.move(room_b, agent_id=agent_a), "move")
    _must(w.put(item_id, cont_b, agent_id=agent_a), "put")
    _must(w.close(cont_b, agent_id=agent_a), "close")
    _must(w.count(location_id=room_b, agent_id=agent_a, include_closed=True), "count")
    return w, item_id, "AT_IN", actions_used


def _make_state_tracking_sync_hook(
    *,
    world_seed: int,
    pattern_idx: int,
    model_config: ModelConfig,
    distractor_count: int,
    distractor_seed: int,
) -> Callable[[MemoryStore], HopChain]:
    def _sync(store: MemoryStore) -> HopChain:
        w, q_ent, q_rel, _ = _build_state_tracking_world(world_seed, pattern_idx, model_config)
        w.sync_to_store(store, include_embeds=True)
        if distractor_count > 0:
            w.inject_distractor_facts(
                store,
                count=distractor_count,
                seed=distractor_seed,
                prefix=f"distractor_st_{world_seed}",
            )
        chain = w.query(q_ent, q_rel)
        return w.reattach_fact_ids(chain)

    return _sync


class _LevelsMixin:
    """Mixin implementing compositional partitioning and Level 0-3 curriculum generation."""

    store: Any
    model_config: ModelConfig
    seed: int
    max_entity_slots: int
    max_frame_depth: int
    natural_variation_rate: float
    unknown_rate: float
    distractor_count: int
    include_world_snapshots: bool
    realizer: Any
    _concepts_by_id: dict[str, dict[str, Any]]
    _all_combo_specs: tuple[_ComboSpec, ...]

    def _has_concept(self, cid: str) -> bool:
        raise NotImplementedError

    def _mint_en_oov(self, rng: random.Random, used: set[str]) -> str:
        raise NotImplementedError

    def _realize_with_id(self, *args: Any, **kwargs: Any) -> tuple[str, str]:
        raise NotImplementedError

    def _make_pair(self, *args: Any, **kwargs: Any) -> BilingualPair:
        raise NotImplementedError

    def _apply_variations_to_pairs(
        self, *args: Any, **kwargs: Any
    ) -> tuple[list[CurriculumExample], list[BilingualPair]]:
        raise NotImplementedError

    def generate_mlc_episodes(self, *args: Any, **kwargs: Any) -> tuple[MLCEpisode, ...]:
        raise NotImplementedError

    # ------------------------------------------------------------------
    # Compositional universe partitioning
    # ------------------------------------------------------------------

    def _build_combo_universe(self) -> tuple[_ComboSpec, ...]:
        specs: list[_ComboSpec] = []
        seen: set[tuple[str, str, str]] = set()

        for pred in _SPATIAL_PREDS:
            locs = _COMP_CONTAINERS_IN if pred == "CONCEPT:at_in" else _COMP_SURFACES_OTHER
            for ent in _COMP_SPATIAL_ENTITIES:
                for loc in locs:
                    if ent == loc:
                        continue
                    if not (
                        self._has_concept(pred)
                        and self._has_concept(ent)
                        and self._has_concept(loc)
                    ):
                        continue
                    key = (pred, ent, loc)
                    if key not in seen:
                        seen.add(key)
                        specs.append(_ComboSpec(key, "spatial", pred, ent, loc))

        for ent in _COMP_SPATIAL_ENTITIES:
            for prop in _COMP_MOD_PROPS:
                if not (self._has_concept(ent) and self._has_concept(prop)):
                    continue
                key = ("CONCEPT:be", ent, prop)
                if key not in seen:
                    seen.add(key)
                    specs.append(_ComboSpec(key, "property", "CONCEPT:be", ent, prop))

        for pred, objs in _COMP_ACTION_TRIPLES_BY_PRED:
            kind = "possession" if pred == "CONCEPT:have" else "action"
            for agent in _COMP_ACTION_AGENTS:
                for obj in objs:
                    if not (
                        self._has_concept(pred)
                        and self._has_concept(agent)
                        and self._has_concept(obj)
                    ):
                        continue
                    key = (pred, agent, obj)
                    if key not in seen:
                        seen.add(key)
                        specs.append(_ComboSpec(key, kind, pred, agent, obj))

        return tuple(specs)

    def _partition_combo_universe(
        self,
        seed: int,
    ) -> tuple[list[_ComboSpec], list[_ComboSpec], list[_ComboSpec], list[_ComboSpec]]:
        """Deterministically partition combo keys into 4 strictly disjoint lists:
        ``(train, eval_id, eval_ood, calibration)`` with 100% atomic coverage of ``eval_ood``
        guaranteed inside ``train``.
        """
        rng = random.Random(_derive_seed(seed, "combo_partition_v1"))
        pool = list(self._all_combo_specs)
        rng.shuffle(pool)

        n = len(pool)
        n_ood = max(64, round(n * 0.18))
        n_cal = max(64, round(n * 0.14))
        n_eid = max(48, round(n * 0.12))

        eval_ood = pool[:n_ood]
        calibration = pool[n_ood : n_ood + n_cal]
        eval_id = pool[n_ood + n_cal : n_ood + n_cal + n_eid]
        train = pool[n_ood + n_cal + n_eid :]

        atom_counts: Counter[str] = Counter()
        for sp in train:
            for a in sp.combo_key:
                atom_counts[a] += 1

        def _ensure_train_covers(target_pool: list[_ComboSpec]) -> None:
            idx = 0
            while idx < len(target_pool):
                sp = target_pool[idx]
                if any(atom_counts[a] == 0 for a in sp.combo_key):
                    moved = target_pool.pop(idx)
                    train.append(moved)
                    for a in moved.combo_key:
                        atom_counts[a] += 1
                else:
                    idx += 1

        _ensure_train_covers(eval_ood)
        _ensure_train_covers(eval_id)

        sets = (
            {s.combo_key for s in train},
            {s.combo_key for s in eval_id},
            {s.combo_key for s in eval_ood},
            {s.combo_key for s in calibration},
        )
        for i in range(4):
            for j in range(i + 1, 4):
                if sets[i] & sets[j]:
                    raise RuntimeError("Combo partition overlap detected")

        return train, eval_id, eval_ood, calibration

    def _combo_spec_to_frames(
        self,
        spec: _ComboSpec,
        rng: random.Random,
        *,
        make_qa: bool,
        allow_modifier_prop: bool = True,
    ) -> tuple[SemanticFrame, SemanticFrame, str]:
        """Build canonical language-neutral ``(input_frame, target_frame, task_type)``."""
        q_var = FrameEntity(kind=NodeKind.QUERY_VAR, is_query=True)

        if spec.kind == "spatial":
            subj_ent = FrameEntity(spec.subj_concept, modifiers=int(ModifierFlag.DEF))
            loc_ent = FrameEntity(spec.obj_or_prop, modifiers=int(ModifierFlag.DEF))
            assert_f = SemanticFrame(
                intent=Intent.ASSERT,
                predicate=spec.predicate,
                arguments=(
                    FrameArgument(EdgeType.THEME, subj_ent),
                    FrameArgument(EdgeType.LOCATION, loc_ent),
                ),
            )
            if not make_qa:
                return assert_f, assert_f, "comp_assert"
            q_kind = rng.choice(("wh_loc", "wh_theme", "yn"))
            if q_kind == "wh_loc":
                qf = SemanticFrame(
                    intent=Intent.ASK_WH,
                    predicate=spec.predicate,
                    arguments=(
                        FrameArgument(EdgeType.THEME, subj_ent),
                        FrameArgument(EdgeType.LOCATION, q_var),
                    ),
                )
            elif q_kind == "wh_theme":
                qf = SemanticFrame(
                    intent=Intent.ASK_WH,
                    predicate=spec.predicate,
                    arguments=(
                        FrameArgument(EdgeType.THEME, q_var),
                        FrameArgument(EdgeType.LOCATION, loc_ent),
                    ),
                )
            else:
                qf = SemanticFrame(
                    intent=Intent.ASK_YN,
                    predicate=spec.predicate,
                    arguments=(
                        FrameArgument(EdgeType.THEME, subj_ent),
                        FrameArgument(EdgeType.LOCATION, loc_ent),
                    ),
                )
            return qf, assert_f, "comp_qa"

        if spec.kind == "property":
            subj_ent = FrameEntity(spec.subj_concept, modifiers=int(ModifierFlag.DEF))
            prop_ent = FrameEntity(spec.obj_or_prop, kind=NodeKind.PROPERTY)
            assert_f = SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:be",
                arguments=(
                    FrameArgument(EdgeType.THEME, subj_ent),
                    FrameArgument(EdgeType.HAS_PROP, prop_ent),
                ),
            )
            if not make_qa:
                return assert_f, assert_f, "comp_assert"
            if rng.random() < 0.65:
                qf = SemanticFrame(
                    intent=Intent.ASK_WH,
                    predicate="CONCEPT:be",
                    arguments=(
                        FrameArgument(EdgeType.THEME, subj_ent),
                        FrameArgument(EdgeType.HAS_PROP, q_var),
                    ),
                )
            else:
                qf = SemanticFrame(
                    intent=Intent.ASK_YN,
                    predicate="CONCEPT:be",
                    arguments=(
                        FrameArgument(EdgeType.THEME, subj_ent),
                        FrameArgument(EdgeType.HAS_PROP, prop_ent),
                    ),
                )
            return qf, assert_f, "comp_qa"

        if spec.kind == "possession":
            poss_ent = FrameEntity(spec.subj_concept, modifiers=int(ModifierFlag.DEF))
            theme_ent = FrameEntity(spec.obj_or_prop, modifiers=int(ModifierFlag.DEF))
            assert_f = SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:have",
                arguments=(
                    FrameArgument(EdgeType.POSSESSOR, poss_ent),
                    FrameArgument(EdgeType.THEME, theme_ent),
                ),
            )
            if not make_qa:
                return assert_f, assert_f, "comp_assert"
            if rng.random() < 0.6:
                qf = SemanticFrame(
                    intent=Intent.ASK_WH,
                    predicate="CONCEPT:have",
                    arguments=(
                        FrameArgument(EdgeType.POSSESSOR, q_var),
                        FrameArgument(EdgeType.THEME, theme_ent),
                    ),
                )
            else:
                qf = SemanticFrame(
                    intent=Intent.ASK_YN,
                    predicate="CONCEPT:have",
                    arguments=(
                        FrameArgument(EdgeType.POSSESSOR, poss_ent),
                        FrameArgument(EdgeType.THEME, theme_ent),
                    ),
                )
            return qf, assert_f, "comp_qa"

        _ = allow_modifier_prop
        agent_ent = FrameEntity(spec.subj_concept, modifiers=int(ModifierFlag.DEF))
        obj_mod = 0 if spec.obj_or_prop in _UNCOUNTABLE_OBJS else int(ModifierFlag.DEF)
        obj_ent = FrameEntity(spec.obj_or_prop, modifiers=obj_mod)
        tense_mod = rng.choice((0, int(ModifierFlag.PAST), int(ModifierFlag.FUT)))
        assert_f = SemanticFrame(
            intent=Intent.ASSERT,
            predicate=spec.predicate,
            predicate_modifiers=tense_mod,
            arguments=(
                FrameArgument(EdgeType.AGENT, agent_ent),
                FrameArgument(EdgeType.PATIENT, obj_ent),
            ),
        )
        if not make_qa:
            return assert_f, assert_f, "comp_assert"
        q_kind = rng.choice(("wh_pat", "wh_agent", "yn"))
        if q_kind == "wh_pat":
            qf = SemanticFrame(
                intent=Intent.ASK_WH,
                predicate=spec.predicate,
                predicate_modifiers=tense_mod,
                arguments=(
                    FrameArgument(EdgeType.AGENT, agent_ent),
                    FrameArgument(EdgeType.PATIENT, q_var),
                ),
            )
        elif q_kind == "wh_agent":
            qf = SemanticFrame(
                intent=Intent.ASK_WH,
                predicate=spec.predicate,
                predicate_modifiers=tense_mod,
                arguments=(
                    FrameArgument(EdgeType.AGENT, q_var),
                    FrameArgument(EdgeType.PATIENT, obj_ent),
                ),
            )
        else:
            qf = SemanticFrame(
                intent=Intent.ASK_YN,
                predicate=spec.predicate,
                predicate_modifiers=tense_mod,
                arguments=(
                    FrameArgument(EdgeType.AGENT, agent_ent),
                    FrameArgument(EdgeType.PATIENT, obj_ent),
                ),
            )
        return qf, assert_f, "comp_qa"

    # ------------------------------------------------------------------
    # Level 0: word pairs, IS_A taxonomy, HAS_PROP, counting 0..10, OOV
    # ------------------------------------------------------------------

    def generate_level_0(
        self,
        count_pairs: int = 36,
        *,
        split: str = "train",
        seed: int | None = None,
        reserved_signatures: set[str] | None = None,
        used_oov_words: set[str] | None = None,
        forbidden_combo_keys: Collection[tuple[str, str, str]] = (),
    ) -> tuple[list[CurriculumExample], list[BilingualPair]]:
        """Generate Level 0 symmetric EN <-> VI pairs (words, IS_A, HAS_PROP, count 0..10, OOV)."""
        if count_pairs <= 0:
            return [], []
        with scoped_store_cache(self.store):
            eff_seed = _derive_seed(self.seed if seed is None else seed, "level0", split)
            rng = random.Random(eff_seed)
            reserved = reserved_signatures if reserved_signatures is not None else set()
            used_oov = used_oov_words if used_oov_words is not None else set()
            forbidden = frozenset(forbidden_combo_keys)

            min_cnt = 11 if (split == "train" and count_pairs >= 28) else 2
            n_count = max(min_cnt, round(count_pairs * 0.30))
            n_word = max(2, round(count_pairs * 0.25))
            n_isa = max(2, round(count_pairs * 0.18))
            n_prop = max(2, round(count_pairs * 0.15))
            n_oov = max(1, count_pairs - (n_count + n_word + n_isa + n_prop))
            while (n_count + n_word + n_isa + n_prop + n_oov) > count_pairs:
                if n_count > 1:
                    n_count -= 1
                elif n_word > 1:
                    n_word -= 1
                elif n_isa > 1:
                    n_isa -= 1
                elif n_prop > 1:
                    n_prop -= 1
                elif n_oov > 0:
                    n_oov -= 1
                elif n_count > 0:
                    n_count -= 1
                elif n_word > 0:
                    n_word -= 1
                elif n_isa > 0:
                    n_isa -= 1
                else:
                    n_prop -= 1

            pairs: list[BilingualPair] = []
            seq = 0
            q_var = FrameEntity(kind=NodeKind.QUERY_VAR, is_query=True)

            # 1. Single concept/word translation pairs (EN -> VI and VI -> EN)
            word_cands = [c for c in _L0_WORD_CONCEPTS if self._has_concept(c)]
            rng.shuffle(word_cands)
            added_word = 0
            for cid in word_cands:
                if added_word >= n_word:
                    break
                sig = f"L0|word_pair|{cid}"
                if sig in reserved:
                    continue
                reserved.add(sig)
                ent = FrameEntity(cid)
                in_f = SemanticFrame(
                    intent=Intent.TRANSLATE,
                    arguments=(FrameArgument(EdgeType.THEME, ent),),
                )
                tgt_f = SemanticFrame(
                    intent=Intent.TEACH_WORD,
                    arguments=(
                        FrameArgument(EdgeType.THEME, ent),
                        FrameArgument(EdgeType.TRANSLATION_OF, ent),
                    ),
                )
                pairs.append(
                    self._make_pair(
                        pair_id=f"{split}_l0_{seq:04d}",
                        split=split,
                        level=0,
                        task_type="word_pair",
                        input_frame=in_f,
                        target_frame=tgt_f,
                        signature=sig,
                        cross_lingual=True,
                        target_bare_concept=ent,
                        metadata={"concept_id": cid},
                    )
                )
                seq += 1
                added_word += 1

            # 2. IS_A taxonomy statements & QA
            isa_pool: list[tuple[str, str, bool]] = []
            for cid, row in sorted(self._concepts_by_id.items()):
                parent = row.get("parent_id")
                if (
                    cid.startswith("CONCEPT:")
                    and isinstance(parent, str)
                    and parent.startswith("CONCEPT:")
                    and parent not in _SKIPPED_ISA_PARENTS
                    and row.get("onto_type") not in _SKIPPED_ISA_ONTO
                ):
                    isa_pool.append((cid, parent, True))
            for child, wrong_parent in _L0_NEG_ISA_PAIRS:
                if self._has_concept(child) and self._has_concept(wrong_parent):
                    isa_pool.append((child, wrong_parent, False))
            rng.shuffle(isa_pool)
            added_isa = 0
            for child, parent, is_pos in isa_pool:
                if added_isa >= n_isa:
                    break
                is_qa = is_pos and (added_isa % 2 == 1)
                ttype = "is_a_qa" if is_qa else "is_a_assert"
                child_ent = FrameEntity(child, modifiers=int(ModifierFlag.INDEF))
                parent_ent = FrameEntity(parent, modifiers=int(ModifierFlag.INDEF))
                assert_f = SemanticFrame(
                    intent=Intent.ASSERT,
                    predicate="CONCEPT:be",
                    predicate_modifiers=0 if is_pos else int(ModifierFlag.NEG),
                    arguments=(
                        FrameArgument(EdgeType.THEME, child_ent),
                        FrameArgument(EdgeType.IS_A, parent_ent),
                    ),
                )
                in_f = (
                    SemanticFrame(
                        intent=Intent.ASK_WH,
                        predicate="CONCEPT:be",
                        arguments=(
                            FrameArgument(EdgeType.THEME, child_ent),
                            FrameArgument(EdgeType.IS_A, q_var),
                        ),
                    )
                    if is_qa
                    else assert_f
                )
                qa_key = _canonical_qa_key(in_f, assert_f)
                prop_key = _canonical_proposition_key(assert_f)
                if qa_key in reserved or prop_key in reserved:
                    continue
                if forbidden and (
                    (_extract_frame_combo_triples(in_f) | _extract_frame_combo_triples(assert_f))
                    & forbidden
                ):
                    continue
                reserved.add(qa_key)
                reserved.add(prop_key)
                pairs.append(
                    self._make_pair(
                        pair_id=f"{split}_l0_{seq:04d}",
                        split=split,
                        level=0,
                        task_type=ttype,
                        input_frame=in_f,
                        target_frame=assert_f,
                        signature=qa_key,
                        metadata={"polarity": 1 if is_pos else 0},
                    )
                )
                seq += 1
                added_isa += 1

            # 3. HAS_PROP statements & QA
            prop_pool = [
                item
                for item in _L0_PROP_PAIRS
                if self._has_concept(item[0]) and self._has_concept(item[1])
            ]
            rng.shuffle(prop_pool)
            added_prop = 0
            for cid, prop, is_pos in prop_pool:
                if added_prop >= n_prop:
                    break
                is_qa = is_pos and (added_prop % 2 == 1)
                ttype = "has_prop_qa" if is_qa else "has_prop_assert"
                subj_ent = FrameEntity(cid, modifiers=int(ModifierFlag.DEF))
                prop_ent = FrameEntity(prop, kind=NodeKind.PROPERTY)
                assert_f = SemanticFrame(
                    intent=Intent.ASSERT,
                    predicate="CONCEPT:be",
                    predicate_modifiers=0 if is_pos else int(ModifierFlag.NEG),
                    arguments=(
                        FrameArgument(EdgeType.THEME, subj_ent),
                        FrameArgument(EdgeType.HAS_PROP, prop_ent),
                    ),
                )
                in_f = (
                    SemanticFrame(
                        intent=Intent.ASK_WH,
                        predicate="CONCEPT:be",
                        arguments=(
                            FrameArgument(EdgeType.THEME, subj_ent),
                            FrameArgument(EdgeType.HAS_PROP, q_var),
                        ),
                    )
                    if is_qa
                    else assert_f
                )
                qa_key = _canonical_qa_key(in_f, assert_f)
                prop_key = _canonical_proposition_key(assert_f)
                if qa_key in reserved or prop_key in reserved:
                    continue
                if forbidden and (
                    (_extract_frame_combo_triples(in_f) | _extract_frame_combo_triples(assert_f))
                    & forbidden
                ):
                    continue
                reserved.add(qa_key)
                reserved.add(prop_key)
                pairs.append(
                    self._make_pair(
                        pair_id=f"{split}_l0_{seq:04d}",
                        split=split,
                        level=0,
                        task_type=ttype,
                        input_frame=in_f,
                        target_frame=assert_f,
                        signature=qa_key,
                        metadata={"polarity": 1 if is_pos else 0},
                    )
                )
                seq += 1
                added_prop += 1

            # 4. Counting 0..10 (explicitly covers EVERY integer 0..10 when n_count >= 11)
            qty_order = list(range(11))
            rng.shuffle(qty_order)
            added_count = 0
            for step_idx in range(n_count * 24):
                if added_count >= n_count:
                    break
                qty = qty_order[added_count % 11]
                num_cid = _NUMERAL_CONCEPTS[qty][1]
                item_cid = rng.choice(_L0_COUNT_ITEMS)
                loc_cid = rng.choice(_L0_COUNT_LOCATIONS)
                if item_cid == loc_cid:
                    continue
                is_qa = added_count % 2 == 1
                ttype = "count_qa" if is_qa else "count_assert"
                loc_ent = FrameEntity(loc_cid, modifiers=int(ModifierFlag.DEF))
                ans_ent = FrameEntity(
                    item_cid,
                    modifiers=int(ModifierFlag.PLURAL) if qty != 1 else 0,
                    quantity=str(qty),
                )
                assert_f = SemanticFrame(
                    intent=Intent.ASSERT,
                    predicate="CONCEPT:exist",
                    arguments=(
                        FrameArgument(EdgeType.THEME, ans_ent),
                        FrameArgument(EdgeType.LOCATION, loc_ent),
                    ),
                )
                in_f = (
                    SemanticFrame(
                        intent=Intent.ASK_WH,
                        predicate="CONCEPT:at_in",
                        arguments=(
                            FrameArgument(EdgeType.QUANTITY, q_var),
                            FrameArgument(
                                EdgeType.THEME,
                                FrameEntity(item_cid, modifiers=int(ModifierFlag.PLURAL)),
                            ),
                            FrameArgument(EdgeType.LOCATION, loc_ent),
                        ),
                    )
                    if is_qa
                    else assert_f
                )
                qa_key = _canonical_qa_key(in_f, assert_f)
                prop_key = _canonical_proposition_key(assert_f)
                if qa_key in reserved or prop_key in reserved:
                    continue
                if forbidden and (
                    (_extract_frame_combo_triples(in_f) | _extract_frame_combo_triples(assert_f))
                    & forbidden
                ):
                    continue
                reserved.add(qa_key)
                reserved.add(prop_key)
                pairs.append(
                    self._make_pair(
                        pair_id=f"{split}_l0_{seq:04d}",
                        split=split,
                        level=0,
                        task_type=ttype,
                        input_frame=in_f,
                        target_frame=assert_f,
                        signature=qa_key,
                        metadata={
                            "count_value": qty,
                            "numeral_concept": num_cid,
                            "step": step_idx,
                        },
                    )
                )
                seq += 1
                added_count += 1

            # 5. OOV detection (fresh random words guaranteed absent from lexicon_en & lexicon_vi)
            added_oov = 0
            while added_oov < n_oov:
                oov_w = self._mint_en_oov(rng, used_oov)
                sig = f"L0|oov_detect|{oov_w}"
                if sig in reserved:
                    continue
                reserved.add(sig)
                oov_ent = FrameEntity(kind=NodeKind.LITERAL, literal_value=oov_w)
                in_f = SemanticFrame(
                    intent=Intent.TRANSLATE,
                    arguments=(FrameArgument(EdgeType.THEME, oov_ent),),
                )
                tgt_f = SemanticFrame(
                    intent=Intent.CLARIFY,
                    arguments=(FrameArgument(EdgeType.THEME, oov_ent),),
                )
                pairs.append(
                    self._make_pair(
                        pair_id=f"{split}_l0_{seq:04d}",
                        split=split,
                        level=0,
                        task_type="oov_detect",
                        input_frame=in_f,
                        target_frame=tgt_f,
                        signature=sig,
                        oov_tokens_en=(oov_w,),
                        oov_tokens_vi=(oov_w,),
                        metadata={"oov_word": oov_w},
                    )
                )
                seq += 1
                added_oov += 1

            # Top up with extra counting items if any pool was exhausted by reserved_signatures
            guard = 0
            while len(pairs) < count_pairs and guard < 600:
                guard += 1
                qty = rng.randint(0, 10)
                item_cid = rng.choice(_L0_COUNT_ITEMS)
                loc_cid = rng.choice(_L0_COUNT_LOCATIONS)
                if item_cid == loc_cid:
                    continue
                loc_ent = FrameEntity(loc_cid, modifiers=int(ModifierFlag.DEF))
                ans_ent = FrameEntity(
                    item_cid,
                    modifiers=int(ModifierFlag.PLURAL) if qty != 1 else 0,
                    quantity=str(qty),
                )
                assert_f = SemanticFrame(
                    intent=Intent.ASSERT,
                    predicate="CONCEPT:exist",
                    arguments=(
                        FrameArgument(EdgeType.THEME, ans_ent),
                        FrameArgument(EdgeType.LOCATION, loc_ent),
                    ),
                )
                qa_key = _canonical_qa_key(assert_f, assert_f)
                if qa_key in reserved:
                    continue
                if forbidden and (_extract_frame_combo_triples(assert_f) & forbidden):
                    continue
                reserved.add(qa_key)
                pairs.append(
                    self._make_pair(
                        pair_id=f"{split}_l0_{seq:04d}",
                        split=split,
                        level=0,
                        task_type="count_assert",
                        input_frame=assert_f,
                        target_frame=assert_f,
                        signature=qa_key,
                        metadata={"count_value": qty},
                    )
                )
                seq += 1

            flat = [ex for p in pairs for ex in (p.en, p.vi)]
            return flat, pairs

    # ------------------------------------------------------------------
    # Level 1: simple aff/neg, EN morph, VI markers/classifiers, variation
    # ------------------------------------------------------------------

    def generate_level_1(
        self,
        count_pairs: int = 72,
        *,
        split: str = "train",
        seed: int | None = None,
        variation_rate: float | None = None,
        variation_bounds: tuple[float, float] | None = DEFAULT_VARIATION_BOUNDS,
        reserved_signatures: set[str] | None = None,
        forbidden_combo_keys: Collection[tuple[str, str, str]] = (),
    ) -> tuple[list[CurriculumExample], list[BilingualPair]]:
        """Generate Level 1 symmetric EN <-> VI pairs covering EN inflection & VI markers."""
        if count_pairs <= 0:
            return [], []
        with scoped_store_cache(self.store):
            eff_seed = _derive_seed(self.seed if seed is None else seed, "level1", split)
            rng = random.Random(eff_seed)
            reserved = reserved_signatures if reserved_signatures is not None else set()
            forbidden = frozenset(forbidden_combo_keys)
            eff_var = (
                self.natural_variation_rate if variation_rate is None else float(variation_rate)
            )
            q_var = FrameEntity(kind=NodeKind.QUERY_VAR, is_query=True)

            pairs: list[BilingualPair] = []
            seq = 0
            attempts = 0
            max_attempts = max(600, count_pairs * 25)

            while len(pairs) < count_pairs and attempts < max_attempts:
                attempts += 1
                bucket = seq % 6
                bucket_idx = seq // 6
                mod_name, pred_mods = _L1_MOD_SCHEDULE[bucket_idx % len(_L1_MOD_SCHEDULE)]

                if bucket == 0:
                    pred, agents, objs = rng.choice(_ACTION_SPECS)
                    agent_cid = (
                        rng.choice(_IRREGULAR_PLURAL_AGENTS)
                        if (bucket_idx % 4 == 0 and pred in _IRREG_PLURAL_PREDS)
                        else rng.choice(agents)
                    )
                    obj_cid = rng.choice(objs)
                    is_plural = bucket_idx % 3 == 0
                    subj_mod = (
                        int(ModifierFlag.DEF | ModifierFlag.PLURAL)
                        if is_plural
                        else int(ModifierFlag.DEF)
                    )
                    obj_mod = 0 if obj_cid in _UNCOUNTABLE_OBJS else int(ModifierFlag.DEF)
                    if rng.random() < 0.25 and agent_cid in _ANIMATE_AGENTS and not is_plural:
                        pname = rng.choice(_PROPER_NAMES)
                        agent_ent = FrameEntity("CONCEPT:person", literal_value=pname)
                        agent_tag = f"name:{pname}"
                    else:
                        agent_ent = FrameEntity(agent_cid, modifiers=subj_mod)
                        agent_tag = f"{agent_cid}:pl{int(is_plural)}"
                    obj_ent = FrameEntity(obj_cid, modifiers=obj_mod)
                    assert_f = SemanticFrame(
                        intent=Intent.ASSERT,
                        predicate=pred,
                        predicate_modifiers=pred_mods,
                        arguments=(
                            FrameArgument(EdgeType.AGENT, agent_ent),
                            FrameArgument(EdgeType.PATIENT, obj_ent),
                        ),
                    )
                    is_qa = (bucket_idx % 5 == 2) and not (pred_mods & int(ModifierFlag.NEG))
                    if is_qa:
                        in_f = SemanticFrame(
                            intent=Intent.ASK_WH,
                            predicate=pred,
                            predicate_modifiers=pred_mods,
                            arguments=(
                                FrameArgument(EdgeType.AGENT, agent_ent),
                                FrameArgument(EdgeType.PATIENT, q_var),
                            ),
                        )
                        ttype = "simple_qa"
                    else:
                        in_f = assert_f
                        ttype = (
                            "morph_inflect"
                            if (is_plural or mod_name != "pres_3sg")
                            else "simple_assert"
                        )
                    sig = f"L1|{ttype}|{pred}|{agent_tag}|{obj_cid}|{pred_mods}"

                elif bucket == 1:
                    pred = rng.choice(_SPATIAL_PREDS)
                    theme_cid = rng.choice(_COMP_SPATIAL_ENTITIES)
                    loc_pool = (
                        _COMP_CONTAINERS_IN if pred == "CONCEPT:at_in" else _COMP_SURFACES_OTHER
                    )
                    loc_cid = rng.choice(loc_pool)
                    if theme_cid == loc_cid:
                        continue
                    is_plural = bucket_idx % 4 == 1
                    loc_prop = rng.choice(
                        (
                            "CONCEPT:red",
                            "CONCEPT:blue",
                            "CONCEPT:green",
                            "CONCEPT:big",
                            "CONCEPT:small",
                            None,
                        )
                    )
                    loc_props = (
                        (loc_prop,)
                        if (loc_prop is not None and loc_cid in _COLORABLE_L1_LOCS)
                        else ()
                    )
                    t_mod = (
                        int(ModifierFlag.DEF | ModifierFlag.PLURAL)
                        if is_plural
                        else int(ModifierFlag.DEF)
                    )
                    s_mod = rng.choice(
                        (0, int(ModifierFlag.NEG), int(ModifierFlag.PAST), int(ModifierFlag.FUT))
                    )
                    theme_ent = FrameEntity(theme_cid, modifiers=t_mod)
                    loc_ent = FrameEntity(
                        loc_cid, modifiers=int(ModifierFlag.DEF), properties=loc_props
                    )
                    assert_f = SemanticFrame(
                        intent=Intent.ASSERT,
                        predicate=pred,
                        predicate_modifiers=s_mod,
                        arguments=(
                            FrameArgument(EdgeType.THEME, theme_ent),
                            FrameArgument(EdgeType.LOCATION, loc_ent),
                        ),
                    )
                    is_qa = (bucket_idx % 3 == 0) and s_mod in (0, int(ModifierFlag.NEG))
                    if is_qa:
                        if s_mod == 0 and rng.random() < 0.6:
                            in_f = SemanticFrame(
                                intent=Intent.ASK_WH,
                                predicate=pred,
                                arguments=(
                                    FrameArgument(EdgeType.THEME, theme_ent),
                                    FrameArgument(EdgeType.LOCATION, q_var),
                                ),
                            )
                        else:
                            in_f = SemanticFrame(
                                intent=Intent.ASK_YN,
                                predicate=pred,
                                arguments=(
                                    FrameArgument(EdgeType.THEME, theme_ent),
                                    FrameArgument(EdgeType.LOCATION, loc_ent),
                                ),
                            )
                        ttype = "simple_qa"
                    else:
                        in_f = assert_f
                        ttype = "vi_marker" if s_mod else "simple_assert"
                    sig = (
                        f"L1|{ttype}|{pred}|{theme_cid}:pl{int(is_plural)}|"
                        f"{loc_cid}:{loc_props}|{s_mod}"
                    )

                elif bucket == 2:
                    mod_name, pred_mods = _L1_MOD_SCHEDULE[(bucket_idx + 5) % len(_L1_MOD_SCHEDULE)]
                    pred, agents, locs = rng.choice(_INTRANSITIVE_SPECS)
                    agent_cid = rng.choice(agents)
                    loc_cid = rng.choice(locs)
                    is_plural = bucket_idx % 2 == 0
                    t_mod = (
                        int(ModifierFlag.DEF | ModifierFlag.PLURAL)
                        if is_plural
                        else int(ModifierFlag.DEF)
                    )
                    agent_ent = FrameEntity(agent_cid, modifiers=t_mod)
                    loc_ent = FrameEntity(loc_cid, modifiers=int(ModifierFlag.DEF))
                    assert_f = SemanticFrame(
                        intent=Intent.ASSERT,
                        predicate=pred,
                        predicate_modifiers=pred_mods,
                        arguments=(
                            FrameArgument(EdgeType.AGENT, agent_ent),
                            FrameArgument(EdgeType.LOCATION, loc_ent),
                        ),
                    )
                    in_f = assert_f
                    ttype = "morph_inflect"
                    sig = f"L1|intrans|{pred}|{agent_cid}:pl{int(is_plural)}|{loc_cid}|{pred_mods}"

                elif bucket == 3:
                    act = rng.choice(("put", "take", "give"))
                    agent_cid = rng.choice(_ANIMATE_AGENTS)
                    item_cid = rng.choice(_L1_TRANSFER_ITEMS)
                    t_mod = rng.choice(
                        (
                            0,
                            int(ModifierFlag.PAST),
                            int(ModifierFlag.FUT),
                            int(ModifierFlag.NEG | ModifierFlag.PERF),
                            int(ModifierFlag.PROG),
                        )
                    )
                    agent_ent = FrameEntity(agent_cid, modifiers=int(ModifierFlag.DEF))
                    item_ent = FrameEntity(item_cid, modifiers=int(ModifierFlag.DEF))
                    if act == "put":
                        goal_cid = rng.choice(
                            ("CONCEPT:box", "CONCEPT:bag", "CONCEPT:cabinet", "CONCEPT:fridge")
                        )
                        assert_f = SemanticFrame(
                            intent=Intent.ASSERT,
                            predicate="CONCEPT:put",
                            predicate_modifiers=t_mod,
                            arguments=(
                                FrameArgument(EdgeType.AGENT, agent_ent),
                                FrameArgument(EdgeType.THEME, item_ent),
                                FrameArgument(
                                    EdgeType.GOAL,
                                    FrameEntity(goal_cid, modifiers=int(ModifierFlag.DEF)),
                                ),
                            ),
                        )
                        sig = f"L1|put|{agent_cid}|{item_cid}|{goal_cid}|{t_mod}"
                    elif act == "take":
                        src_cid = rng.choice(
                            ("CONCEPT:box", "CONCEPT:bag", "CONCEPT:cabinet", "CONCEPT:table")
                        )
                        assert_f = SemanticFrame(
                            intent=Intent.ASSERT,
                            predicate="CONCEPT:take",
                            predicate_modifiers=t_mod,
                            arguments=(
                                FrameArgument(EdgeType.AGENT, agent_ent),
                                FrameArgument(EdgeType.THEME, item_ent),
                                FrameArgument(
                                    EdgeType.SOURCE,
                                    FrameEntity(src_cid, modifiers=int(ModifierFlag.DEF)),
                                ),
                            ),
                        )
                        sig = f"L1|take|{agent_cid}|{item_cid}|{src_cid}|{t_mod}"
                    else:
                        rec_cid = rng.choice([a for a in _ANIMATE_AGENTS if a != agent_cid])
                        assert_f = SemanticFrame(
                            intent=Intent.ASSERT,
                            predicate="CONCEPT:give",
                            predicate_modifiers=t_mod,
                            arguments=(
                                FrameArgument(EdgeType.AGENT, agent_ent),
                                FrameArgument(EdgeType.THEME, item_ent),
                                FrameArgument(
                                    EdgeType.RECIPIENT,
                                    FrameEntity(rec_cid, modifiers=int(ModifierFlag.DEF)),
                                ),
                            ),
                        )
                        sig = f"L1|give|{agent_cid}|{item_cid}|{rec_cid}|{t_mod}"
                    in_f = assert_f
                    ttype = "vi_marker" if t_mod else "simple_assert"

                elif bucket == 4:
                    mod_name, t_mod = _L1_MOD_SCHEDULE[(bucket_idx + 10) % len(_L1_MOD_SCHEDULE)]
                    if bucket_idx % 3 == 0:
                        pred, agents, srcs = rng.choice(_MOTION_SOURCE_SPECS)
                        agent_cid = rng.choice(agents)
                        src_cid = rng.choice(srcs)
                        assert_f = SemanticFrame(
                            intent=Intent.ASSERT,
                            predicate=pred,
                            predicate_modifiers=t_mod,
                            arguments=(
                                FrameArgument(
                                    EdgeType.AGENT,
                                    FrameEntity(agent_cid, modifiers=int(ModifierFlag.DEF)),
                                ),
                                FrameArgument(
                                    EdgeType.SOURCE,
                                    FrameEntity(src_cid, modifiers=int(ModifierFlag.DEF)),
                                ),
                            ),
                        )
                        sig = f"L1|motion_src|{pred}|{agent_cid}|{src_cid}|{t_mod}"
                    else:
                        pred, agents, goals = rng.choice(_MOTION_GOAL_SPECS)
                        agent_cid = rng.choice(agents)
                        goal_cid = rng.choice(goals)
                        assert_f = SemanticFrame(
                            intent=Intent.ASSERT,
                            predicate=pred,
                            predicate_modifiers=t_mod,
                            arguments=(
                                FrameArgument(
                                    EdgeType.AGENT,
                                    FrameEntity(agent_cid, modifiers=int(ModifierFlag.DEF)),
                                ),
                                FrameArgument(
                                    EdgeType.GOAL,
                                    FrameEntity(goal_cid, modifiers=int(ModifierFlag.DEF)),
                                ),
                            ),
                        )
                        sig = f"L1|motion|{pred}|{agent_cid}|{goal_cid}|{t_mod}"
                    in_f = assert_f
                    ttype = "morph_inflect"

                else:
                    sub = rng.choice(("poss", "prop_poly"))
                    if sub == "poss":
                        poss_cid = rng.choice(_ANIMATE_AGENTS)
                        theme_cid = rng.choice(_L1_POSS_THEMES)
                        s_mod = rng.choice((0, int(ModifierFlag.NEG), int(ModifierFlag.PAST)))
                        poss_ent = FrameEntity(poss_cid, modifiers=int(ModifierFlag.DEF))
                        theme_ent = FrameEntity(theme_cid, modifiers=int(ModifierFlag.INDEF))
                        assert_f = SemanticFrame(
                            intent=Intent.ASSERT,
                            predicate="CONCEPT:have",
                            predicate_modifiers=s_mod,
                            arguments=(
                                FrameArgument(EdgeType.POSSESSOR, poss_ent),
                                FrameArgument(EdgeType.THEME, theme_ent),
                            ),
                        )
                        if s_mod in (0, int(ModifierFlag.NEG)) and rng.random() < 0.5:
                            in_f = SemanticFrame(
                                intent=Intent.ASK_YN,
                                predicate="CONCEPT:have",
                                arguments=(
                                    FrameArgument(EdgeType.POSSESSOR, poss_ent),
                                    FrameArgument(EdgeType.THEME, theme_ent),
                                ),
                            )
                            ttype = "simple_qa"
                        else:
                            in_f = assert_f
                            ttype = "simple_assert"
                        sig = f"L1|{ttype}|have|{poss_cid}|{theme_cid}|{s_mod}"
                    else:
                        subj_cid, prop_cid = rng.choice(_L1_PROP_POLY_PAIRS)
                        s_mod = rng.choice((0, int(ModifierFlag.NEG), int(ModifierFlag.PAST)))
                        assert_f = SemanticFrame(
                            intent=Intent.ASSERT,
                            predicate="CONCEPT:be",
                            predicate_modifiers=s_mod,
                            arguments=(
                                FrameArgument(
                                    EdgeType.THEME,
                                    FrameEntity(subj_cid, modifiers=int(ModifierFlag.DEF)),
                                ),
                                FrameArgument(
                                    EdgeType.HAS_PROP,
                                    FrameEntity(prop_cid, kind=NodeKind.PROPERTY),
                                ),
                            ),
                        )
                        in_f = assert_f
                        ttype = "simple_assert"
                        sig = f"L1|prop|{subj_cid}|{prop_cid}|{s_mod}"

                qa_key = _canonical_qa_key(in_f, assert_f)
                prop_key = _canonical_proposition_key(assert_f)
                if sig in reserved or qa_key in reserved or prop_key in reserved:
                    continue
                if forbidden and (
                    (_extract_frame_combo_triples(in_f) | _extract_frame_combo_triples(assert_f))
                    & forbidden
                ):
                    continue
                reserved.add(sig)
                reserved.add(qa_key)
                reserved.add(prop_key)
                actual_mod_name = _L1_MOD_NAME_BY_FLAG.get(
                    int(assert_f.predicate_modifiers), mod_name
                )
                pairs.append(
                    self._make_pair(
                        pair_id=f"{split}_l1_{seq:04d}",
                        split=split,
                        level=1,
                        task_type=ttype,
                        input_frame=in_f,
                        target_frame=assert_f,
                        signature=qa_key,
                        metadata={"morph_tag": actual_mod_name},
                    )
                )
                seq += 1

            return self._apply_variations_to_pairs(
                pairs,
                target_rate=eff_var,
                rng=rng,
                bounds=variation_bounds,
            )

    # ------------------------------------------------------------------
    # Level 2: Compositional OOD + Symmetric Cross-Lingual QA + MLC
    # ------------------------------------------------------------------

    def _generate_level_2_from_specs(
        self,
        specs: Sequence[_ComboSpec],
        count_pairs: int,
        *,
        split: str,
        seed: int,
        is_ood: bool,
        include_cross_lingual: bool,
        variation_rate: float,
        variation_bounds: tuple[float, float] | None,
        mlc_episode_count: int,
        reserved_signatures: set[str],
        used_oov_words: set[str],
        forbidden_combo_keys: Collection[tuple[str, str, str]] = (),
    ) -> tuple[list[CurriculumExample], list[BilingualPair], list[MLCEpisode]]:
        with scoped_store_cache(self.store):
            rng = random.Random(_derive_seed(seed, "level2", split))
            ordered = list(specs)
            rng.shuffle(ordered)

            pairs: list[BilingualPair] = []
            seq = 0

            # For train: greedily cover every single distinct atom appearing in ordered first
            if split == "train" and ordered:
                covered: set[str] = set()
                priority: list[_ComboSpec] = []
                remainder: list[_ComboSpec] = []
                for sp in ordered:
                    if any(a not in covered for a in sp.combo_key):
                        priority.append(sp)
                        covered.update(sp.combo_key)
                    else:
                        remainder.append(sp)
                ordered = priority + remainder

            forbidden_set = frozenset(forbidden_combo_keys)
            for sp in ordered:
                if len(pairs) >= count_pairs:
                    break
                if forbidden_set and sp.combo_key in forbidden_set:
                    continue
                make_qa = seq % 3 != 0
                in_f, tgt_f, ttype = self._combo_spec_to_frames(sp, rng, make_qa=make_qa)
                if forbidden_set and (
                    (_extract_frame_combo_triples(in_f) | _extract_frame_combo_triples(tgt_f))
                    & forbidden_set
                ):
                    continue
                qa_key = _canonical_qa_key(in_f, tgt_f)
                c0, c1, c2 = sp.combo_key
                base_sig = f"L2|{sp.kind}|{c0}|{c1}|{c2}|{ttype}"
                if base_sig in reserved_signatures or qa_key in reserved_signatures:
                    continue
                reserved_signatures.add(base_sig)
                reserved_signatures.add(qa_key)
                pairs.append(
                    self._make_pair(
                        pair_id=f"{split}_l2_{seq:04d}",
                        split=split,
                        level=2,
                        task_type=ttype,
                        input_frame=in_f,
                        target_frame=tgt_f,
                        signature=qa_key,
                        cross_lingual=False,
                        combo_key=sp.combo_key,
                        is_ood=is_ood,
                    )
                )
                seq += 1

                if (
                    include_cross_lingual
                    and make_qa
                    and len(pairs) < count_pairs
                    and (seq % 2 == 1)
                ):
                    x_sig = f"{qa_key}|xling"
                    if x_sig not in reserved_signatures:
                        reserved_signatures.add(x_sig)
                        pairs.append(
                            self._make_pair(
                                pair_id=f"{split}_l2_{seq:04d}",
                                split=split,
                                level=2,
                                task_type="cross_lingual_qa",
                                input_frame=in_f,
                                target_frame=tgt_f,
                                signature=x_sig,
                                cross_lingual=True,
                                combo_key=sp.combo_key,
                                is_ood=is_ood,
                            )
                        )
                        seq += 1

            flat, updated_pairs = self._apply_variations_to_pairs(
                pairs,
                target_rate=variation_rate,
                rng=rng,
                bounds=variation_bounds,
            )

            mlc_eps = list(
                self.generate_mlc_episodes(
                    mlc_episode_count,
                    split=split,
                    seed=seed,
                    num_nonces=2,
                    used_oov_words=used_oov_words,
                    reserved_signatures=reserved_signatures,
                    forbidden_combo_keys=forbidden_combo_keys,
                )
            )
            return flat, updated_pairs, mlc_eps

    def generate_level_2(
        self,
        count_pairs: int = 96,
        *,
        split: str = "train",
        seed: int | None = None,
        variation_rate: float | None = None,
        variation_bounds: tuple[float, float] | None = DEFAULT_VARIATION_BOUNDS,
        include_cross_lingual: bool = True,
        mlc_episode_count: int = 4,
        reserved_signatures: set[str] | None = None,
        used_oov_words: set[str] | None = None,
        forbidden_combo_keys: Collection[tuple[str, str, str]] | None = None,
    ) -> tuple[list[CurriculumExample], list[BilingualPair], list[MLCEpisode]]:
        """Generate Level 2 compositional + cross-lingual QA pairs and dynamic MLC episodes."""
        base_seed = self.seed if seed is None else int(seed)
        tr_s, eid_s, ood_s, cal_s = self._partition_combo_universe(base_seed)
        pool_map = {
            "train": (tr_s, False),
            "eval_id": (eid_s, False),
            "eval_ood": (ood_s, True),
            "calibration": (cal_s, False),
        }
        if split not in pool_map:
            raise ValueError(f"Unknown split {split!r}; expected one of {sorted(pool_map)}")
        specs, is_ood = pool_map[split]
        eff_var = self.natural_variation_rate if variation_rate is None else float(variation_rate)
        reserved = reserved_signatures if reserved_signatures is not None else set()
        used_oov = used_oov_words if used_oov_words is not None else set()
        if forbidden_combo_keys is None:
            eff_forbidden: Collection[tuple[str, str, str]] = (
                frozenset(sp.combo_key for sp in (*tr_s, *eid_s))
                if is_ood
                else frozenset(sp.combo_key for sp in ood_s)
            )
        else:
            eff_forbidden = forbidden_combo_keys
        return self._generate_level_2_from_specs(
            specs,
            count_pairs,
            split=split,
            seed=base_seed,
            is_ood=is_ood,
            include_cross_lingual=include_cross_lingual,
            variation_rate=eff_var,
            variation_bounds=variation_bounds,
            mlc_episode_count=mlc_episode_count,
            reserved_signatures=reserved,
            used_oov_words=used_oov,
            forbidden_combo_keys=eff_forbidden,
        )

    # ------------------------------------------------------------------
    # Level 3: MiniWorld 2-4 hop, compounds, state-tracking, UNKNOWN
    # ------------------------------------------------------------------

    def _scenario_hop_context_turns(
        self,
        sc: MultiHopScenario,
        lang: Lang,
    ) -> tuple[ContextTurn, ...]:
        """Realize active world facts (along the hop chain) as EN/VI context turns."""
        active_by_triple = {
            (wf.src_id, wf.rel_type, wf.dst_id): wf
            for wf in sc.world.get_active_facts(include_ontology=True)
        }
        turns: list[ContextTurn] = []
        for step in sc.chain.hops:
            wf = active_by_triple.get((step.src_id, step.rel_type, step.dst_id))
            if wf is None:
                continue
            try:
                f = sc.world.fact_to_frame(wf)
                g = f.to_bin_graph(
                    max_entity_slots=self.max_entity_slots,
                    max_frame_depth=self.max_frame_depth,
                )
                txt, _ = self._realize_with_id(
                    f, lang, attach_wrappers=False, label="l3_hop_ctx", skip_validate=True
                )
            except (ValueError, LookupError):
                continue
            turns.append(ContextTurn("world", lang, txt, f, g, tick=step.valid_from_tick))
        return tuple(turns)

    def _scenario_hop_context_pair(
        self,
        sc: MultiHopScenario,
        forbidden_combo_keys: frozenset[tuple[str, str, str]],
    ) -> tuple[tuple[ContextTurn, ...], tuple[ContextTurn, ...]] | None:
        """Build shared-graph ``(ctx_en, ctx_vi)`` tuples once, aborting early on forbidden hops."""
        active_by_triple = {
            (wf.src_id, wf.rel_type, wf.dst_id): wf
            for wf in sc.world.get_active_facts(include_ontology=True)
        }
        ctx_en: list[ContextTurn] = []
        ctx_vi: list[ContextTurn] = []
        for step in sc.chain.hops:
            wf = active_by_triple.get((step.src_id, step.rel_type, step.dst_id))
            if wf is None:
                return None
            try:
                f = sc.world.fact_to_frame(wf)
                if forbidden_combo_keys and (
                    _extract_frame_combo_triples(f) & forbidden_combo_keys
                ):
                    return None
                g = f.to_bin_graph(
                    max_entity_slots=self.max_entity_slots,
                    max_frame_depth=self.max_frame_depth,
                )
                txt_en, _ = self._realize_with_id(
                    f, Lang.EN, attach_wrappers=False, label="l3_hop_ctx", skip_validate=True
                )
                txt_vi, _ = self._realize_with_id(
                    f, Lang.VI, attach_wrappers=False, label="l3_hop_ctx", skip_validate=True
                )
            except (ValueError, LookupError):
                return None
            ctx_en.append(ContextTurn("world", Lang.EN, txt_en, f, g, tick=step.valid_from_tick))
            ctx_vi.append(ContextTurn("world", Lang.VI, txt_vi, f, g, tick=step.valid_from_tick))
        return tuple(ctx_en), tuple(ctx_vi)

    def _build_multihop_pair(
        self,
        *,
        pair_id: str,
        split: str,
        world_seed: int,
        hops: int,
        scenario_type: str,
        distractor_count: int,
        sync_store: MemoryStore | None,
        reserved: set[str],
        cross_lingual: bool = False,
        forbidden_combo_keys: frozenset[tuple[str, str, str]] = frozenset(),
        include_world_snapshot: bool = True,
    ) -> BilingualPair | None:
        sc = create_multihop_scenario(
            world_seed,
            hops=hops,
            scenario_type=scenario_type,
            model_config=self.model_config,
        )
        chain = sc.chain
        if not chain.known or chain.depth != hops:
            return None

        qa_key = _canonical_qa_key(sc.query_frame, sc.answer_frame)
        if qa_key in reserved:
            return None

        if forbidden_combo_keys:
            qa_triples = _extract_frame_combo_triples(
                sc.query_frame
            ) | _extract_frame_combo_triples(sc.answer_frame)
            if qa_triples & forbidden_combo_keys:
                return None

        # Avoid awkward Vietnamese double "có có" on CONCEPT:furry YN questions
        q_vi_preview = self.realizer.realize(sc.query_frame, lang=Lang.VI)
        if "có có " in q_vi_preview.lower():
            return None

        ctx_pair = self._scenario_hop_context_pair(sc, forbidden_combo_keys)
        if ctx_pair is None:
            return None
        ctx_en, ctx_vi = ctx_pair

        d_seed = _derive_seed(world_seed, "distractors", split)
        if sync_store is not None:
            sc_synced = sc.sync_to_store(sync_store, include_embeds=True)
            chain = sc_synced.chain
            if distractor_count > 0:
                sc_synced.world.inject_distractor_facts(
                    sync_store,
                    count=distractor_count,
                    seed=d_seed,
                    prefix=f"distractor_{world_seed}",
                )

        sync_hook = _make_multihop_sync_hook(
            world_seed=world_seed,
            hops=hops,
            scenario_type=scenario_type,
            model_config=self.model_config,
            distractor_count=distractor_count,
            distractor_seed=d_seed,
        )
        reserved.add(qa_key)
        return self._make_pair(
            pair_id=pair_id,
            split=split,
            level=3,
            task_type="multihop_qa",
            input_frame=sc.query_frame,
            target_frame=sc.answer_frame,
            signature=qa_key,
            cross_lingual=cross_lingual,
            en_context=ctx_en,
            vi_context=ctx_vi,
            hop_chain=chain,
            world_seed=world_seed,
            world_snapshot=sc.world.snapshot() if include_world_snapshot else None,
            sync_world_to_store=sync_hook,
            metadata={
                "scenario_type": scenario_type,
                "hops": hops,
                "bridge_entities": list(chain.bridge_entities),
                "bridge_relations": list(chain.bridge_relations),
                "distractor_count": distractor_count,
            },
        )

    def _build_compound_pair(
        self,
        *,
        pair_id: str,
        split: str,
        rng: random.Random,
        conn_type: EdgeType,
        reserved: set[str],
        forbidden_combo_keys: frozenset[tuple[str, str, str]] = frozenset(),
    ) -> BilingualPair | None:
        if conn_type == EdgeType.AND:
            if rng.random() < 0.5:
                e1, e2 = rng.sample(_COMP_SPATIAL_ENTITIES, k=2)
                l1, l2 = rng.sample(_COMP_CONTAINERS_IN, k=2)
                sub = SemanticFrame(
                    intent=Intent.ASSERT,
                    predicate="CONCEPT:at_in",
                    arguments=(
                        FrameArgument(
                            EdgeType.THEME, FrameEntity(e2, modifiers=int(ModifierFlag.DEF))
                        ),
                        FrameArgument(
                            EdgeType.LOCATION, FrameEntity(l2, modifiers=int(ModifierFlag.DEF))
                        ),
                    ),
                )
                main = SemanticFrame(
                    intent=Intent.ASSERT,
                    predicate="CONCEPT:at_in",
                    arguments=(
                        FrameArgument(
                            EdgeType.THEME, FrameEntity(e1, modifiers=int(ModifierFlag.DEF))
                        ),
                        FrameArgument(
                            EdgeType.LOCATION, FrameEntity(l1, modifiers=int(ModifierFlag.DEF))
                        ),
                    ),
                    sub_clauses=(SubClause(EdgeType.AND, sub),),
                )
            else:
                p1, a1s, o1s = rng.choice(_ACTION_SPECS[:10])
                p2, a2s, _ = rng.choice(_INTRANSITIVE_SPECS[:4])
                a1 = rng.choice(a1s)
                o1 = rng.choice(o1s)
                a2 = rng.choice(a2s)
                o1_mod = 0 if o1 in _UNCOUNTABLE_OBJS else int(ModifierFlag.DEF)
                sub = SemanticFrame(
                    intent=Intent.ASSERT,
                    predicate=p2,
                    arguments=(
                        FrameArgument(
                            EdgeType.AGENT, FrameEntity(a2, modifiers=int(ModifierFlag.DEF))
                        ),
                    ),
                )
                main = SemanticFrame(
                    intent=Intent.ASSERT,
                    predicate=p1,
                    arguments=(
                        FrameArgument(
                            EdgeType.AGENT, FrameEntity(a1, modifiers=int(ModifierFlag.DEF))
                        ),
                        FrameArgument(EdgeType.PATIENT, FrameEntity(o1, modifiers=o1_mod)),
                    ),
                    sub_clauses=(SubClause(EdgeType.AND, sub),),
                )

        elif conn_type == EdgeType.BECAUSE:
            reason_subj, reason_prop = rng.choice(_BECAUSE_REASONS)
            sub = SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:be",
                arguments=(
                    FrameArgument(
                        EdgeType.THEME, FrameEntity(reason_subj, modifiers=int(ModifierFlag.DEF))
                    ),
                    FrameArgument(
                        EdgeType.HAS_PROP, FrameEntity(reason_prop, kind=NodeKind.PROPERTY)
                    ),
                ),
            )
            if rng.random() < 0.5:
                agent = rng.choice(_ANIMATE_AGENTS)
                pred, pat = rng.choice(_BECAUSE_ACTIONS)
                pat_mod = 0 if pat in _UNCOUNTABLE_OBJS else int(ModifierFlag.DEF)
                main = SemanticFrame(
                    intent=Intent.ASSERT,
                    predicate=pred,
                    arguments=(
                        FrameArgument(
                            EdgeType.AGENT, FrameEntity(agent, modifiers=int(ModifierFlag.DEF))
                        ),
                        FrameArgument(EdgeType.PATIENT, FrameEntity(pat, modifiers=pat_mod)),
                    ),
                    sub_clauses=(SubClause(EdgeType.BECAUSE, sub),),
                )
            else:
                ent = rng.choice(
                    (
                        "CONCEPT:cat",
                        "CONCEPT:dog",
                        "CONCEPT:bird",
                        "CONCEPT:child",
                        "CONCEPT:student",
                    )
                )
                loc = rng.choice(
                    (
                        "CONCEPT:kitchen",
                        "CONCEPT:bedroom",
                        "CONCEPT:living_room",
                        "CONCEPT:garden",
                        "CONCEPT:house",
                    )
                )
                main = SemanticFrame(
                    intent=Intent.ASSERT,
                    predicate="CONCEPT:at_in",
                    arguments=(
                        FrameArgument(
                            EdgeType.THEME, FrameEntity(ent, modifiers=int(ModifierFlag.DEF))
                        ),
                        FrameArgument(
                            EdgeType.LOCATION, FrameEntity(loc, modifiers=int(ModifierFlag.DEF))
                        ),
                    ),
                    sub_clauses=(SubClause(EdgeType.BECAUSE, sub),),
                )

        else:
            cond_subj, cond_prop = rng.choice(_IF_CONDS)
            sub = SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:be",
                arguments=(
                    FrameArgument(
                        EdgeType.THEME, FrameEntity(cond_subj, modifiers=int(ModifierFlag.DEF))
                    ),
                    FrameArgument(
                        EdgeType.HAS_PROP, FrameEntity(cond_prop, kind=NodeKind.PROPERTY)
                    ),
                ),
            )
            if rng.random() < 0.55:
                agent = rng.choice(_ANIMATE_AGENTS)
                pred, pat = rng.choice(_IF_ACTIONS)
                pat_mod = 0 if pat in _UNCOUNTABLE_OBJS else int(ModifierFlag.DEF)
                main = SemanticFrame(
                    intent=Intent.ASSERT,
                    predicate=pred,
                    arguments=(
                        FrameArgument(
                            EdgeType.AGENT, FrameEntity(agent, modifiers=int(ModifierFlag.DEF))
                        ),
                        FrameArgument(EdgeType.PATIENT, FrameEntity(pat, modifiers=pat_mod)),
                    ),
                    sub_clauses=(SubClause(EdgeType.IF_THEN, sub),),
                )
            else:
                ent = rng.choice(
                    (
                        "CONCEPT:cat",
                        "CONCEPT:dog",
                        "CONCEPT:key",
                        "CONCEPT:book",
                        "CONCEPT:apple",
                        "CONCEPT:ball",
                    )
                )
                loc = rng.choice(
                    (
                        "CONCEPT:garden",
                        "CONCEPT:kitchen",
                        "CONCEPT:bedroom",
                        "CONCEPT:box",
                        "CONCEPT:cabinet",
                    )
                )
                main = SemanticFrame(
                    intent=Intent.ASSERT,
                    predicate="CONCEPT:at_in",
                    arguments=(
                        FrameArgument(
                            EdgeType.THEME, FrameEntity(ent, modifiers=int(ModifierFlag.DEF))
                        ),
                        FrameArgument(
                            EdgeType.LOCATION, FrameEntity(loc, modifiers=int(ModifierFlag.DEF))
                        ),
                    ),
                    sub_clauses=(SubClause(EdgeType.IF_THEN, sub),),
                )

        qa_key = _canonical_qa_key(main, main)
        if qa_key in reserved:
            return None
        if forbidden_combo_keys and (_extract_frame_combo_triples(main) & forbidden_combo_keys):
            return None
        reserved.add(qa_key)
        return self._make_pair(
            pair_id=pair_id,
            split=split,
            level=3,
            task_type="compound_clause",
            input_frame=main,
            target_frame=main,
            signature=qa_key,
            metadata={"connector": conn_type.name},
        )

    def _build_state_tracking_pair(
        self,
        *,
        pair_id: str,
        split: str,
        world_seed: int,
        pattern_idx: int,
        distractor_count: int,
        sync_store: MemoryStore | None,
        reserved: set[str],
        forbidden_combo_keys: frozenset[tuple[str, str, str]] = frozenset(),
        include_world_snapshot: bool = True,
    ) -> BilingualPair | None:
        w, q_ent, q_rel, actions_used = _build_state_tracking_world(
            world_seed, pattern_idx, self.model_config
        )
        chain = w.query(q_ent, q_rel)
        if not chain.known:
            return None

        qf = w.query_to_frame(q_ent, q_rel)
        af = w.answer_to_frame(chain)

        qa_key = _canonical_qa_key(qf, af)
        if qa_key in reserved:
            return None

        if forbidden_combo_keys:
            qa_triples = _extract_frame_combo_triples(qf) | _extract_frame_combo_triples(af)
            if qa_triples & forbidden_combo_keys:
                return None

        ev_items: list[tuple[int, SemanticFrame]] = []
        for rec in w.history:
            if not rec.accepted:
                continue
            ev_f = rec.event_frame if rec.event_frame is not None else w.event_to_frame(rec)
            if ev_f is None:
                continue
            if forbidden_combo_keys and (
                _extract_frame_combo_triples(ev_f) & forbidden_combo_keys
            ):
                return None
            ev_items.append((rec.tick, ev_f))

        ctx_en: list[ContextTurn] = []
        ctx_vi: list[ContextTurn] = []
        for tick, ev_f in ev_items:
            try:
                ev_g = ev_f.to_bin_graph(
                    max_entity_slots=self.max_entity_slots,
                    max_frame_depth=self.max_frame_depth,
                )
                txt_en, _ = self._realize_with_id(
                    ev_f, Lang.EN, attach_wrappers=False, label="st_ev_en", skip_validate=True
                )
                txt_vi, _ = self._realize_with_id(
                    ev_f, Lang.VI, attach_wrappers=False, label="st_ev_vi", skip_validate=True
                )
            except (ValueError, LookupError):
                continue
            ctx_en.append(ContextTurn("world", Lang.EN, txt_en, ev_f, ev_g, tick=tick))
            ctx_vi.append(ContextTurn("world", Lang.VI, txt_vi, ev_f, ev_g, tick=tick))

        if not ctx_en:
            return None

        d_seed = _derive_seed(world_seed, "st_distractors", split)
        if sync_store is not None:
            w.sync_to_store(sync_store, include_embeds=True)
            chain = w.reattach_fact_ids(chain)
            if distractor_count > 0:
                w.inject_distractor_facts(
                    sync_store,
                    count=distractor_count,
                    seed=d_seed,
                    prefix=f"distractor_st_{world_seed}",
                )

        sync_hook = _make_state_tracking_sync_hook(
            world_seed=world_seed,
            pattern_idx=pattern_idx,
            model_config=self.model_config,
            distractor_count=distractor_count,
            distractor_seed=d_seed,
        )
        reserved.add(qa_key)
        return self._make_pair(
            pair_id=pair_id,
            split=split,
            level=3,
            task_type="state_tracking_qa",
            input_frame=qf,
            target_frame=af,
            signature=qa_key,
            en_context=ctx_en,
            vi_context=ctx_vi,
            hop_chain=chain,
            world_seed=world_seed,
            world_snapshot=w.snapshot() if include_world_snapshot else None,
            sync_world_to_store=sync_hook,
            metadata={"actions": actions_used, "final_tick": w.tick, "pattern_idx": pattern_idx % 4},
        )

    def _build_unknown_pair(
        self,
        *,
        pair_id: str,
        split: str,
        world_seed: int,
        variant_idx: int,
        distractor_count: int,
        sync_store: MemoryStore | None,
        reserved: set[str],
        forbidden_combo_keys: frozenset[tuple[str, str, str]] = frozenset(),
        include_world_snapshot: bool = True,
    ) -> BilingualPair | None:
        rng = random.Random(world_seed)
        w = MiniWorld(seed=world_seed, model_config=self.model_config, auto_populate=True)
        mode = variant_idx % 3

        item_cid = rng.choice(_UNK_ITEMS)
        color_cid = rng.choice(_ST_COLORS)
        size_cid = rng.choice(
            ("CONCEPT:big", "CONCEPT:small", "CONCEPT:heavy", "CONCEPT:light_weight")
        )
        unplaced_id = f"ENTITY:unplaced_{item_cid.split(':', 1)[1]}_{world_seed}"

        if mode == 0:
            w.add_item(
                unplaced_id,
                concept_id=item_cid,
                location_id=None,
                color=color_cid,
                size=size_cid,
            )
            q_rel = "AT_IN"
            chain = w.query(unplaced_id, q_rel)
            qf = w.query_to_frame(unplaced_id, q_rel, include_entity_meta=False)
        elif mode == 1:
            w.add_item(
                unplaced_id,
                concept_id=item_cid,
                location_id=None,
                color=color_cid,
                size=size_cid,
            )
            q_rel = "POSSESSOR"
            chain = w.query(unplaced_id, q_rel)
            qf = w.query_to_frame(unplaced_id, q_rel, include_entity_meta=False)
        else:
            w.add_item(
                unplaced_id,
                concept_id=item_cid,
                location_id=None,
                color=None,
                size=size_cid,
            )
            q_rel = "HAS_PROP"
            chain = w.query_property(unplaced_id, prop_kind="COLOR", inherit=False)
            qf = SemanticFrame(
                intent=Intent.ASK_WH,
                predicate="CONCEPT:be",
                arguments=(
                    FrameArgument(
                        EdgeType.THEME,
                        FrameEntity(
                            item_cid, modifiers=int(ModifierFlag.DEF), properties=(size_cid,)
                        ),
                    ),
                    FrameArgument(
                        EdgeType.HAS_PROP, FrameEntity(kind=NodeKind.QUERY_VAR, is_query=True)
                    ),
                ),
            )

        if chain.known:
            return None

        af = w.answer_to_frame(chain)
        if af.intent != Intent.ABSTAIN:
            af = SemanticFrame(intent=Intent.ABSTAIN)

        qa_key = _canonical_qa_key(qf, af)
        if qa_key in reserved:
            return None
        if forbidden_combo_keys and (_extract_frame_combo_triples(qf) & forbidden_combo_keys):
            return None

        # Attach unrelated distracting world context turns to break the len(context_turns)==0 shortcut.
        target_ctx = rng.choice((2, 3))
        cand_facts = [
            wf
            for wf in w.get_active_facts(fact_kind="TRANSIENT")
            if wf.rel_type in ("AT_IN", "AT_ON")
            and wf.src_id != unplaced_id
            and wf.dst_id != unplaced_id
        ]
        rng.shuffle(cand_facts)
        ctx_en: list[ContextTurn] = []
        ctx_vi: list[ContextTurn] = []
        for wf in cand_facts:
            if len(ctx_en) >= target_ctx:
                break
            se = w.get_entity(wf.src_id)
            de = w.get_entity(wf.dst_id)
            if (se is not None and se.concept_id == item_cid) or (
                de is not None and de.concept_id == item_cid
            ):
                continue
            try:
                cf = w.fact_to_frame(wf, include_entity_meta=False)
                if forbidden_combo_keys and (
                    _extract_frame_combo_triples(cf) & forbidden_combo_keys
                ):
                    continue
                cg = cf.to_bin_graph(
                    max_entity_slots=self.max_entity_slots,
                    max_frame_depth=self.max_frame_depth,
                )
                t_en, _ = self._realize_with_id(
                    cf, Lang.EN, attach_wrappers=False, label="l3_unk_ctx", skip_validate=True
                )
                t_vi, _ = self._realize_with_id(
                    cf, Lang.VI, attach_wrappers=False, label="l3_unk_ctx", skip_validate=True
                )
            except (ValueError, LookupError):
                continue
            ctx_en.append(ContextTurn("world", Lang.EN, t_en, cf, cg, tick=len(ctx_en)))
            ctx_vi.append(ContextTurn("world", Lang.VI, t_vi, cf, cg, tick=len(ctx_vi)))
        extra_ctx_items: list[tuple[str, str, str, str]] = []
        if len(ctx_en) < 2:
            rooms_list = list(w.rooms)
            rng.shuffle(rooms_list)
            alt_items = [c for c in _UNK_ITEMS if c != item_cid]
            rng.shuffle(alt_items)
            for ac in alt_items:
                if len(ctx_en) >= 2:
                    break
                for rm_id in rooms_list:
                    rm_ent = w.get_entity(rm_id)
                    if rm_ent is None:
                        continue
                    if forbidden_combo_keys and (
                        ("CONCEPT:at_in", ac, rm_ent.concept_id) in forbidden_combo_keys
                    ):
                        continue
                    try:
                        cf = SemanticFrame(
                            intent=Intent.ASSERT,
                            predicate="CONCEPT:at_in",
                            arguments=(
                                FrameArgument(
                                    EdgeType.THEME,
                                    w.entity_to_frame_entity(ac, include_entity_meta=False),
                                ),
                                FrameArgument(
                                    EdgeType.LOCATION,
                                    w.entity_to_frame_entity(rm_id, include_entity_meta=False),
                                ),
                            ),
                        )
                        if forbidden_combo_keys and (
                            _extract_frame_combo_triples(cf) & forbidden_combo_keys
                        ):
                            continue
                        cg = cf.to_bin_graph(
                            max_entity_slots=self.max_entity_slots,
                            max_frame_depth=self.max_frame_depth,
                        )
                        t_en, _ = self._realize_with_id(
                            cf, Lang.EN, attach_wrappers=False, label="l3_unk_ctx", skip_validate=True
                        )
                        t_vi, _ = self._realize_with_id(
                            cf, Lang.VI, attach_wrappers=False, label="l3_unk_ctx", skip_validate=True
                        )
                    except (ValueError, LookupError):
                        continue
                    did = f"ENTITY:unk_ctx_{ac.split(':', 1)[1]}_{world_seed}_{len(extra_ctx_items)}"
                    w.add_item(did, concept_id=ac, location_id=rm_id, portable=True, location_rel="AT_IN")
                    extra_ctx_items.append((did, ac, rm_id, "AT_IN"))
                    ctx_en.append(ContextTurn("world", Lang.EN, t_en, cf, cg, tick=len(ctx_en)))
                    ctx_vi.append(ContextTurn("world", Lang.VI, t_vi, cf, cg, tick=len(ctx_vi)))
                    break

        d_seed = _derive_seed(world_seed, "unk_distractors", split)
        if sync_store is not None:
            w.sync_to_store(sync_store, include_embeds=True)
            if distractor_count > 0:
                w.inject_distractor_facts(
                    sync_store,
                    count=distractor_count,
                    seed=d_seed,
                    prefix=f"distractor_unk_{world_seed}",
                )

        cfg = self.model_config
        frozen_extra_ctx = tuple(extra_ctx_items)

        def _sync_unk(store: MemoryStore) -> HopChain:
            ww = MiniWorld(seed=world_seed, model_config=cfg, auto_populate=True)
            ww.add_item(
                unplaced_id,
                concept_id=item_cid,
                location_id=None,
                color=None if mode == 2 else color_cid,
                size=size_cid,
            )
            for did, ac, rm_id, lrel in frozen_extra_ctx:
                ww.add_item(did, concept_id=ac, location_id=rm_id, portable=True, location_rel=lrel)
            ww.sync_to_store(store, include_embeds=True)
            if distractor_count > 0:
                ww.inject_distractor_facts(
                    store,
                    count=distractor_count,
                    seed=d_seed,
                    prefix=f"distractor_unk_{world_seed}",
                )
            return (
                ww.query_property(unplaced_id, prop_kind="COLOR", inherit=False)
                if mode == 2
                else ww.query(unplaced_id, q_rel)
            )

        reserved.add(qa_key)
        return self._make_pair(
            pair_id=pair_id,
            split=split,
            level=3,
            task_type="unknown_abstain",
            input_frame=qf,
            target_frame=af,
            signature=qa_key,
            en_context=tuple(ctx_en),
            vi_context=tuple(ctx_vi),
            is_unknown=True,
            hop_chain=chain,
            world_seed=world_seed,
            world_snapshot=w.snapshot() if include_world_snapshot else None,
            sync_world_to_store=_sync_unk,
            metadata={"unknown_mode": mode, "query_rel": q_rel, "entity_id": unplaced_id},
        )

    def generate_level_3(
        self,
        count_pairs: int = 72,
        *,
        split: str = "train",
        seed: int | None = None,
        variation_rate: float | None = None,
        variation_bounds: tuple[float, float] | None = DEFAULT_VARIATION_BOUNDS,
        unknown_rate: float | None = None,
        unknown_bounds: tuple[float, float] | None = DEFAULT_UNKNOWN_BOUNDS,
        distractor_count: int | None = None,
        sync_store: MemoryStore | None = None,
        reserved_signatures: set[str] | None = None,
        forbidden_combo_keys: Collection[tuple[str, str, str]] = (),
        include_world_snapshots: bool | None = None,
    ) -> tuple[list[CurriculumExample], list[BilingualPair]]:
        """Generate Level 3 pairs: MiniWorld 2-4 hop, AND/BECAUSE/IF_THEN, state-tracking, UNKNOWN."""
        if count_pairs <= 0:
            return [], []
        cache_ctx = (
            nullcontext() if sync_store is self.store else scoped_store_cache(self.store)
        )
        with cache_ctx:
            base_seed = self.seed if seed is None else int(seed)
            eff_seed = _derive_seed(base_seed, "level3", split)
            rng = random.Random(eff_seed)
            reserved = reserved_signatures if reserved_signatures is not None else set()
            forbidden = frozenset(forbidden_combo_keys)
            eff_var = (
                self.natural_variation_rate if variation_rate is None else float(variation_rate)
            )
            eff_unk = self.unknown_rate if unknown_rate is None else float(unknown_rate)
            eff_dist = (
                self.distractor_count if distractor_count is None else int(distractor_count)
            )
            eff_snap = (
                self.include_world_snapshots
                if include_world_snapshots is None
                else bool(include_world_snapshots)
            )

            n_unk = _compute_bounded_quota(count_pairs, eff_unk, unknown_bounds)
            known_pairs = count_pairs - n_unk
            n_mh = max(3 if known_pairs >= 6 else known_pairs, round(known_pairs * 0.45))
            n_comp = max(3 if known_pairs >= 6 else 0, round(known_pairs * 0.28))
            n_st = max(0, known_pairs - n_mh - n_comp)
            while n_mh + n_comp + n_st > known_pairs:
                if n_mh > 1:
                    n_mh -= 1
                elif n_comp > 0:
                    n_comp -= 1
                else:
                    n_st -= 1

            pairs: list[BilingualPair] = []
            seq = 0

            # 1. 2-4 hop MiniWorld multi-hop reasoning
            added_mh = 0
            offset = 0
            while added_mh < n_mh and offset < max(1200, n_mh * 50):
                stype, hops = _MH_CONFIGS[(added_mh + offset // 8) % len(_MH_CONFIGS)]
                w_seed = _derive_seed(base_seed, "l3_mh", split, offset) % (2**31 - 1)
                offset += 1
                pair = self._build_multihop_pair(
                    pair_id=f"{split}_l3_{seq:04d}",
                    split=split,
                    world_seed=w_seed,
                    hops=hops,
                    scenario_type=stype,
                    distractor_count=eff_dist,
                    sync_store=sync_store,
                    reserved=reserved,
                    cross_lingual=(added_mh % 4 == 3),
                    forbidden_combo_keys=forbidden,
                    include_world_snapshot=eff_snap,
                )
                if pair is not None:
                    pairs.append(pair)
                    seq += 1
                    added_mh += 1

            # 2. Compound clauses (AND, BECAUSE, IF_THEN)
            conns = (EdgeType.AND, EdgeType.BECAUSE, EdgeType.IF_THEN)
            added_comp = 0
            c_att = 0
            while added_comp < n_comp and c_att < max(800, n_comp * 40):
                conn = conns[added_comp % 3]
                c_att += 1
                pair = self._build_compound_pair(
                    pair_id=f"{split}_l3_{seq:04d}",
                    split=split,
                    rng=rng,
                    conn_type=conn,
                    reserved=reserved,
                    forbidden_combo_keys=forbidden,
                )
                if pair is not None:
                    pairs.append(pair)
                    seq += 1
                    added_comp += 1

            # 3. Multi-turn state-tracking mini-dialogues across all 8 MiniWorld actions
            added_st = 0
            st_att = 0
            while added_st < n_st and st_att < max(600, n_st * 40):
                w_seed = _derive_seed(base_seed, "l3_st", split, st_att) % (2**31 - 1)
                p_idx = added_st + (st_att // 20)
                st_att += 1
                pair = self._build_state_tracking_pair(
                    pair_id=f"{split}_l3_{seq:04d}",
                    split=split,
                    world_seed=w_seed,
                    pattern_idx=p_idx,
                    distractor_count=eff_dist,
                    sync_store=sync_store,
                    reserved=reserved,
                    forbidden_combo_keys=forbidden,
                    include_world_snapshot=eff_snap,
                )
                if pair is not None:
                    pairs.append(pair)
                    seq += 1
                    added_st += 1

            # 4. UNKNOWN abstention items (exact quota)
            added_unk = 0
            u_att = 0
            while added_unk < n_unk and u_att < max(1200, n_unk * 50):
                w_seed = _derive_seed(base_seed, "l3_unk", split, u_att) % (2**31 - 1)
                u_att += 1
                pair = self._build_unknown_pair(
                    pair_id=f"{split}_l3_{seq:04d}",
                    split=split,
                    world_seed=w_seed,
                    variant_idx=added_unk + u_att,
                    distractor_count=eff_dist,
                    sync_store=sync_store,
                    reserved=reserved,
                    forbidden_combo_keys=forbidden,
                    include_world_snapshot=eff_snap,
                )
                if pair is not None:
                    pairs.append(pair)
                    seq += 1
                    added_unk += 1

            rng.shuffle(pairs)
            return self._apply_variations_to_pairs(
                pairs,
                target_rate=eff_var,
                rng=rng,
                bounds=variation_bounds,
            )
