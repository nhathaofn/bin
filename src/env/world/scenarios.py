"""Multi-hop scenario factory (1-4 hops) and two-tier retrieval helper."""

from __future__ import annotations

import random
from collections.abc import Sequence

import numpy as np

from src.config import ModelConfig, RetrievalConfig
from src.env.world.models import MultiHopScenario
from src.env.world.ontology import (
    _ONTOLOGY_CHAIN_SEEDS,
    SEED_AGENT_NAMES,
    SEED_COLORS,
    SEED_ROOMS,
    SPATIAL_REL_NAMES,
    _concept_slug,
    _load_seed_ontology,
)
from src.memory.store import MemoryStore, RetrievedFact
from src.utils import is_strict_int

__all__ = [
    "create_multihop_scenario",
    "retrieve_multihop_facts",
]


def create_multihop_scenario(
    seed: int,
    hops: int = 3,
    *,
    scenario_type: str = "spatial",
    model_config: ModelConfig | None = None,
    include_extra_rooms: bool = True,
) -> MultiHopScenario:
    """Create a clean, deterministic 1–4 hop :class:`MiniWorld` scenario with ground-truth chain.

    Supported ``scenario_type`` values:
    - ``"spatial"`` (1–4 hops): ``item -> container_1 -> ... -> room`` (with ``AT_IN`` / ``AT_ON``).
    - ``"ownership"`` (2–4 hops): ``item -> container* -> agent -> room`` (``POSSESSOR`` + ``AT_IN``).
    - ``"ontology"`` (1–4 hops): ``entity -> CONCEPT:... -> ...`` taxonomic ``IS_A`` chain.
    - ``"property"`` (1–3 hops): direct (1-hop) or ``IS_A* -> HAS_PROP`` inherited property chain
      (max non-redundant inheritance depth in ``data/seed/concepts.json`` is 3).
    - ``"locked"`` (2–4 hops): ``item -> container* -> locked_container --LOCKED_BY--> agent``.
    """
    if not is_strict_int(hops) or not (1 <= hops <= 4):
        raise ValueError(f"hops must be an int in [1, 4], got {hops!r}")
    stype = str(scenario_type).strip().lower()
    if stype not in {"spatial", "ownership", "ontology", "property", "locked"}:
        raise ValueError(
            f"Unknown scenario_type {scenario_type!r}; "
            "expected 'spatial', 'ownership', 'ontology', 'property', or 'locked'"
        )

    from src.env.world import MiniWorld

    world = MiniWorld(
        seed=int(seed),
        model_config=model_config,
        auto_populate=False,
        episode_prefix=f"multihop_{stype}_h{hops}",
    )
    rng = random.Random(int(seed) * 31 + hops * 17)
    ontology = _load_seed_ontology()

    rooms = list(rng.sample(SEED_ROOMS, k=len(SEED_ROOMS)))
    target_room_cid = rooms[0]
    target_room_id = world.add_room(
        f"ENTITY:room_{_concept_slug(target_room_cid)}", concept_id=target_room_cid
    )
    if include_extra_rooms:
        for r_cid in rooms[1:3]:
            world.add_room(f"ENTITY:room_{_concept_slug(r_cid)}", concept_id=r_cid)

    agent_name = rng.choice(SEED_AGENT_NAMES)
    agent_role = rng.choice(("CONCEPT:student", "CONCEPT:teacher", "CONCEPT:friend"))
    agent_id = world.add_agent(
        f"ENTITY:agent_{agent_name.lower()}",
        proper_name=agent_name,
        concept_id=agent_role,
        room_id=target_room_id,
        set_active=True,
    )

    if stype == "spatial":
        item_cid = rng.choice(("CONCEPT:key", "CONCEPT:apple", "CONCEPT:pen", "CONCEPT:ball", "CONCEPT:book"))
        container_pool = ["CONCEPT:cabinet", "CONCEPT:bag", "CONCEPT:box", "CONCEPT:bowl", "CONCEPT:bottle"]
        rng.shuffle(container_pool)
        chain = world.build_chain(
            hops=hops,
            item_concept=item_cid,
            room_id=target_room_id,
            container_concepts=container_pool[: max(0, hops - 1)],
            all_open=True,
        )
        q_ent = chain.query_entity
        q_rel = "AT_IN"
        q_frame = world.query_to_frame(q_ent, q_rel)
        a_frame = world.answer_to_frame(chain)

    elif stype == "ownership":
        if hops < 2:
            raise ValueError("scenario_type='ownership' requires hops in [2, 4]")
        item_cid = rng.choice(("CONCEPT:key", "CONCEPT:watch_obj", "CONCEPT:phone", "CONCEPT:pen", "CONCEPT:card"))
        bag_pool = ["CONCEPT:bag", "CONCEPT:box", "CONCEPT:bottle", "CONCEPT:bowl"]
        rng.shuffle(bag_pool)
        chain = world.build_chain(
            hops=hops,
            item_concept=item_cid,
            via_agent_id=agent_id,
            container_concepts=bag_pool[: max(0, hops - 2)],
            all_open=True,
        )
        q_ent = chain.query_entity
        q_rel = "AT_IN"
        q_frame = world.query_to_frame(q_ent, q_rel)
        a_frame = world.answer_to_frame(chain)

    elif stype == "locked":
        if hops < 2:
            raise ValueError("scenario_type='locked' requires hops in [2, 4]")
        item_cid = rng.choice(("CONCEPT:key", "CONCEPT:book", "CONCEPT:phone", "CONCEPT:notebook"))
        c_pool = ["CONCEPT:cabinet", "CONCEPT:bag", "CONCEPT:box"]
        # Build (hops - 1) containers under target_room; outer container is locked by agent_id.
        colors = rng.sample(SEED_COLORS, k=hops + 1)
        parent = target_room_id
        for idx in range(hops - 1):
            c_cid = c_pool[idx % len(c_pool)]
            is_outer = idx == 0
            parent = world.add_container(
                world._next_entity_id(_concept_slug(c_cid), color=colors[idx]),
                concept_id=c_cid,
                location_id=parent,
                color=colors[idx],
                portable=not is_outer,
                openable=True,
                is_open=not is_outer,
                lockable=is_outer,
                is_locked=is_outer,
                locked_by=agent_id if is_outer else None,
            )
        q_ent = world.add_item(
            world._next_entity_id(_concept_slug(item_cid), color=colors[-1]),
            concept_id=item_cid,
            location_id=parent,
            color=colors[-1],
            size="CONCEPT:small",
            portable=True,
        )
        q_rel = "LOCKED_BY"
        chain = world.query_locked_by(q_ent, transitive=True)
        q_frame = world.query_to_frame(q_ent, q_rel)
        a_frame = world.answer_to_frame(chain)

    elif stype == "ontology":
        eligible: list[str] = []
        for cid in _ONTOLOGY_CHAIN_SEEDS:
            if cid not in ontology:
                continue
            cur: str | None = cid
            anc_depth = 0
            while cur is not None and anc_depth < hops:
                parent = ontology.get(cur, {}).get("parent_id")
                if parent is None:
                    break
                anc_depth += 1
                cur = parent
            if anc_depth >= hops - 1:
                eligible.append(cid)
        if not eligible:
            raise RuntimeError(f"No seed concept supports ontology chain of depth {hops}")
        picked_cid = rng.choice(eligible)
        picked_col = rng.choice(SEED_COLORS)
        q_ent = world.add_item(
            world._next_entity_id(_concept_slug(picked_cid), color=picked_col),
            concept_id=picked_cid,
            location_id=target_room_id,
            color=picked_col,
        )
        q_rel = "IS_A"
        chain = world.query_isa(q_ent, depth=hops)
        q_frame = world.query_to_frame(q_ent, q_rel)
        a_frame = world.answer_to_frame(chain)

    else:  # stype == "property"
        if hops == 1:
            picked_cid = rng.choice(
                ("CONCEPT:box", "CONCEPT:apple", "CONCEPT:book", "CONCEPT:ball", "CONCEPT:key")
            )
            target_prop = rng.choice(SEED_COLORS)
            q_ent = world.add_item(
                world._next_entity_id(_concept_slug(picked_cid), color=target_prop),
                concept_id=picked_cid,
                location_id=target_room_id,
                color=target_prop,
            )
            q_rel = "HAS_PROP"
            chain = world.query_property(q_ent, prop_concept=target_prop, inherit=False)
            q_frame = world.query_to_frame(q_ent, q_rel, target_entity=target_prop)
            a_frame = world.answer_to_frame(chain)
        else:
            candidates_prop: list[tuple[str, str]] = []
            for cid in sorted(ontology):
                if ontology[cid]["onto_type"] not in {
                    "ANIMAL",
                    "FOOD",
                    "OBJECT",
                    "CONTAINER",
                    "FURNITURE",
                    "DEVICE",
                    "PLANT",
                }:
                    continue
                cur = cid
                step_idx = 1  # entity -> cid is hop 0 (depth 1); prop on cid is depth 2
                seen_props: set[str] = set()
                while cur is not None and step_idx < hops:
                    info = ontology.get(cur)
                    if info is None:
                        break
                    props_here = info.get("default_props", ())
                    if step_idx == hops - 1:
                        for p in props_here:
                            if p not in seen_props:
                                candidates_prop.append((cid, p))
                    seen_props.update(props_here)
                    cur = info.get("parent_id")
                    step_idx += 1
            if not candidates_prop:
                raise ValueError(
                    f"scenario_type='property' supports hops in [1, 3] under the seed ontology "
                    f"(got hops={hops}); use 'spatial', 'ownership', 'ontology', or 'locked' for 4-hop chains"
                )
            picked_cid, target_prop = rng.choice(candidates_prop)
            col = next(
                (c for c in rng.sample(SEED_COLORS, k=len(SEED_COLORS)) if c != target_prop), None
            )
            q_ent = world.add_item(
                world._next_entity_id(_concept_slug(picked_cid), color=col),
                concept_id=picked_cid,
                location_id=target_room_id,
                color=col,
            )
            q_rel = "HAS_PROP"
            chain = world.query_property(
                q_ent, prop_concept=target_prop, inherit=True, max_hops=hops
            )
            q_frame = world.query_to_frame(q_ent, q_rel, target_entity=target_prop)
            a_frame = world.answer_to_frame(chain)

    if not (chain.known and chain.depth == hops and chain.answer_id is not None):
        raise RuntimeError(
            f"Expected known chain of depth {hops} for scenario_type={stype!r}, got {chain}"
        )
    q_graph = world._frame_to_validated_graph(q_frame)
    a_graph = world._frame_to_validated_graph(a_frame)
    return MultiHopScenario(
        world=world,
        query_entity=q_ent,
        query_rel=q_rel,
        target_entity=chain.answer_id,
        chain=chain,
        query_frame=q_frame,
        query_graph=q_graph,
        answer_frame=a_frame,
        answer_graph=a_graph,
        scenario_type=stype,
    )


def retrieve_multihop_facts(
    store: MemoryStore,
    seed_entities: str | Sequence[str],
    *,
    query_rel: str | None = None,
    query_embed: np.ndarray | Sequence[float] | bytes | None = None,
    initial_topk: int | None = None,
    active_max_hops: int | None = None,
    active_step_k: int | None = None,
    max_total_facts: int | None = None,
    retrieval_config: RetrievalConfig | None = None,
    active_only: bool = True,
    include_packs: bool = True,
    include_ontology: bool = False,
) -> list[RetrievedFact]:
    """Run Tier-1 ``store.hybrid_retrieve()`` followed by iterative Tier-2 bridge hop expansion.

    All default limits (``initial_topk``, ``active_max_hops``, ``active_step_k``,
    ``max_total_facts``) are read directly from ``store.retrieval_config`` / *retrieval_config*.
    """
    rcfg = store.retrieval_config if retrieval_config is None else retrieval_config
    k0 = int(rcfg.initial_topk if initial_topk is None else initial_topk)
    max_hops = int(rcfg.active_max_hops if active_max_hops is None else active_max_hops)
    step_k = int(rcfg.active_step_k if active_step_k is None else active_step_k)
    k_max = int(rcfg.max_total_facts if max_total_facts is None else max_total_facts)

    seeds = [seed_entities] if isinstance(seed_entities, str) else list(seed_entities)
    tier1 = store.hybrid_retrieve(
        seed_entities=seeds,
        query_embed=query_embed,
        top_k=min(k0, k_max),
        active_only=active_only,
        include_packs=include_packs,
        include_ontology=include_ontology,
    )

    collected: list[RetrievedFact] = []
    seen_ids: set[int] = set()
    for rf in tier1:
        if rf.fact_id not in seen_ids and len(collected) < k_max:
            seen_ids.add(rf.fact_id)
            collected.append(rf)

    if max_hops <= 0 or len(collected) >= k_max:
        return collected

    # Choose relation filter preference for bridge expansion while preserving general links.
    rel_up = query_rel.strip().upper() if query_rel is not None else None
    if rel_up in SPATIAL_REL_NAMES or rel_up == "LOCATION":
        preferred_rels: tuple[str, ...] = (*sorted(SPATIAL_REL_NAMES), "POSSESSOR")
    elif rel_up in {"POSSESSOR", "OWNER", "HELD_BY"}:
        preferred_rels = ("POSSESSOR", *sorted(SPATIAL_REL_NAMES))
    elif rel_up == "LOCKED_BY":
        preferred_rels = ("LOCKED_BY", *sorted(SPATIAL_REL_NAMES))
    elif rel_up == "IS_A":
        preferred_rels = ("IS_A",)
    elif rel_up == "HAS_PROP":
        preferred_rels = ("IS_A", "HAS_PROP")
    else:
        preferred_rels = ()

    expanded: set[str] = set()
    frontier: list[str] = list(seeds)

    for _ in range(max_hops):
        if len(collected) >= k_max:
            break
        # Discover bridge entities from already-collected facts reachable from current frontier.
        next_bridges: list[str] = []
        for rf in collected:
            if rf.src_id in frontier and (not preferred_rels or rf.rel_type in preferred_rels):
                if rf.dst_id not in expanded and rf.dst_id not in next_bridges:
                    next_bridges.append(rf.dst_id)
        for s in frontier:
            expanded.add(s)
        if not next_bridges:
            break

        added_this_hop = 0
        for bridge in next_bridges:
            if len(collected) >= k_max or added_this_hop >= step_k:
                break
            hop_rows = store.query_hop(
                bridge,
                rel_type=None,
                direction="out",
                active_only=active_only,
                include_packs=include_packs,
                include_ontology=include_ontology,
            )
            # Prioritize preferred relations first so bridge hops never starve behind static metadata.
            if preferred_rels:
                hop_rows.sort(
                    key=lambda r: (
                        0 if str(r["rel_type"]) in preferred_rels else 1,
                        int(r["fact_id"]),
                    )
                )
            for row in hop_rows:
                fid = int(row["fact_id"])
                if fid in seen_ids:
                    continue
                if len(collected) >= k_max or added_this_hop >= step_k:
                    break
                seen_ids.add(fid)
                added_this_hop += 1
                collected.append(
                    RetrievedFact(
                        fact_id=fid,
                        src_id=str(row["src_id"]),
                        rel_type=str(row["rel_type"]),
                        dst_id=str(row["dst_id"]),
                        fact_kind=str(row["fact_kind"]),
                        polarity=int(row["polarity"]),
                        confidence=float(row["confidence"]),
                        score=0.0,
                        vector_score=0.0,
                        ppr_score=0.0,
                        source_db=str(row.get("source_db", "main")),
                        valid_from_tick=int(row["valid_from_tick"]),
                        valid_to_tick=(
                            int(row["valid_to_tick"]) if row["valid_to_tick"] is not None else None
                        ),
                        conflict_flag=int(row["conflict_flag"]),
                    )
                )
        frontier = next_bridges

    return collected
