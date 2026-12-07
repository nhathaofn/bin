"""Single-transaction MemoryStore synchronization and batched distractor injection."""

from __future__ import annotations

from collections.abc import Collection
from typing import TYPE_CHECKING

import numpy as np

from src.env.world.models import (
    _encode_embed_matrix,
    compute_entity_embed,
    compute_fact_embed,
)
from src.env.world.ontology import _humanize_unknown_id, _validate_identifier
from src.memory.store import MemoryStore
from src.utils import is_strict_int

if TYPE_CHECKING:
    from src.env.world import MiniWorld

__all__ = [
    "inject_distractor_facts",
    "sync_to_store_impl",
]


def sync_to_store_impl(
    world: MiniWorld,
    store: MemoryStore,
    *,
    include_embeds: bool = True,
    include_ontology_facts: bool = False,
    embed_dim: int | None = None,
) -> dict[tuple[str, str, str, str], int]:
    """Idempotently sync entity concepts + DEFINITIONAL & active TRANSIENT facts in ONE transaction."""
    dim = int(store.concept_vec_dim)
    if embed_dim is not None and int(embed_dim) != dim:
        raise ValueError(
            f"embed_dim={embed_dim} does not match store.concept_vec_dim={dim}"
        )

    facts = world.get_active_facts(include_ontology=include_ontology_facts)
    needed_concepts: set[str] = set()
    for ent in world._entities.values():
        needed_concepts.add(ent.concept_id)
        needed_concepts.update(ent.intrinsic_properties)
        if ent.state_concept is not None:
            needed_concepts.add(ent.state_concept)
    for fact in facts:
        for endpoint in (fact.src_id, fact.dst_id):
            if endpoint.startswith("CONCEPT:") or endpoint.startswith("LITERAL:"):
                needed_concepts.add(endpoint)

    sorted_concepts = sorted(needed_concepts)
    for cid in sorted_concepts:
        _validate_identifier(cid, "concept_id")

    active_transient_triples: set[tuple[str, str, str, int]] = set()
    new_id_map: dict[tuple[str, str, str, str], int] = {}
    expired_any = False

    with store.transaction():
        # 1. Register missing seed CONCEPT:* rows without clobbering existing SEED entries.
        for cid in sorted_concepts:
            if store.get_concept(cid, include_packs=True) is not None:
                continue
            onto = world._ontology.get(cid)
            emb = compute_entity_embed(cid, dim=dim) if include_embeds else None
            if onto is not None:
                store.upsert_concept(
                    cid,
                    onto["onto_type"],
                    parent_id=onto["parent_id"],
                    gloss_en=onto["gloss_en"],
                    gloss_vi=onto["gloss_vi"],
                    vi_classifier=onto["vi_classifier"],
                    default_props=onto["default_props"],
                    embed=emb,
                    status="SEED",
                    created_tick=0,
                )
            else:
                store.upsert_concept(
                    cid,
                    "QUANTITY" if cid.startswith("LITERAL:qty_") else "ENTITY",
                    gloss_en=_humanize_unknown_id(cid),
                    gloss_vi=_humanize_unknown_id(cid),
                    embed=emb,
                    status="VERIFIED",
                    created_tick=world._tick,
                )

        # 2. Idempotently register all ENTITY:* instances in main.concepts.
        for eid in sorted(world._entities):
            ent = world._entities[eid]
            onto = world._ontology.get(ent.concept_id)
            emb = (
                compute_entity_embed(eid, concept_id=ent.concept_id, dim=dim)
                if include_embeds
                else None
            )
            label = ent.proper_name if ent.proper_name else _humanize_unknown_id(eid)
            store.upsert_concept(
                eid,
                ent.kind.value,
                parent_id=ent.concept_id,
                gloss_en=label,
                gloss_vi=label,
                vi_classifier=onto["vi_classifier"] if onto is not None else None,
                default_props=ent.intrinsic_properties,
                embed=emb,
                status="VERIFIED",
                created_tick=ent.created_tick,
            )

        # 3. Write DEFINITIONAL + active TRANSIENT facts (inner SAVEPOINTs roll into 1 commit).
        for fact in facts:
            emb = (
                compute_fact_embed(fact.src_id, fact.rel_type, fact.dst_id, dim=dim)
                if include_embeds
                else None
            )
            meta_dict = dict(fact.metadata) if fact.metadata else None
            res = store.add_semantic_fact(
                fact.src_id,
                fact.rel_type,
                fact.dst_id,
                fact_kind=fact.fact_kind,
                polarity=fact.polarity,
                confidence=fact.confidence,
                valid_from_tick=fact.valid_from_tick,
                source=world._store_source,
                status="VERIFIED",
                embed=emb,
                metadata=meta_dict,
                exclusive=fact.exclusive,
            )
            new_id_map[fact.key] = res.fact_id
            if fact.fact_kind == "TRANSIENT":
                active_transient_triples.add(
                    (fact.src_id, fact.rel_type, fact.dst_id, int(fact.polarity))
                )

        # 4. Expire cross-relation stale TRANSIENT facts from earlier syncs of this world.
        stale_rows = store.conn.execute(
            """
            SELECT fact_id, src_id, rel_type, dst_id, polarity, valid_from_tick
            FROM main.semantic_facts
            WHERE source = ?
              AND fact_kind = 'TRANSIENT'
              AND valid_to_tick IS NULL
              AND status IN ('SEED', 'VERIFIED')
            """,
            (world._store_source,),
        ).fetchall()
        to_expire: list[tuple[int, int]] = []
        for row in stale_rows:
            sig = (
                str(row["src_id"]),
                str(row["rel_type"]),
                str(row["dst_id"]),
                int(row["polarity"]),
            )
            if sig not in active_transient_triples:
                expire_tick = max(world._tick, int(row["valid_from_tick"]))
                to_expire.append((expire_tick, int(row["fact_id"])))
        if to_expire:
            store.conn.executemany(
                "UPDATE main.semantic_facts SET valid_to_tick = ? WHERE fact_id = ?",
                to_expire,
            )
            expired_any = True

    if expired_any:
        store.invalidate_graph_cache()

    world._fact_id_map = new_id_map
    return dict(world._fact_id_map)


def inject_distractor_facts(
    store: MemoryStore,
    count: int = 1000,
    *,
    seed: int | None = None,
    embed_dim: int | None = None,
    exclude_ids: Collection[str] = (),
    include_embeds: bool = True,
    register_concepts: bool = True,
    source: str = "mini_world_distractor",
    valid_from_tick: int = 0,
    prefix: str = "distractor",
) -> list[int]:
    """Batch-insert *count* disjoint distractor facts into ``store`` inside a single transaction.

    Guarantees zero FK violations, zero ReCOGS violations, zero false bridges with
    *exclude_ids*, 100% seed determinism (private PCG64 RNG), and proper cache invalidation.
    """
    if not is_strict_int(count) or count < 0:
        raise ValueError(f"count must be an int >= 0, got {count!r}")
    if not isinstance(prefix, str) or not prefix.strip():
        raise ValueError(f"prefix must be a non-empty string, got {prefix!r}")
    clean_prefix = prefix.strip().replace(":", "_")
    _validate_identifier(f"ENTITY:{clean_prefix}_item_00001", "prefix")

    dim = int(store.concept_vec_dim)
    if embed_dim is not None and int(embed_dim) != dim:
        raise ValueError(
            f"embed_dim={embed_dim} does not match store.concept_vec_dim={dim}"
        )
    if count == 0:
        return []

    resolved_seed = (
        int(store.model_config.runtime.seed) + 10_007 if seed is None else int(seed)
    )
    rng = np.random.Generator(np.random.PCG64(resolved_seed))
    exclude_set = set(exclude_ids)

    item_lo = f"ENTITY:{clean_prefix}_item_"
    item_hi = f"{item_lo}\uffff"
    existing_items = store.conn.execute(
        "SELECT DISTINCT src_id FROM main.semantic_facts WHERE src_id >= ? AND src_id < ?",
        (item_lo, item_hi),
    ).fetchall()
    for row in existing_items:
        exclude_set.add(str(row[0]))

    fact_specs: list[tuple[str, str, str, str]] = []
    concept_rows: dict[str, tuple[str, str | None]] = {}

    cluster_idx = 0
    while len(fact_specs) < count:
        item_a = f"ENTITY:{clean_prefix}_item_{cluster_idx:05d}"
        item_b = f"ENTITY:{clean_prefix}_token_{cluster_idx:05d}"
        box = f"ENTITY:{clean_prefix}_box_{cluster_idx:05d}"
        room = f"ENTITY:{clean_prefix}_room_{cluster_idx:05d}"
        agent = f"ENTITY:{clean_prefix}_agent_{cluster_idx:05d}"
        kind = f"CONCEPT:{clean_prefix}_kind_{cluster_idx:05d}"
        trait = f"CONCEPT:{clean_prefix}_trait_{cluster_idx:05d}"
        cluster_idx += 1

        ids = (item_a, item_b, box, room, agent, kind, trait)
        if any(i in exclude_set for i in ids):
            continue

        candidates = (
            (item_a, "AT_IN", box, "TRANSIENT"),
            (box, "AT_IN", room, "TRANSIENT"),
            (agent, "AT_IN", room, "TRANSIENT"),
            (item_b, "POSSESSOR", agent, "TRANSIENT"),
            (item_a, "IS_A", kind, "DEFINITIONAL"),
            (item_a, "HAS_PROP", trait, "DEFINITIONAL"),
        )
        take_n = min(len(candidates), count - len(fact_specs))
        chosen = candidates[:take_n]
        fact_specs.extend(chosen)

        if register_concepts:
            for s, _, d, _ in chosen:
                for node_id in (s, d):
                    if node_id in concept_rows:
                        continue
                    if node_id == room:
                        concept_rows[node_id] = ("ROOM", None)
                    elif node_id == box:
                        concept_rows[node_id] = ("CONTAINER", None)
                    elif node_id == agent:
                        concept_rows[node_id] = ("AGENT", None)
                    elif node_id == kind:
                        concept_rows[node_id] = ("OBJECT", None)
                    elif node_id == trait:
                        concept_rows[node_id] = ("PROPERTY", None)
                    else:
                        concept_rows[node_id] = ("ITEM", kind if kind in concept_rows else None)

    embed_blobs: list[bytes | None]
    if include_embeds:
        mat = rng.standard_normal((len(fact_specs), dim), dtype=np.float32)
        norms = np.linalg.norm(mat, axis=1, keepdims=True)
        norms = np.where(norms > 0.0, norms, 1.0)
        mat = (mat / norms).astype(np.float32, copy=False)
        embed_blobs = list(_encode_embed_matrix(mat, store.embed_storage_dtype))
    else:
        embed_blobs = [None] * len(fact_specs)

    tick_i = int(valid_from_tick)
    inserted_ids: list[int] = []
    with store.transaction():
        if register_concepts and concept_rows:
            c_payload = [
                (cid, otype, parent, "", "", None, "[]", None, "VERIFIED", tick_i)
                for cid, (otype, parent) in concept_rows.items()
            ]
            store.conn.executemany(
                """
                INSERT OR IGNORE INTO main.concepts (
                    concept_id, onto_type, parent_id, gloss_en, gloss_vi,
                    vi_classifier, default_props_json, embed, status, created_tick
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                c_payload,
            )

        cur = store.conn.cursor()
        try:
            prev_max_row = cur.execute(
                "SELECT COALESCE(MAX(fact_id), 0) FROM main.semantic_facts"
            ).fetchone()
            prev_max = int(prev_max_row[0]) if prev_max_row is not None else 0
            f_payload = [
                (src_id, rel_type, dst_id, fact_kind, tick_i, source, blob)
                for (src_id, rel_type, dst_id, fact_kind), blob in zip(
                    fact_specs, embed_blobs, strict=True
                )
            ]
            cur.executemany(
                """
                INSERT INTO main.semantic_facts (
                    src_id, rel_type, dst_id, fact_kind, polarity, confidence,
                    valid_from_tick, valid_to_tick, conflict_flag, conflict_group,
                    source, status, embed, metadata_json
                )
                VALUES (?, ?, ?, ?, 1, 1.0, ?, NULL, 0, NULL, ?, 'VERIFIED', ?, '{}')
                """,
                f_payload,
            )
            inserted_ids = [
                int(r[0])
                for r in cur.execute(
                    "SELECT fact_id FROM main.semantic_facts WHERE fact_id > ? ORDER BY fact_id ASC",
                    (prev_max,),
                ).fetchall()
            ]
        finally:
            cur.close()

    store.invalidate_graph_cache()
    return inserted_ids
