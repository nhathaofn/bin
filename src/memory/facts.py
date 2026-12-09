"""Semantic fact writes (`TRANSIENT` supersede vs `DEFINITIONAL` conflict) & queries."""

from __future__ import annotations

import math
import sqlite3
from collections.abc import Mapping
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy.typing as npt

from src.utils import json_dumps, json_loads

if TYPE_CHECKING:
    from src.memory.store import MemoryStore

__all__ = [
    "ACTIVE_FACT_STATUSES",
    "MULTI_VALUED_REL_TYPES",
    "VALID_FACT_KINDS",
    "FactWriteResult",
    "fact_dedup_key",
    "row_to_fact",
    "add_semantic_fact_impl",
    "get_fact_impl",
    "get_active_facts_impl",
    "get_conflicting_facts_impl",
]

ACTIVE_FACT_STATUSES = frozenset({"SEED", "VERIFIED"})
_ACTIVE_STATUS_SQL = "status IN ('SEED', 'VERIFIED')"
_NON_REJECTED_STATUS_SQL = "status != 'REJECTED'"
# Note: "CAN_PROP" is retained for backward compatibility with existing M1 store contracts.
MULTI_VALUED_REL_TYPES = frozenset({"HAS_PROP", "PART_OF", "CAN_PROP", "AND", "OR", "COMPARE"})
VALID_FACT_KINDS = frozenset({"TRANSIENT", "DEFINITIONAL"})


def _status_sql(*, include_candidates: bool = False) -> str:
    return _NON_REJECTED_STATUS_SQL if include_candidates else _ACTIVE_STATUS_SQL

_INSERT_FACT_SQL = """
INSERT INTO main.semantic_facts (
    src_id, rel_type, dst_id, fact_kind, polarity, confidence,
    valid_from_tick, valid_to_tick, conflict_flag, conflict_group,
    source, status, embed, metadata_json
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
RETURNING fact_id
"""


@dataclass(frozen=True)
class FactWriteResult:
    """Outcome of inserting/updating a semantic fact under conflict rules."""

    fact_id: int
    action: str  # 'inserted' | 'unchanged' | 'updated' | 'promoted' | 'superseded' | 'inserted_historical' | 'conflict'
    superseded_ids: tuple[int, ...] = ()
    conflict_ids: tuple[int, ...] = ()
    conflict_group: str | None = None


def fact_dedup_key(row: Mapping[str, Any], *, active_only: bool) -> tuple[Any, ...]:
    """Return cross-DB deduplication key for a semantic fact row."""
    base = (
        row["src_id"],
        row["rel_type"],
        row["dst_id"],
        int(row["polarity"]),
        row["fact_kind"],
    )
    if active_only:
        return base
    return (*base, int(row["valid_from_tick"]), row["valid_to_tick"])


def row_to_fact(row: sqlite3.Row, source_db: str) -> dict[str, Any]:
    """Convert a `semantic_facts` SQLite row into a dict with parsed `metadata`."""
    d = dict(row)
    d["metadata"] = json_loads(d["metadata_json"])
    d["source_db"] = source_db
    return d


def _is_competing(
    row_dst: str, row_pol: int, dst_id: str, pol: int, is_exclusive: bool
) -> bool:
    if row_dst == dst_id and row_pol != pol:
        return True
    return is_exclusive and pol == 1 and row_pol == 1 and row_dst != dst_id


def _field_updates(
    row: sqlite3.Row,
    *,
    embed_blob: bytes | None,
    conf: float,
    has_metadata: bool,
    meta_json: str,
) -> tuple[list[str], list[Any]]:
    updates: list[str] = []
    params: list[Any] = []
    if embed_blob is not None and row["embed"] != embed_blob:
        updates.append("embed = ?")
        params.append(embed_blob)
    if not math.isclose(float(row["confidence"]), conf, rel_tol=0.0, abs_tol=1e-12):
        updates.append("confidence = ?")
        params.append(conf)
    if has_metadata and row["metadata_json"] != meta_json:
        updates.append("metadata_json = ?")
        params.append(meta_json)
    return updates, params


def _update_row_fields(
    conn: sqlite3.Connection,
    fact_id: int,
    updates: list[str],
    params: list[Any],
    extra_clauses: list[str] | None = None,
    extra_params: list[Any] | None = None,
) -> None:
    all_clauses = [*updates, *(extra_clauses or ())]
    all_params = [*params, *(extra_params or ()), fact_id]
    conn.execute(
        f"UPDATE main.semantic_facts SET {', '.join(all_clauses)} WHERE fact_id = ?",
        all_params,
    )


def _has_pack_definitional_conflict(
    store: MemoryStore,
    src_id: str,
    rel_type: str,
    dst_id: str,
    pol: int,
    is_exclusive: bool,
) -> bool:
    for db in store._iter_knowledge_dbs("semantic_facts", include_packs=True):
        if db == "main":
            continue
        pack_rows = store.conn.execute(
            f'SELECT dst_id, polarity FROM "{db}".semantic_facts '
            "WHERE src_id = ? AND rel_type = ? AND fact_kind = 'DEFINITIONAL' "
            "AND valid_to_tick IS NULL AND status IN ('SEED', 'VERIFIED')",
            (src_id, rel_type),
        ).fetchall()
        for pr in pack_rows:
            if _is_competing(str(pr["dst_id"]), int(pr["polarity"]), dst_id, pol, is_exclusive):
                return True
    return False


def add_semantic_fact_impl(
    store: MemoryStore,
    src_id: str,
    rel_type: str,
    dst_id: str,
    *,
    fact_kind: str = "TRANSIENT",
    polarity: int = 1,
    confidence: float = 1.0,
    valid_from_tick: int = 0,
    source: str = "user",
    status: str = "VERIFIED",
    embed: npt.ArrayLike | bytes | bytearray | memoryview | None = None,
    metadata: Mapping[str, Any] | None = None,
    exclusive: bool | None = None,
    validate_status: Any,
) -> FactWriteResult:
    """Write a semantic fact with `TRANSIENT` superseding vs `DEFINITIONAL` conflict flagging."""
    store._ensure_open()
    if fact_kind not in VALID_FACT_KINDS:
        raise ValueError(
            f"Invalid fact_kind {fact_kind!r}; expected one of {sorted(VALID_FACT_KINDS)}"
        )
    pol = int(polarity)
    if pol not in (-1, 1):
        raise ValueError(f"polarity must be -1 or 1, got {polarity}")
    conf = float(confidence)
    if not math.isfinite(conf) or conf < 0.0:
        raise ValueError(f"confidence must be finite and >= 0, got {confidence}")
    validate_status(status)
    tick = int(valid_from_tick)
    embed_blob = store._coerce_embed(embed)
    has_metadata = metadata is not None
    meta_json = json_dumps(dict(metadata)) if metadata is not None else "{}"
    is_exclusive = (
        (rel_type not in MULTI_VALUED_REL_TYPES) if exclusive is None else bool(exclusive)
    )
    conn = store.conn

    def _insert(*, valid_to: int | None, conflict_flag: int, conflict_group: str | None) -> int:
        cur = conn.execute(
            _INSERT_FACT_SQL,
            (
                src_id,
                rel_type,
                dst_id,
                fact_kind,
                pol,
                conf,
                tick,
                valid_to,
                conflict_flag,
                conflict_group,
                source,
                status,
                embed_blob,
                meta_json,
            ),
        )
        return int(cur.fetchone()[0])

    mutated = False
    with store.transaction():
        if status == "REJECTED":
            new_id = _insert(valid_to=None, conflict_flag=0, conflict_group=None)
            mutated = True
            result = FactWriteResult(fact_id=new_id, action="inserted")
        elif status == "CANDIDATE":
            existing_verified = conn.execute(
                """
                SELECT fact_id, conflict_group FROM main.semantic_facts
                WHERE src_id = ? AND rel_type = ? AND dst_id = ? AND polarity = ?
                  AND fact_kind = ? AND valid_to_tick IS NULL
                  AND status IN ('SEED', 'VERIFIED')
                ORDER BY fact_id ASC LIMIT 1
                """,
                (src_id, rel_type, dst_id, pol, fact_kind),
            ).fetchone()
            if existing_verified is not None:
                result = FactWriteResult(
                    fact_id=int(existing_verified["fact_id"]),
                    action="unchanged",
                    conflict_group=existing_verified["conflict_group"],
                )
            else:
                existing_cand = conn.execute(
                    """
                    SELECT fact_id, confidence, conflict_group, embed, metadata_json
                    FROM main.semantic_facts
                    WHERE src_id = ? AND rel_type = ? AND dst_id = ? AND polarity = ?
                      AND fact_kind = ? AND valid_to_tick IS NULL AND status = 'CANDIDATE'
                    ORDER BY fact_id ASC LIMIT 1
                    """,
                    (src_id, rel_type, dst_id, pol, fact_kind),
                ).fetchone()
                if existing_cand is not None:
                    cand_id = int(existing_cand["fact_id"])
                    updates, upd_params = _field_updates(
                        existing_cand,
                        embed_blob=embed_blob,
                        conf=conf,
                        has_metadata=has_metadata,
                        meta_json=meta_json,
                    )
                    if updates:
                        _update_row_fields(conn, cand_id, updates, upd_params)
                        mutated = True
                    result = FactWriteResult(
                        fact_id=cand_id,
                        action="updated" if updates else "unchanged",
                        conflict_group=existing_cand["conflict_group"],
                    )
                else:
                    new_id = _insert(valid_to=None, conflict_flag=0, conflict_group=None)
                    mutated = True
                    result = FactWriteResult(fact_id=new_id, action="inserted")
        else:
            # Incoming status is SEED or VERIFIED.
            active_rows = conn.execute(
                """
                SELECT fact_id, dst_id, fact_kind, polarity, confidence,
                       valid_from_tick, conflict_flag, conflict_group, embed, metadata_json
                FROM main.semantic_facts
                WHERE src_id = ? AND rel_type = ? AND fact_kind = ?
                  AND valid_to_tick IS NULL AND status IN ('SEED', 'VERIFIED')
                ORDER BY fact_id ASC
                """,
                (src_id, rel_type, fact_kind),
            ).fetchall()
            identical = next(
                (r for r in active_rows if r["dst_id"] == dst_id and int(r["polarity"]) == pol),
                None,
            )
            if identical is not None:
                existing_id = int(identical["fact_id"])
                updates, upd_params = _field_updates(
                    identical,
                    embed_blob=embed_blob,
                    conf=conf,
                    has_metadata=has_metadata,
                    meta_json=meta_json,
                )
                if updates:
                    _update_row_fields(conn, existing_id, updates, upd_params)
                    mutated = True
                result = FactWriteResult(
                    fact_id=existing_id,
                    action="updated" if updates else "unchanged",
                    conflict_group=identical["conflict_group"],
                )
            else:
                cand_row = conn.execute(
                    """
                    SELECT fact_id, confidence, embed, metadata_json
                    FROM main.semantic_facts
                    WHERE src_id = ? AND rel_type = ? AND dst_id = ? AND polarity = ?
                      AND fact_kind = ? AND valid_to_tick IS NULL AND status = 'CANDIDATE'
                    ORDER BY fact_id ASC LIMIT 1
                    """,
                    (src_id, rel_type, dst_id, pol, fact_kind),
                ).fetchone()
                competing = [
                    r
                    for r in active_rows
                    if _is_competing(str(r["dst_id"]), int(r["polarity"]), dst_id, pol, is_exclusive)
                ]
                mutated = True
                if fact_kind == "TRANSIENT":
                    newer = [r for r in competing if int(r["valid_from_tick"]) > tick]
                    if newer:
                        expire_tick = min(int(r["valid_from_tick"]) for r in newer)
                        if cand_row is not None:
                            cand_id = int(cand_row["fact_id"])
                            updates, upd_params = _field_updates(
                                cand_row,
                                embed_blob=embed_blob,
                                conf=conf,
                                has_metadata=has_metadata,
                                meta_json=meta_json,
                            )
                            _update_row_fields(
                                conn,
                                cand_id,
                                updates,
                                upd_params,
                                ["status = ?", "valid_from_tick = ?", "valid_to_tick = ?", "source = ?"],
                                [status, tick, expire_tick, source],
                            )
                            result = FactWriteResult(fact_id=cand_id, action="promoted")
                        else:
                            new_id = _insert(
                                valid_to=expire_tick, conflict_flag=0, conflict_group=None
                            )
                            result = FactWriteResult(
                                fact_id=new_id, action="inserted_historical"
                            )
                    else:
                        superseded = [int(r["fact_id"]) for r in competing]
                        if superseded:
                            ph = ", ".join("?" for _ in superseded)
                            conn.execute(
                                f"UPDATE main.semantic_facts SET valid_to_tick = ? WHERE fact_id IN ({ph})",
                                [tick, *superseded],
                            )
                        if cand_row is not None:
                            cand_id = int(cand_row["fact_id"])
                            updates, upd_params = _field_updates(
                                cand_row,
                                embed_blob=embed_blob,
                                conf=conf,
                                has_metadata=has_metadata,
                                meta_json=meta_json,
                            )
                            _update_row_fields(
                                conn,
                                cand_id,
                                updates,
                                upd_params,
                                [
                                    "status = ?",
                                    "valid_from_tick = ?",
                                    "valid_to_tick = NULL",
                                    "conflict_flag = 0",
                                    "conflict_group = NULL",
                                    "source = ?",
                                ],
                                [status, tick, source],
                            )
                            result = FactWriteResult(
                                fact_id=cand_id,
                                action="promoted",
                                superseded_ids=tuple(superseded),
                            )
                        else:
                            new_id = _insert(valid_to=None, conflict_flag=0, conflict_group=None)
                            result = FactWriteResult(
                                fact_id=new_id,
                                action="superseded" if superseded else "inserted",
                                superseded_ids=tuple(superseded),
                            )
                else:
                    # DEFINITIONAL: check both main and attached RO packs; mutate main only.
                    main_conflicts = [int(r["fact_id"]) for r in competing]
                    has_conflict = bool(main_conflicts) or _has_pack_definitional_conflict(
                        store, src_id, rel_type, dst_id, pol, is_exclusive
                    )
                    group = (
                        (
                            f"{src_id}|{rel_type}"
                            if is_exclusive
                            else f"{src_id}|{rel_type}|{dst_id}"
                        )
                        if has_conflict
                        else None
                    )
                    if main_conflicts:
                        ph = ", ".join("?" for _ in main_conflicts)
                        conn.execute(
                            "UPDATE main.semantic_facts "
                            f"SET conflict_flag = 1, conflict_group = ? WHERE fact_id IN ({ph})",
                            [group, *main_conflicts],
                        )
                    cflag = 1 if has_conflict else 0
                    if cand_row is not None:
                        cand_id = int(cand_row["fact_id"])
                        updates, upd_params = _field_updates(
                            cand_row,
                            embed_blob=embed_blob,
                            conf=conf,
                            has_metadata=has_metadata,
                            meta_json=meta_json,
                        )
                        _update_row_fields(
                            conn,
                            cand_id,
                            updates,
                            upd_params,
                            [
                                "status = ?",
                                "valid_from_tick = ?",
                                "conflict_flag = ?",
                                "conflict_group = ?",
                                "source = ?",
                            ],
                            [status, tick, cflag, group, source],
                        )
                        result = FactWriteResult(
                            fact_id=cand_id,
                            action="promoted",
                            conflict_ids=tuple(main_conflicts),
                            conflict_group=group,
                        )
                    else:
                        new_id = _insert(
                            valid_to=None, conflict_flag=cflag, conflict_group=group
                        )
                        result = FactWriteResult(
                            fact_id=new_id,
                            action="conflict" if has_conflict else "inserted",
                            conflict_ids=tuple(main_conflicts),
                            conflict_group=group,
                        )

    if mutated:
        store._bump_graph_version()
    return result


def get_fact_impl(
    store: MemoryStore, fact_id: int, *, source_db: str = "main"
) -> dict[str, Any] | None:
    """Fetch a single semantic fact by `fact_id` from `main` or an attached pack."""
    store._ensure_open()
    schema = "main" if source_db in {"main", "base"} else source_db
    if schema != "main" and schema not in store._attached_packs:
        raise ValueError(f"Unknown source_db {source_db!r}")
    if schema != "main" and "semantic_facts" not in store._pack_tables[schema]:
        return None
    row = store.conn.execute(
        f'SELECT * FROM "{schema}".semantic_facts WHERE fact_id = ?',
        (int(fact_id),),
    ).fetchone()
    return row_to_fact(row, schema) if row is not None else None


def get_active_facts_impl(
    store: MemoryStore,
    *,
    src_id: str | None = None,
    rel_type: str | None = None,
    dst_id: str | None = None,
    fact_kind: str | None = None,
    active_only: bool = True,
    include_packs: bool = True,
    include_candidates: bool = False,
    limit: int | None = None,
) -> list[dict[str, Any]]:
    """Query semantic facts (by default active `SEED`/`VERIFIED` rows only)."""
    store._ensure_open()
    clauses = [_status_sql(include_candidates=include_candidates)]
    params: list[Any] = []
    if active_only:
        clauses.append("valid_to_tick IS NULL")
    if src_id is not None:
        clauses.append("src_id = ?")
        params.append(src_id)
    if rel_type is not None:
        clauses.append("rel_type = ?")
        params.append(rel_type)
    if dst_id is not None:
        clauses.append("dst_id = ?")
        params.append(dst_id)
    if fact_kind is not None:
        if fact_kind not in VALID_FACT_KINDS:
            raise ValueError(f"Invalid fact_kind {fact_kind!r}")
        clauses.append("fact_kind = ?")
        params.append(fact_kind)
    return store._query_knowledge_dbs(
        "semantic_facts",
        where=" AND ".join(clauses),
        params=params,
        row_fn=row_to_fact,
        dedup_key=lambda d: fact_dedup_key(d, active_only=active_only),
        sort_key=lambda d, db_order: (-int(d["valid_from_tick"]), db_order, int(d["fact_id"])),
        include_packs=include_packs,
        limit=limit,
        order_sql="valid_from_tick DESC, fact_id ASC",
        cross_db_only_dedup=True,
    )


def get_conflicting_facts_impl(
    store: MemoryStore,
    *,
    conflict_group: str | None = None,
    active_only: bool = True,
    include_packs: bool = True,
    include_candidates: bool = False,
) -> list[dict[str, Any]]:
    """Return semantic facts flagged with `conflict_flag = 1` (`SEED`/`VERIFIED` by default)."""
    store._ensure_open()
    clauses = ["conflict_flag = 1", _status_sql(include_candidates=include_candidates)]
    params: list[Any] = []
    if active_only:
        clauses.append("valid_to_tick IS NULL")
    if conflict_group is not None:
        clauses.append("conflict_group = ?")
        params.append(conflict_group)
    return store._query_knowledge_dbs(
        "semantic_facts",
        where=" AND ".join(clauses),
        params=params,
        row_fn=row_to_fact,
        dedup_key=lambda d: fact_dedup_key(d, active_only=active_only),
        sort_key=lambda d, db_order: (
            str(d["conflict_group"] or ""),
            db_order,
            int(d["fact_id"]),
        ),
        include_packs=include_packs,
        order_sql="conflict_group ASC, fact_id ASC",
        cross_db_only_dedup=True,
    )
