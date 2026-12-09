"""Graph hop queries, epoch-stamped `_GraphCache`, and hybrid vector + sparse PPR retrieval."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt

from src.memory.facts import _status_sql, fact_dedup_key, row_to_fact
from src.memory.packing import _decode_bytes_to_float32, _dtype_itemsize

if TYPE_CHECKING:
    from src.memory.store import MemoryStore

__all__ = [
    "VALID_DIRECTIONS",
    "RetrievedFact",
    "_GraphCache",
    "query_hop_impl",
    "cache_stamp_impl",
    "get_graph_cache_impl",
    "hybrid_retrieve_impl",
    "should_use_ann_impl",
]

VALID_DIRECTIONS = frozenset({"out", "in", "both"})
_PPR_L1_TOL = 1e-6


@dataclass(frozen=True)
class RetrievedFact:
    """Single fact scored by hybrid dense cosine + sparse Personalized PageRank."""

    fact_id: int
    src_id: str
    rel_type: str
    dst_id: str
    fact_kind: str
    polarity: int
    confidence: float
    score: float
    vector_score: float
    ppr_score: float
    source_db: str
    valid_from_tick: int
    valid_to_tick: int | None
    conflict_flag: int
    status: str = "VERIFIED"


@dataclass(slots=True)
class _GraphCache:
    """Vectorized graph + normalized embedding cache for fast hybrid retrieval."""

    n_facts: int
    n_nodes: int
    node_to_idx: dict[str, int]
    fact_ids: tuple[int, ...]
    fact_ids_arr: np.ndarray
    src_ids: tuple[str, ...]
    rel_types: tuple[str, ...]
    dst_ids: tuple[str, ...]
    fact_kinds: tuple[str, ...]
    polarities: tuple[int, ...]
    confidences: tuple[float, ...]
    conf_weight_arr: np.ndarray
    db_order_arr: np.ndarray
    source_dbs: tuple[str, ...]
    valid_from_ticks: tuple[int, ...]
    valid_to_ticks: tuple[int | None, ...]
    conflict_flags: tuple[int, ...]
    statuses: tuple[str, ...]
    src_idx: np.ndarray
    dst_idx: np.ndarray
    edge_src: np.ndarray
    edge_dst: np.ndarray
    trans_w: np.ndarray
    csr_indptr: np.ndarray
    is_dangling: np.ndarray
    dangling_idx: np.ndarray
    has_embed_idx: np.ndarray
    embed_normed: np.ndarray
    stamp: tuple[Any, ...]


def _normalize_limit(limit: int | None) -> int | None:
    if limit is None:
        return None
    val = int(limit)
    return 0 if val < 0 else val


def query_hop_impl(
    store: MemoryStore,
    entity_id: str,
    rel_type: str | None = None,
    *,
    direction: str = "out",
    active_only: bool = True,
    limit: int | None = None,
    include_packs: bool = True,
    include_ontology: bool = False,
    include_candidates: bool = False,
) -> list[dict[str, Any]]:
    """Query 1-hop facts (and optionally ontology edges) incident to `entity_id`."""
    store._ensure_open()
    if direction not in VALID_DIRECTIONS:
        raise ValueError(
            f"Invalid direction {direction!r}; expected one of {sorted(VALID_DIRECTIONS)}"
        )
    lim = _normalize_limit(limit)
    if lim == 0:
        return []

    status_sql = _status_sql(include_candidates=include_candidates)
    extra_clauses = [status_sql]
    extra_params: list[Any] = []
    if active_only:
        extra_clauses.append("valid_to_tick IS NULL")
    if rel_type is not None:
        extra_clauses.append("rel_type = ?")
        extra_params.append(rel_type)
    extra_sql = " AND ".join(extra_clauses)

    ranked: list[tuple[tuple[float, int, int, int], dict[str, Any]]] = []
    seen_facts_prev: set[tuple[Any, ...]] = set()
    seen_fact_triples: set[tuple[str, str, str]] = set()
    for db_order, db in enumerate(store._iter_knowledge_dbs("semantic_facts", include_packs)):
        if direction == "out":
            sql = f'SELECT * FROM "{db}".semantic_facts WHERE src_id = ? AND {extra_sql}'
            q_params: list[Any] = [entity_id, *extra_params]
        elif direction == "in":
            sql = f'SELECT * FROM "{db}".semantic_facts WHERE dst_id = ? AND {extra_sql}'
            q_params = [entity_id, *extra_params]
        else:
            sql = (
                f'SELECT * FROM "{db}".semantic_facts WHERE src_id = ? AND {extra_sql} '
                "UNION "
                f'SELECT * FROM "{db}".semantic_facts WHERE dst_id = ? AND {extra_sql}'
            )
            q_params = [entity_id, *extra_params, entity_id, *extra_params]
        rows = store.conn.execute(sql, q_params).fetchall()
        db_keys: set[tuple[Any, ...]] = set()
        for r in rows:
            d = row_to_fact(r, db)
            key = fact_dedup_key(d, active_only=active_only)
            if key in seen_facts_prev:
                continue
            db_keys.add(key)
            if include_ontology and int(d.get("polarity", 1)) == 1 and d.get("valid_to_tick") is None:
                seen_fact_triples.add((str(d["src_id"]), str(d["rel_type"]), str(d["dst_id"])))
            ranked.append(
                (
                    (-float(d["confidence"]), -int(d["valid_from_tick"]), db_order, int(d["fact_id"])),
                    d,
                )
            )
        seen_facts_prev.update(db_keys)

    if include_ontology:
        ont_extra_clauses = [status_sql]
        ont_extra_params: list[Any] = []
        if rel_type is not None:
            ont_extra_clauses.append("rel_type = ?")
            ont_extra_params.append(rel_type)
        ont_extra_sql = " AND ".join(ont_extra_clauses)
        seen_ont_prev: set[tuple[str, str, str]] = set()
        for db_order, db in enumerate(
            store._iter_knowledge_dbs("concept_relations", include_packs)
        ):
            if direction == "out":
                ont_sql = (
                    f'SELECT * FROM "{db}".concept_relations '
                    f"WHERE src_id = ? AND {ont_extra_sql}"
                )
                o_params: list[Any] = [entity_id, *ont_extra_params]
            elif direction == "in":
                ont_sql = (
                    f'SELECT * FROM "{db}".concept_relations '
                    f"WHERE dst_id = ? AND {ont_extra_sql}"
                )
                o_params = [entity_id, *ont_extra_params]
            else:
                ont_sql = (
                    f'SELECT * FROM "{db}".concept_relations '
                    f"WHERE src_id = ? AND {ont_extra_sql} "
                    "UNION "
                    f'SELECT * FROM "{db}".concept_relations '
                    f"WHERE dst_id = ? AND {ont_extra_sql}"
                )
                o_params = [entity_id, *ont_extra_params, entity_id, *ont_extra_params]
            rows = store.conn.execute(ont_sql, o_params).fetchall()
            db_ont_keys: set[tuple[str, str, str]] = set()
            for r in rows:
                okey = (str(r["src_id"]), str(r["rel_type"]), str(r["dst_id"]))
                if okey in seen_ont_prev or okey in seen_fact_triples:
                    continue
                db_ont_keys.add(okey)
                conf_val = float(r["weight"])
                fid = -int(r["id"])
                d = {
                    "fact_id": fid,
                    "src_id": okey[0],
                    "rel_type": okey[1],
                    "dst_id": okey[2],
                    "fact_kind": "DEFINITIONAL",
                    "polarity": 1,
                    "confidence": conf_val,
                    "valid_from_tick": 0,
                    "valid_to_tick": None,
                    "conflict_flag": 0,
                    "conflict_group": None,
                    "source": "ontology",
                    "status": str(r["status"]),
                    "embed": None,
                    "metadata_json": "{}",
                    "metadata": {},
                    "source_db": db,
                    "is_ontology": True,
                }
                ranked.append(((-conf_val, 0, db_order, fid), d))
            seen_ont_prev.update(db_ont_keys)

    ranked.sort(key=lambda item: item[0])
    out = [d for _, d in ranked]
    return out[:lim] if lim is not None else out


def cache_stamp_impl(
    store: MemoryStore,
    *,
    include_packs: bool,
    include_candidates: bool = False,
) -> tuple[Any, ...]:
    """Compute exact graph freshness stamp without invalidating on unrelated table writes.

    Tracks:
    - `store._graph_version` (pack attach/detach, explicit `invalidate_graph_cache()`, writes)
    - `temp._bin_epoch_state.graph_epoch` (SQLite TEMP triggers on `main.semantic_facts` and
      `main.concept_relations`, catching direct raw SQL mutations on `store.conn`)
    - `include_candidates` flag (separating `SEED`/`VERIFIED`-only and candidate-inclusive views)
    - `PRAGMA "<db>".data_version` for `main` (and attached packs when `include_packs=True`),
      catching external WAL connection writes.
    """
    ep_row = store.conn.execute(
        "SELECT graph_epoch FROM temp._bin_epoch_state WHERE id = 1"
    ).fetchone()
    trig_epoch = int(ep_row[0]) if ep_row is not None else 0
    parts: list[Any] = [store._graph_version, trig_epoch, bool(include_candidates)]
    dbs = ["main"]
    if include_packs:
        dbs.extend(store._attached_packs.keys())
    for db in dbs:
        row = store.conn.execute(f'PRAGMA "{db}".data_version').fetchone()
        parts.append((db, int(row[0]) if row is not None else 0))
    return tuple(parts)


def get_graph_cache_impl(
    store: MemoryStore,
    *,
    active_only: bool,
    include_packs: bool,
    include_ontology: bool,
    include_candidates: bool = False,
) -> _GraphCache:
    """Return cached vectorized graph/embedding view, rebuilding only when graph stamp changes."""
    inc_cand = bool(include_candidates)
    key = (bool(active_only), bool(include_packs), bool(include_ontology), inc_cand)
    stamp = cache_stamp_impl(store, include_packs=include_packs, include_candidates=inc_cand)
    cached = store._graph_cache.get(key)
    if cached is not None and cached.stamp == stamp:
        return cached

    fact_ids: list[int] = []
    src_ids: list[str] = []
    rel_types: list[str] = []
    dst_ids: list[str] = []
    fact_kinds: list[str] = []
    polarities: list[int] = []
    confidences: list[float] = []
    db_orders: list[int] = []
    source_dbs: list[str] = []
    valid_from_ticks: list[int] = []
    valid_to_ticks: list[int | None] = []
    conflict_flags: list[int] = []
    statuses: list[str] = []
    embed_indices: list[int] = []
    embed_blobs: list[bytes] = []

    node_to_idx: dict[str, int] = {}
    src_idx_list: list[int] = []
    dst_idx_list: list[int] = []

    def _node_idx(nid: str) -> int:
        idx = node_to_idx.get(nid)
        if idx is None:
            idx = len(node_to_idx)
            node_to_idx[nid] = idx
        return idx

    expected_nbytes = store.concept_vec_dim * _dtype_itemsize(store.embed_storage_dtype)
    status_sql = _status_sql(include_candidates=inc_cand)
    where_sql = (
        f"WHERE {status_sql} AND valid_to_tick IS NULL"
        if active_only
        else f"WHERE {status_sql}"
    )
    select_sql = (
        "SELECT fact_id, src_id, rel_type, dst_id, fact_kind, polarity, "
        "confidence, valid_from_tick, valid_to_tick, conflict_flag, status, embed "
        'FROM "{db}".semantic_facts ' + where_sql
    )

    # Plain tuple cursor avoids sqlite3.Row wrapping overhead on bulk scan.
    cur = store.conn.cursor()
    cur.row_factory = None
    try:
        seen_facts_prev: set[tuple[Any, ...]] = set()
        seen_fact_triples: set[tuple[str, str, str]] = set()
        fact_dbs = store._iter_knowledge_dbs("semantic_facts", include_packs)
        dedup_facts = len(fact_dbs) > 1
        for db_order, db in enumerate(fact_dbs):
            db_keys: set[tuple[Any, ...]] = set()
            for (
                fid,
                sid,
                rtype,
                did,
                fkind,
                pol,
                conf,
                vfrom,
                vto,
                cflag,
                st,
                blob,
            ) in cur.execute(select_sql.format(db=db)):
                pol_i = int(pol)
                vfrom_i = int(vfrom)
                vto_i = int(vto) if vto is not None else None
                if dedup_facts:
                    fkey: tuple[Any, ...] = (
                        (sid, rtype, did, pol_i, fkind)
                        if active_only
                        else (sid, rtype, did, pol_i, fkind, vfrom_i, vto_i)
                    )
                    if fkey in seen_facts_prev:
                        continue
                    db_keys.add(fkey)
                if include_ontology and pol_i == 1 and vto_i is None:
                    seen_fact_triples.add((sid, rtype, did))
                row_pos = len(fact_ids)
                fact_ids.append(int(fid))
                src_ids.append(sid)
                rel_types.append(rtype)
                dst_ids.append(did)
                fact_kinds.append(fkind)
                polarities.append(pol_i)
                confidences.append(float(conf))
                db_orders.append(db_order)
                source_dbs.append(db)
                valid_from_ticks.append(vfrom_i)
                valid_to_ticks.append(vto_i)
                conflict_flags.append(int(cflag))
                statuses.append(str(st))
                src_idx_list.append(_node_idx(sid))
                dst_idx_list.append(_node_idx(did))
                if blob is not None:
                    b = blob if isinstance(blob, bytes) else bytes(blob)
                    if len(b) != expected_nbytes:
                        raise ValueError(
                            f"Corrupted embed BLOB for fact_id={fid} in {db!r}: "
                            f"expected {expected_nbytes} bytes, got {len(b)}"
                        )
                    embed_indices.append(row_pos)
                    embed_blobs.append(b)
            if dedup_facts:
                seen_facts_prev.update(db_keys)

        if include_ontology:
            ont_sql = (
                "SELECT id, src_id, rel_type, dst_id, weight, status "
                'FROM "{db}".concept_relations WHERE ' + status_sql
            )
            seen_ont_prev: set[tuple[str, str, str]] = set()
            ont_dbs = store._iter_knowledge_dbs("concept_relations", include_packs)
            dedup_ont = len(ont_dbs) > 1
            for db_order, db in enumerate(ont_dbs):
                db_ont_keys: set[tuple[str, str, str]] = set()
                for rid, sid, rtype, did, weight, st in cur.execute(ont_sql.format(db=db)):
                    okey = (sid, rtype, did)
                    if okey in seen_fact_triples:
                        continue
                    if dedup_ont:
                        if okey in seen_ont_prev:
                            continue
                        db_ont_keys.add(okey)
                    fact_ids.append(-int(rid))
                    src_ids.append(sid)
                    rel_types.append(rtype)
                    dst_ids.append(did)
                    fact_kinds.append("DEFINITIONAL")
                    polarities.append(1)
                    confidences.append(max(0.0, float(weight)))
                    db_orders.append(db_order)
                    source_dbs.append(db)
                    valid_from_ticks.append(0)
                    valid_to_ticks.append(None)
                    conflict_flags.append(0)
                    statuses.append(str(st))
                    src_idx_list.append(_node_idx(sid))
                    dst_idx_list.append(_node_idx(did))
                if dedup_ont:
                    seen_ont_prev.update(db_ont_keys)
    finally:
        cur.close()

    n_facts = len(fact_ids)
    n_nodes = len(node_to_idx)
    src_idx = np.asarray(src_idx_list, dtype=np.int32)
    dst_idx = np.asarray(dst_idx_list, dtype=np.int32)
    conf_arr = np.asarray(confidences, dtype=np.float64)
    pos_w = np.maximum(conf_arr, 0.0)
    conf_weight_arr = np.clip(pos_w, 0.0, 1.0)
    db_order_arr = np.asarray(db_orders, dtype=np.int32)
    fact_ids_arr = np.asarray(fact_ids, dtype=np.int64)

    if n_facts > 0:
        non_self = src_idx != dst_idx
        raw_src = np.concatenate((src_idx, dst_idx[non_self]))
        raw_dst = np.concatenate((dst_idx, src_idx[non_self]))
        raw_w = np.concatenate((pos_w, pos_w[non_self]))
        out_deg = np.bincount(raw_src, weights=raw_w, minlength=n_nodes)
        nonzero = out_deg > 0.0
        is_dangling = ~nonzero
        dangling_idx = np.flatnonzero(is_dangling).astype(np.int32)
        safe_deg = np.where(nonzero, out_deg, 1.0)
        raw_tw = raw_w / safe_deg[raw_src]
        # Sort directed edges by source node for CSR slicing during sparse-frontier PPR.
        order_src = np.argsort(raw_src, kind="mergesort")
        edge_src = np.ascontiguousarray(raw_src[order_src], dtype=np.int32)
        edge_dst = np.ascontiguousarray(raw_dst[order_src], dtype=np.int32)
        trans_w = np.ascontiguousarray(raw_tw[order_src], dtype=np.float64)
        counts = np.bincount(edge_src, minlength=n_nodes)
        csr_indptr = np.empty(n_nodes + 1, dtype=np.int32)
        csr_indptr[0] = 0
        np.cumsum(counts, out=csr_indptr[1:])
    else:
        edge_src = np.empty((0,), dtype=np.int32)
        edge_dst = np.empty((0,), dtype=np.int32)
        trans_w = np.empty((0,), dtype=np.float64)
        csr_indptr = np.zeros((n_nodes + 1,), dtype=np.int32)
        is_dangling = np.zeros((n_nodes,), dtype=np.bool_)
        dangling_idx = np.empty((0,), dtype=np.int32)

    if embed_blobs:
        n_emb = len(embed_blobs)
        joined = b"".join(embed_blobs)
        flat = _decode_bytes_to_float32(
            joined,
            n_emb * store.concept_vec_dim,
            store.embed_storage_dtype,
            label="semantic_facts.embed",
        )
        mat = flat.reshape(n_emb, store.concept_vec_dim)
        mat64 = mat.astype(np.float64, copy=False)
        norms = np.linalg.norm(mat64, axis=1, keepdims=True)
        normed64 = np.zeros_like(mat64)
        np.divide(mat64, norms, out=normed64, where=(norms > 0.0) & np.isfinite(norms))
        embed_normed = np.ascontiguousarray(normed64, dtype=np.float32)
        has_embed_idx = np.asarray(embed_indices, dtype=np.int32)
    else:
        embed_normed = np.empty((0, store.concept_vec_dim), dtype=np.float32)
        has_embed_idx = np.empty((0,), dtype=np.int32)

    cache = _GraphCache(
        n_facts=n_facts,
        n_nodes=n_nodes,
        node_to_idx=node_to_idx,
        fact_ids=tuple(fact_ids),
        fact_ids_arr=fact_ids_arr,
        src_ids=tuple(src_ids),
        rel_types=tuple(rel_types),
        dst_ids=tuple(dst_ids),
        fact_kinds=tuple(fact_kinds),
        polarities=tuple(polarities),
        confidences=tuple(confidences),
        conf_weight_arr=conf_weight_arr,
        db_order_arr=db_order_arr,
        source_dbs=tuple(source_dbs),
        valid_from_ticks=tuple(valid_from_ticks),
        valid_to_ticks=tuple(valid_to_ticks),
        conflict_flags=tuple(conflict_flags),
        statuses=tuple(statuses),
        src_idx=src_idx,
        dst_idx=dst_idx,
        edge_src=edge_src,
        edge_dst=edge_dst,
        trans_w=trans_w,
        csr_indptr=csr_indptr,
        is_dangling=is_dangling,
        dangling_idx=dangling_idx,
        has_embed_idx=has_embed_idx,
        embed_normed=embed_normed,
        stamp=stamp,
    )
    store._graph_cache[key] = cache
    return cache


def _run_sparse_ppr(
    cache: _GraphCache,
    valid_seed_indices: list[int],
    *,
    damping: float,
    iters: int,
    tol: float = _PPR_L1_TOL,
) -> np.ndarray:
    """Exact sparse Personalized PageRank with active-frontier slicing & L1 early-exit."""
    n_nodes = cache.n_nodes
    inv_seeds = 1.0 / len(valid_seed_indices)
    seed_arr = np.asarray(valid_seed_indices, dtype=np.int32)
    edge_src = cache.edge_src
    edge_dst = cache.edge_dst
    trans_w = cache.trans_w
    indptr = cache.csr_indptr
    has_dangling = cache.dangling_idx.size > 0
    is_dangling = cache.is_dangling
    dangling_idx = cache.dangling_idx
    tele_val = (1.0 - damping) * inv_seeds

    p = np.zeros(n_nodes, dtype=np.float64)
    p[seed_arr] = inv_seeds
    # Track reachable/active nodes with non-zero mass so disconnected/sparse graphs stay O(|E_active|).
    active_limit = max(64, n_nodes // 4)
    dense_mode = len(valid_seed_indices) > active_limit or edge_src.size <= 512
    active_nodes: set[int] = set(valid_seed_indices)
    p_next_buf = np.zeros(n_nodes, dtype=np.float64)

    for _ in range(iters):
        if not dense_mode:
            act_list = list(active_nodes)
            starts = indptr[act_list]
            ends = indptr[[u + 1 for u in act_list]]
            lens = ends - starts
            total_e = int(lens.sum())
            if total_e > edge_src.size // 3:
                dense_mode = True
            else:
                dangling_mass = 0.0
                if has_dangling:
                    act_arr = np.asarray(act_list, dtype=np.int32)
                    dang_act = act_arr[is_dangling[act_arr]]
                    if dang_act.size > 0:
                        dangling_mass = float(p[dang_act].sum())
                # Reset only previously active positions + gather new destination nodes.
                touched = set(active_nodes)
                if total_e > 0:
                    if total_e <= 256:
                        # Tiny frontier: tight Python loop over CSR slices avoids NumPy dispatch overhead.
                        for u, st, en in zip(
                            act_list, starts.tolist(), ends.tolist(), strict=True
                        ):
                            if st == en:
                                continue
                            pu_d = p[u] * damping
                            for ei in range(st, en):
                                v = int(edge_dst[ei])
                                p_next_buf[v] += pu_d * float(trans_w[ei])
                                touched.add(v)
                    else:
                        # Vectorized slice gather for medium frontiers.
                        e_idx = np.concatenate(
                            [
                                np.arange(st, en, dtype=np.int32)
                                for st, en in zip(starts.tolist(), ends.tolist(), strict=True)
                                if en > st
                            ]
                        )
                        dst_sub = edge_dst[e_idx]
                        w_sub = (p[edge_src[e_idx]] * damping) * trans_w[e_idx]
                        np.add.at(p_next_buf, dst_sub, w_sub)
                        touched.update(dst_sub.tolist())
                add_seed = tele_val + damping * dangling_mass * inv_seeds
                for su in valid_seed_indices:
                    p_next_buf[su] += add_seed
                # Exact L1 diff across touched union.
                touched_arr = np.asarray(list(touched), dtype=np.int32)
                diff = float(np.abs(p_next_buf[touched_arr] - p[touched_arr]).sum())
                p[touched_arr] = p_next_buf[touched_arr]
                p_next_buf[touched_arr] = 0.0
                active_nodes = touched
                if len(active_nodes) > active_limit:
                    dense_mode = True
                if diff < tol:
                    break
                continue

        # Dense vectorized propagation once frontier covers a large fraction of the graph.
        propagated = np.bincount(edge_dst, weights=p[edge_src] * trans_w, minlength=n_nodes)
        propagated *= damping
        if has_dangling:
            dangling_mass = float(p[dangling_idx].sum())
            propagated[seed_arr] += tele_val + damping * dangling_mass * inv_seeds
        else:
            propagated[seed_arr] += tele_val
        diff = float(np.abs(propagated - p).sum())
        p = propagated
        if diff < tol:
            break

    return p


def _select_topk_order(
    cache: _GraphCache,
    scores: np.ndarray,
    ppr_norm: np.ndarray,
    vec_scores: np.ndarray,
    k_eff: int,
) -> np.ndarray:
    """Select top-`k_eff` indices with exact 5-key deterministic tie-breaking.

    Matches `np.lexsort((fact_ids_arr, db_order_arr, -vec_scores, -ppr_norm, -scores))[:k_eff]`
    bit-for-bit, using `np.partition` + boundary tie-inclusion when `n_facts > k_eff * 8`.
    """
    n_facts = cache.n_facts
    if n_facts > k_eff * 8 and k_eff < n_facts:
        kth_score = float(np.partition(scores, n_facts - k_eff)[n_facts - k_eff])
        cand = np.flatnonzero(scores >= kth_score)
        if cand.size > max(k_eff * 4, 256):
            strict = np.flatnonzero(scores > kth_score)
            tied = np.flatnonzero(scores == kth_score)
            rem = k_eff - strict.size
            tied_order = tied[
                np.lexsort(
                    (
                        cache.fact_ids_arr[tied],
                        cache.db_order_arr[tied],
                        -vec_scores[tied],
                        -ppr_norm[tied],
                    )
                )[:rem]
            ]
            if strict.size > 0:
                strict_order = strict[
                    np.lexsort(
                        (
                            cache.fact_ids_arr[strict],
                            cache.db_order_arr[strict],
                            -vec_scores[strict],
                            -ppr_norm[strict],
                            -scores[strict],
                        )
                    )
                ]
                return np.concatenate((strict_order, tied_order))
            return tied_order
        return cand[
            np.lexsort(
                (
                    cache.fact_ids_arr[cand],
                    cache.db_order_arr[cand],
                    -vec_scores[cand],
                    -ppr_norm[cand],
                    -scores[cand],
                )
            )
        ][:k_eff]

    return np.lexsort(
        (cache.fact_ids_arr, cache.db_order_arr, -vec_scores, -ppr_norm, -scores)
    )[:k_eff]


def hybrid_retrieve_impl(
    store: MemoryStore,
    seed_entities: Sequence[str] = (),
    query_embed: npt.ArrayLike | bytes | bytearray | memoryview | None = None,
    *,
    top_k: int | None = None,
    active_only: bool = True,
    include_packs: bool = True,
    include_ontology: bool = False,
    include_candidates: bool = False,
    expand_type_instances: bool = False,
    max_instances_per_seed: int = 8,
) -> list[RetrievedFact]:
    """Tier-1 HippoRAG-style hybrid retrieval: `w_vec * cos(q, e_f) + w_ppr * ppr_norm(f)`."""
    store._ensure_open()
    ret = store.retrieval_config
    k = int(ret.initial_topk if top_k is None else top_k)
    if k <= 0:
        return []

    q_vec: np.ndarray | None = None
    if query_embed is not None:
        # Always validate query_embed shape/finiteness even when graph is empty.
        q_vec = store._coerce_query_embed(query_embed)

    cache = get_graph_cache_impl(
        store,
        active_only=active_only,
        include_packs=include_packs,
        include_ontology=include_ontology,
        include_candidates=include_candidates,
    )
    n_facts = cache.n_facts
    if n_facts == 0:
        return []

    w_vec = float(ret.vector_weight) if ret.use_vector_search else 0.0
    w_ppr = float(ret.ppr_weight) if ret.use_ppr else 0.0

    vec_scores = np.zeros(n_facts, dtype=np.float32)
    if ret.use_vector_search and q_vec is not None and cache.has_embed_idx.size > 0:
        q64 = q_vec.astype(np.float64, copy=False)
        q_norm = float(np.linalg.norm(q64))
        if q_norm > 0.0 and np.isfinite(q_norm):
            q_unit = (q64 / q_norm).astype(np.float32, copy=False)
            vec_scores[cache.has_embed_idx] = np.clip(cache.embed_normed @ q_unit, -1.0, 1.0)

    ppr_norm = np.zeros(n_facts, dtype=np.float32)
    if ret.use_ppr and seed_entities and cache.n_nodes > 0:
        valid_seed_indices: list[int] = []
        seen: set[int] = set()
        node_map = cache.node_to_idx
        for ent in seed_entities:
            idx = node_map.get(ent)
            if idx is not None and idx not in seen:
                seen.add(idx)
                valid_seed_indices.append(idx)

        max_inst = max(0, int(max_instances_per_seed)) if expand_type_instances else 0
        if max_inst > 0:
            seed_set = {ent for ent in seed_entities if ent in node_map}
            if seed_set:
                inst_by_type: dict[str, set[str]] = {}
                for sid, rtype, did, pol, vto in zip(
                    cache.src_ids,
                    cache.rel_types,
                    cache.dst_ids,
                    cache.polarities,
                    cache.valid_to_ticks,
                    strict=True,
                ):
                    if (
                        rtype == "IS_A"
                        and pol == 1
                        and vto is None
                        and did in seed_set
                        and sid.startswith("ENTITY:")
                    ):
                        inst_by_type.setdefault(did, set()).add(sid)
                for ent in seed_entities:
                    for inst in sorted(inst_by_type.get(ent, ()))[:max_inst]:
                        idx = node_map.get(inst)
                        if idx is not None and idx not in seen:
                            seen.add(idx)
                            valid_seed_indices.append(idx)

        if valid_seed_indices:
            p = _run_sparse_ppr(
                cache,
                valid_seed_indices,
                damping=float(ret.ppr_damping),
                iters=int(ret.ppr_iters),
            )
            raw_ppr = 0.5 * (p[cache.src_idx] + p[cache.dst_idx]) * cache.conf_weight_arr
            max_ppr = float(raw_ppr.max())
            if max_ppr > 0.0:
                ppr_norm = (raw_ppr / max_ppr).astype(np.float32)

    scores = w_vec * vec_scores.astype(np.float64) + w_ppr * ppr_norm.astype(np.float64)
    k_eff = min(k, n_facts)
    order = _select_topk_order(cache, scores, ppr_norm, vec_scores, k_eff)

    return [
        RetrievedFact(
            fact_id=cache.fact_ids[i],
            src_id=cache.src_ids[i],
            rel_type=cache.rel_types[i],
            dst_id=cache.dst_ids[i],
            fact_kind=cache.fact_kinds[i],
            polarity=cache.polarities[i],
            confidence=cache.confidences[i],
            score=float(scores[i]),
            vector_score=float(vec_scores[i]),
            ppr_score=float(ppr_norm[i]),
            source_db=cache.source_dbs[i],
            valid_from_tick=cache.valid_from_ticks[i],
            valid_to_tick=cache.valid_to_ticks[i],
            conflict_flag=cache.conflict_flags[i],
            status=cache.statuses[i],
        )
        for i in order.tolist()
    ]


def should_use_ann_impl(
    store: MemoryStore,
    fact_count: int | None = None,
    *,
    include_candidates: bool = False,
) -> bool:
    """Return `True` when `fact_count` exceeds `retrieval.ann_switch_threshold`."""
    if fact_count is None:
        store._ensure_open()
        status_sql = _status_sql(include_candidates=include_candidates)
        total = 0
        for db in store._iter_knowledge_dbs("semantic_facts", include_packs=True):
            row = store.conn.execute(
                f'SELECT COUNT(*) FROM "{db}".semantic_facts '
                f"WHERE valid_to_tick IS NULL AND {status_sql}"
            ).fetchone()
            total += int(row[0])
        count = total
    else:
        count = int(fact_count)
    return count > int(store.retrieval_config.ann_switch_threshold)
