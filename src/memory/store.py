"""4-tier dual-SQLite WAL memory store with hybrid dense vector + sparse PPR retrieval."""

from __future__ import annotations

import contextlib
import datetime as dt
import math
import os
import pathlib
import random
import re
import sqlite3
import uuid
from collections.abc import Callable, Iterator, Mapping, Sequence
from typing import Any

import numpy as np
import numpy.typing as npt

from src.config import (
    VALID_CONCRETE_DTYPES,
    MemoryConfig,
    ModelConfig,
    ModelPreset,
    PathsConfig,
    RetrievalConfig,
    get_default_model_config,
    load_paths_config,
)
from src.memory.facts import (
    ACTIVE_FACT_STATUSES,
    MULTI_VALUED_REL_TYPES,
    VALID_FACT_KINDS,
    FactWriteResult,
    _status_sql,
    add_semantic_fact_impl,
    fact_dedup_key,
    get_active_facts_impl,
    get_conflicting_facts_impl,
    get_fact_impl,
    row_to_fact,
)
from src.memory.packing import (
    _as_finite_float32_array,
    _default_embed_spec,
    _dtype_itemsize,
    pack_embed,
    pack_logits,
    unpack_embed,
    unpack_logits,
)
from src.memory.retrieval import (
    VALID_DIRECTIONS,
    RetrievedFact,
    _GraphCache,
    cache_stamp_impl,
    get_graph_cache_impl,
    hybrid_retrieve_impl,
    query_hop_impl,
    should_use_ann_impl,
)
from src.memory.seed_loader import (
    UPSERT_COLLOCATION_SQL,
    UPSERT_CONCEPT_REL_SQL,
    UPSERT_CONCEPT_SQL,
    UPSERT_CONSTRUCTION_SQL,
    UPSERT_LEXICON_EN_SQL,
    UPSERT_LEXICON_VI_SQL,
    UPSERT_MORPHOLOGY_SQL,
    UPSERT_WRAPPER_SQL,
    load_seed_dir_impl,
    nfc_recursive,
)
from src.utils import (
    is_strict_int,
    json_dumps,
    json_loads,
    normalize_nfc,
    require_finite_float,
    require_strict_int,
    strip_vi_accents,
)

SCHEMA_VERSION = 1
BASE_SCHEMA_MARKER = "-- === BASE_KNOWLEDGE_SCHEMA ==="
USER_SCHEMA_MARKER = "-- === USER_MEMORY_SCHEMA ==="
SCHEMA_SQL_PATH = pathlib.Path(__file__).resolve().with_name("schema.sql")

VALID_STATUSES = frozenset({"SEED", "CANDIDATE", "VERIFIED", "REJECTED"})
VALID_LANGS = frozenset({"EN", "VI"})
VALID_WRAPPER_POSITIONS = frozenset({"PREFIX", "SUFFIX", "CIRCUMFIX"})
VALID_ROLES = frozenset({"user", "assistant", "system"})
VALID_REPLAY_BUCKETS = frozenset({"new", "correction", "mini_world", "review"})

_ALIAS_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED_ALIASES = frozenset({"main", "temp", "user_mem"})

# Backward-compatible alias for the shared NFC helper in `src.utils`.
normalize_vi_nfc = normalize_nfc
_nfc_recursive = nfc_recursive
_fact_dedup_key = fact_dedup_key
_row_to_fact = row_to_fact

__all__ = [
    "ACTIVE_FACT_STATUSES",
    "BASE_SCHEMA_MARKER",
    "MULTI_VALUED_REL_TYPES",
    "SCHEMA_SQL_PATH",
    "SCHEMA_VERSION",
    "USER_SCHEMA_MARKER",
    "VALID_DIRECTIONS",
    "VALID_FACT_KINDS",
    "VALID_LANGS",
    "VALID_REPLAY_BUCKETS",
    "VALID_ROLES",
    "VALID_STATUSES",
    "VALID_WRAPPER_POSITIONS",
    "FactWriteResult",
    "MemoryStore",
    "RetrievedFact",
    "load_schema_parts",
    "normalize_vi_nfc",
    "pack_embed",
    "pack_logits",
    "strip_vi_accents",
    "unpack_embed",
    "unpack_logits",
]

# Re-export silence for internal compatibility helper `_default_embed_spec`.
_ = _default_embed_spec


# ---------------------------------------------------------------------------
# Schema, URI, validation & row decoding helpers
# ---------------------------------------------------------------------------


def load_schema_parts(schema_path: str | pathlib.Path | None = None) -> tuple[str, str]:
    """Read schema.sql and split into (base_knowledge_sql, user_memory_sql)."""
    path = pathlib.Path(schema_path) if schema_path is not None else SCHEMA_SQL_PATH
    text = path.read_text(encoding="utf-8")
    base_pos = text.find(BASE_SCHEMA_MARKER)
    user_pos = text.find(USER_SCHEMA_MARKER)
    if base_pos == -1 or user_pos == -1 or user_pos <= base_pos:
        raise ValueError(
            f"schema.sql at {path} must contain {BASE_SCHEMA_MARKER!r} before {USER_SCHEMA_MARKER!r}"
        )
    base_sql = text[base_pos + len(BASE_SCHEMA_MARKER) : user_pos].strip()
    user_sql = text[user_pos + len(USER_SCHEMA_MARKER) :].strip()
    if not base_sql or not user_sql:
        raise ValueError(f"schema.sql at {path} has an empty schema section")
    return base_sql, user_sql


def _path_to_sqlite_uri(path: pathlib.Path, *, mode: str | None = None) -> str:
    uri = path.resolve().as_uri()
    return f"{uri}?mode={mode}" if mode is not None else uri


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def _validate_alias(alias: str) -> str:
    if not isinstance(alias, str) or not _ALIAS_RE.fullmatch(alias):
        raise ValueError(
            f"Invalid SQLite pack alias {alias!r}: must match ^[A-Za-z_][A-Za-z0-9_]*$"
        )
    if alias.lower() in _RESERVED_ALIASES:
        raise ValueError(f"Reserved SQLite pack alias {alias!r} is not allowed")
    return alias


def _derive_pack_alias(pack_path: pathlib.Path, existing: Mapping[str, Any]) -> str:
    stem = re.sub(r"[^A-Za-z0-9_]", "_", pack_path.stem)
    stem = re.sub(r"_+", "_", stem).strip("_") or "db"
    base = f"pack_{stem}"
    if base.lower() in _RESERVED_ALIASES:
        base = f"pack_{base}"
    existing_lower = {k.lower() for k in existing}
    candidate = base
    suffix = 2
    while candidate.lower() in existing_lower or candidate.lower() in _RESERVED_ALIASES:
        candidate = f"{base}_{suffix}"
        suffix += 1
    return candidate


def _norm_path_key(path: pathlib.Path) -> str:
    return os.path.normcase(str(path.resolve()))


def _normalize_limit(limit: int | None) -> int | None:
    if limit is None:
        return None
    val = int(limit)
    return 0 if val < 0 else val


def _validate_existing_schema_meta(
    conn: sqlite3.Connection,
    schema: str,
    expected_role: str,
    *,
    expected_dim: int | None = None,
    expected_dtype: str | None = None,
    require_table: bool = False,
    require_embed_spec: bool = False,
) -> None:
    """Validate `db_role`, `MAX(version)`, and persisted embedding spec on an existing DB."""
    tbl = conn.execute(
        f'SELECT 1 FROM "{schema}".sqlite_master WHERE type = ? AND name = ?',
        ("table", "schema_meta"),
    ).fetchone()
    if tbl is None:
        if require_table:
            raise ValueError(f"Database {schema!r} is missing required schema_meta table")
        return

    col_rows = conn.execute(f'PRAGMA "{schema}".table_info(schema_meta)').fetchall()
    cols = {str(r[1]) for r in col_rows}
    has_embed_cols = "concept_vec_dim" in cols and "embed_storage_dtype" in cols

    if has_embed_cols:
        rows = conn.execute(
            f'SELECT version, db_role, concept_vec_dim, embed_storage_dtype '
            f'FROM "{schema}".schema_meta ORDER BY version DESC'
        ).fetchall()
    else:
        rows = conn.execute(
            f'SELECT version, db_role FROM "{schema}".schema_meta ORDER BY version DESC'
        ).fetchall()

    if not rows:
        raise ValueError(f"schema_meta table in database {schema!r} is empty")
    if any(not isinstance(r[1], str) for r in rows):
        raise ValueError(f"Database role in {schema!r}.schema_meta must be TEXT")
    roles = {r[1] for r in rows}
    if roles != {expected_role}:
        raise ValueError(
            f"Database role mismatch in {schema!r}: expected {expected_role!r}, "
            f"found {sorted(roles)}"
        )
    versions: list[int] = []
    for r in rows:
        if not is_strict_int(r[0]):
            raise ValueError(
                f"Invalid non-integer schema version in {schema!r}: {r[0]!r}"
            )
        versions.append(r[0])
    max_version = max(versions)
    if max_version != SCHEMA_VERSION:
        raise ValueError(
            f"Schema version mismatch in {schema!r}: expected {SCHEMA_VERSION}, "
            f"found {max_version}"
        )

    if has_embed_cols:
        latest = rows[0]
        stored_dim = latest[2]
        stored_dtype = latest[3]
        if stored_dim is not None:
            if not is_strict_int(stored_dim) or stored_dim <= 0:
                raise ValueError(
                    f"Invalid concept_vec_dim in {schema!r}: {stored_dim!r}"
                )
            if expected_dim is not None and stored_dim != int(expected_dim):
                raise ValueError(
                    f"Embedding concept_vec_dim mismatch in {schema!r}: "
                    f"expected {expected_dim}, found {stored_dim}"
                )
        if stored_dtype is not None:
            if not isinstance(stored_dtype, str):
                raise ValueError(
                    f"Invalid embed_storage_dtype in {schema!r}: {stored_dtype!r}"
                )
            if expected_dtype is not None and stored_dtype != str(expected_dtype):
                raise ValueError(
                    f"Embedding embed_storage_dtype mismatch in {schema!r}: "
                    f"expected {expected_dtype!r}, found {stored_dtype!r}"
                )
        if require_embed_spec and (stored_dim is None or stored_dtype is None):
            raise ValueError(
                f"schema_meta in {schema!r} is missing concept_vec_dim or embed_storage_dtype"
            )
    elif require_embed_spec:
        raise ValueError(
            f"schema_meta in {schema!r} is missing required concept_vec_dim/embed_storage_dtype columns"
        )


def _stamp_schema_meta(
    conn: sqlite3.Connection,
    schema: str,
    role: str,
    concept_vec_dim: int,
    embed_storage_dtype: str,
) -> None:
    """Ensure `schema_meta` records `concept_vec_dim` and `embed_storage_dtype` safely."""
    cols = {str(r[1]) for r in conn.execute(f'PRAGMA "{schema}".table_info(schema_meta)').fetchall()}
    if "concept_vec_dim" not in cols:
        conn.execute(f'ALTER TABLE "{schema}".schema_meta ADD COLUMN concept_vec_dim INTEGER')
    if "embed_storage_dtype" not in cols:
        conn.execute(f'ALTER TABLE "{schema}".schema_meta ADD COLUMN embed_storage_dtype TEXT')

    row = conn.execute(
        f'SELECT concept_vec_dim, embed_storage_dtype FROM "{schema}".schema_meta '
        "WHERE version = ?",
        (SCHEMA_VERSION,),
    ).fetchone()
    if row is None:
        raise RuntimeError(f"schema_meta missing version {SCHEMA_VERSION} in {schema!r}")

    stored_dim, stored_dtype = row[0], row[1]
    if stored_dim is not None and int(stored_dim) != int(concept_vec_dim):
        raise ValueError(
            f"Embedding concept_vec_dim mismatch in {schema!r}: "
            f"expected {concept_vec_dim}, found {stored_dim}"
        )
    if stored_dtype is not None and str(stored_dtype) != str(embed_storage_dtype):
        raise ValueError(
            f"Embedding embed_storage_dtype mismatch in {schema!r}: "
            f"expected {embed_storage_dtype!r}, found {stored_dtype!r}"
        )

    if stored_dim is None or stored_dtype is None:
        expected_nbytes = int(concept_vec_dim) * _dtype_itemsize(embed_storage_dtype)
        embed_tables = ("concepts", "semantic_facts") if role == "base_knowledge" else ("episodes",)
        for tbl in embed_tables:
            bad = conn.execute(
                f'SELECT LENGTH(embed) FROM "{schema}"."{tbl}" '
                "WHERE embed IS NOT NULL AND LENGTH(embed) != ? LIMIT 1",
                (expected_nbytes,),
            ).fetchone()
            if bad is not None:
                raise ValueError(
                    f"Existing embed BLOB in {schema!r}.{tbl} has {bad[0]} bytes; "
                    f"expected {expected_nbytes} bytes for dim={concept_vec_dim}, "
                    f"dtype={embed_storage_dtype!r}"
                )
        conn.execute(
            f'UPDATE "{schema}".schema_meta '
            "SET concept_vec_dim = COALESCE(concept_vec_dim, ?), "
            "    embed_storage_dtype = COALESCE(embed_storage_dtype, ?) "
            "WHERE version = ?",
            (int(concept_vec_dim), str(embed_storage_dtype), SCHEMA_VERSION),
        )


def _install_epoch_triggers(conn: sqlite3.Connection) -> None:
    """Install in-memory TEMP table + triggers for exact per-domain mutation epochs.

    - `graph_epoch`: bumped strictly on `main.semantic_facts` and `main.concept_relations`.
    - `knowledge_epoch`: bumped strictly on Semantic/Procedural lookup tables (excluding
      `constructions.usage_count` increments so usage telemetry never evicts pattern caches).
    - Writes to `user_mem` never bump either epoch; TEMP triggers never touch `base_knowledge.db`.
    """
    stmts = [
        """
        CREATE TEMP TABLE IF NOT EXISTS _bin_epoch_state (
            id INTEGER PRIMARY KEY CHECK (id = 1),
            graph_epoch INTEGER NOT NULL DEFAULT 0,
            knowledge_epoch INTEGER NOT NULL DEFAULT 0
        )
        """,
        "INSERT OR IGNORE INTO temp._bin_epoch_state (id, graph_epoch, knowledge_epoch) VALUES (1, 0, 0)",
    ]

    for tbl in ("semantic_facts", "concept_relations"):
        for ev in ("INSERT", "UPDATE", "DELETE"):
            stmts.append(
                f"CREATE TEMP TRIGGER IF NOT EXISTS _bin_trg_g_{tbl}_{ev.lower()} "
                f"AFTER {ev} ON main.{tbl} BEGIN "
                "UPDATE _bin_epoch_state SET graph_epoch = graph_epoch + 1 WHERE id = 1; "
                "END"
            )

    knowledge_tables = (
        "concepts",
        "concept_relations",
        "lexicon_en",
        "lexicon_vi",
        "morphology_irregular",
        "pragmatic_wrappers",
        "collocations",
    )
    for tbl in knowledge_tables:
        for ev in ("INSERT", "UPDATE", "DELETE"):
            stmts.append(
                f"CREATE TEMP TRIGGER IF NOT EXISTS _bin_trg_k_{tbl}_{ev.lower()} "
                f"AFTER {ev} ON main.{tbl} BEGIN "
                "UPDATE _bin_epoch_state SET knowledge_epoch = knowledge_epoch + 1 WHERE id = 1; "
                "END"
            )

    # For constructions, ignore pure `usage_count` updates so telemetry keeps caches hot.
    for ev in ("INSERT", "DELETE"):
        stmts.append(
            f"CREATE TEMP TRIGGER IF NOT EXISTS _bin_trg_k_constructions_{ev.lower()} "
            f"AFTER {ev} ON main.constructions BEGIN "
            "UPDATE _bin_epoch_state SET knowledge_epoch = knowledge_epoch + 1 WHERE id = 1; "
            "END"
        )
    stmts.append(
        "CREATE TEMP TRIGGER IF NOT EXISTS _bin_trg_k_constructions_update "
        "AFTER UPDATE OF construction_id, lang, intent, name, pattern_json, frame_template_json, "
        "priority, status, mdl_gain ON main.constructions BEGIN "
        "UPDATE _bin_epoch_state SET knowledge_epoch = knowledge_epoch + 1 WHERE id = 1; "
        "END"
    )

    for sql in stmts:
        conn.execute(sql)
    conn.commit()


def _validate_status(status: str) -> str:
    if status not in VALID_STATUSES:
        raise ValueError(f"Invalid status {status!r}; expected one of {sorted(VALID_STATUSES)}")
    return status


def _validate_lang(lang: str) -> str:
    up = str(lang).upper()
    if up not in VALID_LANGS:
        raise ValueError(f"Invalid lang {lang!r}; expected one of {sorted(VALID_LANGS)}")
    return up


def _status_filter_clause(
    status: str | Sequence[str] | set[str] | frozenset[str] | None,
    *,
    include_candidates: bool = False,
) -> tuple[str, list[str]]:
    if status is None:
        return _status_sql(include_candidates=include_candidates), []
    if isinstance(status, str):
        return "status = ?", [_validate_status(status)]
    vals = [_validate_status(str(s)) for s in status]
    if not vals:
        return "1 = 0", []
    placeholders = ", ".join("?" for _ in vals)
    return f"status IN ({placeholders})", vals


def _decode_row(
    row: sqlite3.Row,
    json_cols: tuple[tuple[str, str], ...],
    *,
    source_db: str | None = None,
    match_kind: str | None = None,
) -> dict[str, Any]:
    d = dict(row)
    for raw_col, out_key in json_cols:
        d[out_key] = json_loads(d[raw_col])
    if source_db is not None:
        d["source_db"] = source_db
    if match_kind is not None:
        d["match_kind"] = match_kind
    return d


def _row_to_concept(row: sqlite3.Row, source_db: str) -> dict[str, Any]:
    return _decode_row(row, (("default_props_json", "default_props"),), source_db=source_db)


def _row_to_lexicon_en(row: sqlite3.Row, source_db: str) -> dict[str, Any]:
    return _decode_row(row, (("morph_features_json", "morph_features"),), source_db=source_db)


def _row_to_lexicon_vi(
    row: sqlite3.Row, source_db: str, *, match_kind: str | None = None
) -> dict[str, Any]:
    return _decode_row(
        row, (("features_json", "features"),), source_db=source_db, match_kind=match_kind
    )


def _row_to_construction(row: sqlite3.Row, source_db: str) -> dict[str, Any]:
    return _decode_row(
        row,
        (("pattern_json", "pattern"), ("frame_template_json", "frame_template")),
        source_db=source_db,
    )


def _row_to_wrapper(row: sqlite3.Row, source_db: str) -> dict[str, Any]:
    return _decode_row(row, (("allowed_intents_json", "allowed_intents"),), source_db=source_db)


def _row_to_candidate(row: sqlite3.Row) -> dict[str, Any]:
    return _decode_row(
        row,
        (
            ("pattern_json", "pattern"),
            ("frame_template_json", "frame_template"),
            ("sample_sentences_json", "sample_sentences"),
        ),
    )


def _row_to_session(row: sqlite3.Row) -> dict[str, Any]:
    return _decode_row(row, (("coref_table_json", "coref_table"), ("metadata_json", "metadata")))


def _row_to_turn(row: sqlite3.Row) -> dict[str, Any]:
    return _decode_row(row, (("turn_graph_json", "turn_graph"), ("coref_map_json", "coref_map")))


def _row_to_episode(row: sqlite3.Row) -> dict[str, Any]:
    return _decode_row(row, (("trace_json", "trace"),))


def _row_to_replay(row: sqlite3.Row) -> dict[str, Any]:
    return _decode_row(row, (("payload_json", "payload"),))


def _apply_wal_pragmas(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA busy_timeout = 5000")
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA temp_store = MEMORY")


def _allocate_quotas(total: int, weights: tuple[float, float, float]) -> tuple[int, int, int]:
    """Largest-remainder integer allocation summing exactly to `total`."""
    if total <= 0:
        return (0, 0, 0)
    w_sum = sum(max(0.0, float(w)) for w in weights)
    if w_sum <= 0.0:
        base, rem = divmod(total, 3)
        return (base + (1 if rem > 0 else 0), base + (1 if rem > 1 else 0), base)
    exact = [total * max(0.0, float(w)) / w_sum for w in weights]
    floors = [int(math.floor(x)) for x in exact]
    remainder = total - sum(floors)
    order = sorted(range(3), key=lambda i: (-(exact[i] - floors[i]), i))
    for i in order[:remainder]:
        floors[i] += 1
    return (floors[0], floors[1], floors[2])


def _sample_without_replacement(
    pool: list[dict[str, Any]],
    k: int,
    *,
    rng: random.Random | None,
    prioritized: bool,
) -> list[dict[str, Any]]:
    """Deterministic top-k (when `rng is None`) or weighted sampling without replacement."""
    if k <= 0 or not pool:
        return []
    if len(pool) <= k:
        return list(pool)
    if rng is None:
        return pool[:k]
    if not prioritized:
        return rng.sample(pool, k)
    # Efraimidis-Spirakis weighted reservoir key: u ** (1 / w), sorted descending.
    scored: list[tuple[float, int, dict[str, Any]]] = []
    for item in pool:
        w = max(float(item["priority"]), 1e-12)
        u = max(rng.random(), 1e-15)
        key = math.log(u) / w
        scored.append((key, -int(item["item_id"]), item))
    scored.sort(key=lambda t: (t[0], t[1]), reverse=True)
    return [item for _, _, item in scored[:k]]


# ---------------------------------------------------------------------------
# MemoryStore
# ---------------------------------------------------------------------------


class MemoryStore:
    """Dual-SQLite WAL memory layer combining Semantic/Procedural and Working/Episodic DBs.

    - `main` (`base_knowledge.db`): portable Semantic + Procedural tiers.
    - `user_mem` (`user_memory.db`): private Working + Episodic tiers (attached via `ATTACH DATABASE`).
    - Optional read-only Knowledge Packs attached strictly with `?mode=ro`.
    """

    SCHEMA_VERSION: int = SCHEMA_VERSION

    def __init__(
        self,
        base_db_path: str | pathlib.Path | None = None,
        user_db_path: str | pathlib.Path | None = None,
        *,
        model_config: ModelConfig | None = None,
        paths_config: PathsConfig | None = None,
        preset_name: str | None = None,
        read_only_packs: (
            Mapping[str, str | pathlib.Path]
            | Sequence[str | pathlib.Path | tuple[str, str | pathlib.Path]]
        ) = (),
    ) -> None:
        self.paths_config: PathsConfig = (
            paths_config if paths_config is not None else load_paths_config()
        )
        self.model_config: ModelConfig = (
            model_config if model_config is not None else get_default_model_config()
        )
        resolved_preset = preset_name if preset_name is not None else self.model_config.active.preset
        if resolved_preset not in self.model_config.presets:
            raise ValueError(
                f"Unknown preset_name {resolved_preset!r}; available: "
                f"{sorted(self.model_config.presets)}"
            )
        self.preset_name: str = resolved_preset
        self.preset: ModelPreset = self.model_config.presets[resolved_preset]
        self.memory_config: MemoryConfig = self.model_config.memory
        self.retrieval_config: RetrievalConfig = self.model_config.memory.retrieval
        self.concept_vec_dim: int = int(self.preset.concept_vec_dim)
        self.embed_storage_dtype: str = str(self.retrieval_config.embed_storage_dtype)
        _dtype_itemsize(self.embed_storage_dtype)

        raw_base = (
            base_db_path
            if base_db_path is not None
            else self.paths_config.storage["base_knowledge_db"]
        )
        raw_user = (
            user_db_path
            if user_db_path is not None
            else self.paths_config.storage["user_memory_db"]
        )
        self.base_db_path: pathlib.Path = pathlib.Path(raw_base).expanduser().resolve()
        self.user_db_path: pathlib.Path = pathlib.Path(raw_user).expanduser().resolve()
        if _norm_path_key(self.base_db_path) == _norm_path_key(self.user_db_path):
            raise ValueError("base_db_path and user_db_path must point to separate SQLite files")

        self.base_db_path.parent.mkdir(parents=True, exist_ok=True)
        self.user_db_path.parent.mkdir(parents=True, exist_ok=True)

        base_sql, user_sql = load_schema_parts()

        # Initialize user_memory.db standalone first; validate schema_meta before any DDL mutation.
        user_init_conn = sqlite3.connect(
            _path_to_sqlite_uri(self.user_db_path, mode="rwc"), uri=True
        )
        try:
            user_init_conn.execute("PRAGMA busy_timeout = 5000")
            _validate_existing_schema_meta(
                user_init_conn,
                "main",
                "user_memory",
                expected_dim=self.concept_vec_dim,
                expected_dtype=self.embed_storage_dtype,
            )
            _apply_wal_pragmas(user_init_conn)
            user_init_conn.executescript(user_sql)
            _stamp_schema_meta(
                user_init_conn,
                "main",
                "user_memory",
                self.concept_vec_dim,
                self.embed_storage_dtype,
            )
            user_init_conn.commit()
        finally:
            user_init_conn.close()

        # Open primary connection on base_knowledge.db in WAL mode with URI support enabled.
        self.conn: sqlite3.Connection = sqlite3.connect(
            _path_to_sqlite_uri(self.base_db_path, mode="rwc"),
            uri=True,
        )
        self._closed = False
        self._attached_packs: dict[str, pathlib.Path] = {}
        self._pack_tables: dict[str, frozenset[str]] = {}
        self._graph_version: int = 0
        self._knowledge_version: int = 0
        self._savepoint_seq: int = 0
        self._graph_cache: dict[tuple[bool, bool, bool, bool], _GraphCache] = {}

        try:
            self.conn.execute("PRAGMA busy_timeout = 5000")
            self.conn.row_factory = sqlite3.Row
            _validate_existing_schema_meta(
                self.conn,
                "main",
                "base_knowledge",
                expected_dim=self.concept_vec_dim,
                expected_dtype=self.embed_storage_dtype,
            )
            _apply_wal_pragmas(self.conn)
            self.conn.executescript(base_sql)
            _stamp_schema_meta(
                self.conn,
                "main",
                "base_knowledge",
                self.concept_vec_dim,
                self.embed_storage_dtype,
            )
            self.conn.commit()

            self.conn.execute(
                "ATTACH DATABASE ? AS user_mem",
                (_path_to_sqlite_uri(self.user_db_path, mode="rwc"),),
            )
            self.conn.execute("PRAGMA user_mem.journal_mode = WAL")
            self.conn.execute("PRAGMA user_mem.synchronous = NORMAL")
            self.conn.execute("PRAGMA foreign_keys = ON")

            _install_epoch_triggers(self.conn)

            if isinstance(read_only_packs, Mapping):
                for alias, pack_path in read_only_packs.items():
                    self.attach_pack(pack_path, alias=alias)
            else:
                for entry in read_only_packs:
                    if isinstance(entry, tuple) and len(entry) == 2:
                        alias, pack_path = entry
                        self.attach_pack(pack_path, alias=alias)
                    else:
                        self.attach_pack(entry)  # type: ignore[arg-type]
        except BaseException:
            self.close()
            raise

    # -- Lifecycle, transactions & epoch introspection ----------------------

    def __enter__(self) -> MemoryStore:
        self._ensure_open()
        return self

    def __exit__(self, exc_type: Any, exc_val: Any, exc_tb: Any) -> None:
        self.close()

    def close(self) -> None:
        """Close the SQLite connection idempotently, rolling back uncommitted transactions."""
        if self._closed:
            return
        self._graph_cache.clear()
        try:
            if self.conn.in_transaction:
                self.conn.rollback()
        finally:
            self.conn.close()
            self._closed = True

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("MemoryStore connection is closed")

    @contextlib.contextmanager
    def transaction(self) -> Iterator[None]:
        """Reentrant transaction context manager using `SAVEPOINT` when nested.

        - Outer call: starts a SQLite write transaction (`BEGIN IMMEDIATE`), commits on
          clean exit, or rolls back on exception.
        - Nested call (when `self.conn.in_transaction` is already `True`): uses a
          named `SAVEPOINT` so inner writes NEVER prematurely commit an outer
          transaction, and inner exceptions roll back only to the savepoint.
        """
        self._ensure_open()
        if self.conn.in_transaction:
            self._savepoint_seq += 1
            sp = f"_bin_sp_{self._savepoint_seq}"
            self.conn.execute(f'SAVEPOINT "{sp}"')
            try:
                yield
            except BaseException:
                try:
                    if not self._closed and self.conn.in_transaction:
                        self.conn.execute(f'ROLLBACK TO SAVEPOINT "{sp}"')
                        self.conn.execute(f'RELEASE SAVEPOINT "{sp}"')
                finally:
                    self._bump_graph_version()
                    self._bump_knowledge_version()
                raise
            if not self._closed and self.conn.in_transaction:
                self.conn.execute(f'RELEASE SAVEPOINT "{sp}"')
        else:
            self.conn.execute("BEGIN IMMEDIATE")
            try:
                yield
            except BaseException:
                try:
                    if not self._closed and self.conn.in_transaction:
                        self.conn.rollback()
                finally:
                    self._bump_graph_version()
                    self._bump_knowledge_version()
                raise
            if not self._closed and self.conn.in_transaction:
                self.conn.commit()

    def _bump_graph_version(self) -> None:
        self._graph_version += 1
        self._graph_cache.clear()

    def _bump_knowledge_version(self) -> None:
        self._knowledge_version += 1

    def invalidate_graph_cache(self) -> None:
        """Evict cached graph/embedding matrices used by `hybrid_retrieve()`."""
        self._bump_graph_version()

    @property
    def knowledge_epoch(self) -> tuple[Any, ...]:
        """Hashable epoch stamp for Semantic & Procedural lookup tables + attached packs.

        Changes on mutations to `concepts`, `concept_relations`, `lexicon_en`,
        `lexicon_vi`, `morphology_irregular`, `constructions` (excluding pure
        `usage_count` increments), `pragmatic_wrappers`, `collocations`, external
        WAL commits, or pack attach/detach. Never bumped by `user_mem` writes.
        """
        self._ensure_open()
        ep_row = self.conn.execute(
            "SELECT knowledge_epoch FROM temp._bin_epoch_state WHERE id = 1"
        ).fetchone()
        trig_epoch = int(ep_row[0]) if ep_row is not None else 0
        parts: list[Any] = [self._knowledge_version, trig_epoch]
        for db in ("main", *self._attached_packs.keys()):
            row = self.conn.execute(f'PRAGMA "{db}".data_version').fetchone()
            parts.append((db, int(row[0]) if row is not None else 0))
        return tuple(parts)

    @property
    def attached_packs(self) -> dict[str, pathlib.Path]:
        """Copy of currently attached read-only Knowledge Pack aliases -> paths."""
        return dict(self._attached_packs)

    def _resolve_db_schema(self, which: str) -> str:
        if which in {"base", "main"}:
            return "main"
        if which in {"user", "user_mem"}:
            return "user_mem"
        if which in self._attached_packs:
            return which
        raise ValueError(
            f"Unknown database selector {which!r}; expected 'base', 'user', or pack alias"
        )

    def get_schema_version(self, which: str = "base") -> int:
        """Return the highest applied schema version for `'base'`, `'user'`, or a pack alias."""
        self._ensure_open()
        schema = self._resolve_db_schema(which)
        row = self.conn.execute(f'SELECT MAX(version) AS v FROM "{schema}".schema_meta').fetchone()
        if row is None or row["v"] is None:
            raise RuntimeError(f"schema_meta is empty in database {schema!r}")
        return int(row["v"])

    def get_embed_spec(self, which: str = "base") -> tuple[int, str]:
        """Return persisted `(concept_vec_dim, embed_storage_dtype)` from `schema_meta`."""
        self._ensure_open()
        schema = self._resolve_db_schema(which)
        row = self.conn.execute(
            f'SELECT concept_vec_dim, embed_storage_dtype FROM "{schema}".schema_meta '
            "ORDER BY version DESC LIMIT 1"
        ).fetchone()
        if row is None or row["concept_vec_dim"] is None or row["embed_storage_dtype"] is None:
            raise RuntimeError(f"schema_meta embed spec missing in database {schema!r}")
        return int(row["concept_vec_dim"]), str(row["embed_storage_dtype"])

    def get_journal_mode(self, which: str = "base") -> str:
        """Return the active SQLite journal_mode (lowercased) for `'base'` or `'user'`."""
        self._ensure_open()
        schema = self._resolve_db_schema(which)
        row = self.conn.execute(f'PRAGMA "{schema}".journal_mode').fetchone()
        return str(row[0]).lower() if row is not None else ""

    def table_counts(self, *, include_packs: bool = False) -> dict[str, int]:
        """Return row counts for core tables across base & user DBs."""
        self._ensure_open()
        base_tables = (
            "concepts",
            "concept_relations",
            "lexicon_en",
            "lexicon_vi",
            "morphology_irregular",
            "semantic_facts",
            "constructions",
            "pragmatic_wrappers",
            "collocations",
            "induction_candidates",
        )
        user_tables = ("sessions", "working_turns", "episodes", "corrections", "replay_buffer")
        counts: dict[str, int] = {}
        for table in base_tables:
            total = 0
            for db in self._iter_knowledge_dbs(table, include_packs):
                row = self.conn.execute(f'SELECT COUNT(*) FROM "{db}"."{table}"').fetchone()
                total += int(row[0])
            counts[table] = total
        for table in user_tables:
            row = self.conn.execute(f'SELECT COUNT(*) FROM user_mem."{table}"').fetchone()
            counts[table] = int(row[0])
        return counts

    # -- Read-only Knowledge Packs ------------------------------------------

    def attach_pack(self, pack_path: str | pathlib.Path, alias: str | None = None) -> str:
        """Attach an external SQLite Knowledge Pack strictly read-only (`?mode=ro`).

        Requires a valid `schema_meta` table with `db_role='base_knowledge'`, matching
        `SCHEMA_VERSION`, and matching `(concept_vec_dim, embed_storage_dtype)`.
        """
        self._ensure_open()
        resolved = pathlib.Path(pack_path).expanduser().resolve()
        if not resolved.is_file():
            raise FileNotFoundError(f"Knowledge pack file not found: {resolved}")

        norm_target = _norm_path_key(resolved)
        if norm_target == _norm_path_key(self.base_db_path):
            raise ValueError(f"Cannot attach active base_knowledge_db as a pack: {resolved}")
        if norm_target == _norm_path_key(self.user_db_path):
            raise ValueError(f"Cannot attach active user_memory_db as a pack: {resolved}")
        for existing_alias, existing_path in self._attached_packs.items():
            if norm_target == _norm_path_key(existing_path):
                raise ValueError(
                    f"Knowledge pack {resolved} is already attached under alias {existing_alias!r}"
                )

        chosen = (
            _validate_alias(alias)
            if alias is not None
            else _derive_pack_alias(resolved, self._attached_packs)
        )
        if chosen.lower() in {a.lower() for a in self._attached_packs}:
            raise ValueError(f"Knowledge pack alias {chosen!r} is already attached")

        if self.conn.in_transaction:
            raise RuntimeError(
                "Cannot call attach_pack inside an active transaction; commit or roll back first"
            )
        uri = _path_to_sqlite_uri(resolved, mode="ro")
        self.conn.execute(f'ATTACH DATABASE ? AS "{chosen}"', (uri,))
        try:
            rows = self.conn.execute(
                f'SELECT name FROM "{chosen}".sqlite_master WHERE type = ?',
                ("table",),
            ).fetchall()
            tables = frozenset(str(r[0]) for r in rows)
            _validate_existing_schema_meta(
                self.conn,
                chosen,
                "base_knowledge",
                expected_dim=self.concept_vec_dim,
                expected_dtype=self.embed_storage_dtype,
                require_table=True,
                require_embed_spec=True,
            )
        except BaseException:
            with contextlib.suppress(sqlite3.Error):
                self.conn.execute(f'DETACH DATABASE "{chosen}"')
            raise
        self._attached_packs[chosen] = resolved
        self._pack_tables[chosen] = tables
        self._bump_graph_version()
        self._bump_knowledge_version()
        return chosen

    def detach_pack(self, alias: str) -> None:
        """Detach a previously attached read-only Knowledge Pack."""
        self._ensure_open()
        _validate_alias(alias)
        if alias not in self._attached_packs:
            raise KeyError(f"Knowledge pack alias {alias!r} is not attached")
        if self.conn.in_transaction:
            raise RuntimeError(
                "Cannot call detach_pack inside an active transaction; commit or roll back first"
            )
        self.conn.execute(f'DETACH DATABASE "{alias}"')
        del self._attached_packs[alias]
        del self._pack_tables[alias]
        self._bump_graph_version()
        self._bump_knowledge_version()

    def _iter_knowledge_dbs(self, table: str, include_packs: bool) -> list[str]:
        dbs = ["main"]
        if include_packs:
            for alias, tables in self._pack_tables.items():
                if table in tables:
                    dbs.append(alias)
        return dbs

    def _query_knowledge_dbs(
        self,
        table: str,
        *,
        where: str,
        params: Sequence[Any],
        row_fn: Callable[[sqlite3.Row, str], dict[str, Any]],
        dedup_key: Callable[[dict[str, Any]], Any],
        sort_key: Callable[[dict[str, Any], int], Any],
        include_packs: bool = True,
        limit: int | None = None,
        order_sql: str = "",
        cross_db_only_dedup: bool = False,
    ) -> list[dict[str, Any]]:
        """Query `main` + attached RO packs with `main`-first deduplication and global sorting."""
        lim = _normalize_limit(limit)
        if lim == 0:
            return []
        where_clause = f"WHERE {where}" if where else ""
        order_clause = f"ORDER BY {order_sql}" if order_sql else ""
        seen_prev: set[Any] = set()
        ranked: list[tuple[Any, dict[str, Any]]] = []
        for db_order, db in enumerate(self._iter_knowledge_dbs(table, include_packs)):
            rows = self.conn.execute(
                f'SELECT * FROM "{db}"."{table}" {where_clause} {order_clause}',
                params,
            ).fetchall()
            db_keys: set[Any] = set()
            for r in rows:
                d = row_fn(r, db)
                key = dedup_key(d)
                if key in seen_prev:
                    continue
                if not cross_db_only_dedup and key in db_keys:
                    continue
                db_keys.add(key)
                ranked.append((sort_key(d, db_order), d))
            seen_prev.update(db_keys)
        ranked.sort(key=lambda item: item[0])
        out = [d for _, d in ranked]
        return out[:lim] if lim is not None else out

    # -- Instance embedding convenience helpers -----------------------------

    def pack_embed(
        self,
        vec: npt.ArrayLike,
        *,
        dim: int | None = None,
        dtype: str | None = None,
    ) -> bytes:
        """Pack an embedding using this store's configured `concept_vec_dim` and storage dtype."""
        return pack_embed(
            vec,
            dim=self.concept_vec_dim if dim is None else dim,
            dtype=self.embed_storage_dtype if dtype is None else dtype,
        )

    def unpack_embed(
        self,
        blob: bytes | bytearray | memoryview,
        *,
        dim: int | None = None,
        dtype: str | None = None,
        out_dtype: npt.DTypeLike = np.float32,
    ) -> np.ndarray:
        """Unpack an embedding using this store's configured `concept_vec_dim` and storage dtype."""
        return unpack_embed(
            blob,
            dim=self.concept_vec_dim if dim is None else dim,
            dtype=self.embed_storage_dtype if dtype is None else dtype,
            out_dtype=out_dtype,
        )

    def _coerce_embed(
        self, embed: npt.ArrayLike | bytes | bytearray | memoryview | None
    ) -> bytes | None:
        if embed is None:
            return None
        if isinstance(embed, (bytes, bytearray, memoryview)):
            self.unpack_embed(embed)
            return bytes(embed)
        return self.pack_embed(embed)

    def _coerce_query_embed(
        self, query_embed: npt.ArrayLike | bytes | bytearray | memoryview
    ) -> np.ndarray:
        if isinstance(query_embed, (bytes, bytearray, memoryview)):
            return self.unpack_embed(query_embed, out_dtype=np.float32)
        arr = _as_finite_float32_array(query_embed, label="query_embed")
        if arr.ndim != 1 or arr.shape[0] != self.concept_vec_dim:
            raise ValueError(
                f"query_embed must have shape ({self.concept_vec_dim},), got {arr.shape}"
            )
        return arr

    # -- Tier 1: Working Memory (user_mem) ----------------------------------

    def upsert_session(
        self,
        session_id: str,
        *,
        current_tick: int | None = None,
        active_lang: str | None = None,
        state_blob: bytes | bytearray | memoryview | None = None,
        state_dtype: str | None = None,
        coref_table: Mapping[str, Any] | None = None,
        metadata: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Create or partially update a working-memory session in `user_memory.db`."""
        self._ensure_open()
        if not session_id:
            raise ValueError("session_id must be non-empty")
        now = _utc_now_iso()
        default_state_dtype = str(self.model_config.runtime.state_snapshot_dtype)
        if state_dtype is not None and str(state_dtype) not in VALID_CONCRETE_DTYPES:
            raise ValueError(f"Invalid state_dtype: {state_dtype!r}")
        if default_state_dtype not in VALID_CONCRETE_DTYPES:
            raise ValueError(f"Invalid state_dtype: {default_state_dtype!r}")

        ins_tick = 0 if current_tick is None else int(current_tick)
        upd_tick = None if current_tick is None else int(current_tick)
        ins_lang = "EN" if active_lang is None else _validate_lang(active_lang)
        upd_lang = None if active_lang is None else ins_lang
        blob_bytes = bytes(state_blob) if state_blob is not None else None
        ins_dtype = default_state_dtype if state_dtype is None else str(state_dtype)
        upd_dtype = (
            str(state_dtype)
            if state_dtype is not None
            else (default_state_dtype if state_blob is not None else None)
        )
        ins_coref = "{}" if coref_table is None else json_dumps(dict(coref_table))
        upd_coref = None if coref_table is None else ins_coref
        ins_meta = "{}" if metadata is None else json_dumps(dict(metadata))
        upd_meta = None if metadata is None else ins_meta

        with self.transaction():
            self.conn.execute(
                """
                INSERT INTO user_mem.sessions (
                    session_id, created_at, updated_at, current_tick, active_lang,
                    state_blob, state_dtype, coref_table_json, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(session_id) DO UPDATE SET
                    updated_at = excluded.updated_at,
                    current_tick = COALESCE(?, user_mem.sessions.current_tick),
                    active_lang = COALESCE(?, user_mem.sessions.active_lang),
                    state_blob = COALESCE(?, user_mem.sessions.state_blob),
                    state_dtype = COALESCE(?, user_mem.sessions.state_dtype),
                    coref_table_json = COALESCE(?, user_mem.sessions.coref_table_json),
                    metadata_json = COALESCE(?, user_mem.sessions.metadata_json)
                """,
                (
                    session_id,
                    now,
                    now,
                    ins_tick,
                    ins_lang,
                    blob_bytes,
                    ins_dtype,
                    ins_coref,
                    ins_meta,
                    upd_tick,
                    upd_lang,
                    blob_bytes,
                    upd_dtype,
                    upd_coref,
                    upd_meta,
                ),
            )
        session = self.get_session(session_id)
        if session is None:
            raise RuntimeError(f"Failed to read back session {session_id!r} after upsert")
        return session

    def get_session(self, session_id: str) -> dict[str, Any] | None:
        """Fetch a session row from `user_memory.db`, or `None` if absent."""
        self._ensure_open()
        row = self.conn.execute(
            "SELECT * FROM user_mem.sessions WHERE session_id = ?",
            (session_id,),
        ).fetchone()
        return _row_to_session(row) if row is not None else None

    def append_working_turn(
        self,
        session_id: str,
        role: str,
        lang: str,
        raw_text: str,
        *,
        turn_index: int | None = None,
        turn_graph: Mapping[str, Any] | None = None,
        coref_map: Mapping[str, Any] | None = None,
        tick: int = 0,
    ) -> int:
        """Append a turn to `user_mem.working_turns` (auto-creating the session if needed)."""
        self._ensure_open()
        if role not in VALID_ROLES:
            raise ValueError(f"Invalid role {role!r}; expected one of {sorted(VALID_ROLES)}")
        lang_up = _validate_lang(lang)
        now = _utc_now_iso()
        norm_text = normalize_nfc(raw_text)
        tg_json = json_dumps(dict(turn_graph)) if turn_graph is not None else "{}"
        cm_json = json_dumps(dict(coref_map)) if coref_map is not None else "{}"
        default_state_dtype = self.model_config.runtime.state_snapshot_dtype

        with self.transaction():
            self.conn.execute(
                """
                INSERT OR IGNORE INTO user_mem.sessions (
                    session_id, created_at, updated_at, current_tick, active_lang, state_dtype
                )
                VALUES (?, ?, ?, ?, ?, ?)
                """,
                (session_id, now, now, int(tick), lang_up, default_state_dtype),
            )
            if turn_index is None:
                row = self.conn.execute(
                    "SELECT COALESCE(MAX(turn_index), -1) + 1 FROM user_mem.working_turns "
                    "WHERE session_id = ?",
                    (session_id,),
                ).fetchone()
                resolved_idx = int(row[0])
            else:
                resolved_idx = int(turn_index)
            cur = self.conn.execute(
                """
                INSERT INTO user_mem.working_turns (
                    session_id, turn_index, role, lang, raw_text,
                    turn_graph_json, coref_map_json, tick
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                RETURNING turn_id
                """,
                (session_id, resolved_idx, role, lang_up, norm_text, tg_json, cm_json, int(tick)),
            )
            turn_id = int(cur.fetchone()[0])
            self.conn.execute(
                """
                UPDATE user_mem.sessions
                SET updated_at = ?, current_tick = MAX(current_tick, ?), active_lang = ?
                WHERE session_id = ?
                """,
                (now, int(tick), lang_up, session_id),
            )
        return turn_id

    def get_recent_turns(
        self,
        session_id: str,
        *,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Return the most recent `limit` turns (default `memory.local_window_turns`) oldest-first."""
        self._ensure_open()
        k = int(self.memory_config.local_window_turns if limit is None else limit)
        if k <= 0:
            return []
        rows = self.conn.execute(
            """
            SELECT * FROM (
                SELECT * FROM user_mem.working_turns
                WHERE session_id = ?
                ORDER BY turn_index DESC
                LIMIT ?
            ) sub
            ORDER BY turn_index ASC
            """,
            (session_id, k),
        ).fetchall()
        return [_row_to_turn(r) for r in rows]

    # -- Tier 2: Semantic Memory (main + read-only packs) -------------------

    def upsert_concept(
        self,
        concept_id: str,
        onto_type: str,
        *,
        parent_id: str | None = None,
        gloss_en: str = "",
        gloss_vi: str = "",
        vi_classifier: str | None = None,
        default_props: Sequence[str] = (),
        embed: npt.ArrayLike | bytes | bytearray | memoryview | None = None,
        status: str = "SEED",
        created_tick: int = 0,
    ) -> None:
        """Insert or update a concept row in `base_knowledge.db`."""
        self._ensure_open()
        _validate_status(status)
        embed_blob = self._coerce_embed(embed)
        props_json = json_dumps([str(p) for p in default_props])
        norm_cls = normalize_nfc(vi_classifier) if vi_classifier is not None else None
        with self.transaction():
            self.conn.execute(
                UPSERT_CONCEPT_SQL,
                (
                    concept_id,
                    onto_type,
                    parent_id,
                    gloss_en,
                    normalize_nfc(gloss_vi),
                    norm_cls,
                    props_json,
                    embed_blob,
                    status,
                    int(created_tick),
                ),
            )

    def get_concept(
        self,
        concept_id: str,
        *,
        include_packs: bool = True,
        include_candidates: bool = False,
        include_rejected: bool = False,
    ) -> dict[str, Any] | None:
        """Fetch a concept by ID, checking `main` first then attached read-only packs.

        Defaults to active (`SEED`/`VERIFIED`) rows so `main` `CANDIDATE`/`REJECTED` rows
        do not leak or shadow active pack entries. Pass `include_candidates=True` and/or
        `include_rejected=True` to include those statuses in `main`-first priority order
        (so a `main` `REJECTED` row is returned ahead of an attached pack entry when
        `include_rejected=True`).
        """
        self._ensure_open()
        if include_candidates and include_rejected:
            where_sql = "concept_id = ?"
        elif include_rejected:
            where_sql = "concept_id = ? AND status IN ('SEED', 'VERIFIED', 'REJECTED')"
        else:
            where_sql = f"concept_id = ? AND {_status_sql(include_candidates=include_candidates)}"
        for db in self._iter_knowledge_dbs("concepts", include_packs):
            row = self.conn.execute(
                f'SELECT * FROM "{db}".concepts WHERE {where_sql}',
                (concept_id,),
            ).fetchone()
            if row is not None:
                return _row_to_concept(row, db)
        return None

    def list_concepts(
        self,
        *,
        onto_type: str | None = None,
        status: str | Sequence[str] | set[str] | frozenset[str] | None = None,
        include_packs: bool = True,
        include_candidates: bool = False,
    ) -> list[dict[str, Any]]:
        """List concepts from `main` (and attached read-only packs if enabled)."""
        self._ensure_open()
        clauses: list[str] = []
        params: list[Any] = []
        if onto_type is not None:
            clauses.append("onto_type = ?")
            params.append(onto_type)
        st_clause, st_params = _status_filter_clause(
            status, include_candidates=include_candidates
        )
        if st_clause:
            clauses.append(st_clause)
            params.extend(st_params)
        return self._query_knowledge_dbs(
            "concepts",
            where=" AND ".join(clauses),
            params=params,
            row_fn=_row_to_concept,
            dedup_key=lambda d: d["concept_id"],
            sort_key=lambda d, _db_order: d["concept_id"],
            include_packs=include_packs,
            order_sql="concept_id ASC",
        )

    def add_concept_relation(
        self,
        src_id: str,
        rel_type: str,
        dst_id: str,
        *,
        weight: float = 1.0,
        status: str = "SEED",
    ) -> int:
        """Idempotently upsert an ontology edge in `main.concept_relations`."""
        self._ensure_open()
        _validate_status(status)
        w = float(weight)
        if not math.isfinite(w):
            raise ValueError(f"weight must be finite, got {weight}")
        with self.transaction():
            cur = self.conn.execute(
                UPSERT_CONCEPT_REL_SQL + " RETURNING id",
                (src_id, rel_type, dst_id, w, status),
            )
            rel_id = int(cur.fetchone()[0])
        self._bump_graph_version()
        return rel_id

    def get_concept_relations(
        self,
        *,
        src_id: str | None = None,
        rel_type: str | None = None,
        dst_id: str | None = None,
        status: str | Sequence[str] | set[str] | frozenset[str] | None = None,
        include_packs: bool = True,
        include_candidates: bool = False,
    ) -> list[dict[str, Any]]:
        """Query ontology relations across `main` and attached read-only packs."""
        self._ensure_open()
        clauses: list[str] = []
        params: list[Any] = []
        if src_id is not None:
            clauses.append("src_id = ?")
            params.append(src_id)
        if rel_type is not None:
            clauses.append("rel_type = ?")
            params.append(rel_type)
        if dst_id is not None:
            clauses.append("dst_id = ?")
            params.append(dst_id)
        st_clause, st_params = _status_filter_clause(
            status, include_candidates=include_candidates
        )
        if st_clause:
            clauses.append(st_clause)
            params.extend(st_params)
        return self._query_knowledge_dbs(
            "concept_relations",
            where=" AND ".join(clauses),
            params=params,
            row_fn=lambda r, db: {**dict(r), "source_db": db},
            dedup_key=lambda d: (d["src_id"], d["rel_type"], d["dst_id"]),
            sort_key=lambda d, db_order: (
                -float(d["weight"]),
                d["src_id"],
                d["rel_type"],
                d["dst_id"],
                db_order,
            ),
            include_packs=include_packs,
            order_sql="weight DESC, id ASC",
        )

    def upsert_lexicon_en(
        self,
        surface: str,
        lemma: str,
        pos: str,
        concept_id: str,
        *,
        sense_rank: int = 1,
        prior_prob: float = 1.0,
        morph_features: Mapping[str, Any] | None = None,
        status: str = "SEED",
    ) -> int:
        """Idempotently upsert an English lexicon sense."""
        self._ensure_open()
        _validate_status(status)
        mf_json = json_dumps(dict(morph_features)) if morph_features is not None else "{}"
        with self.transaction():
            cur = self.conn.execute(
                UPSERT_LEXICON_EN_SQL + " RETURNING id",
                (
                    normalize_nfc(surface).strip().lower(),
                    normalize_nfc(lemma).strip().lower(),
                    pos,
                    concept_id,
                    int(sense_rank),
                    float(prior_prob),
                    mf_json,
                    status,
                ),
            )
            return int(cur.fetchone()[0])

    def upsert_lexicon_vi(
        self,
        surface: str,
        pos: str,
        concept_id: str,
        *,
        surface_no_accent: str | None = None,
        classifier: str | None = None,
        sense_rank: int = 1,
        prior_prob: float = 1.0,
        is_compound: bool | int | None = None,
        syllable_count: int | None = None,
        features: Mapping[str, Any] | None = None,
        status: str = "SEED",
    ) -> int:
        """Idempotently upsert a Vietnamese lexicon sense (auto NFC + accent stripping)."""
        self._ensure_open()
        _validate_status(status)
        norm_surf = normalize_nfc(surface).strip().lower()
        no_acc = (
            strip_vi_accents(norm_surf).lower()
            if surface_no_accent is None
            else strip_vi_accents(surface_no_accent).strip().lower()
        )
        syllables = [tok for tok in norm_surf.split() if tok]
        syl_cnt = max(1, len(syllables)) if syllable_count is None else int(syllable_count)
        compound = (1 if syl_cnt > 1 else 0) if is_compound is None else int(bool(is_compound))
        norm_cls = normalize_nfc(classifier) if classifier is not None else None
        feat_json = json_dumps(nfc_recursive(dict(features))) if features is not None else "{}"
        with self.transaction():
            cur = self.conn.execute(
                UPSERT_LEXICON_VI_SQL + " RETURNING id",
                (
                    norm_surf,
                    no_acc,
                    pos,
                    concept_id,
                    norm_cls,
                    int(sense_rank),
                    float(prior_prob),
                    compound,
                    syl_cnt,
                    feat_json,
                    status,
                ),
            )
            return int(cur.fetchone()[0])

    def lookup_lexicon_en(
        self,
        surface: str,
        *,
        pos: str | None = None,
        by_lemma: bool = False,
        limit: int | None = None,
        include_packs: bool = True,
        include_candidates: bool = False,
    ) -> list[dict[str, Any]]:
        """Look up English candidate senses across `main` and attached read-only packs."""
        self._ensure_open()
        norm = normalize_nfc(surface).strip().lower()
        if not norm:
            return []
        st_clause, _ = _status_filter_clause(None, include_candidates=include_candidates)
        clauses = [
            "(surface = ? OR lemma = ?)" if by_lemma else "surface = ?",
            st_clause,
        ]
        params: list[Any] = [norm, norm] if by_lemma else [norm]
        if pos is not None:
            clauses.append("pos = ?")
            params.append(pos)
        return self._query_knowledge_dbs(
            "lexicon_en",
            where=" AND ".join(clauses),
            params=params,
            row_fn=_row_to_lexicon_en,
            dedup_key=lambda d: (d["surface"], d["pos"], d["concept_id"]),
            sort_key=lambda d, db_order: (
                int(d["sense_rank"]),
                -float(d["prior_prob"]),
                db_order,
                int(d["id"]),
            ),
            include_packs=include_packs,
            limit=limit,
            order_sql="sense_rank ASC, prior_prob DESC, id ASC",
        )

    def lookup_lexicon_vi(
        self,
        surface: str,
        *,
        pos: str | None = None,
        allow_no_accent: bool = False,
        no_accent_only: bool = False,
        limit: int | None = None,
        include_packs: bool = True,
        include_candidates: bool = False,
    ) -> list[dict[str, Any]]:
        """Look up Vietnamese candidate senses (NFC exact, optional unaccented fallback)."""
        self._ensure_open()
        norm = normalize_nfc(surface).strip().lower()
        if not norm:
            return []
        lim = _normalize_limit(limit)
        if lim == 0:
            return []
        st_clause, _ = _status_filter_clause(None, include_candidates=include_candidates)

        def _query(col: str, key: str, kind: str) -> list[dict[str, Any]]:
            clauses = [f"{col} = ?", st_clause]
            params: list[Any] = [key]
            if pos is not None:
                clauses.append("pos = ?")
                params.append(pos)
            return self._query_knowledge_dbs(
                "lexicon_vi",
                where=" AND ".join(clauses),
                params=params,
                row_fn=lambda r, db: _row_to_lexicon_vi(r, db, match_kind=kind),
                dedup_key=lambda d: (d["surface"], d["pos"], d["concept_id"]),
                sort_key=lambda d, db_order: (
                    int(d["sense_rank"]),
                    -float(d["prior_prob"]),
                    db_order,
                    int(d["id"]),
                ),
                include_packs=include_packs,
                limit=lim,
                order_sql="sense_rank ASC, prior_prob DESC, id ASC",
            )

        if no_accent_only:
            return _query("surface_no_accent", strip_vi_accents(norm).lower(), "no_accent")
        out = _query("surface", norm, "exact")
        if not out and allow_no_accent:
            out = _query("surface_no_accent", strip_vi_accents(norm).lower(), "no_accent")
        return out

    def lookup_surface_for_concept(
        self,
        concept_id: str,
        lang: str,
        *,
        pos: str | None = None,
        include_packs: bool = True,
        include_candidates: bool = False,
    ) -> list[dict[str, Any]]:
        """Reverse lookup: return candidate surface entries realizing `concept_id` in `lang`."""
        self._ensure_open()
        lang_up = _validate_lang(lang)
        table = "lexicon_en" if lang_up == "EN" else "lexicon_vi"
        st_clause, _ = _status_filter_clause(None, include_candidates=include_candidates)
        clauses = ["concept_id = ?", st_clause]
        params: list[Any] = [concept_id]
        if pos is not None:
            clauses.append("pos = ?")
            params.append(pos)
        row_fn = _row_to_lexicon_en if lang_up == "EN" else _row_to_lexicon_vi
        return self._query_knowledge_dbs(
            table,
            where=" AND ".join(clauses),
            params=params,
            row_fn=row_fn,
            dedup_key=lambda d: (d["surface"], d["pos"], d["concept_id"]),
            sort_key=lambda d, db_order: (
                int(d["sense_rank"]),
                -float(d["prior_prob"]),
                db_order,
                int(d["id"]),
            ),
            include_packs=include_packs,
            order_sql="sense_rank ASC, prior_prob DESC, id ASC",
        )

    def upsert_morphology_irregular(
        self,
        lemma: str,
        pos: str,
        form_tag: str,
        inflected: str,
        *,
        lang: str = "EN",
    ) -> int:
        """Idempotently upsert an irregular morphological form."""
        self._ensure_open()
        with self.transaction():
            cur = self.conn.execute(
                UPSERT_MORPHOLOGY_SQL + " RETURNING id",
                (
                    str(lang).upper(),
                    lemma.strip().lower(),
                    pos,
                    form_tag,
                    inflected.strip().lower(),
                ),
            )
            return int(cur.fetchone()[0])

    def get_morphology_irregular(
        self,
        *,
        lang: str | None = "EN",
        lemma: str | None = None,
        pos: str | None = None,
        form_tag: str | None = None,
        inflected: str | None = None,
        include_packs: bool = True,
    ) -> list[dict[str, Any]]:
        """Query irregular morphology rows across `main` and attached read-only packs."""
        self._ensure_open()
        clauses: list[str] = []
        params: list[Any] = []
        if lang is not None:
            clauses.append("lang = ?")
            params.append(str(lang).upper())
        if lemma is not None:
            clauses.append("lemma = ?")
            params.append(lemma.strip().lower())
        if pos is not None:
            clauses.append("pos = ?")
            params.append(pos)
        if form_tag is not None:
            clauses.append("form_tag = ?")
            params.append(form_tag)
        if inflected is not None:
            clauses.append("inflected = ?")
            params.append(inflected.strip().lower())
        return self._query_knowledge_dbs(
            "morphology_irregular",
            where=" AND ".join(clauses),
            params=params,
            row_fn=lambda r, db: {**dict(r), "source_db": db},
            dedup_key=lambda d: (d["lang"], d["lemma"], d["pos"], d["form_tag"]),
            sort_key=lambda d, db_order: (
                d["lang"],
                d["lemma"],
                d["pos"],
                d["form_tag"],
                db_order,
            ),
            include_packs=include_packs,
            order_sql="id ASC",
        )

    def get_irregular_forms(
        self,
        lemma: str,
        *,
        pos: str | None = None,
        form_tag: str | None = None,
        lang: str = "EN",
        include_packs: bool = True,
    ) -> list[dict[str, Any]]:
        """Return irregular inflected forms for `lemma`."""
        return self.get_morphology_irregular(
            lang=lang, lemma=lemma, pos=pos, form_tag=form_tag, include_packs=include_packs
        )

    def lookup_irregular_lemma(
        self,
        inflected: str,
        *,
        pos: str | None = None,
        lang: str = "EN",
        include_packs: bool = True,
    ) -> list[dict[str, Any]]:
        """Reverse lookup from irregular `inflected` surface form to lemma rows."""
        return self.get_morphology_irregular(
            lang=lang, inflected=inflected, pos=pos, include_packs=include_packs
        )

    # -- Semantic facts (delegated to `src.memory.facts`) -------------------

    def add_semantic_fact(
        self,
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
    ) -> FactWriteResult:
        """Write a semantic fact with `TRANSIENT` superseding vs `DEFINITIONAL` conflict flagging."""
        return add_semantic_fact_impl(
            self,
            src_id,
            rel_type,
            dst_id,
            fact_kind=fact_kind,
            polarity=polarity,
            confidence=confidence,
            valid_from_tick=valid_from_tick,
            source=source,
            status=status,
            embed=embed,
            metadata=metadata,
            exclusive=exclusive,
            validate_status=_validate_status,
        )

    def get_fact(self, fact_id: int, *, source_db: str = "main") -> dict[str, Any] | None:
        """Fetch a single semantic fact by `fact_id` from `main` or an attached pack."""
        return get_fact_impl(self, fact_id, source_db=source_db)

    def get_active_facts(
        self,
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
        return get_active_facts_impl(
            self,
            src_id=src_id,
            rel_type=rel_type,
            dst_id=dst_id,
            fact_kind=fact_kind,
            active_only=active_only,
            include_packs=include_packs,
            include_candidates=include_candidates,
            limit=limit,
        )

    def get_conflicting_facts(
        self,
        *,
        conflict_group: str | None = None,
        active_only: bool = True,
        include_packs: bool = True,
        include_candidates: bool = False,
    ) -> list[dict[str, Any]]:
        """Return semantic facts flagged with `conflict_flag = 1` (`SEED`/`VERIFIED` by default)."""
        return get_conflicting_facts_impl(
            self,
            conflict_group=conflict_group,
            active_only=active_only,
            include_packs=include_packs,
            include_candidates=include_candidates,
        )

    # -- Tier 3: Episodic Memory & M3 Sleep / DER++ APIs (user_mem) ---------

    def smooth_surprise(
        self,
        raw_surprise: float,
        prev_surprise: float | None = None,
        *,
        momentum: float | None = None,
    ) -> float:
        """Apply Titans momentum smoothing: `m * prev + (1 - m) * raw`."""
        raw = float(raw_surprise)
        if not math.isfinite(raw) or raw < 0.0:
            raise ValueError(f"raw_surprise must be finite and >= 0, got {raw_surprise}")
        if prev_surprise is None:
            return raw
        prev = float(prev_surprise)
        if not math.isfinite(prev) or prev < 0.0:
            raise ValueError(f"prev_surprise must be finite and >= 0, got {prev_surprise}")
        m = float(self.memory_config.surprise_momentum if momentum is None else momentum)
        if not math.isfinite(m) or not (0.0 <= m <= 1.0):
            raise ValueError(f"surprise_momentum must be in [0.0, 1.0], got {m}")
        return m * prev + (1.0 - m) * raw

    def _compute_replay_priority(self, bucket: str, surprise_score: float | None) -> float:
        if surprise_score is None:
            base = 1.0
        else:
            base = (surprise_score + 1e-6) ** float(self.memory_config.replay_priority_alpha)
        if bucket == "correction":
            base *= float(self.memory_config.correction_priority_boost)
        return base

    def add_episode(
        self,
        lang: str,
        input_text: str,
        *,
        output_text: str = "",
        session_id: str | None = None,
        tick: int = 0,
        reward: float | None = None,
        trace: Mapping[str, Any] | None = None,
        embed: npt.ArrayLike | bytes | bytearray | memoryview | None = None,
        archived: bool | int = 0,
    ) -> int:
        """Record an interaction episode in `user_memory.db`."""
        self._ensure_open()
        lang_up = _validate_lang(lang)
        embed_blob = self._coerce_embed(embed)
        trace_json = json_dumps(dict(trace)) if trace is not None else "{}"
        rew = float(reward) if reward is not None else None
        if rew is not None and not math.isfinite(rew):
            raise ValueError(f"reward must be finite, got {reward}")
        with self.transaction():
            cur = self.conn.execute(
                """
                INSERT INTO user_mem.episodes (
                    session_id, tick, lang, input_text, output_text,
                    reward, trace_json, embed, archived
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                RETURNING episode_id
                """,
                (
                    session_id,
                    int(tick),
                    lang_up,
                    normalize_nfc(input_text),
                    normalize_nfc(output_text),
                    rew,
                    trace_json,
                    embed_blob,
                    int(bool(archived)),
                ),
            )
            return int(cur.fetchone()[0])

    def get_episodes(
        self,
        *,
        session_id: str | None = None,
        lang: str | None = None,
        include_archived: bool = False,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Query recorded episodes from `user_memory.db` newest-first."""
        self._ensure_open()
        clauses: list[str] = []
        params: list[Any] = []
        if not include_archived:
            clauses.append("archived = 0")
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if lang is not None:
            clauses.append("lang = ?")
            params.append(_validate_lang(lang))
        lim = _normalize_limit(limit)
        if lim == 0:
            return []
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim_sql = ""
        if lim is not None:
            lim_sql = "LIMIT ?"
            params.append(lim)
        rows = self.conn.execute(
            f"SELECT * FROM user_mem.episodes {where} ORDER BY tick DESC, episode_id DESC {lim_sql}",
            params,
        ).fetchall()
        return [_row_to_episode(r) for r in rows]

    def archive_episodes(
        self,
        episode_ids: Sequence[int] | None = None,
        *,
        session_id: str | None = None,
        max_tick: int | None = None,
        archived: bool = True,
    ) -> int:
        """Mark matching `user_mem.episodes` rows as archived (or unarchived); returns count."""
        self._ensure_open()
        clauses: list[str] = []
        params: list[Any] = [int(bool(archived))]
        if episode_ids is not None:
            ids = [int(x) for x in episode_ids]
            if not ids:
                return 0
            ph = ", ".join("?" for _ in ids)
            clauses.append(f"episode_id IN ({ph})")
            params.extend(ids)
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if max_tick is not None:
            clauses.append("tick <= ?")
            params.append(int(max_tick))
        if not clauses:
            raise ValueError("archive_episodes requires episode_ids, session_id, or max_tick")
        with self.transaction():
            cur = self.conn.execute(
                f"UPDATE user_mem.episodes SET archived = ? WHERE {' AND '.join(clauses)}",
                params,
            )
            return int(cur.rowcount)

    def add_correction(
        self,
        lang: str,
        bad_text: str,
        fixed_text: str,
        *,
        session_id: str | None = None,
        episode_id: int | None = None,
        note: str = "",
        tick: int = 0,
        applied: bool | int = 0,
    ) -> int:
        """Record a `/fix` user correction in `user_memory.db`."""
        self._ensure_open()
        lang_up = _validate_lang(lang)
        with self.transaction():
            cur = self.conn.execute(
                """
                INSERT INTO user_mem.corrections (
                    session_id, episode_id, lang, bad_text, fixed_text, note, tick, applied
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                RETURNING correction_id
                """,
                (
                    session_id,
                    episode_id,
                    lang_up,
                    normalize_nfc(bad_text),
                    normalize_nfc(fixed_text),
                    normalize_nfc(note),
                    int(tick),
                    int(bool(applied)),
                ),
            )
            return int(cur.fetchone()[0])

    def get_corrections(
        self,
        *,
        session_id: str | None = None,
        lang: str | None = None,
        applied: bool | int | None = None,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Query user corrections from `user_memory.db`."""
        self._ensure_open()
        clauses: list[str] = []
        params: list[Any] = []
        if session_id is not None:
            clauses.append("session_id = ?")
            params.append(session_id)
        if lang is not None:
            clauses.append("lang = ?")
            params.append(_validate_lang(lang))
        if applied is not None:
            clauses.append("applied = ?")
            params.append(int(bool(applied)))
        lim = _normalize_limit(limit)
        if lim == 0:
            return []
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim_sql = ""
        if lim is not None:
            lim_sql = "LIMIT ?"
            params.append(lim)
        rows = self.conn.execute(
            f"SELECT * FROM user_mem.corrections {where} "
            f"ORDER BY tick DESC, correction_id DESC {lim_sql}",
            params,
        ).fetchall()
        return [dict(r) for r in rows]

    def mark_correction_applied(
        self,
        correction_ids: int | Sequence[int],
        *,
        applied: bool = True,
    ) -> int:
        """Mark one or more `/fix` corrections as applied (or pending); returns updated count."""
        self._ensure_open()
        ids = (
            [int(correction_ids)]
            if is_strict_int(correction_ids)
            else [int(x) for x in correction_ids]
        )
        if not ids:
            return 0
        ph = ", ".join("?" for _ in ids)
        with self.transaction():
            cur = self.conn.execute(
                f"UPDATE user_mem.corrections SET applied = ? WHERE correction_id IN ({ph})",
                [int(bool(applied)), *ids],
            )
            return int(cur.rowcount)

    def add_replay_item(
        self,
        payload: Mapping[str, Any],
        *,
        episode_id: int | None = None,
        bucket: str = "new",
        level: int = 0,
        surprise_score: float | None = None,
        prev_surprise: float | None = None,
        teacher_logits: (
            npt.ArrayLike | tuple[bytes | bytearray | memoryview, str, str] | None
        ) = None,
        teacher_logits_dtype: str | None = None,
        priority: float | None = None,
        archived: bool | int = 0,
        created_tick: int = 0,
    ) -> int:
        """Insert a Wake/DER++ replay item into `user_mem.replay_buffer`.

        When `prev_surprise` is provided alongside `surprise_score`, applies Titans
        momentum smoothing via `self.memory_config.surprise_momentum`.
        When `priority is None`:
        - If `surprise_score is None`: base priority defaults to `1.0` (`surprise_score=0.0`).
        - Otherwise: monotonic `(smoothed_surprise + 1e-6) ** replay_priority_alpha`.
        In both cases `bucket == 'correction'` multiplies by `correction_priority_boost`.
        """
        self._ensure_open()
        if bucket not in VALID_REPLAY_BUCKETS:
            raise ValueError(
                f"Invalid bucket {bucket!r}; expected one of {sorted(VALID_REPLAY_BUCKETS)}"
            )
        resolved_dtype = (
            self.embed_storage_dtype
            if teacher_logits_dtype is None
            else str(teacher_logits_dtype)
        )
        if surprise_score is None:
            surp = 0.0
            surp_for_prio: float | None = None
        else:
            surp = self.smooth_surprise(surprise_score, prev_surprise)
            surp_for_prio = surp

        if priority is None:
            resolved_prio = self._compute_replay_priority(bucket, surp_for_prio)
        else:
            resolved_prio = float(priority)
            if not math.isfinite(resolved_prio) or resolved_prio < 0.0:
                raise ValueError(f"priority must be finite and >= 0, got {priority}")

        if teacher_logits is None:
            logits_blob: bytes | None = None
            logits_shape = ""
            logits_dtype = resolved_dtype
            _dtype_itemsize(logits_dtype)
        elif (
            isinstance(teacher_logits, tuple)
            and len(teacher_logits) == 3
            and isinstance(teacher_logits[0], (bytes, bytearray, memoryview))
        ):
            raw_b, logits_shape, logits_dtype = teacher_logits
            unpack_logits(raw_b, logits_shape, logits_dtype)
            logits_blob = bytes(raw_b)
        else:
            logits_blob, logits_shape, logits_dtype = pack_logits(
                teacher_logits, dtype=resolved_dtype
            )

        payload_json = json_dumps(nfc_recursive(dict(payload)))
        with self.transaction():
            cur = self.conn.execute(
                """
                INSERT INTO user_mem.replay_buffer (
                    episode_id, bucket, level, payload_json, surprise_score,
                    teacher_logits, teacher_logits_shape, teacher_logits_dtype,
                    priority, archived, created_tick
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                RETURNING item_id
                """,
                (
                    episode_id,
                    bucket,
                    int(level),
                    payload_json,
                    surp,
                    logits_blob,
                    logits_shape,
                    logits_dtype,
                    resolved_prio,
                    int(bool(archived)),
                    int(created_tick),
                ),
            )
            return int(cur.fetchone()[0])

    def get_replay_items(
        self,
        *,
        bucket: str | None = None,
        level: int | None = None,
        include_archived: bool = False,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Fetch replay buffer items ordered by `priority DESC, item_id DESC`."""
        self._ensure_open()
        clauses: list[str] = []
        params: list[Any] = []
        if not include_archived:
            clauses.append("archived = 0")
        if bucket is not None:
            if bucket not in VALID_REPLAY_BUCKETS:
                raise ValueError(f"Invalid bucket {bucket!r}")
            clauses.append("bucket = ?")
            params.append(bucket)
        if level is not None:
            clauses.append("level = ?")
            params.append(int(level))
        lim = _normalize_limit(limit)
        if lim == 0:
            return []
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        lim_sql = ""
        if lim is not None:
            lim_sql = "LIMIT ?"
            params.append(lim)
        rows = self.conn.execute(
            f"SELECT * FROM user_mem.replay_buffer {where} "
            f"ORDER BY priority DESC, item_id DESC {lim_sql}",
            params,
        ).fetchall()
        return [_row_to_replay(r) for r in rows]

    def get_replay_item_meta(self, item_id: int) -> dict[str, Any] | None:
        """Fetch replay item metadata without loading its `teacher_logits` BLOB."""
        self._ensure_open()
        iid = require_strict_int(item_id, "item_id")
        row = self.conn.execute(
            "SELECT item_id, episode_id, bucket, level, payload_json, surprise_score, "
            "teacher_logits_shape, teacher_logits_dtype, priority, archived, created_tick "
            "FROM user_mem.replay_buffer WHERE item_id = ?",
            (iid,),
        ).fetchone()
        return _row_to_replay(row) if row is not None else None

    def sample_replay_mix(
        self,
        batch_size: int,
        *,
        current_level: int | None = None,
        seed: int | None = None,
        rng: random.Random | None = None,
        include_archived: bool = False,
        prioritized: bool = True,
        mix_weights: tuple[float, float, float] | None = None,
    ) -> list[dict[str, Any]]:
        """Sample a Sleep DER++ replay batch respecting `mix_weights` or `replay_mix` (40/40/20).

        Uses two-phase ID-then-row sampling (never loads unselected `teacher_logits` BLOBs or
        `payload_json`), deterministic top-priority selection when both `seed` and `rng` are
        `None`, or private-RNG sampling without replacement otherwise. When `current_level` is
        specified, strictly excludes future `level > current_level` rows (including backfill).
        """
        self._ensure_open()
        k = require_strict_int(batch_size, "batch_size")
        lvl = (
            None
            if current_level is None
            else require_strict_int(current_level, "current_level")
        )
        if mix_weights is None:
            mix = self.memory_config.replay_mix
            weights = (
                float(mix.new_and_corrections),
                float(mix.mini_world_current),
                float(mix.older_levels_review),
            )
        else:
            if len(mix_weights) != 3:
                raise ValueError(
                    f"mix_weights must have length 3, got {len(mix_weights)}"
                )
            weights = (
                require_finite_float(mix_weights[0], "mix_weights[0]", minimum=0.0),
                require_finite_float(mix_weights[1], "mix_weights[1]", minimum=0.0),
                require_finite_float(mix_weights[2], "mix_weights[2]", minimum=0.0),
            )
            if sum(weights) <= 0.0:
                raise ValueError(
                    f"mix_weights must have positive sum, got {weights}"
                )
        if k <= 0:
            return []
        q_new, q_mw, q_rev = _allocate_quotas(k, weights)
        local_rng = rng if rng is not None else (random.Random(seed) if seed is not None else None)
        clauses: list[str] = []
        params: list[Any] = []
        if not include_archived:
            clauses.append("archived = 0")
        if lvl is not None:
            clauses.append("level <= ?")
            params.append(lvl)
        where_sql = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        # Phase 1: lightweight metadata scan (no teacher_logits BLOB or payload_json).
        all_items = [
            dict(r)
            for r in self.conn.execute(
                "SELECT item_id, bucket, level, priority, surprise_score "
                f"FROM user_mem.replay_buffer {where_sql} "
                "ORDER BY priority DESC, item_id DESC",
                params,
            ).fetchall()
        ]
        if not all_items:
            return []

        pool_new = [it for it in all_items if it["bucket"] in {"new", "correction"}]
        if lvl is None:
            pool_mw = [it for it in all_items if it["bucket"] == "mini_world"]
            pool_rev = [it for it in all_items if it["bucket"] == "review"]
        else:
            pool_mw = [
                it for it in all_items if it["bucket"] == "mini_world" and int(it["level"]) == lvl
            ]
            pool_rev = [
                it
                for it in all_items
                if it["bucket"] == "review"
                or (it["bucket"] == "mini_world" and int(it["level"]) < lvl)
            ]

        picked: list[dict[str, Any]] = []
        picked_ids: set[int] = set()
        for pool, quota in ((pool_new, q_new), (pool_mw, q_mw), (pool_rev, q_rev)):
            avail = [it for it in pool if int(it["item_id"]) not in picked_ids]
            chosen = _sample_without_replacement(avail, quota, rng=local_rng, prioritized=prioritized)
            for it in chosen:
                picked_ids.add(int(it["item_id"]))
                picked.append(it)

        if len(picked) < k:
            rem_pool = [
                it
                for it in all_items
                if int(it["item_id"]) not in picked_ids
                and (lvl is None or int(it["level"]) <= lvl)
            ]
            extra = _sample_without_replacement(
                rem_pool, k - len(picked), rng=local_rng, prioritized=prioritized
            )
            picked.extend(extra)

        selected_ids = [int(it["item_id"]) for it in picked]
        if not selected_ids:
            return []
        # Phase 2: fetch full rows ONLY for selected IDs, preserving exact sampled order.
        rows_by_id: dict[int, dict[str, Any]] = {}
        for start in range(0, len(selected_ids), 500):
            chunk = selected_ids[start : start + 500]
            ph = ", ".join("?" for _ in chunk)
            for row in self.conn.execute(
                f"SELECT * FROM user_mem.replay_buffer WHERE item_id IN ({ph})",
                chunk,
            ).fetchall():
                decoded = _row_to_replay(row)
                rows_by_id[int(decoded["item_id"])] = decoded
        return [rows_by_id[iid] for iid in selected_ids if iid in rows_by_id]

    def purge_archived_replay_items(
        self,
        *,
        max_created_tick: int | None = None,
        bucket: str | None = None,
    ) -> int:
        """Delete archived (`archived = 1`) replay rows to reclaim BLOB storage; returns count."""
        self._ensure_open()
        clauses: list[str] = ["archived = 1"]
        params: list[Any] = []
        if max_created_tick is not None:
            clauses.append("created_tick <= ?")
            params.append(require_strict_int(max_created_tick, "max_created_tick"))
        if bucket is not None:
            if bucket not in VALID_REPLAY_BUCKETS:
                raise ValueError(f"Invalid bucket {bucket!r}")
            clauses.append("bucket = ?")
            params.append(bucket)
        with self.transaction():
            cur = self.conn.execute(
                f"DELETE FROM user_mem.replay_buffer WHERE {' AND '.join(clauses)}",
                params,
            )
            return int(cur.rowcount)

    def archive_replay_items(
        self,
        item_ids: Sequence[int] | None = None,
        *,
        max_created_tick: int | None = None,
        bucket: str | None = None,
        archived: bool = True,
    ) -> int:
        """Mark matching `user_mem.replay_buffer` rows as archived (or active); returns count."""
        self._ensure_open()
        clauses: list[str] = []
        params: list[Any] = [int(bool(archived))]
        if item_ids is not None:
            ids = [int(x) for x in item_ids]
            if not ids:
                return 0
            ph = ", ".join("?" for _ in ids)
            clauses.append(f"item_id IN ({ph})")
            params.extend(ids)
        if max_created_tick is not None:
            clauses.append("created_tick <= ?")
            params.append(int(max_created_tick))
        if bucket is not None:
            if bucket not in VALID_REPLAY_BUCKETS:
                raise ValueError(f"Invalid bucket {bucket!r}")
            clauses.append("bucket = ?")
            params.append(bucket)
        if not clauses:
            raise ValueError("archive_replay_items requires item_ids, max_created_tick, or bucket")
        with self.transaction():
            cur = self.conn.execute(
                f"UPDATE user_mem.replay_buffer SET archived = ? WHERE {' AND '.join(clauses)}",
                params,
            )
            return int(cur.rowcount)

    def update_replay_priority(
        self,
        item_id: int,
        *,
        priority: float | None = None,
        surprise_score: float | None = None,
        use_momentum: bool = True,
    ) -> float:
        """Update `priority` (and optionally Titans-smoothed `surprise_score`) for a replay item."""
        self._ensure_open()
        if priority is None and surprise_score is None:
            raise ValueError("update_replay_priority requires priority and/or surprise_score")
        with self.transaction():
            row = self.conn.execute(
                "SELECT bucket, surprise_score FROM user_mem.replay_buffer WHERE item_id = ?",
                (int(item_id),),
            ).fetchone()
            if row is None:
                raise KeyError(f"Replay item {item_id} not found")
            bucket = str(row["bucket"])
            new_surp = float(row["surprise_score"])
            if surprise_score is not None:
                prev = new_surp if use_momentum else None
                new_surp = self.smooth_surprise(surprise_score, prev)
            if priority is not None:
                new_prio = float(priority)
                if not math.isfinite(new_prio) or new_prio < 0.0:
                    raise ValueError(f"priority must be finite and >= 0, got {priority}")
            else:
                new_prio = self._compute_replay_priority(bucket, new_surp)
            self.conn.execute(
                "UPDATE user_mem.replay_buffer SET surprise_score = ?, priority = ? "
                "WHERE item_id = ?",
                (new_surp, new_prio, int(item_id)),
            )
        return new_prio

    # -- Tier 4: Procedural Memory (main + read-only packs) -----------------

    def upsert_construction(
        self,
        construction_id: str,
        lang: str,
        intent: str,
        name: str,
        pattern: Sequence[Mapping[str, Any]],
        frame_template: Mapping[str, Any],
        *,
        priority: float = 1.0,
        status: str = "SEED",
        mdl_gain: float = 0.0,
        usage_count: int = 0,
    ) -> None:
        """Idempotently upsert a grammatical construction in `base_knowledge.db`."""
        self._ensure_open()
        lang_up = _validate_lang(lang)
        _validate_status(status)
        with self.transaction():
            self.conn.execute(
                UPSERT_CONSTRUCTION_SQL,
                (
                    construction_id,
                    lang_up,
                    intent,
                    normalize_nfc(name),
                    json_dumps(nfc_recursive(list(pattern))),
                    json_dumps(nfc_recursive(dict(frame_template))),
                    float(priority),
                    status,
                    float(mdl_gain),
                    int(usage_count),
                ),
            )

    def increment_construction_usage(self, construction_id: str, delta: int = 1) -> int:
        """Atomically increment `main.constructions.usage_count`; returns the new count."""
        self._ensure_open()
        step = int(delta)
        if step < 0:
            raise ValueError(f"delta must be >= 0, got {delta}")
        with self.transaction():
            cur = self.conn.execute(
                "UPDATE main.constructions SET usage_count = usage_count + ? "
                "WHERE construction_id = ? RETURNING usage_count",
                (step, construction_id),
            )
            row = cur.fetchone()
            if row is None:
                raise KeyError(f"Construction {construction_id!r} not found in main")
            return int(row[0])

    def get_construction(
        self,
        construction_id: str,
        *,
        include_packs: bool = True,
        include_candidates: bool = False,
    ) -> dict[str, Any] | None:
        """Fetch a construction by ID across `main` and attached read-only packs.

        Defaults to active (`SEED`/`VERIFIED`) rows so `main` `CANDIDATE`/`REJECTED` rows
        do not leak or shadow active pack entries; pass `include_candidates=True` to include
        `CANDIDATE` rows (still excluding `REJECTED`).
        """
        self._ensure_open()
        status_sql = _status_sql(include_candidates=include_candidates)
        for db in self._iter_knowledge_dbs("constructions", include_packs):
            row = self.conn.execute(
                f'SELECT * FROM "{db}".constructions WHERE construction_id = ? AND {status_sql}',
                (construction_id,),
            ).fetchone()
            if row is not None:
                return _row_to_construction(row, db)
        return None

    def get_constructions(
        self,
        *,
        lang: str | None = None,
        intent: str | None = None,
        status: str | Sequence[str] | set[str] | frozenset[str] | None = None,
        include_packs: bool = True,
        include_candidates: bool = False,
    ) -> list[dict[str, Any]]:
        """List constructions across `main` and attached packs, ordered by priority DESC."""
        self._ensure_open()
        clauses: list[str] = []
        params: list[Any] = []
        if lang is not None:
            clauses.append("lang = ?")
            params.append(_validate_lang(lang))
        if intent is not None:
            clauses.append("intent = ?")
            params.append(intent)
        st_clause, st_params = _status_filter_clause(
            status, include_candidates=include_candidates
        )
        if st_clause:
            clauses.append(st_clause)
            params.extend(st_params)
        return self._query_knowledge_dbs(
            "constructions",
            where=" AND ".join(clauses),
            params=params,
            row_fn=_row_to_construction,
            dedup_key=lambda d: d["construction_id"],
            sort_key=lambda d, db_order: (-float(d["priority"]), db_order, d["construction_id"]),
            include_packs=include_packs,
            order_sql="priority DESC, construction_id ASC",
        )

    def upsert_pragmatic_wrapper(
        self,
        wrapper_id: str,
        lang: str,
        position: str,
        nuance_tag: str,
        *,
        prefix_text: str = "",
        suffix_text: str = "",
        nuance_vec_ref: int = 0,
        allowed_intents: Sequence[str] = (),
        priority: float = 1.0,
        status: str = "SEED",
    ) -> None:
        """Idempotently upsert a pragmatic wrapper (politeness/discourse particle)."""
        self._ensure_open()
        lang_up = _validate_lang(lang)
        pos_up = str(position).upper()
        if pos_up not in VALID_WRAPPER_POSITIONS:
            raise ValueError(
                f"Invalid position {position!r}; expected one of {sorted(VALID_WRAPPER_POSITIONS)}"
            )
        _validate_status(status)
        with self.transaction():
            self.conn.execute(
                UPSERT_WRAPPER_SQL,
                (
                    wrapper_id,
                    lang_up,
                    pos_up,
                    normalize_nfc(prefix_text),
                    normalize_nfc(suffix_text),
                    nuance_tag,
                    int(nuance_vec_ref),
                    json_dumps([str(i) for i in allowed_intents]),
                    float(priority),
                    status,
                ),
            )

    def get_pragmatic_wrappers(
        self,
        *,
        lang: str | None = None,
        position: str | None = None,
        nuance_tag: str | None = None,
        status: str | Sequence[str] | set[str] | frozenset[str] | None = None,
        include_packs: bool = True,
        include_candidates: bool = False,
    ) -> list[dict[str, Any]]:
        """Query pragmatic wrappers across `main` and attached read-only packs."""
        self._ensure_open()
        clauses: list[str] = []
        params: list[Any] = []
        if lang is not None:
            clauses.append("lang = ?")
            params.append(_validate_lang(lang))
        if position is not None:
            pos_up = str(position).upper()
            if pos_up not in VALID_WRAPPER_POSITIONS:
                raise ValueError(f"Invalid position {position!r}")
            clauses.append("position = ?")
            params.append(pos_up)
        if nuance_tag is not None:
            clauses.append("nuance_tag = ?")
            params.append(nuance_tag)
        st_clause, st_params = _status_filter_clause(
            status, include_candidates=include_candidates
        )
        if st_clause:
            clauses.append(st_clause)
            params.extend(st_params)
        return self._query_knowledge_dbs(
            "pragmatic_wrappers",
            where=" AND ".join(clauses),
            params=params,
            row_fn=_row_to_wrapper,
            dedup_key=lambda d: d["wrapper_id"],
            sort_key=lambda d, db_order: (-float(d["priority"]), db_order, d["wrapper_id"]),
            include_packs=include_packs,
            order_sql="priority DESC, wrapper_id ASC",
        )

    def upsert_collocation(
        self,
        lang: str,
        head_id: str,
        dep_id: str,
        *,
        rel_type: str = "COLLOC",
        surface_hint: str = "",
        score: float = 1.0,
        status: str = "SEED",
    ) -> int:
        """Idempotently upsert a collocation preference in `base_knowledge.db`."""
        self._ensure_open()
        lang_up = _validate_lang(lang)
        _validate_status(status)
        sc = float(score)
        if not math.isfinite(sc):
            raise ValueError(f"score must be finite, got {score}")
        with self.transaction():
            cur = self.conn.execute(
                UPSERT_COLLOCATION_SQL + " RETURNING id",
                (lang_up, head_id, dep_id, rel_type, normalize_nfc(surface_hint), sc, status),
            )
            return int(cur.fetchone()[0])

    def get_collocations(
        self,
        *,
        lang: str | None = None,
        head_id: str | None = None,
        dep_id: str | None = None,
        rel_type: str | None = None,
        status: str | Sequence[str] | set[str] | frozenset[str] | None = None,
        include_packs: bool = True,
        include_candidates: bool = False,
    ) -> list[dict[str, Any]]:
        """Query collocations across `main` and attached read-only packs."""
        self._ensure_open()
        clauses: list[str] = []
        params: list[Any] = []
        if lang is not None:
            clauses.append("lang = ?")
            params.append(_validate_lang(lang))
        if head_id is not None:
            clauses.append("head_id = ?")
            params.append(head_id)
        if dep_id is not None:
            clauses.append("dep_id = ?")
            params.append(dep_id)
        if rel_type is not None:
            clauses.append("rel_type = ?")
            params.append(rel_type)
        st_clause, st_params = _status_filter_clause(
            status, include_candidates=include_candidates
        )
        if st_clause:
            clauses.append(st_clause)
            params.extend(st_params)
        return self._query_knowledge_dbs(
            "collocations",
            where=" AND ".join(clauses),
            params=params,
            row_fn=lambda r, db: {**dict(r), "source_db": db},
            dedup_key=lambda d: (d["lang"], d["head_id"], d["dep_id"], d["rel_type"]),
            sort_key=lambda d, db_order: (-float(d["score"]), db_order, int(d["id"])),
            include_packs=include_packs,
            order_sql="score DESC, id ASC",
        )

    # -- Formula induction queue (CANDIDATE -> VERIFIED / REJECTED) ---------

    def add_induction_candidate(
        self,
        lang: str,
        intent: str,
        pattern: Sequence[Mapping[str, Any]],
        *,
        frame_template: Mapping[str, Any] | None = None,
        match_count: int = 0,
        conflicts: int = 0,
        mdl_gain: float = 0.0,
        roundtrip_acc: float | None = None,
        roundtrip_samples: int = 0,
        sample_sentences: Sequence[str] = (),
        status: str = "CANDIDATE",
        created_tick: int = 0,
        updated_tick: int | None = None,
    ) -> int:
        """Enqueue a CxG/MDL induction candidate into `main.induction_candidates`."""
        self._ensure_open()
        lang_up = _validate_lang(lang)
        _validate_status(status)
        gain = float(mdl_gain)
        if not math.isfinite(gain):
            raise ValueError(f"mdl_gain must be finite, got {mdl_gain}")
        rt_acc: float | None = None
        if roundtrip_acc is not None:
            rt_acc = float(roundtrip_acc)
            if not math.isfinite(rt_acc) or not (0.0 <= rt_acc <= 1.0):
                raise ValueError(f"roundtrip_acc must be in [0.0, 1.0], got {roundtrip_acc}")
        rt_samples = int(roundtrip_samples)
        if rt_samples < 0:
            raise ValueError(f"roundtrip_samples must be >= 0, got {roundtrip_samples}")
        c_tick = int(created_tick)
        u_tick = c_tick if updated_tick is None else int(updated_tick)
        with self.transaction():
            cur = self.conn.execute(
                """
                INSERT INTO main.induction_candidates (
                    lang, intent, pattern_json, frame_template_json,
                    match_count, conflicts, mdl_gain, roundtrip_acc, roundtrip_samples,
                    sample_sentences_json, status, promoted_construction_id,
                    created_tick, updated_tick
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, NULL, ?, ?)
                RETURNING candidate_id
                """,
                (
                    lang_up,
                    intent,
                    json_dumps(nfc_recursive(list(pattern))),
                    json_dumps(nfc_recursive(dict(frame_template))) if frame_template else "{}",
                    int(match_count),
                    int(conflicts),
                    gain,
                    rt_acc,
                    rt_samples,
                    json_dumps([normalize_nfc(str(s)) for s in sample_sentences]),
                    status,
                    c_tick,
                    u_tick,
                ),
            )
            return int(cur.fetchone()[0])

    def list_induction_candidates(
        self,
        *,
        status: str | Sequence[str] | set[str] | frozenset[str] | None = None,
        lang: str | None = None,
        intent: str | None = None,
    ) -> list[dict[str, Any]]:
        """List induction candidates ordered by `mdl_gain DESC, candidate_id ASC`."""
        self._ensure_open()
        clauses: list[str] = []
        params: list[Any] = []
        st_clause, st_params = _status_filter_clause(status, include_candidates=True)
        if st_clause:
            clauses.append(st_clause)
            params.extend(st_params)
        if lang is not None:
            clauses.append("lang = ?")
            params.append(_validate_lang(lang))
        if intent is not None:
            clauses.append("intent = ?")
            params.append(intent)
        where = f"WHERE {' AND '.join(clauses)}" if clauses else ""
        rows = self.conn.execute(
            f"SELECT * FROM main.induction_candidates {where} "
            "ORDER BY mdl_gain DESC, candidate_id ASC",
            params,
        ).fetchall()
        return [_row_to_candidate(r) for r in rows]

    def verify_induction_candidate(
        self,
        candidate_id: int,
        *,
        construction_id: str | None = None,
        name: str | None = None,
        force: bool = False,
        updated_tick: int = 0,
    ) -> str:
        """Promote a candidate to `VERIFIED` and atomically insert it into `constructions`."""
        self._ensure_open()
        with self.transaction():
            row = self.conn.execute(
                "SELECT * FROM main.induction_candidates WHERE candidate_id = ?",
                (int(candidate_id),),
            ).fetchone()
            if row is None:
                raise KeyError(f"Induction candidate {candidate_id} not found")
            if row["status"] == "VERIFIED":
                raise ValueError(
                    f"Induction candidate {candidate_id} is already VERIFIED "
                    f"(construction_id={row['promoted_construction_id']!r})"
                )
            if not force:
                if row["status"] == "REJECTED":
                    raise ValueError(
                        f"Induction candidate {candidate_id} is REJECTED; pass force=True to override"
                    )
                reasons: list[str] = []
                min_count = int(self.memory_config.formula_induction_min_count)
                min_acc = float(self.memory_config.formula_auto_verify_accuracy)
                min_samples = int(self.memory_config.formula_auto_verify_samples)
                if int(row["match_count"]) < min_count:
                    reasons.append(f"match_count={row['match_count']} < {min_count}")
                if float(row["mdl_gain"]) <= 0.0:
                    reasons.append(f"mdl_gain={row['mdl_gain']} <= 0")
                if int(row["conflicts"]) != 0:
                    reasons.append(f"conflicts={row['conflicts']} != 0")
                if row["roundtrip_acc"] is None:
                    reasons.append(f"roundtrip_acc is None (require >= {min_acc})")
                elif float(row["roundtrip_acc"]) < min_acc:
                    reasons.append(f"roundtrip_acc={row['roundtrip_acc']} < {min_acc}")
                if int(row["roundtrip_samples"]) < min_samples:
                    reasons.append(
                        f"roundtrip_samples={row['roundtrip_samples']} < {min_samples}"
                    )
                if reasons:
                    raise ValueError(
                        f"Induction candidate {candidate_id} failed verification gate: "
                        + "; ".join(reasons)
                    )

            lang = str(row["lang"])
            intent = str(row["intent"])
            cid = construction_id or f"CX_{lang}_IND_{int(candidate_id)}"
            cname = name or f"induced_{lang.lower()}_{intent.lower()}_{int(candidate_id)}"
            self.conn.execute(
                """
                INSERT INTO main.constructions (
                    construction_id, lang, intent, name, pattern_json,
                    frame_template_json, priority, status, mdl_gain, usage_count
                )
                VALUES (?, ?, ?, ?, ?, ?, 1.0, 'VERIFIED', ?, 0)
                """,
                (
                    cid,
                    lang,
                    intent,
                    normalize_nfc(cname),
                    row["pattern_json"],
                    row["frame_template_json"],
                    float(row["mdl_gain"]),
                ),
            )
            self.conn.execute(
                """
                UPDATE main.induction_candidates
                SET status = 'VERIFIED', promoted_construction_id = ?, updated_tick = ?
                WHERE candidate_id = ?
                """,
                (cid, int(updated_tick), int(candidate_id)),
            )
        return cid

    def reject_induction_candidate(
        self,
        candidate_id: int,
        *,
        updated_tick: int = 0,
    ) -> None:
        """Mark an unverified induction candidate as `REJECTED`."""
        self._ensure_open()
        with self.transaction():
            row = self.conn.execute(
                "SELECT status, promoted_construction_id "
                "FROM main.induction_candidates WHERE candidate_id = ?",
                (int(candidate_id),),
            ).fetchone()
            if row is None:
                raise KeyError(f"Induction candidate {candidate_id} not found")
            if row["status"] == "VERIFIED":
                raise ValueError(
                    f"Cannot reject induction candidate {candidate_id}: already VERIFIED "
                    f"(construction_id={row['promoted_construction_id']!r})"
                )
            self.conn.execute(
                "UPDATE main.induction_candidates SET status = 'REJECTED', updated_tick = ? "
                "WHERE candidate_id = ?",
                (int(updated_tick), int(candidate_id)),
            )

    # -- Graph hop queries & Tier-1 Hybrid Retrieval (delegated) ------------

    def query_hop(
        self,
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
        return query_hop_impl(
            self,
            entity_id,
            rel_type,
            direction=direction,
            active_only=active_only,
            limit=limit,
            include_packs=include_packs,
            include_ontology=include_ontology,
            include_candidates=include_candidates,
        )

    def _cache_stamp(
        self,
        *,
        include_packs: bool,
        include_candidates: bool = False,
    ) -> tuple[Any, ...]:
        return cache_stamp_impl(
            self,
            include_packs=include_packs,
            include_candidates=include_candidates,
        )

    def _get_graph_cache(
        self,
        *,
        active_only: bool,
        include_packs: bool,
        include_ontology: bool,
        include_candidates: bool = False,
    ) -> _GraphCache:
        return get_graph_cache_impl(
            self,
            active_only=active_only,
            include_packs=include_packs,
            include_ontology=include_ontology,
            include_candidates=include_candidates,
        )

    def hybrid_retrieve(
        self,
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
        return hybrid_retrieve_impl(
            self,
            seed_entities=seed_entities,
            query_embed=query_embed,
            top_k=top_k,
            active_only=active_only,
            include_packs=include_packs,
            include_ontology=include_ontology,
            include_candidates=include_candidates,
            expand_type_instances=expand_type_instances,
            max_instances_per_seed=max_instances_per_seed,
        )

    def should_use_ann(
        self,
        fact_count: int | None = None,
        *,
        include_candidates: bool = False,
    ) -> bool:
        """Return `True` when `fact_count` exceeds `retrieval.ann_switch_threshold`."""
        return should_use_ann_impl(
            self,
            fact_count=fact_count,
            include_candidates=include_candidates,
        )

    # -- Crash-safe WAL snapshot --------------------------------------------

    def safe_snapshot(
        self,
        dest_path: str | pathlib.Path,
        *,
        which: str = "base",
        vacuum: bool = False,
        strict_checkpoint: bool = False,
    ) -> pathlib.Path:
        """Create a standalone, WAL-checkpointed snapshot via `sqlite3.Connection.backup()`."""
        self._ensure_open()
        if which not in {"base", "user"}:
            raise ValueError(f"which must be 'base' or 'user', got {which!r}")
        dest = pathlib.Path(dest_path).expanduser().resolve()
        norm_dest = _norm_path_key(dest)
        live_paths = (self.base_db_path, self.user_db_path, *self._attached_packs.values())
        if any(norm_dest == _norm_path_key(p) for p in live_paths):
            raise ValueError(
                f"Snapshot destination {dest} must not alias an open database or attached pack"
            )
        if self.conn.in_transaction:
            raise RuntimeError(
                "Cannot call safe_snapshot inside an active transaction; commit or roll back first"
            )
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"{dest.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")

        schema_name = "main" if which == "base" else "user_mem"
        dst_conn: sqlite3.Connection | None = None
        bak_tag = f".bak.{os.getpid()}.{uuid.uuid4().hex[:8]}"
        moved_backups: list[tuple[pathlib.Path, pathlib.Path]] = []
        installed_dest = False
        try:
            ckpt_row = self.conn.execute(
                f'PRAGMA "{schema_name}".wal_checkpoint(TRUNCATE)'
            ).fetchone()
            if ckpt_row is not None and strict_checkpoint and (
                int(ckpt_row[0]) != 0 or (int(ckpt_row[1]) >= 0 and int(ckpt_row[2]) != int(ckpt_row[1]))
            ):
                raise RuntimeError(
                    f"WAL checkpoint on {schema_name!r} was blocked "
                    f"(busy={ckpt_row[0]}, log={ckpt_row[1]}, checkpointed={ckpt_row[2]})"
                )

            dst_conn = sqlite3.connect(str(tmp))
            dst_conn.execute("PRAGMA busy_timeout = 5000")
            self.conn.backup(dst_conn, name=schema_name)

            dst_ckpt = dst_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if strict_checkpoint and dst_ckpt is not None and (
                int(dst_ckpt[0]) != 0 or (int(dst_ckpt[1]) >= 0 and int(dst_ckpt[2]) != int(dst_ckpt[1]))
            ):
                raise RuntimeError(
                    f"Snapshot WAL checkpoint failed (busy={dst_ckpt[0]}, "
                    f"log={dst_ckpt[1]}, checkpointed={dst_ckpt[2]})"
                )
            mode_row = dst_conn.execute("PRAGMA journal_mode = DELETE").fetchone()
            actual_mode = str(mode_row[0]).lower() if mode_row is not None else ""
            if actual_mode != "delete":
                raise RuntimeError(
                    f"Failed to switch snapshot journal_mode to 'delete'; got {actual_mode!r}"
                )
            if vacuum:
                dst_conn.execute("VACUUM")
            dst_conn.commit()
            dst_conn.close()
            dst_conn = None

            for sfx in ("-wal", "-shm", "-journal"):
                pathlib.Path(f"{tmp}{sfx}").unlink(missing_ok=True)
            for orig in (dest, *(pathlib.Path(f"{dest}{s}") for s in ("-wal", "-shm", "-journal"))):
                if orig.exists() or orig.is_symlink():
                    bak = orig.with_name(f"{orig.name}{bak_tag}")
                    os.replace(orig, bak)
                    moved_backups.append((bak, orig))
            os.replace(tmp, dest)
            installed_dest = True
            for bak, _ in moved_backups:
                with contextlib.suppress(OSError):
                    bak.unlink(missing_ok=True)
        except BaseException:
            if dst_conn is not None:
                with contextlib.suppress(sqlite3.Error):
                    dst_conn.close()
            if installed_dest:
                with contextlib.suppress(OSError):
                    dest.unlink(missing_ok=True)
            for bak, orig in reversed(moved_backups):
                with contextlib.suppress(OSError):
                    if bak.exists() or bak.is_symlink():
                        os.replace(bak, orig)
            for leftover in (tmp, *(pathlib.Path(f"{tmp}{s}") for s in ("-wal", "-shm", "-journal"))):
                with contextlib.suppress(OSError):
                    leftover.unlink(missing_ok=True)
            raise
        return dest

    # -- Idempotent seed loader (delegated to `src.memory.seed_loader`) -----

    def load_seed_dir(self, seed_dir: str | pathlib.Path | None = None) -> dict[str, int]:
        """Idempotently load all 8 seed JSON arrays from `data/seed/` into `base_knowledge.db`."""
        return load_seed_dir_impl(
            self,
            seed_dir,
            validate_status=_validate_status,
            validate_lang=_validate_lang,
            valid_wrapper_positions=VALID_WRAPPER_POSITIONS,
        )
