"""4-tier dual-SQLite WAL memory store with hybrid dense vector + sparse PPR retrieval."""

from __future__ import annotations

import datetime as dt
import functools
import json
import math
import os
import pathlib
import re
import sqlite3
import unicodedata
import uuid
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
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
    load_model_config,
    load_paths_config,
)

SCHEMA_VERSION = 1
BASE_SCHEMA_MARKER = "-- === BASE_KNOWLEDGE_SCHEMA ==="
USER_SCHEMA_MARKER = "-- === USER_MEMORY_SCHEMA ==="
SCHEMA_SQL_PATH = pathlib.Path(__file__).resolve().with_name("schema.sql")

VALID_STATUSES = frozenset({"SEED", "CANDIDATE", "VERIFIED", "REJECTED"})
ACTIVE_FACT_STATUSES = frozenset({"SEED", "VERIFIED"})
MULTI_VALUED_REL_TYPES = frozenset({"HAS_PROP", "PART_OF", "CAN_PROP", "AND", "OR", "COMPARE"})
VALID_FACT_KINDS = frozenset({"TRANSIENT", "DEFINITIONAL"})
VALID_LANGS = frozenset({"EN", "VI"})
VALID_WRAPPER_POSITIONS = frozenset({"PREFIX", "SUFFIX", "CIRCUMFIX"})
VALID_ROLES = frozenset({"user", "assistant", "system"})
VALID_REPLAY_BUCKETS = frozenset({"new", "correction", "mini_world", "review"})
VALID_DIRECTIONS = frozenset({"out", "in", "both"})

_ALIAS_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")
_RESERVED_ALIASES = frozenset({"main", "temp", "user_mem"})


# ---------------------------------------------------------------------------
# Public result dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class FactWriteResult:
    """Outcome of inserting/updating a semantic fact under conflict rules."""

    fact_id: int
    action: str  # 'inserted' | 'unchanged' | 'updated' | 'promoted' | 'superseded' | 'inserted_historical' | 'conflict'
    superseded_ids: tuple[int, ...] = ()
    conflict_ids: tuple[int, ...] = ()
    conflict_group: str | None = None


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
    src_idx: np.ndarray
    dst_idx: np.ndarray
    edge_src: np.ndarray
    edge_dst: np.ndarray
    trans_w: np.ndarray
    dangling_idx: np.ndarray
    has_embed_idx: np.ndarray
    embed_normed: np.ndarray
    stamp: tuple[int, ...]


# ---------------------------------------------------------------------------
# Schema, URI, text & serialization helpers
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
    if mode is not None:
        return f"{uri}?mode={mode}"
    return uri


def _utc_now_iso() -> str:
    return dt.datetime.now(dt.UTC).strftime("%Y-%m-%dT%H:%M:%S.%f")[:-3] + "Z"


def normalize_vi_nfc(text: str) -> str:
    """Normalize a string to Unicode NFC."""
    return unicodedata.normalize("NFC", text)


def strip_vi_accents(text: str) -> str:
    """Remove Vietnamese diacritics while mapping đ->d and Đ->D."""
    nfc = unicodedata.normalize("NFC", text).replace("đ", "d").replace("Đ", "D")
    decomposed = unicodedata.normalize("NFD", nfc)
    stripped = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", stripped)


def _nfc_recursive(obj: Any) -> Any:
    if isinstance(obj, str):
        return unicodedata.normalize("NFC", obj)
    if isinstance(obj, list):
        return [_nfc_recursive(x) for x in obj]
    if isinstance(obj, tuple):
        return [_nfc_recursive(x) for x in obj]
    if isinstance(obj, Mapping):
        return {unicodedata.normalize("NFC", str(k)): _nfc_recursive(v) for k, v in obj.items()}
    return obj


def _json_dumps(obj: Any) -> str:
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def _json_loads(raw: str) -> Any:
    return json.loads(raw)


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
) -> None:
    """Validate `db_role` and `MAX(version)` on an existing DB before running DDL or attaching."""
    tbl = conn.execute(
        f'SELECT 1 FROM "{schema}".sqlite_master WHERE type = ? AND name = ?',
        ("table", "schema_meta"),
    ).fetchone()
    if tbl is None:
        return
    rows = conn.execute(
        f'SELECT version, db_role FROM "{schema}".schema_meta ORDER BY version DESC'
    ).fetchall()
    if not rows:
        raise ValueError(f"schema_meta table in database {schema!r} is empty")
    roles = {str(r[1]) for r in rows}
    if roles != {expected_role}:
        raise ValueError(
            f"Database role mismatch in {schema!r}: expected {expected_role!r}, "
            f"found {sorted(roles)}"
        )
    max_version = max(int(r[0]) for r in rows)
    if max_version != SCHEMA_VERSION:
        raise ValueError(
            f"Schema version mismatch in {schema!r}: expected {SCHEMA_VERSION}, "
            f"found {max_version}"
        )


def _fact_dedup_key(row: Mapping[str, Any], *, active_only: bool) -> tuple[Any, ...]:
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
) -> tuple[str, list[str]]:
    if status is None:
        return "", []
    if isinstance(status, str):
        _validate_status(status)
        return "status = ?", [status]
    vals = [_validate_status(s) for s in status]
    if not vals:
        return "1 = 0", []
    placeholders = ", ".join("?" for _ in vals)
    return f"status IN ({placeholders})", vals


# ---------------------------------------------------------------------------
# Compact embedding & teacher_logits BLOB packing
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _default_embed_spec() -> tuple[int, str]:
    cfg = load_model_config()
    preset = cfg.presets[cfg.active.preset]
    return int(preset.concept_vec_dim), str(cfg.memory.retrieval.embed_storage_dtype)


def _dtype_itemsize(dtype: str) -> int:
    if dtype not in VALID_CONCRETE_DTYPES:
        raise ValueError(
            f"Unsupported storage dtype {dtype!r}; expected one of {sorted(VALID_CONCRETE_DTYPES)}"
        )
    return 4 if dtype == "float32" else 2


def _as_finite_float32_array(values: npt.ArrayLike, *, label: str) -> np.ndarray:
    raw = np.asarray(values)
    if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number):
        raise ValueError(f"{label} must contain real numeric values, got dtype={raw.dtype}")
    if np.issubdtype(raw.dtype, np.complexfloating):
        raise ValueError(f"{label} must be real-valued, got complex dtype={raw.dtype}")
    arr = np.ascontiguousarray(raw, dtype="<f4")
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} contains NaN or Inf values")
    return arr


def _encode_float32_to_bytes(arr: np.ndarray, dtype: str, *, label: str) -> bytes:
    _dtype_itemsize(dtype)
    if dtype == "float32":
        return arr.astype("<f4", copy=False).tobytes()
    if dtype == "float16":
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            casted = arr.astype("<f2")
        if not np.all(np.isfinite(casted)):
            raise ValueError(f"{label} overflows float16 range to non-finite value")
        return casted.tobytes()
    # IEEE 754 bfloat16 with round-to-nearest-even in pure NumPy.
    u32 = np.ascontiguousarray(arr, dtype="<f4").view("<u4")
    rounding_bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + rounding_bias) >> np.uint32(16)).astype("<u2")
    if np.any((bf16 & np.uint16(0x7F80)) == np.uint16(0x7F80)):
        raise ValueError(f"{label} overflows bfloat16 range to non-finite value")
    return bf16.tobytes()


def _decode_bytes_to_float32(
    blob: bytes | bytearray | memoryview,
    count: int,
    dtype: str,
    *,
    label: str,
) -> np.ndarray:
    if not isinstance(blob, (bytes, bytearray, memoryview)):
        raise TypeError(f"{label} must be bytes-like, got {type(blob).__name__}")
    itemsize = _dtype_itemsize(dtype)
    view = memoryview(blob)
    expected = count * itemsize
    if view.nbytes != expected:
        raise ValueError(
            f"{label} byte length mismatch for dtype={dtype!r} count={count}: "
            f"expected {expected} bytes, got {view.nbytes}"
        )
    if count == 0:
        return np.empty((0,), dtype=np.float32)
    if dtype == "float32":
        arr = np.frombuffer(view, dtype="<f4").astype(np.float32, copy=True)
    elif dtype == "float16":
        arr = np.frombuffer(view, dtype="<f2").astype(np.float32, copy=True)
    else:
        u32 = np.frombuffer(view, dtype="<u2").astype("<u4") << np.uint32(16)
        arr = u32.view("<f4").astype(np.float32, copy=True)
    if not np.all(np.isfinite(arr)):
        raise ValueError(f"{label} decoded bytes contain NaN or Inf values")
    return arr


def pack_embed(
    vec: npt.ArrayLike,
    *,
    dim: int | None = None,
    dtype: str | None = None,
) -> bytes:
    """Pack a 1D concept/fact/episode embedding into a compact little-endian BLOB.

    Defaults for `dim` and `dtype` are loaded from `configs/model.yaml` when omitted.
    """
    default_dim, default_dtype = _default_embed_spec() if (dim is None or dtype is None) else (0, "")
    target_dim = default_dim if dim is None else int(dim)
    target_dtype = default_dtype if dtype is None else str(dtype)
    if target_dim <= 0:
        raise ValueError(f"Embedding dim must be > 0, got {target_dim}")
    arr = _as_finite_float32_array(vec, label="embed")
    if arr.ndim != 1 or arr.shape[0] != target_dim:
        raise ValueError(f"embed must have shape ({target_dim},), got {arr.shape}")
    return _encode_float32_to_bytes(arr, target_dtype, label="embed")


def unpack_embed(
    blob: bytes | bytearray | memoryview,
    *,
    dim: int | None = None,
    dtype: str | None = None,
    out_dtype: npt.DTypeLike = np.float32,
) -> np.ndarray:
    """Unpack a compact embedding BLOB into a finite contiguous 1D NumPy vector."""
    default_dim, default_dtype = _default_embed_spec() if (dim is None or dtype is None) else (0, "")
    target_dim = default_dim if dim is None else int(dim)
    target_dtype = default_dtype if dtype is None else str(dtype)
    if target_dim <= 0:
        raise ValueError(f"Embedding dim must be > 0, got {target_dim}")
    arr = _decode_bytes_to_float32(blob, target_dim, target_dtype, label="embed")
    return arr.astype(out_dtype, copy=False)


def _parse_shape_str(shape_str: str) -> tuple[int, ...]:
    cleaned = shape_str.strip()
    if not cleaned:
        raise ValueError("teacher_logits shape_str must be non-empty")
    if cleaned.startswith("[") and cleaned.endswith("]"):
        parsed = json.loads(cleaned)
        if not isinstance(parsed, list) or not all(isinstance(x, int) and x >= 0 for x in parsed):
            raise ValueError(f"Invalid JSON shape_str: {shape_str!r}")
        return tuple(parsed)
    parts = [p.strip() for p in cleaned.split(",") if p.strip() != ""]
    dims: list[int] = []
    for part in parts:
        val = int(part)
        if val < 0:
            raise ValueError(f"Negative dimension in shape_str: {shape_str!r}")
        dims.append(val)
    if not dims:
        raise ValueError(f"Invalid shape_str: {shape_str!r}")
    return tuple(dims)


def pack_logits(arr: npt.ArrayLike, *, dtype: str = "float16") -> tuple[bytes, str, str]:
    """Pack teacher logits array into `(blob, shape_str, dtype)` for `replay_buffer`."""
    f32 = _as_finite_float32_array(arr, label="teacher_logits")
    if f32.ndim < 1:
        raise ValueError(f"teacher_logits must have ndim >= 1, got shape {f32.shape}")
    blob = _encode_float32_to_bytes(f32.ravel(), dtype, label="teacher_logits")
    shape_str = ",".join(str(d) for d in f32.shape)
    return blob, shape_str, dtype


def unpack_logits(
    blob: bytes | bytearray | memoryview,
    shape_str: str,
    dtype: str = "float16",
    *,
    out_dtype: npt.DTypeLike = np.float32,
) -> np.ndarray:
    """Unpack `replay_buffer.teacher_logits` BLOB back into a NumPy array."""
    shape = _parse_shape_str(shape_str)
    count = math.prod(shape)
    flat = _decode_bytes_to_float32(blob, count, dtype, label="teacher_logits")
    return flat.reshape(shape).astype(out_dtype, copy=False)


# ---------------------------------------------------------------------------
# Row conversion helpers (include both raw *_json columns and parsed objects)
# ---------------------------------------------------------------------------


def _row_to_concept(row: sqlite3.Row, source_db: str) -> dict[str, Any]:
    d = dict(row)
    d["default_props"] = _json_loads(d["default_props_json"])
    d["source_db"] = source_db
    return d


def _row_to_lexicon_en(row: sqlite3.Row, source_db: str) -> dict[str, Any]:
    d = dict(row)
    d["morph_features"] = _json_loads(d["morph_features_json"])
    d["source_db"] = source_db
    return d


def _row_to_lexicon_vi(
    row: sqlite3.Row, source_db: str, *, match_kind: str | None = None
) -> dict[str, Any]:
    d = dict(row)
    d["features"] = _json_loads(d["features_json"])
    d["source_db"] = source_db
    if match_kind is not None:
        d["match_kind"] = match_kind
    return d


def _row_to_fact(row: sqlite3.Row, source_db: str) -> dict[str, Any]:
    d = dict(row)
    d["metadata"] = _json_loads(d["metadata_json"])
    d["source_db"] = source_db
    return d


def _row_to_construction(row: sqlite3.Row, source_db: str) -> dict[str, Any]:
    d = dict(row)
    d["pattern"] = _json_loads(d["pattern_json"])
    d["frame_template"] = _json_loads(d["frame_template_json"])
    d["source_db"] = source_db
    return d


def _row_to_wrapper(row: sqlite3.Row, source_db: str) -> dict[str, Any]:
    d = dict(row)
    d["allowed_intents"] = _json_loads(d["allowed_intents_json"])
    d["source_db"] = source_db
    return d


def _row_to_candidate(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["pattern"] = _json_loads(d["pattern_json"])
    d["frame_template"] = _json_loads(d["frame_template_json"])
    d["sample_sentences"] = _json_loads(d["sample_sentences_json"])
    return d


def _row_to_session(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["coref_table"] = _json_loads(d["coref_table_json"])
    d["metadata"] = _json_loads(d["metadata_json"])
    return d


def _row_to_turn(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["turn_graph"] = _json_loads(d["turn_graph_json"])
    d["coref_map"] = _json_loads(d["coref_map_json"])
    return d


def _row_to_episode(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["trace"] = _json_loads(d["trace_json"])
    return d


def _row_to_replay(row: sqlite3.Row) -> dict[str, Any]:
    d = dict(row)
    d["payload"] = _json_loads(d["payload_json"])
    return d


# ---------------------------------------------------------------------------
# MemoryStore
# ---------------------------------------------------------------------------


def _apply_wal_pragmas(conn: sqlite3.Connection) -> None:
    conn.execute("PRAGMA journal_mode = WAL")
    conn.execute("PRAGMA synchronous = NORMAL")
    conn.execute("PRAGMA foreign_keys = ON")
    conn.execute("PRAGMA temp_store = MEMORY")
    conn.execute("PRAGMA busy_timeout = 5000")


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
            model_config if model_config is not None else load_model_config()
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

        # Initialize user_memory.db standalone first; validate schema_meta before any DDL/PRAGMA mutation.
        user_init_conn = sqlite3.connect(_path_to_sqlite_uri(self.user_db_path, mode="rwc"), uri=True)
        try:
            _validate_existing_schema_meta(user_init_conn, "main", "user_memory")
            _apply_wal_pragmas(user_init_conn)
            user_init_conn.executescript(user_sql)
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
        self._graph_cache: dict[tuple[bool, bool, bool], _GraphCache] = {}

        try:
            self.conn.row_factory = sqlite3.Row
            _validate_existing_schema_meta(self.conn, "main", "base_knowledge")
            _apply_wal_pragmas(self.conn)
            self.conn.executescript(base_sql)
            self.conn.commit()

            self.conn.execute(
                "ATTACH DATABASE ? AS user_mem",
                (_path_to_sqlite_uri(self.user_db_path, mode="rwc"),),
            )
            self.conn.execute("PRAGMA user_mem.journal_mode = WAL")
            self.conn.execute("PRAGMA user_mem.synchronous = NORMAL")
            self.conn.execute("PRAGMA foreign_keys = ON")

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
        except Exception:
            self.close()
            raise

    # -- Lifecycle & introspection ------------------------------------------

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

    def _bump_graph_version(self) -> None:
        self._graph_version += 1
        self._graph_cache.clear()

    def invalidate_graph_cache(self) -> None:
        """Evict cached graph/embedding matrices used by `hybrid_retrieve()`."""
        self._bump_graph_version()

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
        raise ValueError(f"Unknown database selector {which!r}; expected 'base', 'user', or pack alias")

    def get_schema_version(self, which: str = "base") -> int:
        """Return the highest applied schema version for `'base'`, `'user'`, or a pack alias."""
        self._ensure_open()
        schema = self._resolve_db_schema(which)
        row = self.conn.execute(f'SELECT MAX(version) AS v FROM "{schema}".schema_meta').fetchone()
        if row is None or row["v"] is None:
            raise RuntimeError(f"schema_meta is empty in database {schema!r}")
        return int(row["v"])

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
        user_tables = (
            "sessions",
            "working_turns",
            "episodes",
            "corrections",
            "replay_buffer",
        )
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
        """Attach an external SQLite Knowledge Pack strictly read-only (`?mode=ro`)."""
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
            self.conn.commit()
        uri = _path_to_sqlite_uri(resolved, mode="ro")
        self.conn.execute(f'ATTACH DATABASE ? AS "{chosen}"', (uri,))
        try:
            rows = self.conn.execute(
                f'SELECT name FROM "{chosen}".sqlite_master WHERE type = ?',
                ("table",),
            ).fetchall()
            tables = frozenset(str(r[0]) for r in rows)
            if "schema_meta" in tables:
                _validate_existing_schema_meta(self.conn, chosen, "base_knowledge")
        except Exception:
            self.conn.execute(f'DETACH DATABASE "{chosen}"')
            raise
        self._attached_packs[chosen] = resolved
        self._pack_tables[chosen] = tables
        self._bump_graph_version()
        return chosen

    def detach_pack(self, alias: str) -> None:
        """Detach a previously attached read-only Knowledge Pack."""
        self._ensure_open()
        _validate_alias(alias)
        if alias not in self._attached_packs:
            raise KeyError(f"Knowledge pack alias {alias!r} is not attached")
        if self.conn.in_transaction:
            self.conn.commit()
        self.conn.execute(f'DETACH DATABASE "{alias}"')
        del self._attached_packs[alias]
        del self._pack_tables[alias]
        self._bump_graph_version()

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

    def _coerce_embed(self, embed: npt.ArrayLike | bytes | bytearray | memoryview | None) -> bytes | None:
        if embed is None:
            return None
        if isinstance(embed, (bytes, bytearray, memoryview)):
            # Validate byte length, dtype & finiteness before writing to SQLite.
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
        """Create or partially update a working-memory session in `user_memory.db`.

        Omitted (`None`) optional fields preserve their existing values on conflict.
        `state_dtype` is updated only when `state_dtype` or `state_blob` is provided.
        """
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
        ins_lang = "EN" if active_lang is None else str(active_lang).upper()
        upd_lang = None if active_lang is None else str(active_lang).upper()
        blob_bytes = bytes(state_blob) if state_blob is not None else None
        ins_dtype = default_state_dtype if state_dtype is None else str(state_dtype)
        upd_dtype = (
            str(state_dtype)
            if state_dtype is not None
            else (default_state_dtype if state_blob is not None else None)
        )
        ins_coref = "{}" if coref_table is None else _json_dumps(dict(coref_table))
        upd_coref = None if coref_table is None else _json_dumps(dict(coref_table))
        ins_meta = "{}" if metadata is None else _json_dumps(dict(metadata))
        upd_meta = None if metadata is None else _json_dumps(dict(metadata))

        with self.conn:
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
        assert session is not None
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
        now = _utc_now_iso()
        norm_text = normalize_vi_nfc(raw_text)
        lang_up = str(lang).upper()
        tg_json = _json_dumps(dict(turn_graph)) if turn_graph is not None else "{}"
        cm_json = _json_dumps(dict(coref_map)) if coref_map is not None else "{}"
        default_state_dtype = self.model_config.runtime.state_snapshot_dtype

        with self.conn:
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
        props_json = _json_dumps([str(p) for p in default_props])
        norm_gloss_vi = normalize_vi_nfc(gloss_vi)
        norm_cls = normalize_vi_nfc(vi_classifier) if vi_classifier is not None else None
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO main.concepts (
                    concept_id, onto_type, parent_id, gloss_en, gloss_vi,
                    vi_classifier, default_props_json, embed, status, created_tick
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(concept_id) DO UPDATE SET
                    onto_type = excluded.onto_type,
                    parent_id = excluded.parent_id,
                    gloss_en = excluded.gloss_en,
                    gloss_vi = excluded.gloss_vi,
                    vi_classifier = excluded.vi_classifier,
                    default_props_json = excluded.default_props_json,
                    embed = COALESCE(excluded.embed, main.concepts.embed),
                    status = excluded.status
                """,
                (
                    concept_id,
                    onto_type,
                    parent_id,
                    gloss_en,
                    norm_gloss_vi,
                    norm_cls,
                    props_json,
                    embed_blob,
                    status,
                    int(created_tick),
                ),
            )
        self._bump_graph_version()

    def get_concept(
        self,
        concept_id: str,
        *,
        include_packs: bool = True,
    ) -> dict[str, Any] | None:
        """Fetch a concept by ID, checking `main` first then attached read-only packs."""
        self._ensure_open()
        for db in self._iter_knowledge_dbs("concepts", include_packs):
            row = self.conn.execute(
                f'SELECT * FROM "{db}".concepts WHERE concept_id = ?',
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
    ) -> list[dict[str, Any]]:
        """List concepts from `main` (and attached read-only packs if enabled)."""
        self._ensure_open()
        clauses: list[str] = []
        params: list[Any] = []
        if onto_type is not None:
            clauses.append("onto_type = ?")
            params.append(onto_type)
        st_clause, st_params = _status_filter_clause(status)
        if st_clause:
            clauses.append(st_clause)
            params.extend(st_params)
        where = " AND ".join(clauses)
        return self._query_knowledge_dbs(
            "concepts",
            where=where,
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
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO main.concept_relations (src_id, rel_type, dst_id, weight, status)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(src_id, rel_type, dst_id) DO UPDATE SET
                    weight = excluded.weight,
                    status = excluded.status
                RETURNING id
                """,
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
        st_clause, st_params = _status_filter_clause(status)
        if st_clause:
            clauses.append(st_clause)
            params.extend(st_params)
        where = " AND ".join(clauses)
        return self._query_knowledge_dbs(
            "concept_relations",
            where=where,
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
        norm_surf = normalize_vi_nfc(surface).strip().lower()
        norm_lemma = normalize_vi_nfc(lemma).strip().lower()
        mf_json = _json_dumps(dict(morph_features)) if morph_features is not None else "{}"
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO main.lexicon_en (
                    surface, lemma, pos, concept_id, sense_rank, prior_prob,
                    morph_features_json, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(surface, pos, concept_id) DO UPDATE SET
                    lemma = excluded.lemma,
                    sense_rank = excluded.sense_rank,
                    prior_prob = excluded.prior_prob,
                    morph_features_json = excluded.morph_features_json,
                    status = excluded.status
                RETURNING id
                """,
                (
                    norm_surf,
                    norm_lemma,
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
        norm_surf = normalize_vi_nfc(surface).strip().lower()
        no_acc = (
            strip_vi_accents(norm_surf).lower()
            if surface_no_accent is None
            else strip_vi_accents(surface_no_accent).strip().lower()
        )
        syllables = [tok for tok in norm_surf.split() if tok]
        syl_cnt = max(1, len(syllables)) if syllable_count is None else int(syllable_count)
        compound = (1 if syl_cnt > 1 else 0) if is_compound is None else int(bool(is_compound))
        norm_cls = normalize_vi_nfc(classifier) if classifier is not None else None
        feat_json = _json_dumps(_nfc_recursive(dict(features))) if features is not None else "{}"
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO main.lexicon_vi (
                    surface, surface_no_accent, pos, concept_id, classifier,
                    sense_rank, prior_prob, is_compound, syllable_count,
                    features_json, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(surface, pos, concept_id) DO UPDATE SET
                    surface_no_accent = excluded.surface_no_accent,
                    classifier = excluded.classifier,
                    sense_rank = excluded.sense_rank,
                    prior_prob = excluded.prior_prob,
                    is_compound = excluded.is_compound,
                    syllable_count = excluded.syllable_count,
                    features_json = excluded.features_json,
                    status = excluded.status
                RETURNING id
                """,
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
    ) -> list[dict[str, Any]]:
        """Look up English candidate senses across `main` and attached read-only packs."""
        self._ensure_open()
        norm = normalize_vi_nfc(surface).strip().lower()
        if not norm:
            return []
        clauses = ["(surface = ? OR lemma = ?)" if by_lemma else "surface = ?", "status != 'REJECTED'"]
        params: list[Any] = [norm, norm] if by_lemma else [norm]
        if pos is not None:
            clauses.append("pos = ?")
            params.append(pos)
        where = " AND ".join(clauses)
        return self._query_knowledge_dbs(
            "lexicon_en",
            where=where,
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
    ) -> list[dict[str, Any]]:
        """Look up Vietnamese candidate senses (NFC exact, optional unaccented fallback)."""
        self._ensure_open()
        norm = normalize_vi_nfc(surface).strip().lower()
        if not norm:
            return []

        lim = _normalize_limit(limit)
        if lim == 0:
            return []

        def _query(col: str, key: str, kind: str) -> list[dict[str, Any]]:
            clauses = [f"{col} = ?", "status != 'REJECTED'"]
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
    ) -> list[dict[str, Any]]:
        """Reverse lookup: return candidate surface entries realizing `concept_id` in `lang`."""
        self._ensure_open()
        lang_up = _validate_lang(lang)
        table = "lexicon_en" if lang_up == "EN" else "lexicon_vi"
        clauses = ["concept_id = ?", "status != 'REJECTED'"]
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
        lang_up = str(lang).upper()
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO main.morphology_irregular (lang, lemma, pos, form_tag, inflected)
                VALUES (?, ?, ?, ?, ?)
                ON CONFLICT(lang, lemma, pos, form_tag) DO UPDATE SET
                    inflected = excluded.inflected
                RETURNING id
                """,
                (
                    lang_up,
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
            lang=lang,
            lemma=lemma,
            pos=pos,
            form_tag=form_tag,
            include_packs=include_packs,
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
            lang=lang,
            inflected=inflected,
            pos=pos,
            include_packs=include_packs,
        )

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
        """Write a semantic fact with `TRANSIENT` superseding vs `DEFINITIONAL` conflict flagging.

        - `TRANSIENT` and `DEFINITIONAL` are isolated (never supersede or flag cross-kind).
        - Only `status IN ('SEED', 'VERIFIED')` participates in supersede/conflict logic;
          `CANDIDATE` and `REJECTED` rows never mutate active verified facts.
        - Re-inserting an identical active `CANDIDATE` as `SEED`/`VERIFIED` promotes it
          (`action='promoted'`).
        - Out-of-order `TRANSIENT` facts (`valid_from_tick < active.valid_from_tick`) are
          inserted as already-expired (`action='inserted_historical'`).
        - When `exclusive is None`, defaults to `False` for `MULTI_VALUED_REL_TYPES` and
          `True` otherwise. Exclusivity (`dst_id != existing.dst_id`) applies only when
          both rows have `polarity == 1`.
        - For `DEFINITIONAL` facts, attached read-only packs are also checked for conflicts
          (only writable `main` rows are flagged).
        """
        self._ensure_open()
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
        _validate_status(status)
        tick = int(valid_from_tick)
        embed_blob = self._coerce_embed(embed)
        meta_json = _json_dumps(dict(metadata)) if metadata is not None else "{}"
        is_exclusive = (
            (rel_type not in MULTI_VALUED_REL_TYPES) if exclusive is None else bool(exclusive)
        )

        def _is_competing(row_dst: str, row_pol: int) -> bool:
            if row_dst == dst_id and row_pol != pol:
                return True
            return is_exclusive and pol == 1 and row_pol == 1 and row_dst != dst_id

        def _insert_row(
            *,
            valid_to: int | None,
            conflict_flag: int,
            conflict_group: str | None,
        ) -> int:
            cur = self.conn.execute(
                """
                INSERT INTO main.semantic_facts (
                    src_id, rel_type, dst_id, fact_kind, polarity, confidence,
                    valid_from_tick, valid_to_tick, conflict_flag, conflict_group,
                    source, status, embed, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                RETURNING fact_id
                """,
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

        def _field_updates(row: sqlite3.Row) -> tuple[list[str], list[Any]]:
            updates: list[str] = []
            upd_params: list[Any] = []
            if embed_blob is not None and row["embed"] != embed_blob:
                updates.append("embed = ?")
                upd_params.append(embed_blob)
            if not math.isclose(float(row["confidence"]), conf, rel_tol=0.0, abs_tol=1e-12):
                updates.append("confidence = ?")
                upd_params.append(conf)
            if metadata is not None and row["metadata_json"] != meta_json:
                updates.append("metadata_json = ?")
                upd_params.append(meta_json)
            return updates, upd_params

        def _has_pack_definitional_conflict() -> bool:
            for db in self._iter_knowledge_dbs("semantic_facts", include_packs=True):
                if db == "main":
                    continue
                pack_rows = self.conn.execute(
                    f'SELECT dst_id, polarity FROM "{db}".semantic_facts '
                    "WHERE src_id = ? AND rel_type = ? AND fact_kind = 'DEFINITIONAL' "
                    "AND valid_to_tick IS NULL AND status IN ('SEED', 'VERIFIED')",
                    (src_id, rel_type),
                ).fetchall()
                for pr in pack_rows:
                    if _is_competing(str(pr["dst_id"]), int(pr["polarity"])):
                        return True
            return False

        mutated = False
        with self.conn:
            if status == "REJECTED":
                new_id = _insert_row(valid_to=None, conflict_flag=0, conflict_group=None)
                mutated = True
                result = FactWriteResult(fact_id=new_id, action="inserted")
            elif status == "CANDIDATE":
                existing_verified = self.conn.execute(
                    """
                    SELECT fact_id, conflict_group
                    FROM main.semantic_facts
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
                    existing_cand = self.conn.execute(
                        """
                        SELECT fact_id, confidence, conflict_group, embed, metadata_json
                        FROM main.semantic_facts
                        WHERE src_id = ? AND rel_type = ? AND dst_id = ? AND polarity = ?
                          AND fact_kind = ? AND valid_to_tick IS NULL
                          AND status = 'CANDIDATE'
                        ORDER BY fact_id ASC LIMIT 1
                        """,
                        (src_id, rel_type, dst_id, pol, fact_kind),
                    ).fetchone()
                    if existing_cand is not None:
                        cand_id = int(existing_cand["fact_id"])
                        updates, upd_params = _field_updates(existing_cand)
                        if updates:
                            upd_params.append(cand_id)
                            self.conn.execute(
                                f"UPDATE main.semantic_facts SET {', '.join(updates)} "
                                "WHERE fact_id = ?",
                                upd_params,
                            )
                            mutated = True
                        result = FactWriteResult(
                            fact_id=cand_id,
                            action="updated" if updates else "unchanged",
                            conflict_group=existing_cand["conflict_group"],
                        )
                    else:
                        new_id = _insert_row(valid_to=None, conflict_flag=0, conflict_group=None)
                        mutated = True
                        result = FactWriteResult(fact_id=new_id, action="inserted")
            else:
                # Incoming status is SEED or VERIFIED.
                active_rows = self.conn.execute(
                    """
                    SELECT fact_id, dst_id, fact_kind, polarity, confidence,
                           valid_from_tick, conflict_flag, conflict_group, embed, metadata_json
                    FROM main.semantic_facts
                    WHERE src_id = ? AND rel_type = ? AND fact_kind = ?
                      AND valid_to_tick IS NULL
                      AND status IN ('SEED', 'VERIFIED')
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
                    updates, upd_params = _field_updates(identical)
                    if updates:
                        upd_params.append(existing_id)
                        self.conn.execute(
                            f"UPDATE main.semantic_facts SET {', '.join(updates)} WHERE fact_id = ?",
                            upd_params,
                        )
                        mutated = True
                    result = FactWriteResult(
                        fact_id=existing_id,
                        action="updated" if updates else "unchanged",
                        conflict_group=identical["conflict_group"],
                    )
                else:
                    cand_row = self.conn.execute(
                        """
                        SELECT fact_id, confidence, embed, metadata_json
                        FROM main.semantic_facts
                        WHERE src_id = ? AND rel_type = ? AND dst_id = ? AND polarity = ?
                          AND fact_kind = ? AND valid_to_tick IS NULL
                          AND status = 'CANDIDATE'
                        ORDER BY fact_id ASC LIMIT 1
                        """,
                        (src_id, rel_type, dst_id, pol, fact_kind),
                    ).fetchone()
                    competing = [
                        r for r in active_rows if _is_competing(str(r["dst_id"]), int(r["polarity"]))
                    ]

                    if fact_kind == "TRANSIENT":
                        newer = [r for r in competing if int(r["valid_from_tick"]) > tick]
                        if newer:
                            expire_tick = min(int(r["valid_from_tick"]) for r in newer)
                            if cand_row is not None:
                                cand_id = int(cand_row["fact_id"])
                                updates, upd_params = _field_updates(cand_row)
                                updates.extend(
                                    [
                                        "status = ?",
                                        "valid_from_tick = ?",
                                        "valid_to_tick = ?",
                                        "source = ?",
                                    ]
                                )
                                upd_params.extend([status, tick, expire_tick, source, cand_id])
                                self.conn.execute(
                                    f"UPDATE main.semantic_facts SET {', '.join(updates)} "
                                    "WHERE fact_id = ?",
                                    upd_params,
                                )
                                mutated = True
                                result = FactWriteResult(fact_id=cand_id, action="promoted")
                            else:
                                new_id = _insert_row(
                                    valid_to=expire_tick, conflict_flag=0, conflict_group=None
                                )
                                mutated = True
                                result = FactWriteResult(
                                    fact_id=new_id, action="inserted_historical"
                                )
                        else:
                            superseded = [int(r["fact_id"]) for r in competing]
                            if superseded:
                                placeholders = ", ".join("?" for _ in superseded)
                                self.conn.execute(
                                    "UPDATE main.semantic_facts SET valid_to_tick = ? "
                                    f"WHERE fact_id IN ({placeholders})",
                                    [tick, *superseded],
                                )
                            if cand_row is not None:
                                cand_id = int(cand_row["fact_id"])
                                updates, upd_params = _field_updates(cand_row)
                                updates.extend(
                                    [
                                        "status = ?",
                                        "valid_from_tick = ?",
                                        "valid_to_tick = NULL",
                                        "conflict_flag = 0",
                                        "conflict_group = NULL",
                                        "source = ?",
                                    ]
                                )
                                upd_params.extend([status, tick, source, cand_id])
                                self.conn.execute(
                                    f"UPDATE main.semantic_facts SET {', '.join(updates)} "
                                    "WHERE fact_id = ?",
                                    upd_params,
                                )
                                mutated = True
                                result = FactWriteResult(
                                    fact_id=cand_id,
                                    action="promoted",
                                    superseded_ids=tuple(superseded),
                                )
                            else:
                                new_id = _insert_row(
                                    valid_to=None, conflict_flag=0, conflict_group=None
                                )
                                mutated = True
                                result = FactWriteResult(
                                    fact_id=new_id,
                                    action="superseded" if superseded else "inserted",
                                    superseded_ids=tuple(superseded),
                                )
                    else:
                        # DEFINITIONAL: check both main and attached RO packs; mutate main only.
                        main_conflicts = [int(r["fact_id"]) for r in competing]
                        has_pack_conflict = _has_pack_definitional_conflict()
                        has_conflict = bool(main_conflicts) or has_pack_conflict
                        group = (
                            (f"{src_id}|{rel_type}" if is_exclusive else f"{src_id}|{rel_type}|{dst_id}")
                            if has_conflict
                            else None
                        )
                        if main_conflicts:
                            placeholders = ", ".join("?" for _ in main_conflicts)
                            self.conn.execute(
                                "UPDATE main.semantic_facts "
                                "SET conflict_flag = 1, conflict_group = ? "
                                f"WHERE fact_id IN ({placeholders})",
                                [group, *main_conflicts],
                            )
                        if cand_row is not None:
                            cand_id = int(cand_row["fact_id"])
                            updates, upd_params = _field_updates(cand_row)
                            updates.extend(
                                [
                                    "status = ?",
                                    "valid_from_tick = ?",
                                    "conflict_flag = ?",
                                    "conflict_group = ?",
                                    "source = ?",
                                ]
                            )
                            upd_params.extend(
                                [status, tick, 1 if has_conflict else 0, group, source, cand_id]
                            )
                            self.conn.execute(
                                f"UPDATE main.semantic_facts SET {', '.join(updates)} "
                                "WHERE fact_id = ?",
                                upd_params,
                            )
                            mutated = True
                            result = FactWriteResult(
                                fact_id=cand_id,
                                action="promoted",
                                conflict_ids=tuple(main_conflicts),
                                conflict_group=group,
                            )
                        else:
                            new_id = _insert_row(
                                valid_to=None,
                                conflict_flag=1 if has_conflict else 0,
                                conflict_group=group,
                            )
                            mutated = True
                            result = FactWriteResult(
                                fact_id=new_id,
                                action="conflict" if has_conflict else "inserted",
                                conflict_ids=tuple(main_conflicts),
                                conflict_group=group,
                            )

        if mutated:
            self._bump_graph_version()
        return result

    def get_fact(self, fact_id: int, *, source_db: str = "main") -> dict[str, Any] | None:
        """Fetch a single semantic fact by `fact_id` from `main` or an attached pack."""
        self._ensure_open()
        schema = "main" if source_db in {"main", "base"} else source_db
        if schema != "main" and schema not in self._attached_packs:
            raise ValueError(f"Unknown source_db {source_db!r}")
        if schema != "main" and "semantic_facts" not in self._pack_tables[schema]:
            return None
        row = self.conn.execute(
            f'SELECT * FROM "{schema}".semantic_facts WHERE fact_id = ?',
            (int(fact_id),),
        ).fetchone()
        return _row_to_fact(row, schema) if row is not None else None

    def get_active_facts(
        self,
        *,
        src_id: str | None = None,
        rel_type: str | None = None,
        dst_id: str | None = None,
        fact_kind: str | None = None,
        active_only: bool = True,
        include_packs: bool = True,
        limit: int | None = None,
    ) -> list[dict[str, Any]]:
        """Query semantic facts (by default active `valid_to_tick IS NULL` only)."""
        self._ensure_open()
        clauses = ["status != 'REJECTED'"]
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
        return self._query_knowledge_dbs(
            "semantic_facts",
            where=" AND ".join(clauses),
            params=params,
            row_fn=_row_to_fact,
            dedup_key=lambda d: _fact_dedup_key(d, active_only=active_only),
            sort_key=lambda d, db_order: (-int(d["valid_from_tick"]), db_order, int(d["fact_id"])),
            include_packs=include_packs,
            limit=limit,
            order_sql="valid_from_tick DESC, fact_id ASC",
            cross_db_only_dedup=True,
        )

    def get_conflicting_facts(
        self,
        *,
        conflict_group: str | None = None,
        active_only: bool = True,
        include_packs: bool = True,
    ) -> list[dict[str, Any]]:
        """Return semantic facts flagged with `conflict_flag = 1`."""
        self._ensure_open()
        clauses = ["conflict_flag = 1", "status != 'REJECTED'"]
        params: list[Any] = []
        if active_only:
            clauses.append("valid_to_tick IS NULL")
        if conflict_group is not None:
            clauses.append("conflict_group = ?")
            params.append(conflict_group)
        return self._query_knowledge_dbs(
            "semantic_facts",
            where=" AND ".join(clauses),
            params=params,
            row_fn=_row_to_fact,
            dedup_key=lambda d: _fact_dedup_key(d, active_only=active_only),
            sort_key=lambda d, db_order: (
                str(d["conflict_group"] or ""),
                db_order,
                int(d["fact_id"]),
            ),
            include_packs=include_packs,
            order_sql="conflict_group ASC, fact_id ASC",
            cross_db_only_dedup=True,
        )

    # -- Tier 3: Episodic Memory (user_mem) ---------------------------------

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
        embed_blob = self._coerce_embed(embed)
        trace_json = _json_dumps(dict(trace)) if trace is not None else "{}"
        rew = float(reward) if reward is not None else None
        if rew is not None and not math.isfinite(rew):
            raise ValueError(f"reward must be finite, got {reward}")
        with self.conn:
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
                    str(lang).upper(),
                    normalize_vi_nfc(input_text),
                    normalize_vi_nfc(output_text),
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
            params.append(str(lang).upper())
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
        with self.conn:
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
                    normalize_vi_nfc(bad_text),
                    normalize_vi_nfc(fixed_text),
                    normalize_vi_nfc(note),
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

    def add_replay_item(
        self,
        payload: Mapping[str, Any],
        *,
        episode_id: int | None = None,
        bucket: str = "new",
        level: int = 0,
        surprise_score: float | None = None,
        teacher_logits: (
            npt.ArrayLike | tuple[bytes | bytearray | memoryview, str, str] | None
        ) = None,
        teacher_logits_dtype: str = "float16",
        priority: float | None = None,
        archived: bool | int = 0,
        created_tick: int = 0,
    ) -> int:
        """Insert a Wake/DER++ replay item into `user_mem.replay_buffer`.

        When `priority is None`:
        - If `surprise_score is None`: base priority defaults to `1.0` (stored `surprise_score=0.0`).
        - Otherwise: monotonic `(surprise_score + 1e-6) ** replay_priority_alpha`.
        In both cases `bucket == 'correction'` multiplies by `correction_priority_boost`.
        """
        self._ensure_open()
        if bucket not in VALID_REPLAY_BUCKETS:
            raise ValueError(
                f"Invalid bucket {bucket!r}; expected one of {sorted(VALID_REPLAY_BUCKETS)}"
            )
        if surprise_score is None:
            surp = 0.0
        else:
            surp = float(surprise_score)
            if not math.isfinite(surp) or surp < 0.0:
                raise ValueError(f"surprise_score must be finite and >= 0, got {surprise_score}")

        if priority is None:
            if surprise_score is None:
                base_prio = 1.0
            else:
                base_prio = (surp + 1e-6) ** float(self.memory_config.replay_priority_alpha)
            if bucket == "correction":
                base_prio *= float(self.memory_config.correction_priority_boost)
            resolved_prio = base_prio
        else:
            resolved_prio = float(priority)
            if not math.isfinite(resolved_prio) or resolved_prio < 0.0:
                raise ValueError(f"priority must be finite and >= 0, got {priority}")

        if teacher_logits is None:
            logits_blob: bytes | None = None
            logits_shape = ""
            logits_dtype = str(teacher_logits_dtype)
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
                teacher_logits, dtype=teacher_logits_dtype
            )

        payload_json = _json_dumps(_nfc_recursive(dict(payload)))
        with self.conn:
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
        pat_json = _json_dumps(_nfc_recursive(list(pattern)))
        tmpl_json = _json_dumps(_nfc_recursive(dict(frame_template)))
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO main.constructions (
                    construction_id, lang, intent, name, pattern_json,
                    frame_template_json, priority, status, mdl_gain, usage_count
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(construction_id) DO UPDATE SET
                    lang = excluded.lang,
                    intent = excluded.intent,
                    name = excluded.name,
                    pattern_json = excluded.pattern_json,
                    frame_template_json = excluded.frame_template_json,
                    priority = excluded.priority,
                    status = excluded.status,
                    mdl_gain = excluded.mdl_gain
                """,
                (
                    construction_id,
                    lang_up,
                    intent,
                    normalize_vi_nfc(name),
                    pat_json,
                    tmpl_json,
                    float(priority),
                    status,
                    float(mdl_gain),
                    int(usage_count),
                ),
            )

    def get_construction(
        self,
        construction_id: str,
        *,
        include_packs: bool = True,
    ) -> dict[str, Any] | None:
        """Fetch a construction by ID across `main` and attached read-only packs."""
        self._ensure_open()
        for db in self._iter_knowledge_dbs("constructions", include_packs):
            row = self.conn.execute(
                f'SELECT * FROM "{db}".constructions WHERE construction_id = ?',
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
        st_clause, st_params = _status_filter_clause(status)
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
        intents_json = _json_dumps([str(i) for i in allowed_intents])
        with self.conn:
            self.conn.execute(
                """
                INSERT INTO main.pragmatic_wrappers (
                    wrapper_id, lang, position, prefix_text, suffix_text,
                    nuance_tag, nuance_vec_ref, allowed_intents_json, priority, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(wrapper_id) DO UPDATE SET
                    lang = excluded.lang,
                    position = excluded.position,
                    prefix_text = excluded.prefix_text,
                    suffix_text = excluded.suffix_text,
                    nuance_tag = excluded.nuance_tag,
                    nuance_vec_ref = excluded.nuance_vec_ref,
                    allowed_intents_json = excluded.allowed_intents_json,
                    priority = excluded.priority,
                    status = excluded.status
                """,
                (
                    wrapper_id,
                    lang_up,
                    pos_up,
                    normalize_vi_nfc(prefix_text),
                    normalize_vi_nfc(suffix_text),
                    nuance_tag,
                    int(nuance_vec_ref),
                    intents_json,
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
        st_clause, st_params = _status_filter_clause(status)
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
        with self.conn:
            cur = self.conn.execute(
                """
                INSERT INTO main.collocations (
                    lang, head_id, dep_id, rel_type, surface_hint, score, status
                )
                VALUES (?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(lang, head_id, dep_id, rel_type) DO UPDATE SET
                    surface_hint = excluded.surface_hint,
                    score = excluded.score,
                    status = excluded.status
                RETURNING id
                """,
                (lang_up, head_id, dep_id, rel_type, normalize_vi_nfc(surface_hint), sc, status),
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
        st_clause, st_params = _status_filter_clause(status)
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
        pat_json = _json_dumps(_nfc_recursive(list(pattern)))
        tmpl_json = _json_dumps(_nfc_recursive(dict(frame_template))) if frame_template else "{}"
        samples_json = _json_dumps([normalize_vi_nfc(str(s)) for s in sample_sentences])
        with self.conn:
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
                    pat_json,
                    tmpl_json,
                    int(match_count),
                    int(conflicts),
                    gain,
                    rt_acc,
                    rt_samples,
                    samples_json,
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
        st_clause, st_params = _status_filter_clause(status)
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
        """Promote a candidate to `VERIFIED` and atomically insert it into `constructions`.

        When `force=False`, enforces `match_count >= formula_induction_min_count`,
        `mdl_gain > 0`, `conflicts == 0`, `roundtrip_acc >= formula_auto_verify_accuracy`,
        and `roundtrip_samples >= formula_auto_verify_samples` from `self.memory_config`.
        """
        self._ensure_open()
        with self.conn:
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
                    normalize_vi_nfc(cname),
                    row["pattern_json"],
                    row["frame_template_json"],
                    float(row["mdl_gain"]),
                ),
            )
            self.conn.execute(
                """
                UPDATE main.induction_candidates
                SET status = 'VERIFIED',
                    promoted_construction_id = ?,
                    updated_tick = ?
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
        with self.conn:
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
                """
                UPDATE main.induction_candidates
                SET status = 'REJECTED', updated_tick = ?
                WHERE candidate_id = ?
                """,
                (int(updated_tick), int(candidate_id)),
            )

    # -- Graph hop queries & Tier-1 Hybrid Vector + Sparse PPR Retrieval ----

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
    ) -> list[dict[str, Any]]:
        """Query 1-hop facts (and optionally ontology edges) incident to `entity_id`."""
        self._ensure_open()
        if direction not in VALID_DIRECTIONS:
            raise ValueError(
                f"Invalid direction {direction!r}; expected one of {sorted(VALID_DIRECTIONS)}"
            )
        lim = _normalize_limit(limit)
        if lim == 0:
            return []

        extra_clauses = ["status != 'REJECTED'"]
        extra_params: list[Any] = []
        if active_only:
            extra_clauses.append("valid_to_tick IS NULL")
        if rel_type is not None:
            extra_clauses.append("rel_type = ?")
            extra_params.append(rel_type)
        extra_sql = " AND ".join(extra_clauses)

        ranked: list[tuple[tuple[float, int, int, int], dict[str, Any]]] = []
        seen_facts_prev: set[tuple[Any, ...]] = set()
        for db_order, db in enumerate(self._iter_knowledge_dbs("semantic_facts", include_packs)):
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
            rows = self.conn.execute(sql, q_params).fetchall()
            db_keys: set[tuple[Any, ...]] = set()
            for r in rows:
                d = _row_to_fact(r, db)
                key = _fact_dedup_key(d, active_only=active_only)
                if key in seen_facts_prev:
                    continue
                db_keys.add(key)
                ranked.append(
                    (
                        (-float(d["confidence"]), -int(d["valid_from_tick"]), db_order, int(d["fact_id"])),
                        d,
                    )
                )
            seen_facts_prev.update(db_keys)

        if include_ontology:
            ont_extra_clauses = ["status != 'REJECTED'"]
            ont_extra_params: list[Any] = []
            if rel_type is not None:
                ont_extra_clauses.append("rel_type = ?")
                ont_extra_params.append(rel_type)
            ont_extra_sql = " AND ".join(ont_extra_clauses)
            seen_ont_prev: set[tuple[str, str, str]] = set()
            for db_order, db in enumerate(
                self._iter_knowledge_dbs("concept_relations", include_packs)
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
                rows = self.conn.execute(ont_sql, o_params).fetchall()
                db_ont_keys: set[tuple[str, str, str]] = set()
                for r in rows:
                    okey = (str(r["src_id"]), str(r["rel_type"]), str(r["dst_id"]))
                    if okey in seen_ont_prev:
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

    def _cache_stamp(self, *, include_packs: bool) -> tuple[int, ...]:
        """Compute freshness stamp catching direct `self.conn` and external WAL mutations."""
        parts = [self._graph_version, int(self.conn.total_changes)]
        dbs = ["main"]
        if include_packs:
            dbs.extend(self._attached_packs.keys())
        for db in dbs:
            row = self.conn.execute(f'PRAGMA "{db}".data_version').fetchone()
            parts.append(int(row[0]) if row is not None else 0)
        return tuple(parts)

    def _get_graph_cache(
        self,
        *,
        active_only: bool,
        include_packs: bool,
        include_ontology: bool,
    ) -> _GraphCache:
        key = (active_only, include_packs, include_ontology)
        stamp = self._cache_stamp(include_packs=include_packs)
        cached = self._graph_cache.get(key)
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

        expected_nbytes = self.concept_vec_dim * _dtype_itemsize(self.embed_storage_dtype)
        where_sql = (
            "WHERE status != 'REJECTED' AND valid_to_tick IS NULL"
            if active_only
            else "WHERE status != 'REJECTED'"
        )
        select_sql = (
            "SELECT fact_id, src_id, rel_type, dst_id, fact_kind, polarity, "
            "confidence, valid_from_tick, valid_to_tick, conflict_flag, embed "
            'FROM "{db}".semantic_facts ' + where_sql
        )

        # Temporarily bypass sqlite3.Row dict wrapping via plain tuple cursor for fast bulk scan.
        cur = self.conn.cursor()
        cur.row_factory = None
        seen_facts_prev: set[tuple[Any, ...]] = set()
        fact_dbs = self._iter_knowledge_dbs("semantic_facts", include_packs)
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
                src_idx_list.append(_node_idx(sid))
                dst_idx_list.append(_node_idx(did))
                if blob is not None:
                    b = bytes(blob) if not isinstance(blob, bytes) else blob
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
                "SELECT id, src_id, rel_type, dst_id, weight "
                'FROM "{db}".concept_relations WHERE status != \'REJECTED\''
            )
            seen_ont_prev: set[tuple[str, str, str]] = set()
            ont_dbs = self._iter_knowledge_dbs("concept_relations", include_packs)
            dedup_ont = len(ont_dbs) > 1
            for db_order, db in enumerate(ont_dbs):
                db_ont_keys: set[tuple[str, str, str]] = set()
                for rid, sid, rtype, did, weight in cur.execute(ont_sql.format(db=db)):
                    if dedup_ont:
                        okey = (sid, rtype, did)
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
                    src_idx_list.append(_node_idx(sid))
                    dst_idx_list.append(_node_idx(did))
                if dedup_ont:
                    seen_ont_prev.update(db_ont_keys)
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
            edge_src = np.concatenate((src_idx, dst_idx[non_self]))
            edge_dst = np.concatenate((dst_idx, src_idx[non_self]))
            edge_w = np.concatenate((pos_w, pos_w[non_self]))
            out_deg = np.bincount(edge_src, weights=edge_w, minlength=n_nodes)
            nonzero = out_deg > 0.0
            dangling_idx = np.flatnonzero(~nonzero).astype(np.int32)
            safe_deg = np.where(nonzero, out_deg, 1.0)
            trans_w = edge_w / safe_deg[edge_src]
        else:
            edge_src = np.empty((0,), dtype=np.int32)
            edge_dst = np.empty((0,), dtype=np.int32)
            trans_w = np.empty((0,), dtype=np.float64)
            dangling_idx = np.empty((0,), dtype=np.int32)

        if embed_blobs:
            n_emb = len(embed_blobs)
            joined = b"".join(embed_blobs)
            flat = _decode_bytes_to_float32(
                joined,
                n_emb * self.concept_vec_dim,
                self.embed_storage_dtype,
                label="semantic_facts.embed",
            )
            mat = flat.reshape(n_emb, self.concept_vec_dim)
            norms = np.linalg.norm(mat, axis=1, keepdims=True)
            np.divide(mat, norms, out=mat, where=norms > 0.0)
            embed_normed = np.ascontiguousarray(mat, dtype=np.float32)
            has_embed_idx = np.asarray(embed_indices, dtype=np.int32)
        else:
            embed_normed = np.empty((0, self.concept_vec_dim), dtype=np.float32)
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
            src_idx=src_idx,
            dst_idx=dst_idx,
            edge_src=edge_src,
            edge_dst=edge_dst,
            trans_w=trans_w,
            dangling_idx=dangling_idx,
            has_embed_idx=has_embed_idx,
            embed_normed=embed_normed,
            stamp=stamp,
        )
        self._graph_cache[key] = cache
        return cache

    def hybrid_retrieve(
        self,
        seed_entities: Sequence[str] = (),
        query_embed: npt.ArrayLike | bytes | bytearray | memoryview | None = None,
        *,
        top_k: int | None = None,
        active_only: bool = True,
        include_packs: bool = True,
        include_ontology: bool = False,
    ) -> list[RetrievedFact]:
        """Tier-1 HippoRAG-style hybrid retrieval: `w_vec * cos(q, e_f) + w_ppr * ppr_norm(f)`.

        All weights, damping, iteration counts, and default `top_k` come from `self.retrieval_config`.
        """
        self._ensure_open()
        ret = self.retrieval_config
        k = int(ret.initial_topk if top_k is None else top_k)
        if k <= 0:
            return []

        q_vec: np.ndarray | None = None
        if query_embed is not None:
            # Always validate query_embed shape/finiteness even when graph is empty.
            q_vec = self._coerce_query_embed(query_embed)

        cache = self._get_graph_cache(
            active_only=active_only,
            include_packs=include_packs,
            include_ontology=include_ontology,
        )
        n_facts = cache.n_facts
        if n_facts == 0:
            return []

        w_vec = float(ret.vector_weight) if ret.use_vector_search else 0.0
        w_ppr = float(ret.ppr_weight) if ret.use_ppr else 0.0

        vec_scores = np.zeros(n_facts, dtype=np.float32)
        if ret.use_vector_search and q_vec is not None and cache.has_embed_idx.size > 0:
            q_norm = float(np.linalg.norm(q_vec))
            if q_norm > 0.0:
                q_unit = (q_vec / q_norm).astype(np.float32, copy=False)
                vec_scores[cache.has_embed_idx] = cache.embed_normed @ q_unit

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

            if valid_seed_indices:
                damping = float(ret.ppr_damping)
                iters = int(ret.ppr_iters)
                n_nodes = cache.n_nodes
                s = np.zeros(n_nodes, dtype=np.float64)
                s[valid_seed_indices] = 1.0 / len(valid_seed_indices)
                p = s.copy()
                teleport = (1.0 - damping) * s
                edge_src = cache.edge_src
                edge_dst = cache.edge_dst
                trans_w = cache.trans_w
                has_dangling = cache.dangling_idx.size > 0
                dangling_idx = cache.dangling_idx
                for _ in range(iters):
                    propagated = np.bincount(
                        edge_dst,
                        weights=p[edge_src] * trans_w,
                        minlength=n_nodes,
                    )
                    if has_dangling:
                        dangling_mass = float(p[dangling_idx].sum())
                        p = teleport + damping * (propagated + dangling_mass * s)
                    else:
                        p = teleport + damping * propagated

                raw_ppr = 0.5 * (p[cache.src_idx] + p[cache.dst_idx]) * cache.conf_weight_arr
                max_ppr = float(raw_ppr.max())
                if max_ppr > 0.0:
                    ppr_norm = (raw_ppr / max_ppr).astype(np.float32)

        scores = w_vec * vec_scores.astype(np.float64) + w_ppr * ppr_norm.astype(np.float64)
        k_eff = min(k, n_facts)
        if n_facts > 20_000 and k_eff < n_facts:
            cand = np.argpartition(-scores, k_eff - 1)[:k_eff]
            order = cand[
                np.lexsort(
                    (
                        cache.fact_ids_arr[cand],
                        cache.db_order_arr[cand],
                        -vec_scores[cand],
                        -ppr_norm[cand],
                        -scores[cand],
                    )
                )
            ]
        else:
            order = np.lexsort(
                (cache.fact_ids_arr, cache.db_order_arr, -vec_scores, -ppr_norm, -scores)
            )[:k_eff]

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
            )
            for i in order.tolist()
        ]

    def should_use_ann(self, fact_count: int | None = None) -> bool:
        """Return `True` when `fact_count` exceeds `retrieval.ann_switch_threshold`."""
        if fact_count is None:
            self._ensure_open()
            total = 0
            for db in self._iter_knowledge_dbs("semantic_facts", include_packs=True):
                row = self.conn.execute(
                    f'SELECT COUNT(*) FROM "{db}".semantic_facts '
                    "WHERE valid_to_tick IS NULL AND status != 'REJECTED'"
                ).fetchone()
                total += int(row[0])
            count = total
        else:
            count = int(fact_count)
        return count > int(self.retrieval_config.ann_switch_threshold)

    # -- Crash-safe WAL snapshot --------------------------------------------

    def safe_snapshot(
        self,
        dest_path: str | pathlib.Path,
        *,
        which: str = "base",
        vacuum: bool = False,
        strict_checkpoint: bool = False,
    ) -> pathlib.Path:
        """Create a standalone, WAL-checkpointed snapshot via `sqlite3.Connection.backup()`.

        Uses `self.conn.backup(dst_conn, name=...)` for both `'base'` (`main`) and `'user'`
        (`user_mem`), checkpoints before switching to `journal_mode=DELETE` so zero
        `-wal`/`-shm` sidecars linger, rejects destination paths aliasing live/attached DBs,
        and installs the file atomically via `os.replace()`.
        """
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
        dest.parent.mkdir(parents=True, exist_ok=True)
        tmp = dest.with_name(f"{dest.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:8]}")

        if self.conn.in_transaction:
            self.conn.commit()

        schema_name = "main" if which == "base" else "user_mem"
        dst_conn: sqlite3.Connection | None = None
        try:
            ckpt_row = self.conn.execute(
                f'PRAGMA "{schema_name}".wal_checkpoint(TRUNCATE)'
            ).fetchone()
            if ckpt_row is not None:
                busy, log_frames, ckpt_frames = (
                    int(ckpt_row[0]),
                    int(ckpt_row[1]),
                    int(ckpt_row[2]),
                )
                if strict_checkpoint and busy != 0:
                    raise RuntimeError(
                        f"WAL checkpoint on {schema_name!r} was blocked "
                        f"(busy={busy}, log={log_frames}, checkpointed={ckpt_frames})"
                    )

            dst_conn = sqlite3.connect(str(tmp))
            self.conn.backup(dst_conn, name=schema_name)

            # Checkpoint BEFORE switching to DELETE journal mode, then verify DELETE mode.
            dst_ckpt = dst_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            if strict_checkpoint and dst_ckpt is not None and int(dst_ckpt[0]) != 0:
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

            for sidecar in (f"{tmp}-wal", f"{tmp}-shm"):
                pathlib.Path(sidecar).unlink(missing_ok=True)

            os.replace(tmp, dest)
            for sidecar in (f"{dest}-wal", f"{dest}-shm"):
                pathlib.Path(sidecar).unlink(missing_ok=True)
        except Exception:
            if dst_conn is not None:
                dst_conn.close()
            for leftover in (tmp, pathlib.Path(f"{tmp}-wal"), pathlib.Path(f"{tmp}-shm")):
                leftover.unlink(missing_ok=True)
            raise
        return dest

    # -- Idempotent seed loader ---------------------------------------------

    def load_seed_dir(self, seed_dir: str | pathlib.Path | None = None) -> dict[str, int]:
        """Idempotently load all 8 seed JSON arrays from `data/seed/` into `base_knowledge.db`."""
        self._ensure_open()
        root = pathlib.Path(
            seed_dir if seed_dir is not None else self.paths_config.storage["seed_dir"]
        ).expanduser().resolve()

        def _read_array(filename: str) -> list[dict[str, Any]]:
            fp = root / filename
            if not fp.is_file():
                raise FileNotFoundError(f"Required seed file not found: {fp}")
            data = json.loads(fp.read_text(encoding="utf-8"))
            if not isinstance(data, list):
                raise ValueError(f"Seed file {fp} must contain a top-level JSON array")
            return data

        concepts = _read_array("concepts.json")
        lex_en = _read_array("lexicon_en.json")
        lex_vi = _read_array("lexicon_vi.json")
        morph_en = _read_array("morphology_en.json")
        cx_en = _read_array("constructions_en.json")
        cx_vi = _read_array("constructions_vi.json")
        wrappers = _read_array("pragmatic_wrappers.json")
        collocs = _read_array("collocations.json")

        seen_relations: set[tuple[str, str, str]] = set()

        with self.conn:
            for item in concepts:
                cid = str(item["concept_id"])
                onto_type = str(item["onto_type"])
                parent_id = str(item["parent_id"]) if item.get("parent_id") is not None else None
                gloss_en = str(item.get("gloss_en", ""))
                gloss_vi = normalize_vi_nfc(str(item.get("gloss_vi", "")))
                raw_cls = item.get("vi_classifier")
                vi_cls = normalize_vi_nfc(str(raw_cls)) if raw_cls is not None else None
                raw_props = item.get("default_props", ())
                if isinstance(raw_props, str):
                    raw_props = json.loads(raw_props)
                props = [str(p) for p in raw_props]
                status = _validate_status(str(item.get("status", "SEED")))
                created_tick = int(item.get("created_tick", 0))
                embed_blob = self._coerce_embed(item.get("embed"))

                self.conn.execute(
                    """
                    INSERT INTO main.concepts (
                        concept_id, onto_type, parent_id, gloss_en, gloss_vi,
                        vi_classifier, default_props_json, embed, status, created_tick
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(concept_id) DO UPDATE SET
                        onto_type = excluded.onto_type,
                        parent_id = excluded.parent_id,
                        gloss_en = excluded.gloss_en,
                        gloss_vi = excluded.gloss_vi,
                        vi_classifier = excluded.vi_classifier,
                        default_props_json = excluded.default_props_json,
                        embed = COALESCE(excluded.embed, main.concepts.embed),
                        status = excluded.status
                    """,
                    (
                        cid,
                        onto_type,
                        parent_id,
                        gloss_en,
                        gloss_vi,
                        vi_cls,
                        _json_dumps(props),
                        embed_blob,
                        status,
                        created_tick,
                    ),
                )

                if parent_id is not None:
                    rel_key = (cid, "IS_A", parent_id)
                    seen_relations.add(rel_key)
                    self.conn.execute(
                        """
                        INSERT INTO main.concept_relations (src_id, rel_type, dst_id, weight, status)
                        VALUES (?, 'IS_A', ?, 1.0, 'SEED')
                        ON CONFLICT(src_id, rel_type, dst_id) DO UPDATE SET
                            weight = excluded.weight,
                            status = excluded.status
                        """,
                        (cid, parent_id),
                    )
                for prop_id in props:
                    rel_key = (cid, "HAS_PROP", prop_id)
                    seen_relations.add(rel_key)
                    self.conn.execute(
                        """
                        INSERT INTO main.concept_relations (src_id, rel_type, dst_id, weight, status)
                        VALUES (?, 'HAS_PROP', ?, 1.0, 'SEED')
                        ON CONFLICT(src_id, rel_type, dst_id) DO UPDATE SET
                            weight = excluded.weight,
                            status = excluded.status
                        """,
                        (cid, prop_id),
                    )

            for item in lex_en:
                status = _validate_status(str(item.get("status", "SEED")))
                mf = item.get("morph_features", {})
                if isinstance(mf, str):
                    mf = json.loads(mf)
                self.conn.execute(
                    """
                    INSERT INTO main.lexicon_en (
                        surface, lemma, pos, concept_id, sense_rank, prior_prob,
                        morph_features_json, status
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(surface, pos, concept_id) DO UPDATE SET
                        lemma = excluded.lemma,
                        sense_rank = excluded.sense_rank,
                        prior_prob = excluded.prior_prob,
                        morph_features_json = excluded.morph_features_json,
                        status = excluded.status
                    """,
                    (
                        normalize_vi_nfc(str(item["surface"])).strip().lower(),
                        normalize_vi_nfc(str(item["lemma"])).strip().lower(),
                        str(item["pos"]),
                        str(item["concept_id"]),
                        int(item.get("sense_rank", 1)),
                        float(item.get("prior_prob", 1.0)),
                        _json_dumps(dict(mf)),
                        status,
                    ),
                )

            for item in lex_vi:
                status = _validate_status(str(item.get("status", "SEED")))
                surf = normalize_vi_nfc(str(item["surface"])).strip().lower()
                raw_no_acc = item.get("surface_no_accent")
                no_acc = (
                    strip_vi_accents(surf).lower()
                    if raw_no_acc is None
                    else strip_vi_accents(str(raw_no_acc)).strip().lower()
                )
                syllables = [tok for tok in surf.split() if tok]
                syl_cnt = (
                    max(1, len(syllables))
                    if item.get("syllable_count") is None
                    else int(item["syllable_count"])
                )
                is_comp = (
                    (1 if syl_cnt > 1 else 0)
                    if item.get("is_compound") is None
                    else int(bool(item["is_compound"]))
                )
                raw_cls = item.get("classifier")
                vi_cls = normalize_vi_nfc(str(raw_cls)) if raw_cls is not None else None
                feats = item.get("features", {})
                if isinstance(feats, str):
                    feats = json.loads(feats)
                self.conn.execute(
                    """
                    INSERT INTO main.lexicon_vi (
                        surface, surface_no_accent, pos, concept_id, classifier,
                        sense_rank, prior_prob, is_compound, syllable_count,
                        features_json, status
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(surface, pos, concept_id) DO UPDATE SET
                        surface_no_accent = excluded.surface_no_accent,
                        classifier = excluded.classifier,
                        sense_rank = excluded.sense_rank,
                        prior_prob = excluded.prior_prob,
                        is_compound = excluded.is_compound,
                        syllable_count = excluded.syllable_count,
                        features_json = excluded.features_json,
                        status = excluded.status
                    """,
                    (
                        surf,
                        no_acc,
                        str(item["pos"]),
                        str(item["concept_id"]),
                        vi_cls,
                        int(item.get("sense_rank", 1)),
                        float(item.get("prior_prob", 1.0)),
                        is_comp,
                        syl_cnt,
                        _json_dumps(_nfc_recursive(dict(feats))),
                        status,
                    ),
                )

            for item in morph_en:
                self.conn.execute(
                    """
                    INSERT INTO main.morphology_irregular (lang, lemma, pos, form_tag, inflected)
                    VALUES (?, ?, ?, ?, ?)
                    ON CONFLICT(lang, lemma, pos, form_tag) DO UPDATE SET
                        inflected = excluded.inflected
                    """,
                    (
                        str(item.get("lang", "EN")).upper(),
                        str(item["lemma"]).strip().lower(),
                        str(item["pos"]),
                        str(item["form_tag"]),
                        str(item["inflected"]).strip().lower(),
                    ),
                )

            for item in (*cx_en, *cx_vi):
                lang_up = _validate_lang(str(item["lang"]))
                status = _validate_status(str(item.get("status", "SEED")))
                pat = item["pattern"] if "pattern" in item else json.loads(item["pattern_json"])
                tmpl = (
                    item["frame_template"]
                    if "frame_template" in item
                    else json.loads(item["frame_template_json"])
                )
                self.conn.execute(
                    """
                    INSERT INTO main.constructions (
                        construction_id, lang, intent, name, pattern_json,
                        frame_template_json, priority, status, mdl_gain, usage_count
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(construction_id) DO UPDATE SET
                        lang = excluded.lang,
                        intent = excluded.intent,
                        name = excluded.name,
                        pattern_json = excluded.pattern_json,
                        frame_template_json = excluded.frame_template_json,
                        priority = excluded.priority,
                        status = excluded.status,
                        mdl_gain = excluded.mdl_gain
                    """,
                    (
                        str(item["construction_id"]),
                        lang_up,
                        str(item["intent"]),
                        normalize_vi_nfc(str(item["name"])),
                        _json_dumps(_nfc_recursive(list(pat))),
                        _json_dumps(_nfc_recursive(dict(tmpl))),
                        float(item.get("priority", 1.0)),
                        status,
                        float(item.get("mdl_gain", 0.0)),
                        int(item.get("usage_count", 0)),
                    ),
                )

            for item in wrappers:
                lang_up = _validate_lang(str(item["lang"]))
                pos_up = str(item["position"]).upper()
                if pos_up not in VALID_WRAPPER_POSITIONS:
                    raise ValueError(f"Invalid wrapper position {pos_up!r}")
                status = _validate_status(str(item.get("status", "SEED")))
                intents = (
                    item.get("allowed_intents", ())
                    if "allowed_intents" in item
                    else json.loads(item.get("allowed_intents_json", "[]"))
                )
                self.conn.execute(
                    """
                    INSERT INTO main.pragmatic_wrappers (
                        wrapper_id, lang, position, prefix_text, suffix_text,
                        nuance_tag, nuance_vec_ref, allowed_intents_json, priority, status
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(wrapper_id) DO UPDATE SET
                        lang = excluded.lang,
                        position = excluded.position,
                        prefix_text = excluded.prefix_text,
                        suffix_text = excluded.suffix_text,
                        nuance_tag = excluded.nuance_tag,
                        nuance_vec_ref = excluded.nuance_vec_ref,
                        allowed_intents_json = excluded.allowed_intents_json,
                        priority = excluded.priority,
                        status = excluded.status
                    """,
                    (
                        str(item["wrapper_id"]),
                        lang_up,
                        pos_up,
                        normalize_vi_nfc(str(item.get("prefix_text", ""))),
                        normalize_vi_nfc(str(item.get("suffix_text", ""))),
                        str(item["nuance_tag"]),
                        int(item.get("nuance_vec_ref", 0)),
                        _json_dumps([str(i) for i in intents]),
                        float(item.get("priority", 1.0)),
                        status,
                    ),
                )

            for item in collocs:
                lang_up = _validate_lang(str(item["lang"]))
                status = _validate_status(str(item.get("status", "SEED")))
                self.conn.execute(
                    """
                    INSERT INTO main.collocations (
                        lang, head_id, dep_id, rel_type, surface_hint, score, status
                    )
                    VALUES (?, ?, ?, ?, ?, ?, ?)
                    ON CONFLICT(lang, head_id, dep_id, rel_type) DO UPDATE SET
                        surface_hint = excluded.surface_hint,
                        score = excluded.score,
                        status = excluded.status
                    """,
                    (
                        lang_up,
                        str(item["head_id"]),
                        str(item["dep_id"]),
                        str(item.get("rel_type", "COLLOC")),
                        normalize_vi_nfc(str(item.get("surface_hint", ""))),
                        float(item.get("score", 1.0)),
                        status,
                    ),
                )

        self._bump_graph_version()
        return {
            "concepts": len(concepts),
            "concept_relations": len(seen_relations),
            "lexicon_en": len(lex_en),
            "lexicon_vi": len(lex_vi),
            "morphology_irregular": len(morph_en),
            "constructions_en": len(cx_en),
            "constructions_vi": len(cx_vi),
            "constructions": len(cx_en) + len(cx_vi),
            "pragmatic_wrappers": len(wrappers),
            "collocations": len(collocs),
        }
