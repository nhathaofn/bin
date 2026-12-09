"""Low-level security, tensor/EMA, safetensors, SQLite, and rollback helpers for ``.binpkg``."""

from __future__ import annotations

import contextlib
import dataclasses
import hashlib
import importlib.util
import json
import math
import ntpath
import os
import pathlib
import pickle
import re
import shutil
import sqlite3
import stat
import struct
import sys
import zipfile
from collections.abc import Callable, Mapping, Sequence
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    import torch

ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src import config as _cfg  # noqa: E402
from src.experiment import _unique_tmp_path  # noqa: E402
from src.memory.store import SCHEMA_VERSION, MemoryStore  # noqa: E402
from src.utils import is_strict_int  # noqa: E402

BUNDLE_FORMAT_VERSION = 1
MANIFEST_FILENAME = "manifest.json"
BASE_DB_FILENAME = "base_knowledge.db"
USER_DB_FILENAME = "user_memory.db"
VECTORS_FILENAME = "vectors.usearch"
PACKS_DIRNAME = "packs"
VALID_WEIGHT_FORMATS = frozenset({"pt", "safetensors", "auto"})
VALID_WEIGHT_DTYPES = frozenset({"keep", "bfloat16", "float16", "float32"})
SIDECAR_SUFFIXES = ("-wal", "-shm", "-journal")
MAX_MANIFEST_BYTES = 16 * 1024 * 1024
DEFAULT_MAX_BUNDLE_BYTES = 2 * 1024 * 1024 * 1024
CHUNK_BYTES = 1024 * 1024
SQLITE_MAGIC = b"SQLite format 3\x00"

TIED_EMA_PREFIXES: tuple[tuple[str, str], ...] = (
    ("prelude.closed_embed.", "closed_embed."),
    ("prelude.byte_encoder.", "byte_encoder."),
    ("concept_encoder.slot_embed.", "closed_embed.slot_embed."),
    ("concept_encoder.modifier_proj.", "closed_embed.modifier_proj."),
    ("fact_encoder.edge_type_embed.", "closed_embed.edge_type_embed."),
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_WIN_DRIVE_RE = re.compile(r"^[A-Za-z]:")
_WIN_RESERVED_RE = re.compile(
    r"^(CON|PRN|AUX|NUL|CONIN\$|CONOUT\$|COM[0-9¹²³]|LPT[0-9¹²³])(\.|$)",
    re.IGNORECASE,
)
_FORBIDDEN_WIN_CHARS = frozenset('<>:"/\\|?*')
_DOS_DIR_ATTR = 0x10
_WIN_REPARSE_ATTR = 0x400
_LOCAL_HEADER_STRUCT = struct.Struct("<4sHHHHHIIIHH")
_REG_ATTR = (stat.S_IFREG | 0o644) << 16
_REQ_MANIFEST = frozenset({
    "bundle_format_version", "model_name", "version", "schema_version", "git_rev",
    "created_at_utc", "preset", "variant", "weights_file", "weights_format",
    "weights_source", "config_resolved", "include_user_memory", "packs", "sha256", "sizes",
})


def _req(cond: bool, msg: str) -> None:
    if not cond:
        raise ValueError(msg)


def _req_bool(val: Any, name: str) -> bool:
    if not isinstance(val, bool):
        raise ValueError(f"{name} must be bool, got {type(val).__name__} ({val!r})")
    return val


def _torch() -> Any:
    import torch

    return torch


def is_safetensors_available() -> bool:
    """Return ``True`` when the optional ``safetensors`` package is importable."""
    if "safetensors" in sys.modules:
        return sys.modules["safetensors"] is not None
    try:
        return importlib.util.find_spec("safetensors") is not None
    except ValueError:
        return False


def _is_sidecar(name: str) -> bool:
    return name.lower().endswith(SIDECAR_SUFFIXES)


def _cleanup(path: pathlib.Path) -> None:
    with contextlib.suppress(OSError):
        if path.is_dir() and not path.is_symlink():
            shutil.rmtree(path, ignore_errors=True)
        elif path.exists() or path.is_symlink():
            path.unlink()


def _copy_file_fsync(src: pathlib.Path, dst: pathlib.Path) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with src.open("rb") as rf, dst.open("wb") as wf:
        shutil.copyfileobj(rf, wf, length=CHUNK_BYTES)
        wf.flush()
        os.fsync(wf.fileno())


def _write_bytes_fsync(dst: pathlib.Path, data: bytes) -> None:
    dst.parent.mkdir(parents=True, exist_ok=True)
    with dst.open("wb") as wf:
        wf.write(data)
        wf.flush()
        os.fsync(wf.fileno())


def _sha256_file(path: pathlib.Path) -> tuple[str, int]:
    h, total = hashlib.sha256(), 0
    with path.open("rb") as fh:
        while chunk := fh.read(CHUNK_BYTES):
            h.update(chunk)
            total += len(chunk)
    return h.hexdigest().lower(), total


def _norm_key(path: pathlib.Path) -> str:
    return os.path.normcase(str(path.resolve()))


def _is_windows_reserved_name(name: str) -> bool:
    """Return ``True`` if *name* uses a Windows reserved device name (Python 3.12+ safe)."""
    is_res = getattr(ntpath, "isreserved", None)
    if callable(is_res):
        return bool(is_res(name))
    if not name:
        return False
    if pathlib.PureWindowsPath(name).is_reserved():
        return True
    tail = ntpath.splitdrive(name)[1]
    for part in re.split(r"[/\\]", tail):
        cleaned = part.split(":", 1)[0].rstrip(" .")
        if not cleaned:
            continue
        stem = cleaned.split(".", 1)[0].rstrip(" .")
        if _WIN_RESERVED_RE.match(cleaned) or (stem and _WIN_RESERVED_RE.match(stem)):
            return True
    return False


def _safe_name(name: str, label: str) -> str:
    """Validate a single filename/path component against POSIX & Windows hazards."""
    _req(isinstance(name, str) and bool(name), f"Unsafe empty {label}: {name!r}")
    _req(
        not any(ord(c) < 0x20 or ord(c) == 0x7F for c in name),
        f"Control character forbidden in {label}: {name!r}",
    )
    _req(
        not any(c in _FORBIDDEN_WIN_CHARS for c in name),
        f"Forbidden path/Windows character in {label}: {name!r}",
    )
    _req(name not in {".", ".."} and not name.endswith((" ", ".")), f"Unsafe {label}: {name!r}")
    _req(
        not _is_windows_reserved_name(name),
        f"Windows reserved device name forbidden in {label}: {name!r}",
    )
    return name


def _loads_strict_json(raw: bytes, label: str) -> Any:
    """Decode UTF-8 JSON rejecting ``NaN``/``Infinity`` and duplicate object keys."""

    def _reject_const(tok: str) -> Any:
        raise ValueError(f"Non-standard JSON constant {tok!r} forbidden in {label}")

    def _no_dup_pairs(pairs: list[tuple[str, Any]]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for k, v in pairs:
            if k in out:
                raise ValueError(f"Duplicate JSON key {k!r} forbidden in {label}")
            out[k] = v
        return out

    try:
        return json.loads(
            raw.decode("utf-8"),
            parse_constant=_reject_const,
            object_pairs_hook=_no_dup_pairs,
        )
    except (UnicodeDecodeError, json.JSONDecodeError) as exc:
        raise ValueError(f"Invalid UTF-8/JSON in {label}: {exc}") from exc


def _resolve_format(fmt: str, *, st_avail_fn: Callable[[], bool] = is_safetensors_available) -> str:
    norm = str(fmt).strip().lower()
    _req(norm in VALID_WEIGHT_FORMATS, f"Unsupported weight format {fmt!r}; expected one of {sorted(VALID_WEIGHT_FORMATS)}")
    if norm == "safetensors" and not st_avail_fn():
        raise RuntimeError(
            "Requested --format safetensors, but the 'safetensors' package is not installed. "
            "Install safetensors or use --format pt."
        )
    return ("safetensors" if st_avail_fn() else "pt") if norm == "auto" else norm


def _resolve_dtype(name: str) -> torch.dtype | None:
    norm = str(name).strip().lower()
    _req(norm in VALID_WEIGHT_DTYPES, f"Unsupported weights_dtype {name!r}; expected one of {sorted(VALID_WEIGHT_DTYPES)}")
    return None if norm == "keep" else getattr(_torch(), norm)


# ---------------------------------------------------------------------------
# Canonical tensor / EMA / safetensors helpers (shared with scripts/_common.py)
# ---------------------------------------------------------------------------


def is_tensor_dict(obj: Any) -> bool:
    """Return ``True`` iff *obj* is a non-empty ``Mapping[str, torch.Tensor]`` (rejects ``{}``)."""
    if not isinstance(obj, Mapping) or not obj:
        return False
    t_cls = _torch().Tensor
    return all(isinstance(k, str) and isinstance(v, t_cls) for k, v in obj.items())


def tensor_storage_sig(tensor: torch.Tensor) -> tuple[Any, ...] | None:
    """Return alias-identity tuple incl. ``device`` & ``dtype``, or ``None`` for 0-byte/null tensors."""
    storage = tensor.untyped_storage()
    ptr = int(storage.data_ptr())
    if tensor.numel() == 0 or int(storage.nbytes()) == 0 or ptr == 0:
        return None
    return (
        str(tensor.device),
        ptr,
        int(tensor.storage_offset()),
        tuple(int(s) for s in tensor.shape),
        tuple(int(s) for s in tensor.stride()),
        tensor.dtype,
    )


def propagate_tied_ema(
    model_sd: Mapping[str, torch.Tensor] | None,
    ema_sd: Mapping[str, torch.Tensor] | None,
    *,
    clone_tensors: bool = False,
    target_device: str | torch.device | None = None,
    target_dtype: torch.dtype | None = None,
    tied_prefixes: Sequence[tuple[str, str]] = TIED_EMA_PREFIXES,
) -> dict[str, torch.Tensor]:
    """Overlay *ema_sd* onto *model_sd*, propagating EMA across aliased and value-equal tied keys.

    - Checks tensor types and exact shapes on overlapping keys.
    - Handles both storage-aliased ``state_dict()`` dicts (via :func:`tensor_storage_sig`) and
      per-key cloned dicts such as ``SleepTrainer.save_checkpoint()`` (via *tied_prefixes* +
      ``torch.equal`` guard).
    - When ``clone_tensors=True``, every value is an independent contiguous clone (required by
      ``safetensors.torch.save_file``).
    """
    th = _torch()
    out: dict[str, torch.Tensor] = {}
    if model_sd is not None:
        for k, v in model_sd.items():
            _req(isinstance(k, str) and isinstance(v, th.Tensor), f"Non-tensor weight entry for key {k!r}")
            t = v.detach()
            if target_device is not None:
                t = t.to(device=target_device)
            if target_dtype is not None and t.is_floating_point():
                t = t.to(dtype=target_dtype)
            out[k] = t.contiguous().clone() if clone_tensors else t

    ema_by_sig: dict[tuple[Any, ...], torch.Tensor] = {}
    if ema_sd is not None:
        for k, v in ema_sd.items():
            _req(isinstance(k, str) and isinstance(v, th.Tensor), f"Non-tensor EMA entry for key {k!r}")
            if k in out:
                _req(
                    tuple(v.shape) == tuple(out[k].shape),
                    f"EMA shape mismatch for {k!r}: {tuple(v.shape)} != {tuple(out[k].shape)}",
                )
            t = v.detach()
            dst_dev = target_device if target_device is not None else (out[k].device if k in out else None)
            if dst_dev is not None and str(t.device) != str(th.device(dst_dev)):
                t = t.to(device=dst_dev)
            if target_dtype is not None and t.is_floating_point():
                t = t.to(dtype=target_dtype)
            elif k in out and out[k].is_floating_point() and t.is_floating_point():
                t = t.to(dtype=out[k].dtype)
            val = t.contiguous().clone() if clone_tensors else t
            out[k] = val
            if model_sd is not None and k in model_sd and (sig := tensor_storage_sig(model_sd[k])) is not None:
                ema_by_sig[sig] = val

    if model_sd is not None and ema_sd is not None:
        for ak, raw_a in model_sd.items():
            if ak in ema_sd:
                continue
            sig = tensor_storage_sig(raw_a)
            if sig is not None and sig in ema_by_sig:
                src_t = ema_by_sig[sig]
                out[ak] = src_t.contiguous().clone() if clone_tensors else src_t
                continue
            for apfx, cpfx in tied_prefixes:
                if ak.startswith(apfx):
                    ck = cpfx + ak[len(apfx) :]
                    if ck in ema_sd and ck in model_sd:
                        raw_c = model_sd[ck]
                        if raw_a.shape == raw_c.shape and raw_a.dtype == raw_c.dtype:
                            ba, bc = raw_a.detach(), raw_c.detach()
                            if ba.device != bc.device:
                                ba, bc = ba.cpu(), bc.cpu()
                            if th.equal(ba, bc):
                                src_t = out[ck]
                                out[ak] = src_t.contiguous().clone() if clone_tensors else src_t
                    break

    _req(bool(out), "Extracted weight state_dict is empty")
    return out


def _validate_safetensors_header_bytes(path: pathlib.Path) -> None:
    """Pure-Python structural check of a ``.safetensors`` file when the package is absent."""
    total_size = path.stat().st_size
    _req(total_size >= 8, f"Invalid safetensors file {path.name}: smaller than 8-byte header")
    with path.open("rb") as fh:
        (hdr_len,) = struct.unpack("<Q", fh.read(8))
        _req(
            0 < hdr_len <= MAX_MANIFEST_BYTES and 8 + hdr_len <= total_size,
            f"Invalid safetensors header length {hdr_len} in {path.name}",
        )
        hdr_raw = fh.read(hdr_len)
    hdr = _loads_strict_json(hdr_raw, f"{path.name} header")
    _req(isinstance(hdr, dict), f"Safetensors header in {path.name} must be a JSON object")
    payload_len = total_size - 8 - hdr_len
    n_tensors = 0
    for k, meta in hdr.items():
        if k == "__metadata__":
            _req(
                isinstance(meta, dict) and all(isinstance(mk, str) and isinstance(mv, str) for mk, mv in meta.items()),
                f"Invalid __metadata__ in {path.name}",
            )
            continue
        _req(isinstance(meta, dict), f"Invalid tensor entry {k!r} in {path.name}")
        _req(isinstance(meta.get("dtype"), str) and bool(meta["dtype"]), f"Missing dtype for {k!r} in {path.name}")
        shape = meta.get("shape")
        _req(isinstance(shape, list) and all(is_strict_int(d) and d >= 0 for d in shape), f"Invalid shape for {k!r}")
        offs = meta.get("data_offsets")
        _req(
            isinstance(offs, list) and len(offs) == 2 and all(is_strict_int(x) for x in offs)
            and 0 <= offs[0] <= offs[1] <= payload_len,
            f"Invalid data_offsets for {k!r} in {path.name}",
        )
        n_tensors += 1
    _req(n_tensors > 0, f"Safetensors file {path.name} contains zero tensors")


def load_safetensors_dict(
    path: str | pathlib.Path | bytes | bytearray,
    *,
    map_location: str | torch.device = "cpu",
    _st_avail_fn: Callable[[], bool] = is_safetensors_available,
) -> dict[str, torch.Tensor]:
    """Load a non-empty pure tensor dict from a ``.safetensors`` file (or raw bytes).

    Raises ``RuntimeError`` if the optional ``safetensors`` package is not installed,
    ``FileNotFoundError`` for missing paths, and ``ValueError`` for corrupt or empty payloads.
    """
    is_bytes = isinstance(path, (bytes, bytearray))
    label = "<bytes>"
    src_path: pathlib.Path | None = None
    if not is_bytes:
        src_path = pathlib.Path(path).expanduser().resolve()
        label = src_path.name
        if not src_path.is_file():
            raise FileNotFoundError(f"Safetensors file not found: {src_path}")
    if not _st_avail_fn():
        raise RuntimeError(f"Cannot load {label}: the 'safetensors' package is not installed.")
    try:
        import safetensors.torch as st_torch
    except ImportError as exc:
        raise RuntimeError(f"Cannot load {label}: the 'safetensors' package is not installed.") from exc

    dev_str = str(_torch().device(map_location))
    try:
        if is_bytes:
            raw_loaded = st_torch.load(bytes(path))
        else:
            assert src_path is not None
            raw_loaded = st_torch.load_file(str(src_path), device=dev_str)
    except (FileNotFoundError, RuntimeError) as exc:
        if isinstance(exc, FileNotFoundError):
            raise
        raise ValueError(f"Invalid safetensors file {label}: {exc}") from exc
    except Exception as exc:
        raise ValueError(f"Invalid safetensors file {label}: {exc}") from exc

    _req(is_tensor_dict(raw_loaded), f"Expected a non-empty pure tensor mapping in {label}")
    out: dict[str, torch.Tensor] = {}
    for k, v in raw_loaded.items():
        out[str(k)] = v if str(v.device) == dev_str else v.to(device=dev_str)
    return out


def load_bundle_weights(
    weights_path: str | pathlib.Path,
    *,
    map_location: str | torch.device = "cpu",
    _st_avail_fn: Callable[[], bool] = is_safetensors_available,
) -> dict[str, torch.Tensor]:
    """Load an exported ``weights.pt`` (``weights_only=True``) or ``weights.safetensors`` file."""
    src = pathlib.Path(weights_path).expanduser().resolve()
    if not src.is_file():
        raise FileNotFoundError(f"Weights file not found: {src}")
    sfx = src.suffix.lower()
    if sfx == ".safetensors":
        return load_safetensors_dict(src, map_location=map_location, _st_avail_fn=_st_avail_fn)
    _req(sfx == ".pt", f"Unsupported bundle weights extension {sfx!r} for {src.name}")
    try:
        loaded = _torch().load(src, map_location=map_location, weights_only=True)
    except (pickle.UnpicklingError, RuntimeError, EOFError, zipfile.BadZipFile, TypeError, ValueError) as exc:
        raise ValueError(f"Unsafe or invalid weights file {src.name} (weights_only=True): {exc}") from exc
    _req(is_tensor_dict(loaded), f"Expected a non-empty pure tensor mapping in {src.name}")
    return {str(k): v for k, v in loaded.items()}


# ---------------------------------------------------------------------------
# SQLite read-only validation & safe non-mutating snapshot helpers
# ---------------------------------------------------------------------------


def _check_ckpt_row(row: Any, label: str, *, strict: bool) -> None:
    if row is None or not strict:
        return
    busy, log_frames, checkpointed = int(row[0]), int(row[1]), int(row[2])
    if busy != 0 or (log_frames >= 0 and checkpointed != log_frames):
        raise RuntimeError(
            f"WAL checkpoint failed for {label} (busy={busy}, log={log_frames}, checkpointed={checkpointed})"
        )


def _inspect_sqlite_db(
    db_path: pathlib.Path,
    *,
    expected_role: str,
    expected_dim: int | None = None,
    expected_dtype: str | None = None,
    require_embed_spec: bool = False,
    require_delete_journal: bool = False,
    check_integrity: bool = True,
) -> tuple[int, int | None, str | None, str]:
    """Validate SQLite integrity, ``db_role``, strict int ``schema_meta`` & embed spec read-only."""
    if not db_path.is_file():
        raise FileNotFoundError(f"SQLite database not found: {db_path}")
    _req(db_path.stat().st_size > 0, f"SQLite database {db_path.name} is empty (0 bytes)")
    conn = sqlite3.connect(f"{db_path.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
    try:
        conn.execute("PRAGMA busy_timeout = 5000")
        if check_integrity:
            chk = conn.execute("PRAGMA integrity_check").fetchone()
            _req(chk is not None and str(chk[0]).lower() == "ok", f"SQLite integrity_check failed for {db_path.name}")
        jm = conn.execute("PRAGMA journal_mode").fetchone()
        jmode = str(jm[0] if jm else "").lower()
        if require_delete_journal:
            _req(jmode == "delete", f"Expected journal_mode='delete' on {db_path.name}, got {jmode!r}")
        has_tbl = conn.execute("SELECT 1 FROM sqlite_master WHERE type='table' AND name='schema_meta'").fetchone()
        _req(has_tbl is not None, f"Database {db_path.name} is missing required schema_meta table")
        cols = {str(r[1]) for r in conn.execute("PRAGMA table_info(schema_meta)").fetchall()}
        has_emb = {"concept_vec_dim", "embed_storage_dtype"} <= cols
        sel = "version, db_role, concept_vec_dim, embed_storage_dtype" if has_emb else "version, db_role"
        rows = conn.execute(f"SELECT {sel} FROM schema_meta ORDER BY version DESC").fetchall()
        _req(bool(rows), f"schema_meta table in {db_path.name} is empty")
        _req(all(isinstance(r[1], str) for r in rows), f"DB role in {db_path.name}.schema_meta must be TEXT")
        _req({r[1] for r in rows} == {expected_role}, f"DB role mismatch in {db_path.name}: expected {expected_role!r}")
        versions: list[int] = []
        for r in rows:
            _req(is_strict_int(r[0]), f"Non-integer schema_version in {db_path.name}: {r[0]!r}")
            versions.append(r[0])
        max_ver = max(versions)
        _req(max_ver == SCHEMA_VERSION, f"SQLite schema_version mismatch in {db_path.name}: expected {SCHEMA_VERSION}, found {max_ver}")

        dim: int | None = None
        dt_s: str | None = None
        if has_emb:
            raw_dim, raw_dt = rows[0][2], rows[0][3]
            if raw_dim is not None:
                _req(is_strict_int(raw_dim) and raw_dim > 0, f"Invalid concept_vec_dim in {db_path.name}: {raw_dim!r}")
                dim = raw_dim
            if raw_dt is not None:
                _req(isinstance(raw_dt, str) and bool(raw_dt), f"Invalid embed_storage_dtype in {db_path.name}: {raw_dt!r}")
                dt_s = raw_dt
        _req(not require_embed_spec or (dim is not None and dt_s is not None), f"{db_path.name} schema_meta missing embed spec")
        _req(expected_dim is None or dim is None or dim == int(expected_dim), f"concept_vec_dim mismatch in {db_path.name}: expected {expected_dim}, found {dim}")
        _req(expected_dtype is None or dt_s is None or dt_s == str(expected_dtype), f"embed_storage_dtype mismatch in {db_path.name}: expected {expected_dtype!r}, found {dt_s!r}")
        return max_ver, dim, dt_s, jmode
    except sqlite3.DatabaseError as exc:
        raise ValueError(f"Invalid SQLite database {db_path.name}: {exc}") from exc
    finally:
        conn.close()


def _snapshot_sqlite_db(
    src_path: pathlib.Path,
    dest_path: pathlib.Path,
    *,
    expected_role: str,
    expected_dim: int | None = None,
    expected_dtype: str | None = None,
    require_embed_spec: bool = True,
) -> tuple[int | None, str | None]:
    """Pre-validate *src_path* read-only, then safely back up into a ``DELETE`` + ``VACUUM`` snapshot."""
    _, _, _, src_jmode = _inspect_sqlite_db(
        src_path,
        expected_role=expected_role,
        expected_dim=expected_dim,
        expected_dtype=expected_dtype,
        require_embed_spec=require_embed_spec,
        check_integrity=False,
    )
    dest_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = _unique_tmp_path(dest_path)
    src_conn = dst_conn = None
    try:
        uri_base = src_path.resolve().as_uri()
        if src_jmode == "wal":
            try:
                src_conn = sqlite3.connect(f"{uri_base}?mode=rw", uri=True, timeout=5.0)
                src_conn.execute("PRAGMA busy_timeout = 5000")
                src_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
            except sqlite3.OperationalError:
                if src_conn is not None:
                    src_conn.close()
                src_conn = sqlite3.connect(f"{uri_base}?mode=ro", uri=True, timeout=5.0)
                src_conn.execute("PRAGMA busy_timeout = 5000")
        else:
            src_conn = sqlite3.connect(f"{uri_base}?mode=ro", uri=True, timeout=5.0)
            src_conn.execute("PRAGMA busy_timeout = 5000")

        dst_conn = sqlite3.connect(str(tmp), timeout=5.0)
        dst_conn.execute("PRAGMA busy_timeout = 5000")
        src_conn.backup(dst_conn)
        dst_ckpt = dst_conn.execute("PRAGMA wal_checkpoint(TRUNCATE)").fetchone()
        _check_ckpt_row(dst_ckpt, src_path.name, strict=True)
        mode = dst_conn.execute("PRAGMA journal_mode = DELETE").fetchone()
        if str(mode[0] if mode else "").lower() != "delete":
            raise RuntimeError(f"Failed to switch snapshot {src_path.name} to journal_mode=DELETE")
        dst_conn.execute("VACUUM")
        dst_conn.commit()
        dst_conn.close()
        src_conn.close()
        dst_conn = src_conn = None

        for sfx in SIDECAR_SUFFIXES:
            pathlib.Path(f"{tmp}{sfx}").unlink(missing_ok=True)
        os.replace(tmp, dest_path)
        for sfx in SIDECAR_SUFFIXES:
            pathlib.Path(f"{dest_path}{sfx}").unlink(missing_ok=True)
    except BaseException:
        for c in (dst_conn, src_conn):
            if c is not None:
                with contextlib.suppress(sqlite3.Error):
                    c.close()
        for leftover in (tmp, *(pathlib.Path(f"{tmp}{s}") for s in SIDECAR_SUFFIXES)):
            _cleanup(leftover)
        raise

    _, dim, dtype, _ = _inspect_sqlite_db(
        dest_path,
        expected_role=expected_role,
        expected_dim=expected_dim,
        expected_dtype=expected_dtype,
        require_embed_spec=require_embed_spec,
        require_delete_journal=True,
        check_integrity=True,
    )
    return dim, dtype


def _init_empty_user_db(
    dest: pathlib.Path,
    *,
    preset: str,
    dim: int,
    dtype: str,
    model_cfg: _cfg.ModelConfig,
    paths_cfg: _cfg.PathsConfig,
    scratch: pathlib.Path,
) -> pathlib.Path:
    """Create a clean empty ``user_memory.db`` via :class:`MemoryStore` matching ``(dim, dtype)``."""
    _req(dtype in _cfg.VALID_CONCRETE_DTYPES, f"Unsupported bundle embed_storage_dtype: {dtype!r}")
    chosen = (
        preset
        if (preset in model_cfg.presets and int(model_cfg.presets[preset].concept_vec_dim) == int(dim))
        else next((k for k, v in model_cfg.presets.items() if int(v.concept_vec_dim) == int(dim)), None)
    )
    eff_model_cfg = model_cfg
    if chosen is None:
        base_pname = model_cfg.active.preset
        custom_presets = dict(model_cfg.presets)
        custom_presets[base_pname] = dataclasses.replace(custom_presets[base_pname], concept_vec_dim=int(dim))
        eff_model_cfg = dataclasses.replace(eff_model_cfg, presets=custom_presets)
        chosen = base_pname
    if eff_model_cfg.memory.retrieval.embed_storage_dtype != dtype:
        eff_model_cfg = dataclasses.replace(
            eff_model_cfg,
            memory=dataclasses.replace(
                eff_model_cfg.memory,
                retrieval=dataclasses.replace(eff_model_cfg.memory.retrieval, embed_storage_dtype=dtype),
            ),
        )
    scratch.mkdir(parents=True, exist_ok=True)
    with MemoryStore(scratch / "_b.db", scratch / "_u.db", model_config=eff_model_cfg, paths_config=paths_cfg, preset_name=chosen) as st:
        st.safe_snapshot(dest, which="user", vacuum=True)
    for sfx in SIDECAR_SUFFIXES:
        pathlib.Path(f"{dest}{sfx}").unlink(missing_ok=True)
    return dest


# ---------------------------------------------------------------------------
# ZIP security, local-header extent checks & strict manifest validation
# ---------------------------------------------------------------------------


def _validate_entry(info: zipfile.ZipInfo, root_resolved: pathlib.Path) -> str:
    name = info.filename
    _req(bool(name) and "\x00" not in name, f"Invalid empty/NUL archive entry: {name!r}")
    _req("\\" not in name and not name.startswith("/") and not ntpath.isabs(name), f"Absolute/backslash path forbidden in archive: {name!r}")
    _req(not _WIN_DRIVE_RE.match(name) and not ntpath.splitdrive(name)[0], f"Windows drive/UNC path forbidden in archive: {name!r}")
    _req((info.flag_bits & 0x1) == 0, f"Encrypted ZIP entry forbidden in .binpkg archive: {name!r}")
    _req(info.compress_type == zipfile.ZIP_STORED, f"Compressed ZIP entry forbidden ({info.compress_type}); .binpkg requires ZIP_STORED: {name!r}")
    _req(info.file_size >= 0 and info.file_size == info.compress_size, f"ZIP size mismatch (file_size={info.file_size} != compress_size={info.compress_size}) for {name!r}")

    umode = info.external_attr >> 16
    _req(not stat.S_ISLNK(umode) and stat.S_IFMT(umode) in (0, stat.S_IFREG), f"Symlink/directory/special file forbidden in archive: {name!r}")
    _req((info.external_attr & _WIN_REPARSE_ATTR) == 0, f"Windows reparse-point entry forbidden in archive: {name!r}")
    _req((info.external_attr & _DOS_DIR_ATTR) == 0, f"DOS directory entry forbidden in archive: {name!r}")
    _req(not info.is_dir() and not name.endswith("/"), f"Directory entry forbidden in .binpkg archive: {name!r}")

    parts = name.split("/")
    for part in parts:
        _safe_name(part, f"archive component in {name!r}")
    _req(not _is_sidecar(name), f"SQLite journal/WAL/SHM sidecar forbidden in archive: {name!r}")
    try:
        (root_resolved / pathlib.PurePosixPath(*parts)).resolve().relative_to(root_resolved)
    except ValueError as exc:
        raise ValueError(f"Archive entry escapes staging directory: {name!r}") from exc
    return name


def _verify_local_extents(bundle_path: pathlib.Path, infos: Sequence[zipfile.ZipInfo], archive_size: int) -> None:
    """Verify every entry uses ``ZIP_STORED`` locally and occupies disjoint archive byte ranges."""
    extents: list[tuple[int, int, str]] = []
    total_payload = 0
    with bundle_path.open("rb") as fh:
        for info in infos:
            off = int(info.header_offset)
            _req(0 <= off <= archive_size - _LOCAL_HEADER_STRUCT.size, f"Invalid local header offset for {info.filename!r}")
            fh.seek(off)
            hdr = fh.read(_LOCAL_HEADER_STRUCT.size)
            _req(len(hdr) == _LOCAL_HEADER_STRUCT.size, f"Truncated local ZIP header for {info.filename!r}")
            sig, _, flags, method, _, _, _, l_csize, l_usize, fn_len, ex_len = _LOCAL_HEADER_STRUCT.unpack(hdr)
            _req(sig == b"PK\x03\x04", f"Bad local ZIP header signature for {info.filename!r}")
            _req((flags & 0x1) == 0, f"Encrypted local ZIP header forbidden for {info.filename!r}")
            _req(method == zipfile.ZIP_STORED, f"Local ZIP header is not ZIP_STORED for {info.filename!r}")
            if (flags & 0x8) == 0 and l_csize != 0xFFFFFFFF and l_usize != 0xFFFFFFFF:
                _req(l_csize == info.compress_size and l_usize == info.file_size, f"Local/central ZIP size mismatch for {info.filename!r}")
            data_start = off + _LOCAL_HEADER_STRUCT.size + fn_len + ex_len
            data_end = data_start + int(info.compress_size)
            _req(data_end <= archive_size, f"Archive entry {info.filename!r} extends past EOF")
            extents.append((off, data_end, info.filename))
            total_payload += int(info.file_size)

    _req(total_payload <= archive_size, f"Declared ZIP payload ({total_payload}) exceeds archive size ({archive_size})")
    extents.sort(key=lambda item: item[0])
    for (_, prev_end, prev_name), (cur_start, _, cur_name) in zip(extents, extents[1:], strict=False):
        _req(prev_end <= cur_start, f"Overlapping ZIP entries forbidden: {prev_name!r} overlaps {cur_name!r}")


def _validate_optional_manifest_extras(mapping: Mapping[str, Any], prefix: str = "manifest") -> None:
    """Strictly validate optional muP, Split Conformal, and ``verifier_temperature`` fields."""
    if (um := mapping.get("use_mup")) is not None:
        _req(isinstance(um, bool), f"{prefix}.use_mup must be bool, got {um!r}")
    if (db := mapping.get("d_base")) is not None:
        _req(is_strict_int(db) and db >= 1, f"{prefix}.d_base must be int >= 1, got {db!r}")
    for qk in ("conformal_q_hat", "intent_q_hat"):
        if (qv := mapping.get(qk)) is not None:
            _req(
                not isinstance(qv, bool) and isinstance(qv, (int, float)) and math.isfinite(float(qv)),
                f"{prefix}.{qk} must be a finite float, got {qv!r}",
            )
    if (vt := mapping.get("verifier_temperature")) is not None:
        _req(
            isinstance(vt, (list, tuple)) and len(vt) == 3,
            f"{prefix}.verifier_temperature must be a 3-element list/tuple, got {vt!r}",
        )
        for i, item in enumerate(vt):
            _req(
                not isinstance(item, bool) and isinstance(item, (int, float))
                and math.isfinite(float(item)) and 0.0 < float(item) <= 100.0,
                f"{prefix}.verifier_temperature[{i}] must be a finite float in (0.0, 100.0], got {item!r}",
            )


def _extract_checkpoint_extras(payload: Mapping[str, Any]) -> dict[str, Any]:
    """Extract & validate optional muP, Split Conformal, and ``verifier_temperature`` fields."""
    sources = [
        s
        for s in (payload, payload.get("metadata"), payload.get("config_resolved"), payload.get("resolved_config"))
        if isinstance(s, Mapping)
    ]
    extras: dict[str, Any] = {}
    for key in ("use_mup", "d_base", "conformal_q_hat", "intent_q_hat", "verifier_temperature"):
        for src in sources:
            val = src.get(key)
            if val is not None:
                extras[key] = val
                break
    _validate_optional_manifest_extras(extras, prefix="checkpoint")
    for qk in ("conformal_q_hat", "intent_q_hat"):
        if qk in extras:
            extras[qk] = float(extras[qk])
    if "verifier_temperature" in extras:
        extras["verifier_temperature"] = [float(x) for x in extras["verifier_temperature"]]
    return extras


def _validate_manifest(
    manifest: Mapping[str, Any],
    entries: Mapping[str, zipfile.ZipInfo],
    *,
    archive_size: int,
    max_bundle_bytes: int,
) -> dict[str, Any]:
    missing = sorted(_REQ_MANIFEST - set(manifest))
    _req(not missing, f"{MANIFEST_FILENAME} missing required field(s): {missing}")
    _req(is_strict_int(manifest["bundle_format_version"]) and manifest["bundle_format_version"] == BUNDLE_FORMAT_VERSION, f"Unsupported bundle_format_version: {manifest['bundle_format_version']!r}")
    sv = manifest["schema_version"]
    _req(is_strict_int(sv) and sv == SCHEMA_VERSION, f"Bundle schema_version mismatch: expected {SCHEMA_VERSION}, found {sv!r}")
    for k in ("model_name", "version", "git_rev", "created_at_utc", "preset", "variant"):
        _req(isinstance(manifest[k], str) and bool(manifest[k].strip()), f"manifest.{k} must be a non-empty string")
    w_fmt = manifest["weights_format"]
    _req(w_fmt in {"pt", "safetensors"}, f"Invalid manifest.weights_format: {w_fmt!r}")
    w_file = "weights.pt" if w_fmt == "pt" else "weights.safetensors"
    _req(manifest["weights_file"] == w_file, f"manifest.weights_file expected {w_file!r}, got {manifest['weights_file']!r}")
    _req(manifest["weights_source"] in {"ema", "model"}, f"Invalid manifest.weights_source: {manifest['weights_source']!r}")
    _req(isinstance(manifest["config_resolved"], dict), "manifest.config_resolved must be a JSON object")
    inc_user = _req_bool(manifest["include_user_memory"], "manifest.include_user_memory")

    packs = manifest["packs"]
    _req(isinstance(packs, list) and all(isinstance(x, str) for x in packs), "manifest.packs must be a list of strings")
    seen_p: set[str] = set()
    for pm in packs:
        ps = pm.split("/")
        _req(len(ps) == 2 and ps[0] == PACKS_DIRNAME and ps[1].lower().endswith(".db") and not _is_sidecar(ps[1]), f"Invalid pack entry: {pm!r}")
        _safe_name(ps[1], "pack filename")
        _req(pm.lower() not in seen_p, f"Duplicate pack entry: {pm!r}")
        seen_p.add(pm.lower())

    sha_map, sizes = manifest["sha256"], manifest["sizes"]
    _req(isinstance(sha_map, dict) and bool(sha_map) and MANIFEST_FILENAME not in sha_map, "manifest.sha256 must be non-empty and exclude manifest.json")
    for m, d in sha_map.items():
        _req(isinstance(m, str) and isinstance(d, str) and bool(_HEX64_RE.fullmatch(d)), f"Invalid SHA-256 entry for {m!r}")
    _req(isinstance(sizes, dict) and set(sizes) == set(sha_map), "manifest.sizes keys must match manifest.sha256")
    for m, sz in sizes.items():
        _req(is_strict_int(sz) and 0 <= sz <= max_bundle_bytes, f"Invalid size in manifest.sizes for {m!r}: {sz!r}")
    _req(sum(sizes.values()) <= archive_size, "Total manifest.sizes exceeds archive byte size")

    expected: set[str] = {w_file, BASE_DB_FILENAME, *packs} | ({USER_DB_FILENAME} if inc_user else set()) | ({VECTORS_FILENAME} if VECTORS_FILENAME in sha_map else set())
    _req(set(sha_map) == expected, f"manifest.sha256 mismatch (extra={sorted(set(sha_map) - expected)}, missing={sorted(expected - set(sha_map))})")
    expected_zip = expected | {MANIFEST_FILENAME}
    archive_names = set(entries)
    _req(archive_names == expected_zip, f"Archive members mismatch (extra={sorted(archive_names - expected_zip)}, missing={sorted(expected_zip - archive_names)})")
    for member, exp_sz in sizes.items():
        zi = entries[member]
        _req(zi.file_size == exp_sz and zi.compress_size == exp_sz, f"Size mismatch for {member!r}: ZIP header {zi.file_size} != manifest {exp_sz}")
    _validate_optional_manifest_extras(manifest, prefix="manifest")
    out = dict(manifest)
    if out.get("verifier_temperature") is not None:
        out["verifier_temperature"] = [float(x) for x in out["verifier_temperature"]]
    return out


def _cross_check_embed_spec(manifest: Mapping[str, Any], base_dim: int, base_dtype: str, model_cfg: _cfg.ModelConfig | None) -> None:
    _req(base_dtype in _cfg.VALID_CONCRETE_DTYPES, f"Unsupported embed_storage_dtype in base_knowledge.db: {base_dtype!r}")
    cfg_res = manifest["config_resolved"]
    if isinstance(cfg_res.get("preset_name"), str):
        _req(cfg_res["preset_name"] == manifest["preset"], f"manifest.preset ({manifest['preset']!r}) != config_resolved.preset_name ({cfg_res['preset_name']!r})")
    if isinstance(cfg_res.get("variant_name"), str):
        _req(cfg_res["variant_name"] == manifest["variant"], f"manifest.variant ({manifest['variant']!r}) != config_resolved.variant_name ({cfg_res['variant_name']!r})")
    p_sec = cfg_res.get("preset")
    if isinstance(p_sec, Mapping) and "concept_vec_dim" in p_sec:
        c_dim = p_sec["concept_vec_dim"]
        _req(is_strict_int(c_dim) and c_dim == base_dim, f"config_resolved.preset.concept_vec_dim ({c_dim!r}) != base_knowledge.db ({base_dim})")
    m_sec = cfg_res.get("memory")
    if isinstance(m_sec, Mapping) and isinstance(m_sec.get("retrieval"), Mapping) and "embed_storage_dtype" in m_sec["retrieval"]:
        c_dt = m_sec["retrieval"]["embed_storage_dtype"]
        _req(c_dt == base_dtype, f"config_resolved embed_storage_dtype ({c_dt!r}) != base_knowledge.db ({base_dtype!r})")
    if model_cfg is not None and manifest["preset"] in model_cfg.presets:
        preset_dim = int(model_cfg.presets[manifest["preset"]].concept_vec_dim)
        _req(preset_dim == base_dim, f"Preset {manifest['preset']!r} expects concept_vec_dim={preset_dim}, base_knowledge.db has {base_dim}")


def _read_zip_metadata(
    bundle_path: pathlib.Path,
    zf: zipfile.ZipFile,
    staging_root: pathlib.Path,
    *,
    archive_size: int,
    max_bundle_bytes: int,
) -> tuple[dict[str, zipfile.ZipInfo], dict[str, Any], bool]:
    infos = zf.infolist()
    _req(bool(infos), "Bundle archive is empty")
    root_res = staging_root.resolve()
    entries: dict[str, zipfile.ZipInfo] = {}
    seen_low: dict[str, str] = {}
    for info in infos:
        name = _validate_entry(info, root_res)
        _req(name not in entries and name.lower() not in seen_low, f"Duplicate archive member name: {name!r}")
        entries[name], seen_low[name.lower()] = info, name
    _verify_local_extents(bundle_path, infos, archive_size)
    _req(MANIFEST_FILENAME in entries, f"Bundle archive is missing required {MANIFEST_FILENAME}")
    m_info = entries[MANIFEST_FILENAME]
    _req(m_info.file_size <= MAX_MANIFEST_BYTES, f"{MANIFEST_FILENAME} exceeds {MAX_MANIFEST_BYTES} bytes limit")
    buf = bytearray()
    with zf.open(m_info, "r") as fh:
        while chunk := fh.read(65536):
            buf.extend(chunk)
            _req(len(buf) <= MAX_MANIFEST_BYTES, f"{MANIFEST_FILENAME} exceeds {MAX_MANIFEST_BYTES} bytes limit")
    _req(len(buf) == m_info.file_size, f"{MANIFEST_FILENAME} byte length mismatch")
    parsed = _loads_strict_json(bytes(buf), MANIFEST_FILENAME)
    _req(isinstance(parsed, dict), f"{MANIFEST_FILENAME} root must be a JSON object")
    manifest = _validate_manifest(parsed, entries, archive_size=archive_size, max_bundle_bytes=max_bundle_bytes)
    return entries, manifest, True


def _stage_and_verify(
    bundle_path: pathlib.Path,
    staging_root: pathlib.Path,
    *,
    max_bundle_bytes: int = DEFAULT_MAX_BUNDLE_BYTES,
    model_cfg: _cfg.ModelConfig | None = None,
    return_weights: bool = False,
    map_location: str | torch.device = "cpu",
    st_avail_fn: Callable[[], bool] = is_safetensors_available,
) -> tuple[dict[str, Any], dict[str, pathlib.Path], bool, int, str, dict[str, torch.Tensor] | None]:
    """Validate ZIP security/extents, strict manifest, SHA-256, SQLite DBs & weights safely."""
    _req(is_strict_int(max_bundle_bytes) and max_bundle_bytes > 0, f"max_bundle_bytes must be positive int, got {max_bundle_bytes!r}")
    if not bundle_path.is_file():
        raise FileNotFoundError(f"Bundle file not found: {bundle_path}")
    archive_size = bundle_path.stat().st_size
    _req(archive_size <= max_bundle_bytes, f"Bundle size ({archive_size} B) exceeds max_bundle_bytes ({max_bundle_bytes} B)")

    try:
        with zipfile.ZipFile(bundle_path, mode="r") as zf:
            entries, manifest, all_stored = _read_zip_metadata(
                bundle_path, zf, staging_root, archive_size=archive_size, max_bundle_bytes=max_bundle_bytes
            )
            staged: dict[str, pathlib.Path] = {}
            for member in sorted(manifest["sha256"]):
                dest = (staging_root / pathlib.PurePosixPath(*member.split("/"))).resolve()
                dest.parent.mkdir(parents=True, exist_ok=True)
                exp_sz, exp_sha = int(manifest["sizes"][member]), manifest["sha256"][member]
                h, written = hashlib.sha256(), 0
                with zf.open(entries[member], "r") as src, dest.open("wb") as dst:
                    while chunk := src.read(CHUNK_BYTES):
                        written += len(chunk)
                        _req(written <= exp_sz, f"Size mismatch for {member!r}: exceeds {exp_sz} bytes")
                        h.update(chunk)
                        dst.write(chunk)
                    dst.flush()
                    os.fsync(dst.fileno())
                _req(written == exp_sz, f"Size mismatch for {member!r}: expected {exp_sz}, got {written}")
                got_sha = h.hexdigest().lower()
                _req(got_sha == exp_sha, f"SHA-256 mismatch for {member!r}: expected {exp_sha}, got {got_sha}")
                staged[member] = dest
    except zipfile.BadZipFile as exc:
        raise ValueError(f"Invalid ZIP/.binpkg archive {bundle_path}: {exc}") from exc
    except RuntimeError as exc:
        if "encrypted" in str(exc).lower():
            raise ValueError(f"Encrypted ZIP entry forbidden in {bundle_path}: {exc}") from exc
        raise

    _, base_dim, base_dtype, _ = _inspect_sqlite_db(
        staged[BASE_DB_FILENAME], expected_role="base_knowledge", require_embed_spec=True, require_delete_journal=True
    )
    assert base_dim is not None and base_dtype is not None
    _cross_check_embed_spec(manifest, base_dim, base_dtype, model_cfg)
    if manifest["include_user_memory"]:
        _inspect_sqlite_db(
            staged[USER_DB_FILENAME], expected_role="user_memory", expected_dim=base_dim,
            expected_dtype=base_dtype, require_embed_spec=True, require_delete_journal=True,
        )
    for pm in manifest["packs"]:
        _inspect_sqlite_db(
            staged[pm], expected_role="base_knowledge", expected_dim=base_dim,
            expected_dtype=base_dtype, require_embed_spec=True, require_delete_journal=True,
        )

    w_file = str(manifest["weights_file"])
    w_stage = staged[w_file]
    weights_out: dict[str, torch.Tensor] | None = None
    if w_file.endswith(".pt"):
        loaded = load_bundle_weights(w_stage, map_location=map_location if return_weights else "cpu", _st_avail_fn=st_avail_fn)
        weights_out = loaded if return_weights else None
    elif st_avail_fn() or return_weights:
        loaded = load_safetensors_dict(w_stage, map_location=map_location if return_weights else "cpu", _st_avail_fn=st_avail_fn)
        weights_out = loaded if return_weights else None
    else:
        _validate_safetensors_header_bytes(w_stage)

    return manifest, staged, all_stored, base_dim, base_dtype, weights_out


def _commit_staged_files(
    *,
    commit_dir: pathlib.Path,
    install_map: Sequence[tuple[pathlib.Path, pathlib.Path]],
    remove_paths: Sequence[pathlib.Path],
    created_target_dir: bool,
    target_dir: pathlib.Path,
) -> None:
    """Atomically move existing files/sidecars to backup, install new files, or roll back all."""
    new_dir = commit_dir / "new"
    bak_dir = commit_dir / "bak"
    new_dir.mkdir(parents=True, exist_ok=True)
    bak_dir.mkdir(parents=True, exist_ok=True)

    prepared: list[tuple[pathlib.Path, pathlib.Path]] = []
    for idx, (src, dst) in enumerate(install_map):
        dst.parent.mkdir(parents=True, exist_ok=True)
        local_new = new_dir / f"{idx:04d}_{dst.name}"
        _copy_file_fsync(src, local_new)
        prepared.append((local_new, dst))

    seen_keys: set[str] = set()
    to_backup: list[pathlib.Path] = []
    for p in (*remove_paths, *(dst for _, dst in prepared)):
        key = os.path.normcase(str(p))
        if key not in seen_keys:
            seen_keys.add(key)
            if p.is_symlink():
                raise ValueError(f"Refusing to follow or overwrite symlink at {p}")
            if p.exists():
                to_backup.append(p)

    backed_up: list[tuple[pathlib.Path, pathlib.Path]] = []
    installed: list[pathlib.Path] = []
    try:
        for idx, orig in enumerate(to_backup):
            bak = bak_dir / f"{idx:04d}_{orig.name}"
            os.replace(orig, bak)
            backed_up.append((bak, orig))
        for local_new, dst in prepared:
            os.replace(local_new, dst)
            installed.append(dst)
    except BaseException:
        for dst in reversed(installed):
            with contextlib.suppress(OSError):
                dst.unlink(missing_ok=True)
        for bak, orig in reversed(backed_up):
            with contextlib.suppress(OSError):
                if bak.exists():
                    os.replace(bak, orig)
        if created_target_dir:
            with contextlib.suppress(OSError):
                packs_d = target_dir / PACKS_DIRNAME
                if packs_d.is_dir():
                    packs_d.rmdir()
        raise
