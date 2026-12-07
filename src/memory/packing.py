"""Compact embedding & teacher_logits BLOB packing (float32 / float16 / bfloat16)."""

from __future__ import annotations

import math

import numpy as np
import numpy.typing as npt

from src.config import VALID_CONCRETE_DTYPES, get_default_model_config
from src.utils import is_strict_int, json_loads

__all__ = [
    "pack_embed",
    "unpack_embed",
    "pack_logits",
    "unpack_logits",
]


def _default_embed_spec() -> tuple[int, str]:
    cfg = get_default_model_config()
    preset = cfg.presets[cfg.active.preset]
    return int(preset.concept_vec_dim), str(cfg.memory.retrieval.embed_storage_dtype)


def _default_logits_dtype() -> str:
    cfg = get_default_model_config()
    return str(cfg.memory.retrieval.embed_storage_dtype)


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
    default_dim, default_dtype = (
        _default_embed_spec() if (dim is None or dtype is None) else (0, "")
    )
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
    default_dim, default_dtype = (
        _default_embed_spec() if (dim is None or dtype is None) else (0, "")
    )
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
        parsed = json_loads(cleaned)
        if not isinstance(parsed, list) or not all(
            is_strict_int(x) and x >= 0 for x in parsed
        ):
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


def pack_logits(
    arr: npt.ArrayLike,
    *,
    dtype: str | None = None,
) -> tuple[bytes, str, str]:
    """Pack teacher logits array into `(blob, shape_str, dtype)` for `replay_buffer`.

    When `dtype` is `None`, defaults to `memory.retrieval.embed_storage_dtype` from config.
    """
    target_dtype = _default_logits_dtype() if dtype is None else str(dtype)
    f32 = _as_finite_float32_array(arr, label="teacher_logits")
    if f32.ndim < 1:
        raise ValueError(f"teacher_logits must have ndim >= 1, got shape {f32.shape}")
    blob = _encode_float32_to_bytes(f32.ravel(), target_dtype, label="teacher_logits")
    shape_str = ",".join(str(d) for d in f32.shape)
    return blob, shape_str, target_dtype


def unpack_logits(
    blob: bytes | bytearray | memoryview,
    shape_str: str,
    dtype: str | None = None,
    *,
    out_dtype: npt.DTypeLike = np.float32,
) -> np.ndarray:
    """Unpack `replay_buffer.teacher_logits` BLOB back into a NumPy array.

    When `dtype` is `None`, defaults to `memory.retrieval.embed_storage_dtype` from config.
    """
    target_dtype = _default_logits_dtype() if dtype is None else str(dtype)
    shape = _parse_shape_str(shape_str)
    count = math.prod(shape)
    flat = _decode_bytes_to_float32(blob, count, target_dtype, label="teacher_logits")
    return flat.reshape(shape).astype(out_dtype, copy=False)
