"""Prioritized Wake-Sleep replay manager with Titans surprise momentum & DER++ logit packing."""

from __future__ import annotations

import base64
import copy
import math
import random
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

import numpy as np
import numpy.typing as npt
import torch

from src.config import (
    VALID_CONCRETE_DTYPES,
    EffectiveConfig,
    MemoryConfig,
    ModelConfig,
    ReplayMixConfig,
    get_default_model_config,
)
from src.memory.store import VALID_REPLAY_BUCKETS, pack_logits, unpack_logits
from src.utils import (
    is_strict_int,
    json_loads,
    normalize_nfc,
    require_finite_float,
    require_strict_int,
)

if TYPE_CHECKING:
    from src.memory.store import MemoryStore

__all__ = [
    "TEACHER_HEADS_KEY",
    "TEACHER_NEGINF_MASK_KEY",
    "PrioritizedReplayManager",
    "ReplayRecord",
    "TitansSurpriseWeights",
    "bucket_counts",
    "compute_delta_error_ratio",
    "compute_raw_surprise",
    "compute_sampling_probabilities",
    "mix_group_counts",
    "pack_teacher_logits",
    "pack_teacher_logits_dict",
    "unpack_teacher_logits",
    "unpack_teacher_logits_dict",
]

TEACHER_HEADS_KEY = "_teacher_logits_heads"
TEACHER_NEGINF_MASK_KEY = "_teacher_neg_inf_mask"
_CORRECTED_KEY = "_corrected"
_EMA_META_KEY = "_replay_ema_surprise"
_DEFAULT_EMA_SESSION = "__replay_meta__"
type PackedLogits = tuple[bytes | bytearray | memoryview, str, str]
type SingleLogitsInput = torch.Tensor | npt.ArrayLike
type TeacherLogitsInput = SingleLogitsInput | PackedLogits | Mapping[str, SingleLogitsInput]


def _chk_ids(ids: Sequence[int], label: str) -> list[int]:
    return [require_strict_int(x, f"{label}[{i}]") for i, x in enumerate(ids)]


def _default_logits_dtype() -> str:
    return str(get_default_model_config().memory.retrieval.embed_storage_dtype)


def _to_cpu_array(values: SingleLogitsInput, *, label: str, np_dtype: Any = np.float32, allow_neg_inf: bool = False) -> np.ndarray:
    t_dtype = torch.float64 if np_dtype is np.float64 else torch.float32
    if isinstance(values, torch.Tensor):
        if values.dtype == torch.bool or values.is_complex():
            raise ValueError(f"{label} must be real-valued numeric, got torch dtype={values.dtype}")
        with torch.no_grad():
            arr = np.ascontiguousarray(values.detach().to(device="cpu", dtype=t_dtype).numpy())
    else:
        raw = np.asarray(values)
        if raw.dtype == np.bool_ or not np.issubdtype(raw.dtype, np.number) or np.issubdtype(raw.dtype, np.complexfloating):
            raise ValueError(f"{label} must be real-valued numeric, got dtype={raw.dtype}")
        arr = np.ascontiguousarray(raw, dtype=np_dtype)
    if arr.size > 0:
        valid = (np.isfinite(arr) | np.isneginf(arr)) if allow_neg_inf else np.isfinite(arr)
        if not bool(np.all(valid)):
            msg = "NaN or +Inf" if allow_neg_inf else "NaN or Inf"
            raise ValueError(f"{label} contains {msg} values")
    return arr


def _parse_shape(shape_str: str) -> tuple[int, ...]:
    cleaned = shape_str.strip()
    if not cleaned:
        raise ValueError("teacher_logits shape_str must be non-empty")
    if cleaned.startswith("[") and cleaned.endswith("]"):
        parsed = json_loads(cleaned)
        if not isinstance(parsed, list) or not all(is_strict_int(x) and x >= 0 for x in parsed):
            raise ValueError(f"Invalid JSON shape_str: {shape_str!r}")
        return tuple(int(x) for x in parsed)
    parts = [p.strip() for p in cleaned.split(",") if p.strip() != ""]
    dims = [int(p) for p in parts]
    if not dims or any(d < 0 for d in dims):
        raise ValueError(f"Invalid shape_str: {shape_str!r}")
    return tuple(dims)


def _encode_neg_inf_mask(mask: np.ndarray) -> dict[str, Any]:
    flat = np.ascontiguousarray(mask, dtype=np.bool_).ravel()
    raw = np.packbits(flat, bitorder="little").tobytes()
    return {"n": int(flat.size), "b64": base64.b64encode(raw).decode("ascii")}


def _decode_neg_inf_mask(spec: Any, count: int) -> np.ndarray:
    if isinstance(spec, Mapping) and "b64" in spec and "n" in spec:
        n = require_strict_int(spec["n"], "neg_inf_mask.n", minimum=0)
        if n != count:
            raise ValueError(f"neg_inf_mask length {n} != expected element count {count}")
        raw = base64.b64decode(str(spec["b64"]), validate=True)
        expected = (count + 7) // 8
        if len(raw) != expected:
            raise ValueError(f"neg_inf_mask byte length {len(raw)} != expected {expected}")
        return np.unpackbits(np.frombuffer(raw, dtype=np.uint8), bitorder="little", count=count).astype(np.bool_)
    if isinstance(spec, torch.Tensor):
        if spec.dtype != torch.bool:
            raise ValueError(f"neg_inf_mask tensor must be bool, got {spec.dtype}")
        arr = spec.detach().to(device="cpu").numpy().ravel()
    else:
        arr = np.asarray(spec)
        if arr.dtype != np.bool_:
            raise ValueError(f"neg_inf_mask must be bool array or encoded dict, got {arr.dtype}")
        arr = arr.ravel()
    if arr.size != count:
        raise ValueError(f"neg_inf_mask size {arr.size} != expected element count {count}")
    return arr


def _encode_f32_allow_neginf(arr: np.ndarray, dtype: str, *, label: str = "teacher_logits") -> bytes:
    if dtype not in VALID_CONCRETE_DTYPES:
        raise ValueError(f"Unsupported storage dtype {dtype!r}; expected {sorted(VALID_CONCRETE_DTYPES)}")
    flat = np.ascontiguousarray(arr, dtype="<f4").ravel()
    neg_inf = np.isneginf(flat)
    if not bool(np.any(neg_inf)):
        return pack_logits(flat, dtype=dtype)[0]
    if dtype == "float32":
        return flat.tobytes()
    safe = np.where(neg_inf, np.float32(0.0), flat)
    if dtype == "float16":
        with np.errstate(over="ignore", under="ignore", invalid="ignore"):
            casted = safe.astype("<f2")
        if not bool(np.all(np.isfinite(casted))):
            raise ValueError(f"{label} finite values overflow float16 range")
        casted[neg_inf] = np.float16(-np.inf)
        return casted.tobytes()
    # IEEE-754 bfloat16 round-to-nearest-even on finite entries; exact 0xFF80 for -inf.
    u32 = np.ascontiguousarray(safe, dtype="<f4").view("<u4")
    bias = np.uint32(0x7FFF) + ((u32 >> np.uint32(16)) & np.uint32(1))
    bf16 = ((u32 + bias) >> np.uint32(16)).astype("<u2")
    if bool(np.any((bf16 & np.uint16(0x7F80)) == np.uint16(0x7F80))):
        raise ValueError(f"{label} finite values overflow bfloat16 range")
    bf16[neg_inf] = np.uint16(0xFF80)
    return bf16.tobytes()


def _decode_to_f32(blob: bytes | bytearray | memoryview, shape_str: str, dtype: str | None, *, allow_neg_inf: bool = False, neg_inf_mask: Any = None) -> np.ndarray:
    if not allow_neg_inf:
        arr = unpack_logits(blob, shape_str, dtype=dtype, out_dtype=np.float32)
    else:
        if not isinstance(blob, (bytes, bytearray, memoryview)):
            raise TypeError(f"teacher_logits must be bytes-like, got {type(blob).__name__}")
        target_dtype = _default_logits_dtype() if dtype is None else str(dtype)
        if target_dtype not in VALID_CONCRETE_DTYPES:
            raise ValueError(f"Unsupported storage dtype {target_dtype!r}; expected {sorted(VALID_CONCRETE_DTYPES)}")
        shape = _parse_shape(shape_str)
        count = math.prod(shape)
        itemsize = 4 if target_dtype == "float32" else 2
        view = memoryview(blob)
        if view.nbytes != count * itemsize:
            raise ValueError(f"teacher_logits byte length mismatch: expected {count * itemsize}, got {view.nbytes}")
        if count == 0:
            arr = np.empty(shape, dtype=np.float32)
        elif target_dtype == "float32":
            arr = np.frombuffer(view, dtype="<f4").astype(np.float32, copy=True).reshape(shape)
        elif target_dtype == "float16":
            arr = np.frombuffer(view, dtype="<f2").astype(np.float32, copy=True).reshape(shape)
        else:
            u32 = np.frombuffer(view, dtype="<u2").astype("<u4") << np.uint32(16)
            arr = u32.view("<f4").astype(np.float32, copy=True).reshape(shape)
        if arr.size > 0 and not bool(np.all(np.isfinite(arr) | np.isneginf(arr))):
            raise ValueError("teacher_logits decoded bytes contain NaN or +Inf values")
    if neg_inf_mask is not None:
        mask_arr = _decode_neg_inf_mask(neg_inf_mask, arr.size)
        if bool(np.any(mask_arr)):
            if not arr.flags.writeable:
                arr = arr.copy()
            arr.ravel()[mask_arr] = -np.inf
    return arr


def _validate_mix(mix: ReplayMixConfig) -> tuple[float, float, float]:
    w = tuple(require_finite_float(getattr(mix, k), f"replay_mix.{k}", minimum=0.0) for k in ("new_and_corrections", "mini_world_current", "older_levels_review"))
    if sum(w) <= 0.0:
        raise ValueError(f"replay_mix weights must have positive sum, got {w}")
    return (w[0], w[1], w[2])


def _resolve_memory_config(cfg: EffectiveConfig | ModelConfig | MemoryConfig | None, store: MemoryStore) -> MemoryConfig:
    if isinstance(cfg, MemoryConfig):
        return cfg
    if isinstance(cfg, (EffectiveConfig, ModelConfig)):
        return cfg.memory
    if cfg is None:
        sc = getattr(store, "memory_config", None)
        return sc if isinstance(sc, MemoryConfig) else get_default_model_config().memory
    raise TypeError(f"Expected EffectiveConfig, ModelConfig, MemoryConfig, or None; got {type(cfg).__name__}")


def _slice_heads_views(unpacked: np.ndarray | torch.Tensor, heads_manifest: Mapping[str, Sequence[int]]) -> dict[str, np.ndarray | torch.Tensor]:
    """Slice multi-head views from a single already-unpacked array/tensor (zero extra copy)."""
    if not heads_manifest:
        raise ValueError("heads_manifest must be non-empty")
    is_t = isinstance(unpacked, torch.Tensor)
    flat: Any = unpacked.reshape(-1) if is_t else unpacked.ravel()
    total = int(flat.numel()) if is_t else int(flat.size)
    out: dict[str, np.ndarray | torch.Tensor] = {}
    offset = 0
    for key in sorted(heads_manifest.keys()):
        raw_shape = heads_manifest[key]
        if not raw_shape or not all(is_strict_int(d) and d >= 0 for d in raw_shape):
            raise ValueError(f"Invalid shape for head {key!r}: {raw_shape!r}")
        shape = tuple(int(d) for d in raw_shape)
        count = math.prod(shape)
        if offset + count > total:
            raise ValueError(f"Multi-head teacher logits truncated at head {key!r}")
        out[key] = flat[offset : offset + count].reshape(shape)
        offset += count
    if offset != total:
        raise ValueError(f"Multi-head manifest size {offset} != unpacked element count {total}")
    return out


@dataclass(frozen=True)
class TitansSurpriseWeights:
    """Non-negative weights for gradient-free Wake surprise (§4.3(5))."""

    w_known: float = 0.30
    w_consistent: float = 0.25
    w_delta: float = 0.25
    w_corrected: float = 0.20
    eps: float = 1e-6

    def __post_init__(self) -> None:
        for name in ("w_known", "w_consistent", "w_delta", "w_corrected"):
            object.__setattr__(self, name, require_finite_float(getattr(self, name), name, minimum=0.0))
        object.__setattr__(self, "eps", require_finite_float(self.eps, "eps", minimum=0.0, exclusive_min=True))


def compute_raw_surprise(*, p_known: float, p_consistent: float, delta_error_ratio: float = 0.0, corrected: bool = False, weights: TitansSurpriseWeights | None = None) -> float:
    """Compute exact §4.3(5) gradient-free Wake surprise ``u_t`` (clamps probs to ``[0, 1]``)."""
    if not isinstance(corrected, (bool, np.bool_)):
        raise ValueError(f"corrected must be bool, got {type(corrected).__name__} ({corrected!r})")
    w = weights if weights is not None else TitansSurpriseWeights()
    pk = min(1.0, max(0.0, require_finite_float(p_known, "p_known")))
    pc = min(1.0, max(0.0, require_finite_float(p_consistent, "p_consistent")))
    dr = max(0.0, require_finite_float(delta_error_ratio, "delta_error_ratio"))
    return float(w.w_known * (1.0 - pk) + w.w_consistent * (1.0 - pc) + w.w_delta * dr + (w.w_corrected if bool(corrected) else 0.0))


def compute_delta_error_ratio(v_t: SingleLogitsInput, s_dec_k_t: SingleLogitsInput, eps: float = 1e-6, *, dim: int | None = -1) -> float:
    """Gradient-free ``||v_t - S_dec k_t||_2 / (||v_t||_2 + eps)`` in float32 (``dim=-1`` head-mean; ``None`` flat)."""
    eps_f = require_finite_float(eps, "eps", minimum=0.0, exclusive_min=True)
    if isinstance(v_t, torch.Tensor) and isinstance(s_dec_k_t, torch.Tensor):
        if v_t.dtype == torch.bool or v_t.is_complex() or s_dec_k_t.dtype == torch.bool or s_dec_k_t.is_complex():
            raise ValueError("v_t and s_dec_k_t must be real-valued numeric tensors")
        if tuple(v_t.shape) != tuple(s_dec_k_t.shape):
            raise ValueError(f"Shape mismatch: {tuple(v_t.shape)} vs {tuple(s_dec_k_t.shape)}")
        if v_t.numel() == 0:
            return 0.0
        with torch.no_grad():
            vf, sf = v_t.detach().float(), s_dec_k_t.detach().to(device=v_t.device, dtype=torch.float32)
            if not (bool(torch.isfinite(vf).all()) and bool(torch.isfinite(sf).all())):
                raise ValueError("v_t and s_dec_k_t must be finite")
            diff = vf - sf
            if vf.ndim == 0:
                return float((diff.abs() / (vf.abs() + eps_f)).item())
            num = torch.linalg.vector_norm(diff) if dim is None else torch.linalg.vector_norm(diff, dim=dim)
            den = torch.linalg.vector_norm(vf) if dim is None else torch.linalg.vector_norm(vf, dim=dim)
            return float((num / (den + eps_f)).mean().item())
    va, sa = _to_cpu_array(v_t, label="v_t"), _to_cpu_array(s_dec_k_t, label="s_dec_k_t")
    if va.shape != sa.shape:
        raise ValueError(f"Shape mismatch: {va.shape} vs {sa.shape}")
    if va.size == 0:
        return 0.0
    da = va - sa
    if va.ndim == 0:
        return float(abs(float(da)) / (abs(float(va)) + eps_f))
    num_a = np.linalg.norm(da.ravel()) if dim is None else np.linalg.norm(da, axis=dim)
    den_a = np.linalg.norm(va.ravel()) if dim is None else np.linalg.norm(va, axis=dim)
    return float(np.mean(num_a / (den_a + eps_f)))


def compute_sampling_probabilities(surprises: Sequence[float] | SingleLogitsInput, *, alpha: float = 0.6, eps: float = 1e-4) -> np.ndarray:
    """Return prioritized distribution ``(u_i + eps)^alpha / sum_j (u_j + eps)^alpha`` (float64)."""
    a = require_finite_float(alpha, "alpha", minimum=0.0)
    e = require_finite_float(eps, "eps", minimum=0.0)
    arr = _to_cpu_array(surprises, label="surprises", np_dtype=np.float64)
    if arr.ndim != 1:
        raise ValueError(f"surprises must be 1D, got shape {arr.shape}")
    if arr.size == 0:
        return np.empty((0,), dtype=np.float64)
    if np.any(arr < 0.0):
        raise ValueError("surprises must be non-negative")
    if a == 0.0:
        return np.full(arr.shape, 1.0 / arr.size, dtype=np.float64)
    weights = np.power(arr + e, a)
    total = float(weights.sum())
    return weights / total if (math.isfinite(total) and total > 0.0) else np.full(arr.shape, 1.0 / arr.size, dtype=np.float64)


def pack_teacher_logits(logits: SingleLogitsInput, *, dtype: str | None = None, allow_neg_inf: bool = False) -> tuple[bytes, str, str]:
    """Detach and pack teacher logits (default: finite pre-mask logits; set ``allow_neg_inf=True`` for grammar masks)."""
    arr = _to_cpu_array(logits, label="teacher_logits", allow_neg_inf=allow_neg_inf)
    if not allow_neg_inf:
        return pack_logits(arr, dtype=dtype)
    if arr.ndim < 1:
        raise ValueError(f"teacher_logits must have ndim >= 1, got shape {arr.shape}")
    target_dtype = _default_logits_dtype() if dtype is None else str(dtype)
    blob = _encode_f32_allow_neginf(arr, target_dtype, label="teacher_logits")
    return blob, ",".join(str(d) for d in arr.shape), target_dtype


def _as_out(arr: np.ndarray, *, as_torch: bool, device: torch.device | str | None) -> np.ndarray | torch.Tensor:
    if not as_torch:
        return arr
    t = torch.from_numpy(np.ascontiguousarray(arr, dtype=np.float32))
    return t.to(device=device) if device is not None else t


def unpack_teacher_logits(blob: bytes | bytearray | memoryview, shape_str: str, dtype: str | None = None, *, allow_neg_inf: bool = False, neg_inf_mask: Any = None, as_torch: bool = False, device: torch.device | str | None = None) -> np.ndarray | torch.Tensor:
    """Unpack stored teacher logits BLOB into contiguous float32 NumPy array or Torch tensor."""
    arr = _decode_to_f32(blob, shape_str, dtype, allow_neg_inf=allow_neg_inf, neg_inf_mask=neg_inf_mask)
    return _as_out(arr, as_torch=as_torch, device=device)


def pack_teacher_logits_dict(logits_map: Mapping[str, SingleLogitsInput], *, dtype: str | None = None, allow_neg_inf: bool = False) -> tuple[tuple[bytes, str, str], dict[str, list[int]]]:
    """Pack a multi-head ``{name: logits}`` mapping into a flat BLOB + ``{name: shape}`` manifest."""
    if not logits_map:
        raise ValueError("logits_map must be non-empty")
    chunks, manifest = [], {}
    for key in sorted(logits_map.keys()):
        if not isinstance(key, str) or not key:
            raise ValueError(f"Head name must be a non-empty str, got {key!r}")
        arr = _to_cpu_array(logits_map[key], label=f"teacher_logits[{key!r}]", allow_neg_inf=allow_neg_inf)
        if arr.ndim < 1:
            raise ValueError(f"teacher_logits[{key!r}] must have ndim >= 1, got {arr.shape}")
        manifest[key] = [int(d) for d in arr.shape]
        chunks.append(arr.ravel())
    flat = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
    return pack_teacher_logits(flat, dtype=dtype, allow_neg_inf=allow_neg_inf), manifest


def unpack_teacher_logits_dict(blob: bytes | bytearray | memoryview, shape_str: str, heads_manifest: Mapping[str, Sequence[int]], dtype: str | None = None, *, allow_neg_inf: bool = False, neg_inf_mask: Any = None, as_torch: bool = False, device: torch.device | str | None = None) -> dict[str, np.ndarray | torch.Tensor]:
    """Unpack a flat multi-head BLOB once and return sliced views per head."""
    unpacked = unpack_teacher_logits(blob, shape_str, dtype=dtype, allow_neg_inf=allow_neg_inf, neg_inf_mask=neg_inf_mask, as_torch=as_torch, device=device)
    return _slice_heads_views(unpacked, heads_manifest)


@dataclass
class ReplayRecord:
    """Typed view of a ``user_mem.replay_buffer`` row with optional unpacked DER++ teacher logits."""

    row_id: int
    bucket: str
    level: int
    priority: float
    surprise_score: float
    payload: dict[str, Any]
    teacher_logits: np.ndarray | torch.Tensor | None = None
    teacher_logits_heads: dict[str, np.ndarray | torch.Tensor] | None = None
    teacher_logits_shape: str = ""
    teacher_logits_dtype: str = ""
    episode_id: int | None = None
    archived: bool = False
    created_tick: int = 0

    @property
    def item_id(self) -> int:
        return self.row_id

    @classmethod
    def from_row(cls, row: Mapping[str, Any], *, unpack_teacher: bool = True, as_torch: bool = False, device: torch.device | str | None = None) -> ReplayRecord:
        payload = copy.deepcopy(dict(row.get("payload") or {}))
        blob = row.get("teacher_logits")
        shape_str = "" if blob is None else str(row.get("teacher_logits_shape") or "")
        dtype_str = "" if blob is None else str(row.get("teacher_logits_dtype") or "")
        logits = heads = None
        if unpack_teacher and blob is not None and shape_str:
            neg_mask = payload.get(TEACHER_NEGINF_MASK_KEY)
            # Single unpack shared between flat `teacher_logits` and sliced `teacher_logits_heads` views.
            logits = unpack_teacher_logits(blob, shape_str, dtype=dtype_str or None, neg_inf_mask=neg_mask, as_torch=as_torch, device=device)
            manifest = payload.get(TEACHER_HEADS_KEY)
            if isinstance(manifest, Mapping) and manifest:
                heads = _slice_heads_views(logits, manifest)
        ep = row.get("episode_id")
        return cls(int(row["item_id"]), str(row["bucket"]), int(row.get("level", 0)), float(row["priority"]), float(row["surprise_score"]), payload, logits, heads, shape_str, dtype_str, None if ep is None else int(ep), bool(row.get("archived", 0)), int(row.get("created_tick", 0)))


def bucket_counts(records: Sequence[ReplayRecord]) -> dict[str, int]:
    """Return per-bucket counts over ``VALID_REPLAY_BUCKETS`` (sums to ``len(records)``)."""
    counts = {b: 0 for b in sorted(VALID_REPLAY_BUCKETS)}
    for rec in records:
        counts[rec.bucket] = counts.get(rec.bucket, 0) + 1
    return counts


def mix_group_counts(records: Sequence[ReplayRecord], *, current_level: int | None = None) -> dict[str, int]:
    """Return 40/40/20 replay-mix group counts matching ``MemoryStore.sample_replay_mix``."""
    out = {"new_and_corrections": 0, "mini_world_current": 0, "older_levels_review": 0}
    lvl = None if current_level is None else require_strict_int(current_level, "current_level")
    for rec in records:
        if rec.bucket in {"new", "correction"}:
            out["new_and_corrections"] += 1
        elif rec.bucket == "mini_world" and (lvl is None or rec.level == lvl):
            out["mini_world_current"] += 1
        elif rec.bucket == "review" or (rec.bucket == "mini_world" and lvl is not None and rec.level < lvl):
            out["older_levels_review"] += 1
        else:
            out["other"] = out.get("other", 0) + 1
    return out


class PrioritizedReplayManager:
    """Gradient-free Wake surprise logger & 40/40/20 prioritized Sleep/DER++ replay manager."""

    def __init__(self, store: MemoryStore, cfg: EffectiveConfig | ModelConfig | MemoryConfig | None = None, *, surprise_weights: TitansSurpriseWeights | None = None, initial_ema_surprise: float | None = 0.0) -> None:
        self.store = store
        mc = self.memory_config = _resolve_memory_config(cfg, store)
        self.replay_mix, self.der_pp_config = mc.replay_mix, mc.der_pp
        self.priority_alpha, self.correction_priority_boost = float(mc.replay_priority_alpha), float(mc.correction_priority_boost)
        self.surprise_momentum, self.embed_storage_dtype = float(mc.surprise_momentum), str(mc.retrieval.embed_storage_dtype)
        self.surprise_weights = surprise_weights if surprise_weights is not None else TitansSurpriseWeights()
        self._ema_surprise: float | None = None if initial_ema_surprise is None else require_finite_float(initial_ema_surprise, "initial_ema_surprise", minimum=0.0)

    @property
    def ema_surprise(self) -> float:
        return 0.0 if self._ema_surprise is None else self._ema_surprise

    def reset_surprise_momentum(self, value: float | None = 0.0) -> None:
        """Reset running Wake surprise momentum (``None`` seeds next item directly from raw)."""
        self._ema_surprise = None if value is None else require_finite_float(value, "value", minimum=0.0)

    def save_ema_surprise(self, *, session_id: str = _DEFAULT_EMA_SESSION) -> float | None:
        """Persist running Wake surprise EMA into ``user_mem.sessions`` metadata (schema-safe)."""
        existing = self.store.get_session(session_id)
        meta = dict(existing["metadata"]) if (existing and isinstance(existing.get("metadata"), Mapping)) else {}
        meta[_EMA_META_KEY] = self._ema_surprise
        self.store.upsert_session(session_id, metadata=meta)
        return self._ema_surprise

    def load_ema_surprise(self, *, session_id: str = _DEFAULT_EMA_SESSION, default: float | None = None) -> float | None:
        """Restore Wake surprise EMA from ``user_mem.sessions`` metadata (or apply *default*)."""
        row = self.store.get_session(session_id)
        meta = row.get("metadata") if row is not None else None
        if isinstance(meta, Mapping) and _EMA_META_KEY in meta:
            raw = meta[_EMA_META_KEY]
            self._ema_surprise = None if raw is None else require_finite_float(raw, "ema_surprise", minimum=0.0)
            return self._ema_surprise
        if default is not None:
            self._ema_surprise = require_finite_float(default, "default", minimum=0.0)
            return self._ema_surprise
        return None

    def _compute_priority(self, surprise: float, *, is_correction: bool) -> float:
        base = (surprise + self.surprise_weights.eps) ** self.priority_alpha
        return float(base * self.correction_priority_boost if is_correction else base)

    def _pack_for_store(self, arr: np.ndarray, payload_copy: dict[str, Any], dtype: str) -> tuple[bytes, str, str]:
        """Store finite BLOB in SQLite (compatible with M1 ``unpack_logits``) + compact ``-inf`` bitmask."""
        neg_inf = np.isneginf(arr)
        if bool(np.any(neg_inf)):
            payload_copy[TEACHER_NEGINF_MASK_KEY] = _encode_neg_inf_mask(neg_inf)
            safe = np.where(neg_inf, np.float32(0.0), arr)
            return pack_logits(safe, dtype=dtype)
        payload_copy.pop(TEACHER_NEGINF_MASK_KEY, None)
        return pack_logits(arr, dtype=dtype)

    def _prepare_teacher(self, teacher_logits: TeacherLogitsInput | None, payload_copy: dict[str, Any], dtype: str, *, allow_neg_inf: bool) -> tuple[bytes, str, str] | None:
        if teacher_logits is None:
            return None
        if isinstance(teacher_logits, Mapping):
            if not teacher_logits:
                raise ValueError("logits_map must be non-empty")
            chunks, manifest = [], {}
            for key in sorted(teacher_logits.keys()):
                if not isinstance(key, str) or not key:
                    raise ValueError(f"Head name must be a non-empty str, got {key!r}")
                arr = _to_cpu_array(teacher_logits[key], label=f"teacher_logits[{key!r}]", allow_neg_inf=allow_neg_inf)
                if arr.ndim < 1:
                    raise ValueError(f"teacher_logits[{key!r}] must have ndim >= 1, got {arr.shape}")
                manifest[key] = [int(d) for d in arr.shape]
                chunks.append(arr.ravel())
            payload_copy[TEACHER_HEADS_KEY] = manifest
            flat = np.concatenate(chunks, axis=0) if len(chunks) > 1 else chunks[0]
            return self._pack_for_store(flat, payload_copy, dtype)
        if isinstance(teacher_logits, tuple) and len(teacher_logits) == 3 and isinstance(teacher_logits[0], (bytes, bytearray, memoryview)):
            raw_b, shp, dt = teacher_logits[0], str(teacher_logits[1]), str(teacher_logits[2])
            if allow_neg_inf:
                decoded = _decode_to_f32(raw_b, shp, dt, allow_neg_inf=True)
                if bool(np.any(np.isneginf(decoded))):
                    return self._pack_for_store(decoded, payload_copy, dt)
            return (bytes(raw_b), shp, dt)
        arr = _to_cpu_array(teacher_logits, label="teacher_logits", allow_neg_inf=allow_neg_inf)
        return self._pack_for_store(arr, payload_copy, dtype)

    def record_wake_item(self, payload: Mapping[str, Any], *, bucket: str = "new", level: int = 0, episode_id: int | None = None, created_tick: int = 0, p_known: float = 1.0, p_consistent: float = 1.0, delta_error_ratio: float = 0.0, corrected: bool = False, raw_surprise: float | None = None, teacher_logits: TeacherLogitsInput | None = None, teacher_logits_dtype: str | None = None, allow_neg_inf: bool = False, priority: float | None = None, use_momentum: bool = True, archived: bool = False) -> ReplayRecord:
        """Insert a Wake/DER++ replay item atomically (0 backward) with Titans surprise priority.

        ``teacher_logits`` defaults to pre-mask finite logits (``allow_neg_inf=False``); pass
        ``allow_neg_inf=True`` to preserve grammar-masked ``-inf`` entries via ``_teacher_neg_inf_mask``.
        """
        if bucket not in VALID_REPLAY_BUCKETS:
            raise ValueError(f"Invalid bucket {bucket!r}; expected {sorted(VALID_REPLAY_BUCKETS)}")
        if not isinstance(corrected, (bool, np.bool_)):
            raise ValueError(f"corrected must be bool, got {type(corrected).__name__}")
        lvl = require_strict_int(level, "level")
        tick = require_strict_int(created_tick, "created_tick")
        if episode_id is not None:
            require_strict_int(episode_id, "episode_id")
        is_corr = (bucket == "correction") or bool(corrected)
        with torch.no_grad():
            raw_u = require_finite_float(raw_surprise, "raw_surprise", minimum=0.0) if raw_surprise is not None else compute_raw_surprise(p_known=p_known, p_consistent=p_consistent, delta_error_ratio=delta_error_ratio, corrected=bool(corrected), weights=self.surprise_weights)
            smoothed = self.store.smooth_surprise(raw_u, self._ema_surprise, momentum=self.surprise_momentum) if use_momentum else raw_u
            prio = self._compute_priority(smoothed, is_correction=is_corr) if priority is None else require_finite_float(priority, "priority", minimum=0.0)
            rdt = self.embed_storage_dtype if teacher_logits_dtype is None else str(teacher_logits_dtype)
            payload_copy = copy.deepcopy(dict(payload))
            if is_corr:
                payload_copy[_CORRECTED_KEY] = True
            packed = self._prepare_teacher(teacher_logits, payload_copy, rdt, allow_neg_inf=allow_neg_inf)
            with self.store.transaction():
                item_id = self.store.add_replay_item(payload_copy, episode_id=episode_id, bucket=bucket, level=lvl, surprise_score=smoothed, prev_surprise=None, teacher_logits=packed, teacher_logits_dtype=rdt, priority=prio, archived=archived, created_tick=tick)
            if use_momentum:
                self._ema_surprise = smoothed
            return ReplayRecord(item_id, bucket, lvl, prio, smoothed, payload_copy, None, None, packed[1] if packed else "", packed[2] if packed else "", episode_id, bool(archived), tick)

    def record_correction(self, lang: str, bad_text: str, fixed_text: str, *, payload: Mapping[str, Any] | None = None, session_id: str | None = None, episode_id: int | None = None, note: str = "", level: int = 0, tick: int = 0, p_known: float = 0.0, p_consistent: float = 0.0, delta_error_ratio: float = 0.0, raw_surprise: float | None = None, teacher_logits: TeacherLogitsInput | None = None, teacher_logits_dtype: str | None = None, allow_neg_inf: bool = False, priority: float | None = None, use_momentum: bool = True, simpo_metadata: Mapping[str, Any] | None = None) -> tuple[int, ReplayRecord]:
        """Atomically record a ``/fix`` correction + boosted ``correction`` replay item (incl. SimPO)."""
        bad_nfc, fixed_nfc, prev_ema = normalize_nfc(bad_text), normalize_nfc(fixed_text), self._ema_surprise
        try:
            with self.store.transaction():
                corr_id = self.store.add_correction(lang, bad_nfc, fixed_nfc, session_id=session_id, episode_id=episode_id, note=note, tick=tick, applied=0)
                merged = copy.deepcopy(dict(payload)) if payload is not None else {}
                merged.update({"correction_id": corr_id, "lang": str(lang).strip().upper(), "bad_text": bad_nfc, "fixed_text": fixed_nfc, "y_w": fixed_nfc, "y_l": bad_nfc})
                if note:
                    merged["note"] = normalize_nfc(note)
                if simpo_metadata is not None:
                    merged["simpo"] = copy.deepcopy(dict(simpo_metadata))
                rec = self.record_wake_item(merged, bucket="correction", level=level, episode_id=episode_id, created_tick=tick, p_known=p_known, p_consistent=p_consistent, delta_error_ratio=delta_error_ratio, corrected=True, raw_surprise=raw_surprise, teacher_logits=teacher_logits, teacher_logits_dtype=teacher_logits_dtype, allow_neg_inf=allow_neg_inf, priority=priority, use_momentum=use_momentum)
        except Exception:
            self._ema_surprise = prev_ema
            raise
        return corr_id, rec

    def sample_mix(self, batch_size: int, *, current_level: int | None = None, seed: int | None = None, rng: random.Random | None = None, mix_override: ReplayMixConfig | None = None, include_archived: bool = False, prioritized: bool = True, unpack_teacher: bool = True, as_torch: bool = False, device: torch.device | str | None = None) -> list[ReplayRecord]:
        """Sample a prioritized Sleep/DER++ batch via two-phase store sampling (never leaks ``level > current_level``)."""
        bsz = require_strict_int(batch_size, "batch_size", minimum=0)
        lvl = None if current_level is None else require_strict_int(current_level, "current_level")
        if bsz == 0:
            return []
        eff_mix = self.replay_mix if mix_override is None else mix_override
        weights = _validate_mix(eff_mix)
        mix_arg = None if eff_mix == self.store.memory_config.replay_mix else weights
        rows = self.store.sample_replay_mix(bsz, current_level=lvl, seed=seed, rng=rng, include_archived=include_archived, prioritized=prioritized, mix_weights=mix_arg)
        return [ReplayRecord.from_row(r, unpack_teacher=unpack_teacher, as_torch=as_torch, device=device) for r in rows]

    @staticmethod
    def bucket_counts(records: Sequence[ReplayRecord]) -> dict[str, int]:
        return bucket_counts(records)

    @staticmethod
    def mix_group_counts(records: Sequence[ReplayRecord], *, current_level: int | None = None) -> dict[str, int]:
        return mix_group_counts(records, current_level=current_level)

    def update_priorities(self, updates: Mapping[int, float], *, is_surprise: bool = False, use_momentum: bool = True) -> dict[int, float]:
        """Atomically update priorities (or Titans-smoothed surprises), preserving 3.0x correction boost."""
        if not updates:
            return {}
        validated = [(require_strict_int(raw_id, "item_id"), require_finite_float(raw_val, f"updates[{raw_id}]", minimum=0.0)) for raw_id, raw_val in updates.items()]
        result: dict[int, float] = {}
        with self.store.transaction():
            for item_id, val in validated:
                if not is_surprise:
                    result[item_id] = self.store.update_replay_priority(item_id, priority=val)
                else:
                    meta = self.store.get_replay_item_meta(item_id)
                    if meta is None:
                        raise KeyError(f"Replay item {item_id} not found")
                    smoothed = self.store.smooth_surprise(val, float(meta["surprise_score"]) if use_momentum else None, momentum=self.surprise_momentum)
                    payload = meta.get("payload")
                    is_corr = str(meta["bucket"]) == "correction" or (isinstance(payload, Mapping) and bool(payload.get(_CORRECTED_KEY)))
                    prio = self._compute_priority(smoothed, is_correction=is_corr)
                    result[item_id] = self.store.update_replay_priority(item_id, priority=prio, surprise_score=smoothed, use_momentum=False)
        return result

    def mark_corrections_applied(self, correction_ids: Sequence[int] | int, *, applied: bool = True) -> int:
        """Atomically mark one or more ``/fix`` corrections as applied (or pending)."""
        ids: int | list[int] = int(correction_ids) if is_strict_int(correction_ids) else _chk_ids(correction_ids, "correction_ids")
        if isinstance(ids, list) and not ids:
            return 0
        with self.store.transaction():
            return self.store.mark_correction_applied(ids, applied=applied)

    def archive_consolidated(self, *, replay_ids: Sequence[int] | None = None, max_created_tick: int | None = None, bucket: str | None = None, episode_ids: Sequence[int] | None = None, session_id: str | None = None, max_episode_tick: int | None = None, archived: bool = True) -> dict[str, int]:
        """Atomically archive consolidated replay items and/or episodes inside one transaction."""
        r_ids = None if replay_ids is None else _chk_ids(replay_ids, "replay_ids")
        e_ids = None if episode_ids is None else _chk_ids(episode_ids, "episode_ids")
        has_r = r_ids is not None or max_created_tick is not None or bucket is not None
        has_e = e_ids is not None or session_id is not None or max_episode_tick is not None
        if not has_r and not has_e:
            return {"replay_archived": 0, "episodes_archived": 0}
        with self.store.transaction():
            r_cnt = self.store.archive_replay_items(r_ids, max_created_tick=max_created_tick, bucket=bucket, archived=archived) if has_r else 0
            e_cnt = self.store.archive_episodes(e_ids, session_id=session_id, max_tick=max_episode_tick, archived=archived) if has_e else 0
        return {"replay_archived": r_cnt, "episodes_archived": e_cnt}

    def purge_archived(self, *, max_created_tick: int | None = None, bucket: str | None = None) -> int:
        """Permanently delete archived replay rows to reclaim teacher_logits BLOB storage."""
        tick = None if max_created_tick is None else require_strict_int(max_created_tick, "max_created_tick")
        return self.store.purge_archived_replay_items(max_created_tick=tick, bucket=bucket)
