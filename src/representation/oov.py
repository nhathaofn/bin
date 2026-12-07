"""UTF-8 byte-stream OOV encoder, Unicode NFC/Vietnamese helpers, and Soft Lexicon Lattice types.

Follows the §4.2 Tensor Contract in ``docs/AI_RESEARCH_FOUNDATIONS.md``:
- ``PAD_ID = 0``
- raw UTF-8 bytes ``1..255`` (NUL byte ``0x00`` mapped to ``UNK_ID``)
- ``BOS_ID = 256``, ``EOS_ID = 257``, ``UNK_ID = 258``
- ``BYTE_VOCAB_SIZE = 259``
- Soft Lexicon Lattice cap ``MAX_LATTICE_CANDIDATES = 3`` (``A <= 3``).
"""

from __future__ import annotations

import functools
import unicodedata
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, overload

import numpy as np

from src.config import ModelConfig, auto_select_hardware_profile, load_model_config
from src.representation.graph import Lang, PosTag

# ---------------------------------------------------------------------------
# Byte vocabulary & lattice constants (§4.2 Tensor Contract)
# ---------------------------------------------------------------------------

PAD_ID: int = 0
BOS_ID: int = 256
EOS_ID: int = 257
UNK_ID: int = 258
BYTE_VOCAB_SIZE: int = 259

MAX_LATTICE_CANDIDATES: int = 3

_VI_STROKE_TRANSLATE = str.maketrans({"đ": "d", "Đ": "D"})


# ---------------------------------------------------------------------------
# Cached config helpers (always read via src/config.py)
# ---------------------------------------------------------------------------


@functools.lru_cache(maxsize=1)
def _default_model_config() -> ModelConfig:
    return load_model_config()


def _default_max_oov_bytes() -> int:
    return _default_model_config().structure.max_oov_bytes


def _default_concept_vec_dim() -> int:
    cfg = _default_model_config()
    return cfg.presets[cfg.active.preset].concept_vec_dim


def default_max_surface_len(profile_name: str | None = None) -> int:
    """Return ``max_surface_len`` from the requested or default hardware profile in config."""
    cfg = _default_model_config()
    name = profile_name or cfg.active.hardware_profile
    if name == "auto":
        name = auto_select_hardware_profile(cfg.hardware_profiles, cuda_available=False)
    if name not in cfg.hardware_profiles:
        raise ValueError(f"Unknown hardware profile: {name!r}")
    return cfg.hardware_profiles[name].max_surface_len


def _is_strict_int(val: Any) -> bool:
    return isinstance(val, int) and not isinstance(val, bool)


# ---------------------------------------------------------------------------
# Unicode NFC & Vietnamese accent helpers
# ---------------------------------------------------------------------------


def normalize_nfc(text: str) -> str:
    """Normalize *text* to Unicode Canonical Composition (NFC)."""
    return unicodedata.normalize("NFC", text)


def strip_vi_accents(text: str) -> str:
    """Strip Vietnamese tone/diacritic marks while mapping ``đ -> d`` and ``Đ -> D``."""
    decomposed = unicodedata.normalize("NFD", text)
    no_marks = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", no_marks.translate(_VI_STROKE_TRANSLATE))


# ---------------------------------------------------------------------------
# UTF-8 byte stream encode / decode
# ---------------------------------------------------------------------------


def encode_token_bytes(
    token: str,
    max_oov_bytes: int | None = None,
    *,
    add_bos_eos: bool = True,
) -> np.ndarray:
    """Encode a single token into a fixed-width ``[C_byte]`` ``int16`` UTF-8 byte vector."""
    c_byte = _default_max_oov_bytes() if max_oov_bytes is None else max_oov_bytes
    if not _is_strict_int(c_byte) or c_byte < 1:
        raise ValueError(f"max_oov_bytes must be an integer >= 1, got {c_byte!r}")

    arr = np.full((c_byte,), PAD_ID, dtype=np.int16)
    raw = normalize_nfc(token).encode("utf-8", errors="replace")
    mapped = [UNK_ID if b == 0 else b for b in raw]

    if add_bos_eos:
        arr[0] = BOS_ID
        if c_byte == 1:
            return arr
        if c_byte == 2:
            arr[1] = EOS_ID
            return arr
        payload = mapped[: c_byte - 2]
        if payload:
            arr[1 : 1 + len(payload)] = payload
        arr[1 + len(payload)] = EOS_ID
    else:
        payload = mapped[:c_byte]
        if payload:
            arr[: len(payload)] = payload

    return arr


def encode_sequence_bytes(
    tokens: Sequence[str],
    max_surface_len: int | None = None,
    max_oov_bytes: int | None = None,
    *,
    add_bos_eos: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Encode a token sequence into ``(surf_bytes [L, C_byte] int16, surf_mask [L] bool)``.

    When *max_surface_len* is ``None``, ``L`` defaults to ``len(tokens)``; otherwise the
    sequence is padded or truncated to ``max_surface_len``.
    """
    c_byte = _default_max_oov_bytes() if max_oov_bytes is None else max_oov_bytes
    if not _is_strict_int(c_byte) or c_byte < 1:
        raise ValueError(f"max_oov_bytes must be an integer >= 1, got {c_byte!r}")

    seq_len = len(tokens) if max_surface_len is None else max_surface_len
    if not _is_strict_int(seq_len) or seq_len < 0:
        raise ValueError(f"max_surface_len must be an integer >= 0, got {seq_len!r}")

    surf_bytes = np.full((seq_len, c_byte), PAD_ID, dtype=np.int16)
    surf_mask = np.zeros((seq_len,), dtype=np.bool_)

    n_valid = min(len(tokens), seq_len)
    for i in range(n_valid):
        surf_bytes[i] = encode_token_bytes(
            tokens[i],
            max_oov_bytes=c_byte,
            add_bos_eos=add_bos_eos,
        )
        surf_mask[i] = True

    return surf_bytes, surf_mask


def _trim_trailing_incomplete_utf8(data: bytes) -> bytes:
    """Drop only a valid truncated trailing UTF-8 multi-byte prefix; leave invalid bytes intact."""
    n = len(data)
    if n == 0:
        return data
    idx = n - 1
    while idx >= 0 and (data[idx] & 0xC0) == 0x80:
        idx -= 1
    if idx < 0:
        return data
    cont_count = n - 1 - idx
    lead = data[idx]
    if 0xC2 <= lead <= 0xDF:
        if cont_count == 0:
            return data[:idx]
        return data
    if 0xE0 <= lead <= 0xEF:
        if cont_count < 2:
            if cont_count == 1:
                b1 = data[idx + 1]
                if (lead == 0xE0 and b1 < 0xA0) or (lead == 0xED and b1 >= 0xA0):
                    return data
            return data[:idx]
        return data
    if 0xF0 <= lead <= 0xF4:
        if cont_count < 3:
            if cont_count >= 1:
                b1 = data[idx + 1]
                if (lead == 0xF0 and b1 < 0x90) or (lead == 0xF4 and b1 > 0x8F):
                    return data
            return data[:idx]
        return data
    return data


def decode_token_bytes(arr: np.ndarray | Sequence[int]) -> str:
    """Decode a 1D byte-ID array produced by :func:`encode_token_bytes` back to UTF-8 ``str``.

    Strips ``PAD_ID`` / ``BOS_ID`` / ``EOS_ID``. Safely trims an incomplete trailing UTF-8
    multi-byte prefix caused by byte truncation, while decoding mid-stream or genuinely
    invalid UTF-8 bytes with ``errors="replace"`` (``U+FFFD``).
    """
    raw_arr = np.asarray(arr)
    if raw_arr.ndim != 1:
        raise ValueError(f"Expected 1D byte-ID array, got shape {raw_arr.shape}")

    parts: list[str] = []
    buf = bytearray()

    for item in raw_arr.tolist():
        if not _is_strict_int(item):
            raise ValueError(f"Byte-ID entries must be integers, got {item!r}")
        if item < 0 or item >= BYTE_VOCAB_SIZE:
            raise ValueError(f"Byte-ID {item} out of valid range [0, {BYTE_VOCAB_SIZE})")
        if item in (PAD_ID, BOS_ID):
            continue
        if item == EOS_ID:
            break
        if item == UNK_ID:
            if buf:
                parts.append(bytes(buf).decode("utf-8", errors="replace"))
                buf.clear()
            parts.append("\ufffd")
        else:
            buf.append(item)

    if buf:
        trimmed = _trim_trailing_incomplete_utf8(bytes(buf))
        parts.append(trimmed.decode("utf-8", errors="replace"))

    return "".join(parts)


def is_oov_token(candidates: Sequence[Any]) -> bool:
    """Return True if a token has no lexicon candidates (out-of-vocabulary)."""
    return len(candidates) == 0


# ---------------------------------------------------------------------------
# Shared Soft Lexicon Lattice dataclasses (used by en_surface & vi_surface)
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class LexiconCandidate:
    """Single soft lexical / compound candidate covering span ``[span_start, span_end)``."""

    concept_id: str
    surface: str
    lemma: str
    pos: PosTag
    span_start: int
    span_end: int
    prior_prob: float = 1.0
    sense_rank: int = 1
    match_kind: str = "exact"
    morph_tags: tuple[str, ...] = ()
    classifier: str | None = None
    is_function_word: bool = False
    function_tag: str | None = None


@dataclass(frozen=True)
class LatticeToken:
    """Single surface token enriched with up to ``A <= max_candidates`` soft candidates."""

    index: int
    text: str
    normalized: str
    lemma_hint: str
    pos_hint: PosTag
    particle_id: int
    is_oov: bool
    candidates: tuple[LexiconCandidate, ...]
    max_candidates: int = field(
        default=MAX_LATTICE_CANDIDATES,
        repr=False,
        compare=False,
        kw_only=True,
    )

    def __post_init__(self) -> None:
        if not _is_strict_int(self.index) or self.index < 0:
            raise ValueError(f"LatticeToken.index must be int >= 0, got {self.index!r}")
        if not _is_strict_int(self.max_candidates) or self.max_candidates < 1:
            raise ValueError(
                f"LatticeToken.max_candidates must be int >= 1, got {self.max_candidates!r}"
            )
        if len(self.candidates) > self.max_candidates:
            raise ValueError(
                f"LatticeToken at index {self.index} has {len(self.candidates)} candidates, "
                f"exceeding cap max_candidates={self.max_candidates}"
            )


@dataclass(frozen=True)
class LatticeSpan:
    """Matched contiguous token span ``[start, end)`` retaining all overlapping compounds."""

    start: int
    end: int
    surface: str
    candidates: tuple[LexiconCandidate, ...]

    def __post_init__(self) -> None:
        if not _is_strict_int(self.start) or not _is_strict_int(self.end):
            raise ValueError("LatticeSpan start and end must be integers")
        if self.start < 0 or self.end <= self.start:
            raise ValueError(f"Invalid LatticeSpan bounds: [{self.start}, {self.end})")


@dataclass(frozen=True)
class ExtractedWrapper:
    """Pragmatic prefix/suffix/circumfix wrapper stripped cleanly from core text."""

    wrapper_id: str
    lang: Lang
    position: str
    prefix_text: str
    suffix_text: str
    nuance_tag: str
    nuance_vec_ref: int


@dataclass(frozen=True)
class SurfaceAnalysis:
    """Neural-first Soft Surface output (no intent/predicate/role/coref decisions)."""

    lang: Lang
    raw_text: str
    normalized_text: str
    core_text: str
    wrappers: tuple[ExtractedWrapper, ...]
    tokens: tuple[LatticeToken, ...]
    spans: tuple[LatticeSpan, ...]
    surf_bytes: np.ndarray
    surf_mask: np.ndarray
    cand_closed_ids: np.ndarray
    cand_concept_ids: tuple[tuple[str | None, ...], ...]

    def __post_init__(self) -> None:
        if self.surf_bytes.ndim != 2:
            raise ValueError(f"surf_bytes must be 2D [L, C_byte], got shape {self.surf_bytes.shape}")
        if self.surf_bytes.dtype != np.int16:
            raise ValueError(f"surf_bytes must have dtype int16, got {self.surf_bytes.dtype}")
        seq_len = int(self.surf_bytes.shape[0])
        if self.surf_mask.shape != (seq_len,) or self.surf_mask.dtype != np.bool_:
            raise ValueError(
                f"surf_mask must have shape ({seq_len},) and dtype bool, "
                f"got {self.surf_mask.shape} {self.surf_mask.dtype}"
            )
        if self.cand_closed_ids.shape != (seq_len, 4) or self.cand_closed_ids.dtype != np.int32:
            raise ValueError(
                f"cand_closed_ids must have shape ({seq_len}, 4) and dtype int32, "
                f"got {self.cand_closed_ids.shape} {self.cand_closed_ids.dtype}"
            )
        if len(self.cand_concept_ids) != seq_len:
            raise ValueError(
                f"cand_concept_ids length {len(self.cand_concept_ids)} must match L={seq_len}"
            )
        if len(self.tokens) > seq_len:
            raise ValueError(
                f"tokens length {len(self.tokens)} exceeds sequence length L={seq_len}"
            )
        active_count = int(self.surf_mask.sum())
        if active_count != len(self.tokens):
            raise ValueError(
                f"surf_mask active count {active_count} must equal len(tokens)={len(self.tokens)}"
            )

    @overload
    def build_cand_concept_vecs(
        self,
        concept_vec_lookup: Callable[[str], np.ndarray | Sequence[float] | None],
        *,
        concept_vec_dim: int | None = None,
        max_candidates: int | None = None,
        return_mask: Literal[False] = False,
    ) -> np.ndarray: ...

    @overload
    def build_cand_concept_vecs(
        self,
        concept_vec_lookup: Callable[[str], np.ndarray | Sequence[float] | None],
        *,
        concept_vec_dim: int | None = None,
        max_candidates: int | None = None,
        return_mask: Literal[True],
    ) -> tuple[np.ndarray, np.ndarray]: ...

    def build_cand_concept_vecs(
        self,
        concept_vec_lookup: Callable[[str], np.ndarray | Sequence[float] | None],
        *,
        concept_vec_dim: int | None = None,
        max_candidates: int | None = None,
        return_mask: bool = False,
    ) -> np.ndarray | tuple[np.ndarray, np.ndarray]:
        """Assemble ``[L, A, d_c]`` ``float32`` candidate concept prototype tensor.

        When *return_mask* is ``True``, returns ``(vecs, cand_mask)`` where ``cand_mask``
        is a ``[L, A]`` ``bool`` array marking non-``None`` candidate slots (allowing callers
        to distinguish padding from zero-initialized Wake concepts ``v_c = 0``).
        """
        d_c = _default_concept_vec_dim() if concept_vec_dim is None else concept_vec_dim
        if not _is_strict_int(d_c) or d_c < 1:
            raise ValueError(f"concept_vec_dim must be an integer >= 1, got {d_c!r}")

        seq_len = int(self.surf_bytes.shape[0])
        if max_candidates is None:
            row_max = max((len(row) for row in self.cand_concept_ids), default=0)
            num_cands = row_max if row_max > 0 else MAX_LATTICE_CANDIDATES
        else:
            if not _is_strict_int(max_candidates) or max_candidates < 1:
                raise ValueError(f"max_candidates must be an integer >= 1, got {max_candidates!r}")
            num_cands = max_candidates

        out = np.zeros((seq_len, num_cands, d_c), dtype=np.float32)
        cand_mask = np.zeros((seq_len, num_cands), dtype=np.bool_)
        for i, row in enumerate(self.cand_concept_ids):
            for a, cid in enumerate(row[:num_cands]):
                if cid is None:
                    continue
                cand_mask[i, a] = True
                raw_vec = concept_vec_lookup(cid)
                if raw_vec is None:
                    continue
                vec = np.asarray(raw_vec, dtype=np.float32)
                if vec.shape != (d_c,):
                    raise ValueError(
                        f"Concept vector for {cid!r} has shape {vec.shape}, expected ({d_c},)"
                    )
                if not np.all(np.isfinite(vec)):
                    raise ValueError(f"Concept vector for {cid!r} contains NaN or Inf")
                out[i, a] = vec

        if return_mask:
            return out, cand_mask
        return out


__all__ = [
    "BOS_ID",
    "BYTE_VOCAB_SIZE",
    "EOS_ID",
    "ExtractedWrapper",
    "LatticeSpan",
    "LatticeToken",
    "LexiconCandidate",
    "MAX_LATTICE_CANDIDATES",
    "PAD_ID",
    "SurfaceAnalysis",
    "UNK_ID",
    "decode_token_bytes",
    "default_max_surface_len",
    "encode_sequence_bytes",
    "encode_token_bytes",
    "is_oov_token",
    "normalize_nfc",
    "strip_vi_accents",
]
