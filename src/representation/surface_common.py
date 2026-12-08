"""Shared EN/VI surface helpers, epoch-stamped read cache, wrapper handling, and realizer utils.

STRICT NEURAL-FIRST BOUNDARY (AI_RESEARCH_FOUNDATIONS §3.1):
- Frontend helpers (``ParticleHint``, ``FUNCTION_TAG_TO_PARTICLE_ID``, ``StoreReadCache``,
  ``extract_pragmatic_wrappers``, ``select_diverse_token_candidates``, normalization and
  tokenization helpers) NEVER reference ``Intent``, ``SemanticFrame``, ``BinGraph``,
  ``EdgeType``, or semantic roles.
- Realizer-only helpers at the bottom of this module are called exclusively by
  ``EnglishRealizer``, ``VietnameseRealizer``, and ``SurfaceRealizer``.
"""

from __future__ import annotations

import functools
import json
import re
import threading
import weakref
from collections import OrderedDict
from collections.abc import Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass, field
from enum import IntEnum
from typing import TYPE_CHECKING, Any

from src.config import ModelConfig, get_default_model_config
from src.representation.frames import FrameEntity, SemanticFrame
from src.representation.graph import (
    EdgeType,
    Intent,
    Lang,
    ModifierFlag,
    NodeKind,
    PosTag,
)
from src.representation.oov import (
    MAX_LATTICE_CANDIDATES,
    ExtractedWrapper,
    LexiconCandidate,
    normalize_nfc,
)

if TYPE_CHECKING:
    from src.memory.store import MemoryStore


# ---------------------------------------------------------------------------
# Closed-class lexical function / particle hints (NOT intent or role labels)
# ---------------------------------------------------------------------------


class ParticleHint(IntEnum):
    """Deterministic closed-class lexical particle/function hints for ``cand_closed_ids[:, 2]``."""

    NONE = 0
    TENSE_PAST = 1
    ASPECT_PROG = 2
    TENSE_FUT = 3
    ASPECT_RECENT = 4
    ASPECT_PERF = 5
    NEG = 6
    NEG_PERF = 7
    QUANTIFIER = 8
    INTENSIFIER = 9
    CLASSIFIER = 10
    TOPIC_MARKER = 11
    PASSIVE = 12
    MODAL = 13
    DEMONSTRATIVE = 14
    POSSESSIVE = 15
    DETERMINER = 16
    COPULA = 17
    AUX_DO = 18
    AUX_HAVE = 19
    CONJUNCTION = 20
    PRAGMATIC_PART = 21
    WH_WORD = 22
    PREPOSITION = 23
    INTERJECTION = 24
    DISCOURSE = 25


FUNCTION_TAG_TO_PARTICLE_ID: dict[str, int] = {
    "TENSE_PAST": int(ParticleHint.TENSE_PAST),
    "PAST": int(ParticleHint.TENSE_PAST),
    "ASPECT_PROG": int(ParticleHint.ASPECT_PROG),
    "TENSE_PROG": int(ParticleHint.ASPECT_PROG),
    "PROG": int(ParticleHint.ASPECT_PROG),
    "TENSE_FUT": int(ParticleHint.TENSE_FUT),
    "FUT": int(ParticleHint.TENSE_FUT),
    "ASPECT_RECENT": int(ParticleHint.ASPECT_RECENT),
    "RECENT": int(ParticleHint.ASPECT_RECENT),
    "ASPECT_PERF": int(ParticleHint.ASPECT_PERF),
    "PERF": int(ParticleHint.ASPECT_PERF),
    "NEG": int(ParticleHint.NEG),
    "NEG_IMP": int(ParticleHint.NEG),
    "NEG_PERF": int(ParticleHint.NEG_PERF),
    "QUANTIFIER": int(ParticleHint.QUANTIFIER),
    "PLURAL_MARKER": int(ParticleHint.QUANTIFIER),
    "INTENSIFIER": int(ParticleHint.INTENSIFIER),
    "CLASSIFIER": int(ParticleHint.CLASSIFIER),
    "CLF": int(ParticleHint.CLASSIFIER),
    "TOPIC_MARKER": int(ParticleHint.TOPIC_MARKER),
    "TOPIC": int(ParticleHint.TOPIC_MARKER),
    "PASSIVE": int(ParticleHint.PASSIVE),
    "MODAL": int(ParticleHint.MODAL),
    "MODAL_CAN": int(ParticleHint.MODAL),
    "MODAL_MUST": int(ParticleHint.MODAL),
    "MODAL_SHOULD": int(ParticleHint.MODAL),
    "MODAL_WANT": int(ParticleHint.MODAL),
    "MODAL_MAY": int(ParticleHint.MODAL),
    "MODAL_NEED": int(ParticleHint.MODAL),
    "MODAL_WOULD": int(ParticleHint.MODAL),
    "DEMONSTRATIVE": int(ParticleHint.DEMONSTRATIVE),
    "DEM_PROX": int(ParticleHint.DEMONSTRATIVE),
    "DEM_DIST": int(ParticleHint.DEMONSTRATIVE),
    "DEICTIC": int(ParticleHint.DEMONSTRATIVE),
    "POSSESSIVE": int(ParticleHint.POSSESSIVE),
    "POSS_MARKER": int(ParticleHint.POSSESSIVE),
    "DETERMINER": int(ParticleHint.DETERMINER),
    "DET": int(ParticleHint.DETERMINER),
    "DET_DEF": int(ParticleHint.DETERMINER),
    "DET_INDEF": int(ParticleHint.DETERMINER),
    "COPULA": int(ParticleHint.COPULA),
    "AUX_BE": int(ParticleHint.COPULA),
    "AUX_DO": int(ParticleHint.AUX_DO),
    "AUX_HAVE": int(ParticleHint.AUX_HAVE),
    "CONJUNCTION": int(ParticleHint.CONJUNCTION),
    "CONJ": int(ParticleHint.CONJUNCTION),
    "CONJ_AND": int(ParticleHint.CONJUNCTION),
    "CONJ_OR": int(ParticleHint.CONJUNCTION),
    "CONJ_BUT": int(ParticleHint.CONJUNCTION),
    "CONJ_BECAUSE": int(ParticleHint.CONJUNCTION),
    "CONJ_IF": int(ParticleHint.CONJUNCTION),
    "CONJ_THEN": int(ParticleHint.CONJUNCTION),
    "CONJ_SO": int(ParticleHint.CONJUNCTION),
    "CONJ_THAT": int(ParticleHint.CONJUNCTION),
    "COMP": int(ParticleHint.CONJUNCTION),
    "COMPLEMENTIZER": int(ParticleHint.CONJUNCTION),
    "PRAGMATIC": int(ParticleHint.PRAGMATIC_PART),
    "PRAGMATIC_PART": int(ParticleHint.PRAGMATIC_PART),
    "PARTICLE": int(ParticleHint.PRAGMATIC_PART),
    "POLITE": int(ParticleHint.PRAGMATIC_PART),
    "DISCOURSE": int(ParticleHint.PRAGMATIC_PART),
    "WH": int(ParticleHint.WH_WORD),
    "WH_WORD": int(ParticleHint.WH_WORD),
    "WH_WHEN": int(ParticleHint.WH_WORD),
    "WH_WHERE": int(ParticleHint.WH_WORD),
    "WH_WHO": int(ParticleHint.WH_WORD),
    "WH_WHAT": int(ParticleHint.WH_WORD),
    "WH_WHY": int(ParticleHint.WH_WORD),
    "WH_HOW": int(ParticleHint.WH_WORD),
    "PREP": int(ParticleHint.PREPOSITION),
    "PREPOSITION": int(ParticleHint.PREPOSITION),
    "PREP_FOR": int(ParticleHint.PREPOSITION),
    "PREP_FROM": int(ParticleHint.PREPOSITION),
    "PREP_INTO": int(ParticleHint.PREPOSITION),
    "PREP_LOC": int(ParticleHint.PREPOSITION),
    "PREP_TO": int(ParticleHint.PREPOSITION),
    "PREP_WITH": int(ParticleHint.PREPOSITION),
    "PREP_AT": int(ParticleHint.PREPOSITION),
    "PREP_IN": int(ParticleHint.PREPOSITION),
    "PREP_ON": int(ParticleHint.PREPOSITION),
    "PREP_OF": int(ParticleHint.PREPOSITION),
    "PREP_BY": int(ParticleHint.PREPOSITION),
    "PREP_OUT": int(ParticleHint.PREPOSITION),
    "PREP_ABOUT": int(ParticleHint.PREPOSITION),
    "ACK": int(ParticleHint.INTERJECTION),
    "GREET": int(ParticleHint.INTERJECTION),
    "INTJ": int(ParticleHint.INTERJECTION),
    "EXPLETIVE": int(ParticleHint.DISCOURSE),
    "META": int(ParticleHint.DISCOURSE),
}

FUNCTION_POS: frozenset[PosTag] = frozenset(
    {PosTag.DET, PosTag.AUX, PosTag.PART, PosTag.CLF, PosTag.CONJ, PosTag.WH, PosTag.ADP}
)

_POS_ALIASES: dict[str, str] = {
    "PREP": "ADP",
    "CCONJ": "CONJ",
    "SCONJ": "CONJ",
    "PRN": "PRON",
    "PRO": "PRON",
    "CLASSIFIER": "CLF",
    "INTERJ": "INTJ",
}


# ---------------------------------------------------------------------------
# Epoch-stamped per-store read cache (weak-referenced to avoid leaks)
# ---------------------------------------------------------------------------


DEFAULT_LEXICON_CACHE_MAXSIZE: int = 2048


class _BoundedCache[K, V](OrderedDict[K, V]):
    """LRU-bounded ``dict`` subclass capping memory growth on unbounded OOV lookups."""

    __slots__ = ("max_entries",)

    def __init__(self, max_entries: int = DEFAULT_LEXICON_CACHE_MAXSIZE) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError(f"max_entries must be a positive int, got {max_entries!r}")
        super().__init__()
        self.max_entries = max_entries

    def __getitem__(self, key: K) -> V:
        val = super().__getitem__(key)
        self.move_to_end(key)
        return val

    def get(self, key: K, default: Any = None) -> Any:
        if key in self:
            val = super().__getitem__(key)
            self.move_to_end(key)
            return val
        return default

    def __setitem__(self, key: K, value: V) -> None:
        super().__setitem__(key, value)
        self.move_to_end(key)
        while len(self) > self.max_entries:
            self.popitem(last=False)

    def set(self, key: K, value: V) -> None:
        self[key] = value

    def resize(self, max_entries: int) -> None:
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError(f"max_entries must be a positive int, got {max_entries!r}")
        self.max_entries = max_entries
        while len(self) > self.max_entries:
            self.popitem(last=False)


@dataclass(slots=True)
class StoreReadCache:
    """In-memory lookup cache bound to a store's ``knowledge_epoch`` stamp."""

    epoch: Any
    max_entries: int = DEFAULT_LEXICON_CACHE_MAXSIZE
    wrappers_sorted: dict[str, tuple[dict[str, Any], ...]] = field(default_factory=dict)
    wrappers_by_id: dict[str, dict[str, dict[str, Any]]] = field(default_factory=dict)
    wrappers_by_prio: dict[str, tuple[tuple[dict[str, Any], frozenset[str]], ...]] = field(
        default_factory=dict
    )
    en_lexicon: _BoundedCache[tuple[str, bool], tuple[dict[str, Any], ...]] = field(
        default_factory=_BoundedCache
    )
    vi_lexicon_exact: _BoundedCache[str, tuple[dict[str, Any], ...]] = field(
        default_factory=_BoundedCache
    )
    vi_lexicon_noacc: _BoundedCache[str, tuple[dict[str, Any], ...]] = field(
        default_factory=_BoundedCache
    )
    irreg_lemma: _BoundedCache[str, tuple[tuple[str, str, str], ...]] = field(
        default_factory=_BoundedCache
    )
    irreg_inflected: _BoundedCache[tuple[str, str, str], str | None] = field(
        default_factory=_BoundedCache
    )
    surface_rows: _BoundedCache[tuple[str, str, str | None], tuple[dict[str, Any], ...]] = field(
        default_factory=_BoundedCache
    )
    concepts: _BoundedCache[str, dict[str, Any] | None] = field(default_factory=_BoundedCache)
    constructions: dict[tuple[str, str], tuple[Any, ...]] = field(default_factory=dict)
    construction_by_id: dict[str, dict[str, Any] | None] = field(default_factory=dict)

    def __post_init__(self) -> None:
        self.set_max_entries(self.max_entries)

    def set_max_entries(self, max_entries: int) -> None:
        """Update the per-bucket LRU cap on all bounded lexicon/concept tables."""
        if isinstance(max_entries, bool) or not isinstance(max_entries, int) or max_entries < 1:
            raise ValueError(f"max_entries must be a positive int, got {max_entries!r}")
        self.max_entries = max_entries
        for bucket in (
            self.en_lexicon,
            self.vi_lexicon_exact,
            self.vi_lexicon_noacc,
            self.irreg_lemma,
            self.irreg_inflected,
            self.surface_rows,
            self.concepts,
        ):
            if isinstance(bucket, _BoundedCache):
                bucket.resize(max_entries)

    def reset(self, new_epoch: Any) -> None:
        self.epoch = new_epoch
        self.wrappers_sorted.clear()
        self.wrappers_by_id.clear()
        self.wrappers_by_prio.clear()
        self.en_lexicon.clear()
        self.vi_lexicon_exact.clear()
        self.vi_lexicon_noacc.clear()
        self.irreg_lemma.clear()
        self.irreg_inflected.clear()
        self.surface_rows.clear()
        self.concepts.clear()
        self.constructions.clear()
        self.construction_by_id.clear()


_STORE_CACHES: weakref.WeakKeyDictionary[Any, StoreReadCache] = weakref.WeakKeyDictionary()
_PINNED_CACHE = threading.local()


def get_store_cache(store: Any, *, max_entries: int | None = None) -> StoreReadCache | None:
    """Return the active epoch-matched cache for *store*, or ``None`` if uncached/untracked."""
    if store is None:
        return None
    pinned = getattr(_PINNED_CACHE, "entry", None)
    if pinned is not None and pinned[0] is store:
        if max_entries is not None and pinned[1] is not None:
            pinned[1].set_max_entries(max_entries)
        return pinned[1]
    epoch = getattr(store, "knowledge_epoch", None)
    if epoch is None:
        return None
    try:
        cache = _STORE_CACHES.get(store)
    except TypeError:
        return None
    if cache is None:
        cap = DEFAULT_LEXICON_CACHE_MAXSIZE if max_entries is None else max_entries
        cache = StoreReadCache(epoch=epoch, max_entries=cap)
        try:
            _STORE_CACHES[store] = cache
        except TypeError:
            return None
        return cache
    if cache.epoch != epoch:
        cache.reset(epoch)
    if max_entries is not None:
        cache.set_max_entries(max_entries)
    return cache


@contextmanager
def scoped_store_cache(store: Any) -> Iterator[StoreReadCache | None]:
    """Validate ``store.knowledge_epoch`` ONCE for the duration of a single read operation."""
    prev = getattr(_PINNED_CACHE, "entry", None)
    if prev is not None and prev[0] is store:
        yield prev[1]
        return
    cache = get_store_cache(store)
    _PINNED_CACHE.entry = (store, cache)
    try:
        yield cache
    finally:
        _PINNED_CACHE.entry = prev


def clear_store_cache(store: Any | None = None) -> None:
    """Clear the surface read cache for *store* (or all stores when ``None``)."""
    if store is None:
        _STORE_CACHES.clear()
        return
    try:
        _STORE_CACHES.pop(store, None)
    except TypeError:
        pass


# ---------------------------------------------------------------------------
# Basic config / parsing / text normalization helpers (frontend-safe)
# ---------------------------------------------------------------------------


def resolve_oov_bytes(model_config: ModelConfig | None, max_oov_bytes: int | None) -> int:
    if max_oov_bytes is not None:
        if max_oov_bytes < 1:
            raise ValueError(f"max_oov_bytes must be >= 1, got {max_oov_bytes}")
        return int(max_oov_bytes)
    cfg = model_config or get_default_model_config()
    return int(cfg.structure.max_oov_bytes)


def clamp_max_candidates(max_candidates: int) -> int:
    return max(1, min(int(max_candidates), MAX_LATTICE_CANDIDATES))


def coerce_pos_tag(raw: str | PosTag | None) -> PosTag:
    if isinstance(raw, PosTag):
        return raw
    if not raw:
        return PosTag.OOV
    key = str(raw).strip().upper()
    key = _POS_ALIASES.get(key, key)
    try:
        return PosTag[key]
    except KeyError:
        return PosTag.OOV


def decode_json_field(row: Mapping[str, Any], key: str, json_key: str, default: Any) -> Any:
    if key in row and row[key] is not None and not isinstance(row[key], str):
        return row[key]
    raw = row.get(json_key, row.get(key))
    if raw is None:
        return default
    if isinstance(raw, str):
        stripped = raw.strip()
        if not stripped:
            return default
        return json.loads(stripped)
    return raw


def is_punct_token(tok: str) -> bool:
    return bool(tok) and all(not ch.isalnum() and ch != "'" for ch in tok)


def normalize_smart_quotes(text: str) -> str:
    return (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u02bc", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u00a0", " ")
    )


_WS_RE = re.compile(r"\s+")
_TRAILING_PUNCT_RE = re.compile(r"([.?!…]+)\s*$")
_FIRST_WORD_RE = re.compile(r"[^\W\d_]+", flags=re.UNICODE)


def collapse_whitespace(text: str) -> str:
    return _WS_RE.sub(" ", text).strip()


def split_trailing_punct(text: str) -> tuple[str, str]:
    stripped = text.strip()
    m = _TRAILING_PUNCT_RE.search(stripped)
    if not m:
        return stripped, ""
    return stripped[: m.start()].rstrip(), m.group(1)


# ---------------------------------------------------------------------------
# Cached lexicon & irregular queries (frontend-safe)
# ---------------------------------------------------------------------------


def cached_lookup_lexicon_en(
    store: MemoryStore,
    surface: str,
    *,
    by_lemma: bool = False,
) -> tuple[dict[str, Any], ...]:
    cache = get_store_cache(store)
    key = (surface, by_lemma)
    if cache is not None:
        hit = cache.en_lexicon.get(key)
        if hit is not None:
            return hit
    rows = store.lookup_lexicon_en(surface, by_lemma=by_lemma)
    filtered: list[dict[str, Any]] = []
    for r in rows:
        if str(r.get("status", "SEED")).upper() == "REJECTED":
            continue
        item = dict(r)
        item["morph_features"] = decode_json_field(item, "morph_features", "morph_features_json", {})
        filtered.append(item)
    res = tuple(filtered)
    if cache is not None:
        cache.en_lexicon[key] = res
    return res


def cached_lookup_lexicon_vi_exact(
    store: MemoryStore,
    surface: str,
) -> tuple[dict[str, Any], ...]:
    cache = get_store_cache(store)
    if cache is not None:
        hit = cache.vi_lexicon_exact.get(surface)
        if hit is not None:
            return hit
    rows = store.lookup_lexicon_vi(surface, allow_no_accent=False)
    filtered: list[dict[str, Any]] = []
    for r in rows:
        if str(r.get("status", "SEED")).upper() == "REJECTED":
            continue
        item = dict(r)
        item["features"] = decode_json_field(item, "features", "features_json", {})
        filtered.append(item)
    res = tuple(filtered)
    if cache is not None:
        cache.vi_lexicon_exact[surface] = res
    return res


def cached_lookup_lexicon_vi_no_accent(
    store: MemoryStore,
    surface_no_accent: str,
) -> tuple[dict[str, Any], ...]:
    cache = get_store_cache(store)
    if cache is not None:
        hit = cache.vi_lexicon_noacc.get(surface_no_accent)
        if hit is not None:
            return hit
    rows = store.lookup_lexicon_vi(surface_no_accent, no_accent_only=True)
    filtered: list[dict[str, Any]] = []
    for r in rows:
        if str(r.get("status", "SEED")).upper() == "REJECTED":
            continue
        item = dict(r)
        item["features"] = decode_json_field(item, "features", "features_json", {})
        filtered.append(item)
    res = tuple(filtered)
    if cache is not None:
        cache.vi_lexicon_noacc[surface_no_accent] = res
    return res


def cached_lookup_irregular_lemma(
    store: MemoryStore,
    word: str,
    pos_name: str | None,
) -> tuple[tuple[str, str, str], ...]:
    """Fetch irregular lemma rows with at most ONE SQLite lookup per unique *word*."""
    cache = get_store_cache(store)
    if cache is not None:
        all_rows = cache.irreg_lemma.get(word)
        if all_rows is None:
            raw = store.lookup_irregular_lemma(word, lang="EN", pos=None)
            all_rows = tuple(
                (str(r["lemma"]).lower(), str(r["pos"]).upper(), str(r["form_tag"]).upper())
                for r in raw
            )
            cache.irreg_lemma[word] = all_rows
        if pos_name is None:
            return all_rows
        return tuple(h for h in all_rows if h[1] == pos_name)
    rows = store.lookup_irregular_lemma(word, lang="EN", pos=pos_name)
    return tuple(
        (str(r["lemma"]).lower(), str(r["pos"]).upper(), str(r["form_tag"]).upper()) for r in rows
    )


def cached_lookup_irregular_inflected(
    store: MemoryStore,
    lemma: str,
    pos_name: str,
    form_tag: str,
) -> str | None:
    cache = get_store_cache(store)
    key = (lemma, pos_name, form_tag)
    if cache is not None and key in cache.irreg_inflected:
        return cache.irreg_inflected[key]
    forms = store.get_irregular_forms(lemma, lang="EN", pos=pos_name, form_tag=form_tag)
    val = str(forms[0]["inflected"]).lower() if forms else None
    if cache is not None:
        cache.irreg_inflected[key] = val
    return val


def cached_get_concept(store: MemoryStore, concept_id: str) -> dict[str, Any] | None:
    cache = get_store_cache(store)
    if cache is not None and concept_id in cache.concepts:
        return cache.concepts[concept_id]
    row = store.get_concept(concept_id)
    val = dict(row) if row is not None else None
    if cache is not None:
        cache.concepts[concept_id] = val
    return val


# ---------------------------------------------------------------------------
# Pragmatic wrapper extraction & pre-compiled boundary regexes (frontend-safe)
# ---------------------------------------------------------------------------

_EN_PLEASE_BLOCK_FOLLOWERS = frozenset(
    {
        "the",
        "a",
        "an",
        "this",
        "that",
        "these",
        "those",
        "my",
        "your",
        "his",
        "her",
        "its",
        "our",
        "their",
        "him",
        "me",
        "us",
        "them",
        "everyone",
        "everybody",
        "someone",
        "somebody",
        "anyone",
        "nobody",
        "people",
        "all",
        "both",
        "each",
        "every",
        "many",
        "some",
    }
)
_EN_PLEASE_BLOCK_PRECEDERS = frozenset(
    {
        "to",
        "can",
        "could",
        "will",
        "would",
        "must",
        "should",
        "may",
        "might",
        "not",
        "do",
        "does",
        "did",
    }
)


@functools.lru_cache(maxsize=512)
def _compile_prefix_re(pref: str, require_comma: bool) -> re.Pattern[str]:
    sep = r"(\s*[,;:]\s*)" if require_comma else r"(\s*[,;:]\s*|\s+)"
    return re.compile(rf"^{re.escape(pref)}{sep}(.+)$", flags=re.IGNORECASE | re.UNICODE)


@functools.lru_cache(maxsize=512)
def _compile_suffix_re(suff: str, require_comma: bool) -> re.Pattern[str]:
    sep = r"(\s*[,;:]\s*)" if require_comma else r"(\s*[,;:]\s*|\s+)"
    return re.compile(rf"^(.+?){sep}{re.escape(suff)}$", flags=re.IGNORECASE | re.UNICODE)


def _match_prefix(
    body: str,
    prefix: str,
    *,
    require_comma: bool = False,
) -> tuple[str, bool] | None:
    """Match ``prefix`` at start of ``body`` on word/comma boundary -> ``(remainder, had_comma)``."""
    pref = normalize_nfc(prefix).strip()
    if not pref:
        return None
    m = _compile_prefix_re(pref, require_comma).match(body)
    if not m:
        return None
    had_comma = any(ch in ",;:" for ch in m.group(1))
    rest = m.group(2).strip(" ,;:")
    return (rest, had_comma) if rest else None


def _match_suffix(
    body: str,
    suffix: str,
    *,
    require_comma: bool = False,
) -> tuple[str, bool] | None:
    """Match ``suffix`` at end of ``body`` on word/comma boundary -> ``(remainder, had_comma)``."""
    suff = normalize_nfc(suffix).strip()
    if not suff:
        return None
    m = _compile_suffix_re(suff, require_comma).match(body)
    if not m:
        return None
    had_comma = any(ch in ",;:" for ch in m.group(2))
    rest = m.group(1).strip(" ,;:")
    return (rest, had_comma) if rest else None


def _first_word_lower(text: str) -> str:
    m = _FIRST_WORD_RE.match(text.lstrip())
    return m.group(0).lower() if m else ""


def _last_word_lower(text: str) -> str:
    matches = _FIRST_WORD_RE.findall(text.rstrip())
    return matches[-1].lower() if matches else ""


def _wrapper_sort_key(row: Mapping[str, Any]) -> tuple[int, float, int, str]:
    pos = str(row.get("position", "")).upper()
    pos_order = 0 if pos == "CIRCUMFIX" else 1
    pref = str(row.get("prefix_text", "") or "").strip()
    suff = str(row.get("suffix_text", "") or "").strip()
    prio = float(row.get("priority", 1.0))
    return (pos_order, -prio, -(len(pref) + len(suff)), str(row.get("wrapper_id", "")))


def _load_wrappers_sorted(store: MemoryStore, lang_name: str) -> tuple[dict[str, Any], ...]:
    cache = get_store_cache(store)
    if cache is not None:
        hit = cache.wrappers_sorted.get(lang_name)
        if hit is not None:
            return hit
    raw_rows = [
        dict(r)
        for r in store.get_pragmatic_wrappers(lang=lang_name)
        if str(r.get("status", "SEED")).upper() != "REJECTED"
    ]
    for r in raw_rows:
        r["_norm_pos"] = str(r.get("position", "")).upper()
        r["_norm_pref"] = normalize_nfc(str(r.get("prefix_text") or "")).strip()
        r["_norm_suff"] = normalize_nfc(str(r.get("suffix_text") or "")).strip()
    raw_rows.sort(key=_wrapper_sort_key)
    res = tuple(raw_rows)
    if cache is not None:
        cache.wrappers_sorted[lang_name] = res
    return res


def extract_pragmatic_wrappers(
    text: str,
    store: MemoryStore,
    lang: Lang,
    *,
    comma_preferred_prefixes: frozenset[str] = frozenset(),
    comma_preferred_suffixes: frozenset[str] = frozenset(),
    blocked_prefix_bigrams: frozenset[tuple[str, str]] = frozenset(),
    blocked_suffix_preceders: Mapping[str, frozenset[str]] | None = None,
    check_lexicon_prefix_compound: bool = False,
) -> tuple[str, tuple[ExtractedWrapper, ...]]:
    """Strip configured Pragmatic Wrappers from ``text`` while preserving trailing punctuation.

    Never predicts or assigns ``Intent``; purely strips configured surface wrappers
    from the SQLite ``pragmatic_wrappers`` table without emptying the core clause or
    splitting lexicalized compounds/content phrases.
    """
    nfc = collapse_whitespace(normalize_smart_quotes(normalize_nfc(text)))
    if not nfc:
        return "", ()

    body, trail_punct = split_trailing_punct(nfc)
    if not body:
        return nfc, ()

    wrappers_sorted = _load_wrappers_sorted(store, lang.name)
    if not wrappers_sorted:
        return nfc, ()

    def _prefix_allowed(pref: str, rest: str, had_comma: bool) -> bool:
        if had_comma:
            return True
        pref_l = pref.lower()
        next_w = _first_word_lower(rest)
        if not next_w:
            return False
        if (pref_l, next_w) in blocked_prefix_bigrams:
            return False
        if lang == Lang.EN and pref_l == "please" and next_w in _EN_PLEASE_BLOCK_FOLLOWERS:
            return False
        if check_lexicon_prefix_compound and lang == Lang.VI:
            if cached_lookup_lexicon_vi_exact(store, f"{pref_l} {next_w}"):
                return False
        return True

    def _suffix_allowed(suff: str, rest: str, had_comma: bool) -> bool:
        if had_comma:
            return True
        suff_l = suff.lower()
        prev_w = _last_word_lower(rest)
        if not prev_w:
            return False
        if lang == Lang.EN and suff_l == "please" and prev_w in _EN_PLEASE_BLOCK_PRECEDERS:
            return False
        if blocked_suffix_preceders and suff_l in blocked_suffix_preceders:
            if prev_w in blocked_suffix_preceders[suff_l]:
                return False
        return True

    extracted: list[ExtractedWrapper] = []
    used_ids: set[str] = set()

    changed = True
    while changed and body:
        changed = False
        for row in wrappers_sorted:
            wid = str(row["wrapper_id"])
            if wid in used_ids:
                continue
            pos = row["_norm_pos"]
            pref = row["_norm_pref"]
            suff = row["_norm_suff"]

            new_body: str | None = None
            if pos == "CIRCUMFIX" and pref and suff:
                pm = _match_prefix(
                    body, pref, require_comma=pref.lower() in comma_preferred_prefixes
                )
                if pm and _prefix_allowed(pref, pm[0], pm[1]):
                    sm = _match_suffix(
                        pm[0], suff, require_comma=suff.lower() in comma_preferred_suffixes
                    )
                    if sm and _suffix_allowed(suff, sm[0], sm[1]):
                        new_body = sm[0]
            elif pos == "PREFIX" and pref:
                pm = _match_prefix(
                    body, pref, require_comma=pref.lower() in comma_preferred_prefixes
                )
                if pm and _prefix_allowed(pref, pm[0], pm[1]):
                    new_body = pm[0]
            elif pos == "SUFFIX" and suff:
                sm = _match_suffix(
                    body, suff, require_comma=suff.lower() in comma_preferred_suffixes
                )
                if sm and _suffix_allowed(suff, sm[0], sm[1]):
                    new_body = sm[0]

            if new_body:
                body = new_body
                used_ids.add(wid)
                extracted.append(
                    ExtractedWrapper(
                        wrapper_id=wid,
                        lang=lang,
                        position=pos,
                        prefix_text=pref,
                        suffix_text=suff,
                        nuance_tag=str(row.get("nuance_tag", "")),
                        nuance_vec_ref=int(row.get("nuance_vec_ref", 0)),
                    )
                )
                changed = True
                break

    core = f"{body}{trail_punct}" if trail_punct else body
    return core, tuple(extracted)


# ---------------------------------------------------------------------------
# Soft Lexicon Lattice diverse candidate selector (frontend-safe)
# ---------------------------------------------------------------------------


def select_diverse_token_candidates(
    covering: Sequence[tuple[int, LexiconCandidate]],
    max_candidates: int,
) -> tuple[LexiconCandidate, ...]:
    """Select up to ``max_candidates`` (<= 3) candidates for one token position.

    Deduplicates by ``(concept_id, span_start, span_end)`` keeping the best
    ``match_priority``. When multiple spans cover the token (e.g. overlapping
    compounds ``[học sinh]`` and ``[sinh học]`` plus ``[sinh]``), round-robins
    the top-1 candidate from each distinct span (compounds first within the same
    ``match_priority``) before filling remaining slots by quality.
    """
    cap = clamp_max_candidates(max_candidates)
    if not covering:
        return ()

    best_by_key: dict[tuple[str, int, int], tuple[int, LexiconCandidate]] = {}
    for prio, cand in covering:
        key = (cand.concept_id, cand.span_start, cand.span_end)
        prev = best_by_key.get(key)
        if prev is None or (prio, cand.sense_rank, -cand.prior_prob) < (
            prev[0],
            prev[1].sense_rank,
            -prev[1].prior_prob,
        ):
            best_by_key[key] = (prio, cand)

    by_span: dict[tuple[int, int], list[tuple[int, LexiconCandidate]]] = {}
    for item in best_by_key.values():
        span_key = (item[1].span_start, item[1].span_end)
        by_span.setdefault(span_key, []).append(item)

    for items in by_span.values():
        items.sort(key=lambda x: (x[0], x[1].sense_rank, -x[1].prior_prob, x[1].concept_id))

    span_order = sorted(
        by_span.keys(),
        key=lambda sk: (
            by_span[sk][0][0],
            0 if (sk[1] - sk[0]) > 1 else 1,
            -(sk[1] - sk[0]),
            sk[0],
            by_span[sk][0][1].sense_rank,
            -by_span[sk][0][1].prior_prob,
        ),
    )

    chosen: list[LexiconCandidate] = []
    chosen_keys: set[tuple[str, int, int]] = set()

    for sk in span_order:
        if len(chosen) >= cap:
            break
        _, cand = by_span[sk][0]
        ckey = (cand.concept_id, cand.span_start, cand.span_end)
        if ckey not in chosen_keys:
            chosen.append(cand)
            chosen_keys.add(ckey)

    if len(chosen) < cap:
        remaining = sorted(
            best_by_key.values(),
            key=lambda x: (
                x[0],
                0 if (x[1].span_end - x[1].span_start) > 1 else 1,
                -(x[1].span_end - x[1].span_start),
                x[1].sense_rank,
                -x[1].prior_prob,
                x[1].span_start,
                x[1].concept_id,
            ),
        )
        for _, cand in remaining:
            if len(chosen) >= cap:
                break
            ckey = (cand.concept_id, cand.span_start, cand.span_end)
            if ckey not in chosen_keys:
                chosen.append(cand)
                chosen_keys.add(ckey)

    return tuple(chosen)


# ---------------------------------------------------------------------------
# Text finalization & wrapper re-attachment (shared by EN & VI realizers)
# ---------------------------------------------------------------------------

_SPACE_BEFORE_PUNCT_RE = re.compile(r"\s+([.,!?;:…])")
_POSS_S_RE = re.compile(r"(\w)\s+(['’]s)\b")
_POSS_PL_RE = re.compile(r"([A-Za-z]s)\s+(['’])(?!\w)")
_SPACE_AFTER_OPEN_RE = re.compile(r"([(\[{“‘])\s+")
_SPACE_BEFORE_CLOSE_RE = re.compile(r"\s+([)\]}”’])")
_DUP_COMMA_RE = re.compile(r",\s*,+")
_LEAD_PUNCT_RE = re.compile(r"^[,;:\s]+")


def finalize_sentence_text(
    tokens: Sequence[str],
    punctuation: str = ".",
    *,
    capitalize: bool = True,
) -> str:
    """Join surface tokens with clean punctuation spacing and optional sentence capitalization."""
    cleaned: list[str] = []
    for raw in tokens:
        part = collapse_whitespace(str(raw))
        if part:
            cleaned.append(part)

    if not cleaned:
        return ""

    text = " ".join(cleaned)
    text = _SPACE_BEFORE_PUNCT_RE.sub(r"\1", text)
    text = _POSS_S_RE.sub(r"\1\2", text)
    text = _POSS_PL_RE.sub(r"\1\2", text)
    text = _SPACE_AFTER_OPEN_RE.sub(r"\1", text)
    text = _SPACE_BEFORE_CLOSE_RE.sub(r"\1", text)
    text = _DUP_COMMA_RE.sub(",", text)
    text = _LEAD_PUNCT_RE.sub("", text).strip()
    if not text:
        return ""

    if capitalize:
        for idx, ch in enumerate(text):
            if ch in "\"'([{“‘":
                continue
            if ch.isalpha():
                text = text[:idx] + ch.upper() + text[idx + 1 :]
            break

    if punctuation:
        body, existing = split_trailing_punct(text)
        if existing:
            if existing in ("...", "…"):
                text = f"{body}{existing}"
            elif existing == "." and punctuation in {"?", "!"}:
                text = f"{body}{punctuation}"
            elif len(existing) > 1 and set(existing) <= {".", "?", "!"}:
                chosen = punctuation if punctuation in existing else existing[0]
                text = f"{body}{chosen}"
            else:
                text = f"{body}{existing}"
        else:
            text = f"{body}{punctuation}"

    return normalize_nfc(text)


def _lowercase_leading_for_prefix(core: str, lang: Lang) -> str:
    if not core:
        return core
    first_word = core.split(" ", 1)[0].rstrip(".,!?;:")
    if lang == Lang.EN and first_word in {"I", "I'm", "I've", "I'll", "I'd"}:
        return core
    if len(first_word) > 1 and first_word.isupper():
        return core
    return core[0].lower() + core[1:]


def attach_pragmatic_wrappers_text(
    core_text: str,
    wrappers: Sequence[Mapping[str, Any]],
    lang: Lang,
    *,
    lower_core: bool = True,
) -> str:
    """Re-attach one or more Pragmatic Wrappers in outer-to-inner extraction order."""
    text = normalize_nfc(core_text).strip()
    if not text:
        return text
    if not wrappers:
        body, punct = split_trailing_punct(text)
        return finalize_sentence_text([body], punctuation=punct)

    body, punct = split_trailing_punct(text)
    if not body:
        return text

    for step, row in enumerate(reversed(wrappers)):
        pos = str(row.get("position", "")).upper()
        pref = normalize_nfc(str(row.get("prefix_text") or "")).strip()
        suff = normalize_nfc(str(row.get("suffix_text") or "")).strip()
        should_lower = lower_core and step == 0

        if pos == "CIRCUMFIX" and pref and suff:
            inner = _lowercase_leading_for_prefix(body, lang) if should_lower else body
            body = f"{pref}, {inner} {suff}"
        elif pos == "PREFIX" and pref:
            inner = _lowercase_leading_for_prefix(body, lang) if should_lower else body
            if (
                lang == Lang.EN
                and pref.lower() == "please"
                and _first_word_lower(inner) not in _EN_PLEASE_BLOCK_FOLLOWERS
            ):
                body = f"{pref} {inner}"
            else:
                body = f"{pref}, {inner}"
        elif pos == "SUFFIX" and suff:
            if lang == Lang.EN and suff.lower() in {"right", "please"}:
                body = f"{body}, {suff}"
            else:
                body = f"{body} {suff}"

    return finalize_sentence_text([body], punctuation=punct)


# ---------------------------------------------------------------------------
# Realizer-only helpers (NEVER called by EN/VI Soft Surface Frontends)
# ---------------------------------------------------------------------------

_PLURAL_QTY_WORDS = frozenset(
    {
        "0",
        "zero",
        "two",
        "three",
        "four",
        "five",
        "six",
        "seven",
        "eight",
        "nine",
        "ten",
        "many",
        "several",
        "some",
        "few",
        "all",
        "both",
        "hai",
        "ba",
        "bốn",
        "năm",
        "nhiều",
    }
)
_NUMERIC_QTY_RE = re.compile(r"\d+(?:\.\d+)?")
_FALLBACK_SUFFIXES = (
    "_adj",
    "_noun",
    "_obj",
    "_color",
    "_dir",
    "_mat",
    "_animal",
    "_stick",
    "_building",
)


def is_query_entity(entity: FrameEntity) -> bool:
    return bool(entity.is_query or entity.kind == NodeKind.QUERY_VAR)


def fallback_concept_surface(concept_id: str | None) -> str:
    if not concept_id:
        return ""
    body = concept_id.split(":", 1)[1] if ":" in concept_id else concept_id
    for suffix in _FALLBACK_SUFFIXES:
        if body.endswith(suffix) and len(body) > len(suffix):
            body = body[: -len(suffix)]
            break
    return body.replace("_", " ")


def is_plural_quantity(quantity: str | None) -> bool:
    if not quantity:
        return False
    q = quantity.strip().lower()
    if q in {"1", "one", "a", "an", "single", "một"}:
        return False
    if _NUMERIC_QTY_RE.fullmatch(q):
        return float(q) != 1.0
    return q in _PLURAL_QTY_WORDS


def cached_lookup_surface_rows(
    store: MemoryStore,
    concept_id: str,
    lang: Lang,
    preferred_pos: str | None = None,
) -> tuple[dict[str, Any], ...]:
    """Cached lookup returning normalized rows from ``store.lookup_surface_for_concept``."""
    cache = get_store_cache(store)
    key = (concept_id, lang.name, preferred_pos)
    if cache is not None:
        hit = cache.surface_rows.get(key)
        if hit is not None:
            return hit

    fn = getattr(store, "lookup_surface_for_concept", None)
    out: list[dict[str, Any]] = []
    if callable(fn):
        try:
            res = fn(concept_id, lang=lang.name, pos=preferred_pos)
        except TypeError:
            res = fn(concept_id, lang=lang.name)
            if isinstance(res, Sequence) and not isinstance(res, (str, bytes)) and preferred_pos:
                matched = [
                    item
                    for item in res
                    if isinstance(item, Mapping)
                    and str(item.get("pos", "")).upper() == preferred_pos
                ]
                res = matched if matched else res

        if isinstance(res, str) and res:
            out.append({"surface": res})
        elif isinstance(res, Mapping) and res.get("surface"):
            item = dict(res)
            if "morph_features_json" in item or "morph_features" in item:
                item["morph_features"] = decode_json_field(
                    item, "morph_features", "morph_features_json", {}
                )
            out.append(item)
        elif isinstance(res, Sequence) and not isinstance(res, (str, bytes)):
            for raw in res:
                if isinstance(raw, Mapping):
                    if raw.get("surface"):
                        item = dict(raw)
                        if "morph_features_json" in item or "morph_features" in item:
                            item["morph_features"] = decode_json_field(
                                item, "morph_features", "morph_features_json", {}
                            )
                        out.append(item)
                elif raw:
                    out.append({"surface": str(raw)})

    tup = tuple(out)
    if cache is not None:
        cache.surface_rows[key] = tup
    return tup


def lookup_surface_generic(
    store: MemoryStore,
    concept_id: str,
    lang: Lang,
    preferred_pos: str | None = None,
) -> str | None:
    """Lookup best surface form for ``concept_id`` from ``store`` (epoch-cached)."""
    rows = cached_lookup_surface_rows(store, concept_id, lang, preferred_pos)
    if rows:
        return str(rows[0]["surface"])
    if preferred_pos is not None:
        rows_any = cached_lookup_surface_rows(store, concept_id, lang, None)
        if rows_any:
            return str(rows_any[0]["surface"])
    return None


def check_literal_requirements(
    elem: Mapping[str, Any],
    frame: SemanticFrame,
    *,
    lang: Lang,
) -> bool:
    del lang  # PRO_DROP suppresses dangling prepositions in BOTH EN and VI
    req_role = elem.get("requires_role")
    if req_role:
        roles = [req_role] if isinstance(req_role, str) else list(req_role)
        for rname in roles:
            try:
                edge = EdgeType[str(rname).upper()]
            except KeyError:
                return False
            ents = frame.get_args(edge)
            if not ents:
                return False
            if not any(not (ent.modifiers & int(ModifierFlag.PRO_DROP)) for ent in ents):
                return False

    req_mod = elem.get("requires_mod")
    if req_mod:
        mods = [req_mod] if isinstance(req_mod, str) else list(req_mod)
        for mname in mods:
            try:
                flag = ModifierFlag[str(mname).upper()]
            except KeyError:
                return False
            if not (frame.predicate_modifiers & int(flag)):
                return False

    req_conn = elem.get("requires_connector") or elem.get("requires_clause")
    if req_conn:
        conns = [req_conn] if isinstance(req_conn, str) else list(req_conn)
        present = {sc.connector.name for sc in frame.sub_clauses}
        if not any(str(c).upper() in present for c in conns):
            return False

    return True


def _load_wrapper_index(
    store: MemoryStore,
    lang_name: str,
) -> tuple[dict[str, dict[str, Any]], tuple[tuple[dict[str, Any], frozenset[str]], ...]]:
    cache = get_store_cache(store)
    if cache is not None and lang_name in cache.wrappers_by_id:
        return cache.wrappers_by_id[lang_name], cache.wrappers_by_prio[lang_name]
    rows = [dict(r) for r in store.get_pragmatic_wrappers(lang=lang_name)]
    by_id = {str(r["wrapper_id"]): r for r in rows}
    rows.sort(key=lambda r: -float(r.get("priority", 1.0)))
    by_prio = tuple(
        (
            r,
            frozenset(
                str(x) for x in (decode_json_field(r, "allowed_intents", "allowed_intents_json", []) or ())
            ),
        )
        for r in rows
    )
    if cache is not None:
        cache.wrappers_by_id[lang_name] = by_id
        cache.wrappers_by_prio[lang_name] = by_prio
    return by_id, by_prio


def resolve_wrappers_for_frame(
    store: MemoryStore,
    frame: SemanticFrame,
    lang: Lang,
    wrapper_ids: Sequence[str] | None,
    attach_wrappers: bool,
) -> list[dict[str, Any]]:
    """Resolve pragmatic wrapper rows for *frame* with zero-SQLite fast path when none requested."""
    if not attach_wrappers:
        return []
    if (
        wrapper_ids is None
        and not frame.pragmatic_tags
        and (frame.nuance_vec_ref is None or frame.nuance_vec_ref <= 0)
    ):
        return []

    by_id, by_prio = _load_wrapper_index(store, lang.name)
    if not by_id:
        return []

    if wrapper_ids is not None:
        return [by_id[wid] for wid in wrapper_ids if wid in by_id]

    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    intent_name = frame.intent.name

    for tag in frame.pragmatic_tags:
        if tag in by_id and tag not in seen:
            selected.append(by_id[tag])
            seen.add(tag)
            continue
        tag_l = tag.lower()
        for row, allowed in by_prio:
            wid = str(row["wrapper_id"])
            if wid in seen:
                continue
            if str(row.get("nuance_tag", "")).lower() == tag_l:
                if not allowed or intent_name in allowed:
                    selected.append(row)
                    seen.add(wid)
                    break

    if not selected and frame.nuance_vec_ref is not None and frame.nuance_vec_ref > 0:
        for row, allowed in by_prio:
            if int(row.get("nuance_vec_ref", 0)) == frame.nuance_vec_ref:
                if not allowed or intent_name in allowed:
                    selected.append(row)
                    break

    return selected


def default_punctuation(frame: SemanticFrame, template: Mapping[str, Any] | None) -> str:
    punct = str(template.get("punctuation", "")) if isinstance(template, Mapping) else ""
    if punct:
        return punct
    if frame.intent in {Intent.ASK_WH, Intent.ASK_YN, Intent.CLARIFY}:
        return "?"
    if frame.intent in {Intent.COMMAND, Intent.GREET}:
        return "!"
    return "."


@dataclass(frozen=True, slots=True)
class ParsedConstruction:
    """Pre-parsed construction record avoiding repeated ``json.loads()`` per ``realize()``."""

    row: dict[str, Any]
    construction_id: str
    intent: str
    status: str
    priority: float
    pattern: tuple[Mapping[str, Any], ...]
    template: Mapping[str, Any]
    req_roles: frozenset[str]
    opt_roles: frozenset[str]
    all_roles: frozenset[str]
    pred_set: frozenset[str]
    conn_tuple: tuple[str, ...]
    conn_set: frozenset[str]
    clause_conns_in_pat: frozenset[str]
    pat_wh_roles: frozenset[str]


def parse_construction_row(raw: Mapping[str, Any]) -> ParsedConstruction:
    row = dict(raw)
    tmpl_raw = decode_json_field(row, "frame_template", "frame_template_json", {})
    tmpl: Mapping[str, Any] = tmpl_raw if isinstance(tmpl_raw, Mapping) else {}
    pat_raw = decode_json_field(row, "pattern", "pattern_json", [])
    pat: tuple[Mapping[str, Any], ...] = tuple(pat_raw) if isinstance(pat_raw, Sequence) else ()
    # Attach parsed forms on row copy so downstream callers avoid re-running json.loads
    row.setdefault("frame_template", tmpl)
    row.setdefault("pattern", list(pat))
    req_roles = frozenset(str(r).upper() for r in (tmpl.get("required_roles") or ()))
    opt_roles = frozenset(str(r).upper() for r in (tmpl.get("optional_roles") or ()))
    pred_set = frozenset(str(p) for p in (tmpl.get("predicates") or ()))
    conn_tuple = tuple(str(c).upper() for c in (tmpl.get("connectors") or ()))
    clause_conns_in_pat = frozenset(
        str(e.get("connector", "")).upper()
        for e in pat
        if str(e.get("kind", "")).lower() == "clause"
    )
    pat_wh_roles = frozenset(
        str(e.get("role", "")).upper() for e in pat if str(e.get("kind", "")).lower() == "wh"
    )
    return ParsedConstruction(
        row=row,
        construction_id=str(row.get("construction_id", "")),
        intent=str(row.get("intent", "")).upper(),
        status=str(row.get("status", "SEED")).upper(),
        priority=float(row.get("priority", 1.0)),
        pattern=pat,
        template=tmpl,
        req_roles=req_roles,
        opt_roles=opt_roles,
        all_roles=req_roles | opt_roles,
        pred_set=pred_set,
        conn_tuple=conn_tuple,
        conn_set=frozenset(conn_tuple),
        clause_conns_in_pat=clause_conns_in_pat,
        pat_wh_roles=pat_wh_roles,
    )


def score_parsed_construction(
    pc: ParsedConstruction,
    frame: SemanticFrame,
    frame_roles: set[str] | frozenset[str],
    frame_conns: set[str] | frozenset[str],
    query_roles: set[str] | frozenset[str],
) -> tuple[int, int, int, int, int, float] | None:
    if pc.status == "REJECTED" or pc.intent != frame.intent.name:
        return None
    if not pc.req_roles.issubset(frame_roles):
        return None

    pred_match = 0
    if pc.pred_set:
        if frame.predicate not in pc.pred_set:
            return None
        pred_match = 1

    conn_match = 0
    if pc.conn_tuple:
        if not any(c in frame_conns for c in pc.conn_tuple):
            return None
        conn_match = sum(1 for c in pc.conn_tuple if c in frame_conns)
    elif frame_conns:
        conn_match = sum(1 for c in frame_conns if c in pc.clause_conns_in_pat)

    wh_match = 0
    if frame.intent == Intent.ASK_WH and query_roles and pc.pat_wh_roles:
        if not (query_roles & pc.pat_wh_roles):
            return None
        wh_match = 1

    covered_roles = len(pc.all_roles & frame_roles)
    topic_bonus = 1 if ("TOPIC" in frame_roles and "TOPIC" in pc.all_roles) else 0
    return (conn_match, pred_match, wh_match, covered_roles + topic_bonus, len(pc.req_roles), pc.priority)


def score_construction(
    cx: Mapping[str, Any],
    frame: SemanticFrame,
) -> tuple[int, int, int, int, int, float] | None:
    """Return match score tuple if ``cx`` is compatible with ``frame``, else ``None``."""
    pc = parse_construction_row(cx)
    frame_roles = {arg.role.name for arg in frame.arguments}
    frame_conns = {sc.connector.name for sc in frame.sub_clauses}
    query_roles = {arg.role.name for arg in frame.arguments if is_query_entity(arg.entity)}
    return score_parsed_construction(pc, frame, frame_roles, frame_conns, query_roles)


def cached_constructions(
    store: MemoryStore,
    lang: Lang,
    intent_name: str,
) -> tuple[ParsedConstruction, ...]:
    cache = get_store_cache(store)
    key = (lang.name, intent_name)
    if cache is not None:
        hit = cache.constructions.get(key)
        if hit is not None:
            return hit  # type: ignore[return-value]
    rows = [parse_construction_row(r) for r in store.get_constructions(lang=lang.name, intent=intent_name)]
    rows.sort(key=lambda pc: pc.construction_id)
    tup = tuple(rows)
    if cache is not None:
        cache.constructions[key] = tup
    return tup


def cached_get_construction(store: MemoryStore, construction_id: str) -> dict[str, Any] | None:
    cache = get_store_cache(store)
    if cache is not None and construction_id in cache.construction_by_id:
        row = cache.construction_by_id[construction_id]
        return dict(row) if row is not None else None
    fetched = store.get_construction(construction_id)
    val = parse_construction_row(fetched).row if fetched is not None else None
    if cache is not None:
        cache.construction_by_id[construction_id] = val
    return dict(val) if val is not None else None


def select_construction_parsed(
    store: MemoryStore,
    frame: SemanticFrame,
    lang: Lang,
) -> ParsedConstruction:
    """Select the highest-scoring compatible SQLite construction for ``(frame, lang)``."""
    if lang not in {Lang.EN, Lang.VI}:
        raise ValueError(f"Realization requires Lang.EN or Lang.VI, got {lang!r}")

    pcs = cached_constructions(store, lang, frame.intent.name)
    frame_roles = {arg.role.name for arg in frame.arguments}
    frame_conns = {sc.connector.name for sc in frame.sub_clauses}
    query_roles = {arg.role.name for arg in frame.arguments if is_query_entity(arg.entity)}

    best_pc: ParsedConstruction | None = None
    best_score: tuple[int, int, int, int, int, float] | None = None
    for pc in pcs:
        score = score_parsed_construction(pc, frame, frame_roles, frame_conns, query_roles)
        if score is not None and (best_score is None or score > best_score):
            best_score = score
            best_pc = pc

    if best_pc is not None:
        return best_pc

    active_pcs = [pc for pc in pcs if pc.status != "REJECTED"]
    if active_pcs:

        def _relaxed_key(pc: ParsedConstruction) -> tuple[int, int, int, int, int, float]:
            missing_conns = 1 if (pc.conn_set and not (pc.conn_set & frame_conns)) else 0
            pred_ok = 1 if (not pc.pred_set or frame.predicate in pc.pred_set) else 0
            wh_ok = 0
            if frame.intent == Intent.ASK_WH and query_roles and pc.pat_wh_roles:
                wh_ok = 1 if (query_roles & pc.pat_wh_roles) else -1
            covered = len(pc.all_roles & frame_roles)
            missing = len(pc.req_roles - frame_roles)
            return (-missing_conns, wh_ok, -missing, covered, pred_ok, pc.priority)

        best_rel = active_pcs[0]
        best_rel_key = _relaxed_key(best_rel)
        for pc in active_pcs[1:]:
            rk = _relaxed_key(pc)
            if rk > best_rel_key:
                best_rel_key = rk
                best_rel = pc
        return best_rel

    raise LookupError(
        f"No construction found in store for lang={lang.name}, intent={frame.intent.name}"
    )


def render_clause_with_realizer(
    realizer_obj: Any,
    store: MemoryStore,
    frame: SemanticFrame,
    lang: Lang,
    *,
    construction: Mapping[str, Any] | None = None,
    wrapper_ids: Sequence[str] | None = None,
    attach_wrappers: bool = True,
    sub_realizer: Any = None,
    capitalize: bool = True,
) -> str:
    """Shared ``realize()`` skeleton used by both ``EnglishRealizer`` and ``VietnameseRealizer``."""
    with scoped_store_cache(store):
        if construction is not None:
            pattern = decode_json_field(construction, "pattern", "pattern_json", [])
            template = decode_json_field(construction, "frame_template", "frame_template_json", {})
        else:
            pc = select_construction_parsed(store, frame, lang)
            pattern = pc.pattern
            template = pc.template

        punct = default_punctuation(frame, template)
        clause_helper = sub_realizer if sub_realizer is not None else realizer_obj
        tokens = realizer_obj._render_pattern_tokens(frame, pattern, clause_helper)
        if not tokens:
            tokens = realizer_obj._fallback_tokens(frame, clause_helper)

        wrappers = resolve_wrappers_for_frame(store, frame, lang, wrapper_ids, attach_wrappers)
        if wrappers:
            raw_core = finalize_sentence_text(tokens, punctuation=punct, capitalize=False)
            return attach_pragmatic_wrappers_text(raw_core, wrappers, lang, lower_core=False)
        return finalize_sentence_text(tokens, punctuation=punct, capitalize=capitalize)


def render_embedded_clause(realizer_obj: Any, store: MemoryStore, frame: SemanticFrame, lang: Lang) -> str:
    """Realize an embedded sub-clause without outer punctuation, wrappers, or forced cap."""
    try:
        pc = select_construction_parsed(store, frame, lang)
        cx: Mapping[str, Any] = pc.row
    except LookupError:
        cx = {"pattern": [], "frame_template": {"punctuation": ""}}
    text = realizer_obj.realize(
        frame, cx, attach_wrappers=False, sub_realizer=realizer_obj, capitalize=False
    )
    body, _ = split_trailing_punct(text)
    return body


__all__ = [
    "DEFAULT_LEXICON_CACHE_MAXSIZE",
    "FUNCTION_POS",
    "FUNCTION_TAG_TO_PARTICLE_ID",
    "ParsedConstruction",
    "ParticleHint",
    "StoreReadCache",
    "attach_pragmatic_wrappers_text",
    "cached_constructions",
    "cached_get_concept",
    "cached_get_construction",
    "cached_lookup_irregular_inflected",
    "cached_lookup_irregular_lemma",
    "cached_lookup_lexicon_en",
    "cached_lookup_lexicon_vi_exact",
    "cached_lookup_lexicon_vi_no_accent",
    "cached_lookup_surface_rows",
    "check_literal_requirements",
    "clamp_max_candidates",
    "clear_store_cache",
    "coerce_pos_tag",
    "collapse_whitespace",
    "decode_json_field",
    "default_punctuation",
    "extract_pragmatic_wrappers",
    "fallback_concept_surface",
    "finalize_sentence_text",
    "get_store_cache",
    "is_plural_quantity",
    "is_punct_token",
    "is_query_entity",
    "lookup_surface_generic",
    "normalize_smart_quotes",
    "parse_construction_row",
    "render_clause_with_realizer",
    "render_embedded_clause",
    "resolve_oov_bytes",
    "resolve_wrappers_for_frame",
    "scoped_store_cache",
    "score_construction",
    "score_parsed_construction",
    "select_construction_parsed",
    "select_diverse_token_candidates",
    "split_trailing_punct",
]
