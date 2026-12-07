"""English Neural-First Soft Surface frontend, morphology, and Nấc-1 realizer.

CRITICAL ARCHITECTURAL RULE (Neural-First Soft Surface, AI_RESEARCH_FOUNDATIONS §3.1):
- ``EnglishSurfaceFrontend`` ONLY normalizes text (NFC + contraction expansion),
  strips configured ``Pragmatic Wrapper``s from SQLite, and emits a parallel
  UTF-8 byte stream + Soft Lexicon Lattice (``A <= 3`` candidate concepts per token).
- It NEVER predicts or assigns ``Intent``, ``predicate``, semantic ``role``,
  or ``coreference`` — comprehension belongs solely to the M3 neural Prelude.
- ``EnglishRealizer`` and ``SurfaceRealizer`` perform deterministic Nấc-1
  realization from ``(SemanticFrame | BinGraph, Construction)`` + wrappers.
"""

from __future__ import annotations

import functools
import json
import re
from collections.abc import Mapping, Sequence
from enum import IntEnum
from typing import TYPE_CHECKING, Any

import numpy as np

from src.config import ModelConfig, load_model_config
from src.representation.frames import FrameEntity, SemanticFrame
from src.representation.graph import (
    BinGraph,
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
    LatticeSpan,
    LatticeToken,
    LexiconCandidate,
    SurfaceAnalysis,
    encode_sequence_bytes,
    is_oov_token,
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

_EN_LEXICAL_PARTICLES: dict[str, tuple[int, str]] = {
    "not": (int(ParticleHint.NEG), "NEG"),
    "never": (int(ParticleHint.NEG), "NEG"),
    "no": (int(ParticleHint.NEG), "NEG"),
    "will": (int(ParticleHint.TENSE_FUT), "TENSE_FUT"),
    "shall": (int(ParticleHint.TENSE_FUT), "TENSE_FUT"),
    "can": (int(ParticleHint.MODAL), "MODAL"),
    "could": (int(ParticleHint.MODAL), "MODAL"),
    "must": (int(ParticleHint.MODAL), "MODAL"),
    "should": (int(ParticleHint.MODAL), "MODAL"),
    "would": (int(ParticleHint.MODAL), "MODAL"),
    "may": (int(ParticleHint.MODAL), "MODAL"),
    "might": (int(ParticleHint.MODAL), "MODAL"),
    "the": (int(ParticleHint.DETERMINER), "DETERMINER"),
    "a": (int(ParticleHint.DETERMINER), "DETERMINER"),
    "an": (int(ParticleHint.DETERMINER), "DETERMINER"),
    "this": (int(ParticleHint.DEMONSTRATIVE), "DEMONSTRATIVE"),
    "that": (int(ParticleHint.DEMONSTRATIVE), "DEMONSTRATIVE"),
    "these": (int(ParticleHint.DEMONSTRATIVE), "DEMONSTRATIVE"),
    "those": (int(ParticleHint.DEMONSTRATIVE), "DEMONSTRATIVE"),
    "all": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    "every": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    "each": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    "some": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    "many": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    "few": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    "very": (int(ParticleHint.INTENSIFIER), "INTENSIFIER"),
    "quite": (int(ParticleHint.INTENSIFIER), "INTENSIFIER"),
    "too": (int(ParticleHint.INTENSIFIER), "INTENSIFIER"),
    "really": (int(ParticleHint.INTENSIFIER), "INTENSIFIER"),
    "'s": (int(ParticleHint.POSSESSIVE), "POSSESSIVE"),
    "of": (int(ParticleHint.POSSESSIVE), "POSSESSIVE"),
    "be": (int(ParticleHint.COPULA), "COPULA"),
    "am": (int(ParticleHint.COPULA), "COPULA"),
    "is": (int(ParticleHint.COPULA), "COPULA"),
    "are": (int(ParticleHint.COPULA), "COPULA"),
    "was": (int(ParticleHint.COPULA), "COPULA"),
    "were": (int(ParticleHint.COPULA), "COPULA"),
    "do": (int(ParticleHint.AUX_DO), "AUX_DO"),
    "does": (int(ParticleHint.AUX_DO), "AUX_DO"),
    "did": (int(ParticleHint.AUX_DO), "AUX_DO"),
    "have": (int(ParticleHint.AUX_HAVE), "AUX_HAVE"),
    "has": (int(ParticleHint.AUX_HAVE), "AUX_HAVE"),
    "had": (int(ParticleHint.AUX_HAVE), "AUX_HAVE"),
    "and": (int(ParticleHint.CONJUNCTION), "CONJUNCTION"),
    "or": (int(ParticleHint.CONJUNCTION), "CONJUNCTION"),
    "but": (int(ParticleHint.CONJUNCTION), "CONJUNCTION"),
    "because": (int(ParticleHint.CONJUNCTION), "CONJUNCTION"),
    "if": (int(ParticleHint.CONJUNCTION), "CONJUNCTION"),
    "then": (int(ParticleHint.CONJUNCTION), "CONJUNCTION"),
    "what": (int(ParticleHint.WH_WORD), "WH_WORD"),
    "who": (int(ParticleHint.WH_WORD), "WH_WORD"),
    "where": (int(ParticleHint.WH_WORD), "WH_WORD"),
    "when": (int(ParticleHint.WH_WORD), "WH_WORD"),
    "why": (int(ParticleHint.WH_WORD), "WH_WORD"),
    "how": (int(ParticleHint.WH_WORD), "WH_WORD"),
    "which": (int(ParticleHint.WH_WORD), "WH_WORD"),
    "please": (int(ParticleHint.PRAGMATIC_PART), "POLITE"),
    "well": (int(ParticleHint.PRAGMATIC_PART), "DISCOURSE"),
    "hey": (int(ParticleHint.PRAGMATIC_PART), "DISCOURSE"),
}

_FUNCTION_POS = frozenset(
    {PosTag.DET, PosTag.AUX, PosTag.PART, PosTag.CLF, PosTag.CONJ, PosTag.WH, PosTag.ADP}
)


@functools.lru_cache(maxsize=1)
def _get_default_model_config() -> ModelConfig:
    return load_model_config()


def _resolve_oov_bytes(model_config: ModelConfig | None, max_oov_bytes: int | None) -> int:
    if max_oov_bytes is not None:
        if max_oov_bytes < 1:
            raise ValueError(f"max_oov_bytes must be >= 1, got {max_oov_bytes}")
        return int(max_oov_bytes)
    cfg = model_config or _get_default_model_config()
    return int(cfg.structure.max_oov_bytes)


def _clamp_max_candidates(max_candidates: int) -> int:
    return max(1, min(int(max_candidates), MAX_LATTICE_CANDIDATES))


def _parse_pos_tag(raw: str | PosTag | None) -> PosTag:
    if isinstance(raw, PosTag):
        return raw
    if not raw:
        return PosTag.OOV
    key = str(raw).strip().upper()
    aliases = {
        "PREP": "ADP",
        "CCONJ": "CONJ",
        "SCONJ": "CONJ",
        "PRN": "PRON",
        "PRO": "PRON",
        "CLASSIFIER": "CLF",
        "INTERJ": "INTJ",
    }
    key = aliases.get(key, key)
    try:
        return PosTag[key]
    except KeyError:
        return PosTag.OOV


def _parse_json_field(row: Mapping[str, Any], key: str, json_key: str, default: Any) -> Any:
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


def _is_punct_token(tok: str) -> bool:
    return bool(tok) and all(not ch.isalnum() and ch != "'" for ch in tok)


def _normalize_smart_quotes(text: str) -> str:
    return (
        text.replace("\u2019", "'")
        .replace("\u2018", "'")
        .replace("\u02bc", "'")
        .replace("\u201c", '"')
        .replace("\u201d", '"')
        .replace("\u00a0", " ")
    )


def _collapse_whitespace(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip()


_TRAILING_PUNCT_RE = re.compile(r"([.?!…]+)\s*$")


def _split_trailing_punct(text: str) -> tuple[str, str]:
    stripped = text.strip()
    m = _TRAILING_PUNCT_RE.search(stripped)
    if not m:
        return stripped, ""
    return stripped[: m.start()].rstrip(), m.group(1)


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
    sep = r"(\s*[,;:]\s*)" if require_comma else r"(\s*[,;:]\s*|\s+)"
    pattern = re.compile(
        rf"^{re.escape(pref)}{sep}(.+)$",
        flags=re.IGNORECASE | re.UNICODE,
    )
    m = pattern.match(body)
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
    sep = r"(\s*[,;:]\s*)" if require_comma else r"(\s*[,;:]\s*|\s+)"
    pattern = re.compile(
        rf"^(.+?){sep}{re.escape(suff)}$",
        flags=re.IGNORECASE | re.UNICODE,
    )
    m = pattern.match(body)
    if not m:
        return None
    had_comma = any(ch in ",;:" for ch in m.group(2))
    rest = m.group(1).strip(" ,;:")
    return (rest, had_comma) if rest else None


def _first_word_lower(text: str) -> str:
    m = re.match(r"[^\W\d_]+", text.lstrip(), flags=re.UNICODE)
    return m.group(0).lower() if m else ""


def _last_word_lower(text: str) -> str:
    matches = re.findall(r"[^\W\d_]+", text.rstrip(), flags=re.UNICODE)
    return matches[-1].lower() if matches else ""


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
    nfc = _collapse_whitespace(_normalize_smart_quotes(normalize_nfc(text)))
    if not nfc:
        return "", ()

    body, trail_punct = _split_trailing_punct(nfc)
    if not body:
        return nfc, ()

    raw_rows = list(store.get_pragmatic_wrappers(lang=lang.name))
    if not raw_rows:
        return nfc, ()

    def _sort_key(row: Mapping[str, Any]) -> tuple[int, float, int, str]:
        pos = str(row.get("position", "")).upper()
        pos_order = 0 if pos == "CIRCUMFIX" else 1
        pref = str(row.get("prefix_text", "") or "").strip()
        suff = str(row.get("suffix_text", "") or "").strip()
        prio = float(row.get("priority", 1.0))
        return (pos_order, -prio, -(len(pref) + len(suff)), str(row.get("wrapper_id", "")))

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
            bigram = f"{pref_l} {next_w}"
            hits = [
                r
                for r in store.lookup_lexicon_vi(bigram, allow_no_accent=False)
                if str(r.get("status", "SEED")).upper() != "REJECTED"
            ]
            if hits:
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

    wrappers_sorted = sorted(raw_rows, key=_sort_key)
    extracted: list[ExtractedWrapper] = []
    used_ids: set[str] = set()

    changed = True
    while changed and body:
        changed = False
        for row in wrappers_sorted:
            wid = str(row["wrapper_id"])
            if wid in used_ids:
                continue
            status = str(row.get("status", "SEED")).upper()
            if status == "REJECTED":
                continue
            pos = str(row["position"]).upper()
            pref = normalize_nfc(str(row.get("prefix_text") or "")).strip()
            suff = normalize_nfc(str(row.get("suffix_text") or "")).strip()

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


def select_diverse_token_candidates(
    covering: Sequence[tuple[int, LexiconCandidate]],
    max_candidates: int,
) -> tuple[LexiconCandidate, ...]:
    """Select up to ``max_candidates`` (<= 3) candidates for one token position.

    Deduplicates by ``(concept_id, span_start, span_end)`` keeping the best
    ``match_priority``. When multiple spans cover the token (e.g. overlapping
    compounds ``[học sinh]`` and ``[sinh học]`` plus ``[sinh]``), round-robins
    the top-1 candidate from each distinct span (compounds first within the same
    ``match_priority``) before filling remaining slots by
    ``(match_priority, span_is_single, -span_len, sense_rank, -prior_prob)``.
    For single-span homonyms (e.g. ``"đá"`` or ``"light"``), this reduces directly
    to ``(match_priority, sense_rank, -prior_prob)``.
    """
    cap = _clamp_max_candidates(max_candidates)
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
            by_span[sk][0][0],  # best match_priority in span (exact < irregular < lemma < no_accent)
            0 if (sk[1] - sk[0]) > 1 else 1,  # multi-word compounds first
            -(sk[1] - sk[0]),  # longer compound before shorter
            sk[0],  # left-to-right tie-break
            by_span[sk][0][1].sense_rank,
            -by_span[sk][0][1].prior_prob,
        ),
    )

    chosen: list[LexiconCandidate] = []
    chosen_keys: set[tuple[str, int, int]] = set()

    # Pass 1: top-1 from each distinct span so overlapping compounds survive A <= 3.
    for sk in span_order:
        if len(chosen) >= cap:
            break
        _, cand = by_span[sk][0]
        ckey = (cand.concept_id, cand.span_start, cand.span_end)
        if ckey not in chosen_keys:
            chosen.append(cand)
            chosen_keys.add(ckey)

    # Pass 2: fill remaining slots ordered by quality across all covering spans.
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


def finalize_sentence_text(
    tokens: Sequence[str],
    punctuation: str = ".",
    *,
    capitalize: bool = True,
) -> str:
    """Join surface tokens with clean punctuation spacing and optional sentence capitalization."""
    cleaned: list[str] = []
    for raw in tokens:
        part = _collapse_whitespace(str(raw))
        if not part:
            continue
        cleaned.append(part)

    if not cleaned:
        return ""

    text = " ".join(cleaned)
    # Remove spaces before standard closing punctuation and possessives without mangling quotes
    text = re.sub(r"\s+([.,!?;:…])", r"\1", text)
    text = re.sub(r"(\w)\s+(['’]s)\b", r"\1\2", text)
    text = re.sub(r"([A-Za-z]s)\s+(['’])(?!\w)", r"\1\2", text)
    text = re.sub(r"([(\[{“‘])\s+", r"\1", text)
    text = re.sub(r"\s+([)\]}”’])", r"\1", text)
    # Fix accidental duplicate commas / leading punctuation
    text = re.sub(r",\s*,+", ",", text)
    text = re.sub(r"^[,;:\s]+", "", text)
    text = text.strip()
    if not text:
        return ""

    if capitalize:
        # Capitalize the first character if alphabetic (allowing only leading quotes/brackets,
        # NOT skipping past leading digits like "2 quyển sách" or "3 red apples").
        for idx, ch in enumerate(text):
            if ch in "\"'([{“‘":
                continue
            if ch.isalpha():
                text = text[:idx] + ch.upper() + text[idx + 1 :]
            break

    if punctuation:
        body, existing = _split_trailing_punct(text)
        if existing:
            if existing == "..." or existing == "…":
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
    """Lowercase the first char of ``core`` after a wrapper prefix unless proper noun / EN 'I'."""
    if not core:
        return core
    first_word = core.split(" ", 1)[0].rstrip(".,!?;:")
    if lang == Lang.EN and first_word in {"I", "I'm", "I've", "I'll", "I'd"}:
        return core
    # Keep ALL-CAPS acronyms as-is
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
    """Re-attach one or more Pragmatic Wrappers in outer-to-inner extraction order.

    ``wrappers`` is expected in outer-first order (matching ``extract_pragmatic_wrappers``),
    so re-attachment applies ``reversed(wrappers)`` from innermost to outermost.
    Set ``lower_core=False`` when ``core_text`` is still un-capitalized so proper nouns
    (e.g. ``"Nam"``, ``"Lan"``) retain their initial uppercase letter.
    """
    text = normalize_nfc(core_text).strip()
    if not text:
        return text
    if not wrappers:
        body, punct = _split_trailing_punct(text)
        return finalize_sentence_text([body], punctuation=punct)

    body, punct = _split_trailing_punct(text)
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


def _resolve_wrappers_for_frame(
    store: MemoryStore,
    frame: SemanticFrame,
    lang: Lang,
    wrapper_ids: Sequence[str] | None,
    attach_wrappers: bool,
) -> list[dict[str, Any]]:
    if not attach_wrappers:
        return []
    rows = [dict(r) for r in store.get_pragmatic_wrappers(lang=lang.name)]
    if not rows:
        return []
    by_id = {str(r["wrapper_id"]): r for r in rows}

    if wrapper_ids is not None:
        return [by_id[wid] for wid in wrapper_ids if wid in by_id]

    selected: list[dict[str, Any]] = []
    seen: set[str] = set()
    rows_sorted = sorted(rows, key=lambda r: -float(r.get("priority", 1.0)))

    # Match explicit pragmatic_tags (either wrapper_id or nuance_tag)
    for tag in frame.pragmatic_tags:
        if tag in by_id and tag not in seen:
            selected.append(by_id[tag])
            seen.add(tag)
            continue
        for row in rows_sorted:
            wid = str(row["wrapper_id"])
            if wid in seen:
                continue
            if str(row.get("nuance_tag", "")).lower() == tag.lower():
                allowed = _parse_json_field(row, "allowed_intents", "allowed_intents_json", [])
                if not allowed or frame.intent.name in allowed:
                    selected.append(row)
                    seen.add(wid)
                    break

    # Match nuance_vec_ref if no pragmatic_tags resolved a wrapper
    if not selected and frame.nuance_vec_ref is not None and frame.nuance_vec_ref > 0:
        for row in rows_sorted:
            if int(row.get("nuance_vec_ref", 0)) == frame.nuance_vec_ref:
                allowed = _parse_json_field(row, "allowed_intents", "allowed_intents_json", [])
                if not allowed or frame.intent.name in allowed:
                    selected.append(row)
                    break

    return selected


# ---------------------------------------------------------------------------
# English contraction expansion & tokenization
# ---------------------------------------------------------------------------

_EN_APOSTROPHE_CONTRACTIONS: dict[str, str] = {
    "cannot": "can not",
    "don't": "do not",
    "doesn't": "does not",
    "didn't": "did not",
    "can't": "can not",
    "won't": "will not",
    "shan't": "shall not",
    "ain't": "am not",
    "isn't": "is not",
    "aren't": "are not",
    "wasn't": "was not",
    "weren't": "were not",
    "haven't": "have not",
    "hasn't": "has not",
    "hadn't": "had not",
    "couldn't": "could not",
    "shouldn't": "should not",
    "wouldn't": "would not",
    "mustn't": "must not",
    "mightn't": "might not",
    "needn't": "need not",
    "i'm": "i am",
    "it's": "it is",
    "that's": "that is",
    "there's": "there is",
    "here's": "here is",
    "what's": "what is",
    "where's": "where is",
    "who's": "who is",
    "when's": "when is",
    "why's": "why is",
    "how's": "how is",
    "he's": "he is",
    "she's": "she is",
    "let's": "let us",
    "we're": "we are",
    "they're": "they are",
    "you're": "you are",
    "what're": "what are",
    "who're": "who are",
    "where're": "where are",
    "how're": "how are",
    "i've": "i have",
    "we've": "we have",
    "they've": "they have",
    "you've": "you have",
    "there've": "there have",
    "who've": "who have",
    "what've": "what have",
    "could've": "could have",
    "should've": "should have",
    "would've": "would have",
    "might've": "might have",
    "must've": "must have",
    "i'll": "i will",
    "we'll": "we will",
    "they'll": "they will",
    "you'll": "you will",
    "he'll": "he will",
    "she'll": "she will",
    "it'll": "it will",
    "that'll": "that will",
    "there'll": "there will",
    "i'd": "i would",
    "we'd": "we would",
    "they'd": "they would",
    "you'd": "you would",
    "he'd": "he would",
    "she'd": "she would",
    "it'd": "it would",
    "who'd": "who would",
    "that'd": "that would",
    "there'd": "there would",
}

_EN_SPACED_CONTRACTIONS: dict[str, str] = {
    k.replace("'", " "): v
    for k, v in _EN_APOSTROPHE_CONTRACTIONS.items()
    if "'" in k
    and k
    not in {
        # Avoid ambiguous spaced English bigrams
        "he'd",
        "she'd",
        "we'd",
        "i'd",
        "you'd",
        "they'd",
        "it'd",
        "who'd",
        "that'd",
        "there'd",
        "let's",
    }
}

_EN_SKIP_ADVERBS = frozenset({"not", "already", "just", "never", "ever", "always", "still", "also"})
_EN_HAS_PARTICIPLES = frozenset(
    {
        "been",
        "had",
        "done",
        "gone",
        "eaten",
        "drunk",
        "seen",
        "taken",
        "given",
        "known",
        "begun",
        "flown",
        "forgotten",
        "got",
        "gotten",
        "heard",
        "meant",
        "run",
        "said",
        "sat",
        "slept",
        "spoken",
        "stood",
        "swum",
        "taught",
        "thought",
        "thrown",
        "told",
        "woken",
        "won",
        "bought",
        "brought",
        "caught",
        "come",
        "drawn",
        "fallen",
        "become",
        "grown",
        "shown",
        "sung",
        "driven",
        "ridden",
        "chosen",
        "stolen",
        "bitten",
        "hidden",
        "risen",
    }
)
_EN_HAD_EXTRA_PARTICIPLES = _EN_HAS_PARTICIPLES | frozenset(
    {
        "better",
        "broken",
        "built",
        "cut",
        "felt",
        "found",
        "held",
        "hit",
        "kept",
        "laid",
        "left",
        "let",
        "lost",
        "made",
        "met",
        "paid",
        "put",
        "quit",
        "read",
        "sent",
        "set",
        "shut",
        "sold",
        "spent",
        "worn",
        "written",
    }
)
_EN_NOT_ED_PARTICIPLE = frozenset(
    {
        "need",
        "feed",
        "seed",
        "bleed",
        "breed",
        "speed",
        "heed",
        "weed",
        "shed",
        "fled",
        "wed",
        "sled",
        "embed",
        "shred",
        "proceed",
        "succeed",
        "exceed",
        "agreed",  # already past participle; keep in check below
    }
) - {"agreed"}
_EN_AMBIG_S = frozenset(
    {
        "it's",
        "he's",
        "she's",
        "that's",
        "there's",
        "here's",
        "what's",
        "where's",
        "who's",
        "when's",
        "why's",
        "how's",
    }
)
_EN_AMBIG_D = frozenset(
    {
        "i'd",
        "we'd",
        "they'd",
        "you'd",
        "he'd",
        "she'd",
        "it'd",
        "who'd",
        "that'd",
        "there'd",
    }
)
_EN_AINT_PLURAL = frozenset({"we", "they", "you"})
_EN_AINT_3SG = frozenset({"he", "she", "it", "that", "this", "there", "here", "what", "who"})

_EN_APOS_RE = re.compile(
    r"(?<!-)\b("
    + "|".join(re.escape(k) for k in sorted(_EN_APOSTROPHE_CONTRACTIONS, key=len, reverse=True))
    + r")\b(?!-)",
    flags=re.IGNORECASE,
)

_EN_SPACED_RE = re.compile(
    r"(?<!-)\b("
    + "|".join(
        re.escape(k).replace(r"\ ", r"\s+")
        for k in sorted(_EN_SPACED_CONTRACTIONS, key=len, reverse=True)
    )
    + r")\b(?!-)",
    flags=re.IGNORECASE,
)

_EN_TOKEN_RE = re.compile(
    r"'s\b|(?<=[A-Za-z]s)'(?!\w)|\d+(?:,\d{3})*(?:\.\d+)?|[A-Za-z]+(?:-[A-Za-z]+)*|[^\W\d_]+|[.?!,;:()\[\]{}\"…—–\-]"
)


def _match_case(source: str, replacement: str) -> str:
    letters = [c for c in source if c.isalpha()]
    if len(letters) > 1 and all(c.isupper() for c in letters):
        return replacement.upper()
    if source and source[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _peek_next_content_word(text: str, end_pos: int) -> str:
    tail = text[end_pos:]
    words = re.findall(r"[A-Za-z]+", tail[:48])
    for idx, w in enumerate(words):
        lw = w.lower()
        if idx == 0 and lw in _EN_SKIP_ADVERBS:
            continue
        return lw
    return ""


def _peek_prev_word(text: str, start_pos: int) -> str:
    head = text[max(0, start_pos - 32) : start_pos]
    words = re.findall(r"[A-Za-z]+", head)
    return words[-1].lower() if words else ""


def expand_contractions(text: str) -> str:
    """Expand EN apostrophe contractions, ``cannot``, curly apostrophes, and spaced typos.

    Uses strictly lightweight surface-token morphology hints for ambiguous ``'s`` (``has``
    vs ``is``), ``'d`` (``had`` vs ``would``), and ``ain't`` agreement, while avoiding
    corrupting hyphenated words (``we re-read``) or capitalized initials (``Don T``).
    """
    norm = _normalize_smart_quotes(normalize_nfc(text))

    def _replace_apos(match: re.Match[str]) -> str:
        raw = match.group(1)
        low = raw.lower()
        if low in _EN_AMBIG_S:
            nxt = _peek_next_content_word(norm, match.end())
            if nxt in _EN_HAS_PARTICIPLES:
                base = low.split("'", 1)[0]
                return _match_case(raw, f"{base} has")
        elif low in _EN_AMBIG_D:
            nxt = _peek_next_content_word(norm, match.end())
            is_ed = nxt.endswith("ed") and len(nxt) > 3 and nxt not in _EN_NOT_ED_PARTICIPLE
            if nxt in _EN_HAD_EXTRA_PARTICIPLES or is_ed:
                base = low.split("'", 1)[0]
                return _match_case(raw, f"{base} had")
        elif low == "ain't":
            prev = _peek_prev_word(norm, match.start())
            if prev in _EN_AINT_PLURAL:
                return _match_case(raw, "are not")
            if prev in _EN_AINT_3SG:
                return _match_case(raw, "is not")
            if prev == "i":
                return _match_case(raw, "am not")
            return _match_case(raw, "is not")
        exp = _EN_APOSTROPHE_CONTRACTIONS[low]
        return _match_case(raw, exp)

    def _replace_spaced(match: re.Match[str]) -> str:
        raw = match.group(1)
        parts = raw.split()
        if len(parts) == 2:
            first, second = parts
            # Guard capitalized initials / titlecase tokens like "Don T" or "I M Pei"
            if not second.islower() and not (
                first.isupper() and len(first) >= 2 and second.isupper()
            ):
                return raw
        key = re.sub(r"\s+", " ", raw.lower())
        apos_key = key.replace(" ", "'")
        if apos_key in _EN_AMBIG_S:
            nxt = _peek_next_content_word(norm, match.end())
            if nxt in _EN_HAS_PARTICIPLES:
                return _match_case(raw, f"{key.split()[0]} has")
        exp = _EN_SPACED_CONTRACTIONS[key]
        return _match_case(raw, exp)

    norm = _EN_APOS_RE.sub(_replace_apos, norm)
    norm = _EN_SPACED_RE.sub(_replace_spaced, norm)
    return _collapse_whitespace(norm)


def tokenize_en(text: str) -> list[str]:
    """Tokenize normalized English text into word, possessive ``'s``, number, and punctuation tokens."""
    cleaned = _collapse_whitespace(_normalize_smart_quotes(normalize_nfc(text)))
    if not cleaned:
        return []
    return _EN_TOKEN_RE.findall(cleaned)


# ---------------------------------------------------------------------------
# English Morphology (irregular table from MemoryStore + regular rules)
# ---------------------------------------------------------------------------

_VOWELS = frozenset("aeiou")
_NO_DOUBLE_FINAL = frozenset("wxy")
_DOUBLE_KEEP_FINAL = frozenset("lsfz")
_STRESSED_FINAL_TWO_SYL = frozenset(
    {
        "admit",
        "allot",
        "begin",
        "commit",
        "compel",
        "confer",
        "control",
        "defer",
        "emit",
        "equip",
        "excel",
        "expel",
        "forget",
        "occur",
        "omit",
        "patrol",
        "permit",
        "prefer",
        "propel",
        "rebel",
        "refer",
        "regret",
        "remit",
        "repel",
        "submit",
        "transfer",
        "transmit",
    }
)
_NO_STRIP_EED_WORDS = frozenset(
    {
        "bleed",
        "breed",
        "exceed",
        "feed",
        "greed",
        "heed",
        "indeed",
        "need",
        "proceed",
        "reed",
        "seed",
        "speed",
        "steed",
        "succeed",
        "tweed",
        "weed",
    }
)
_PRONOUNCEABLE_A_ACRONYMS = frozenset({"nasa", "nato", "ram", "rom", "laser", "radar", "scuba"})


def _has_vowel(stem: str) -> bool:
    return any(ch in "aeiouy" for ch in stem)
_NO_STRIP_S_WORDS = frozenset(
    {
        "is",
        "as",
        "us",
        "his",
        "has",
        "was",
        "this",
        "yes",
        "bus",
        "gas",
        "plus",
        "thus",
        "glass",
        "grass",
        "class",
        "pass",
        "less",
        "dress",
        "across",
        "chess",
        "moss",
        "loss",
        "boss",
        "cross",
    }
)
_AN_EXCEPTIONS = frozenset({"hour", "hourly", "honest", "honestly", "honor", "honour", "honorable", "honourable", "heir", "heiress", "heirloom"})
_A_EXCEPTIONS_EXACT = frozenset(
    {
        "one",
        "once",
        "use",
        "used",
        "user",
        "users",
        "useful",
        "useless",
        "usual",
        "usually",
        "unit",
        "units",
        "united",
        "union",
        "unions",
        "unique",
        "unisex",
        "universe",
        "universal",
        "university",
        "universities",
        "uniform",
        "uniforms",
        "unicorn",
        "unicorns",
        "unicycle",
        "unanimous",
        "unilateral",
        "utensil",
        "utensils",
        "utility",
        "utilities",
        "utopia",
        "utopian",
        "ukulele",
        "uranium",
        "ubiquitous",
        "euro",
        "euros",
        "european",
        "europeans",
        "ewe",
        "eulogy",
        "euphemism",
        "ouija",
    }
)
_AN_ACRONYM_LETTERS = frozenset("aefhilmnorsx")

# Minimal built-in fallback used ONLY when ``store is None`` (or for closed aux forms)
_BUILTIN_IRREGULAR_ROWS: tuple[tuple[str, str, str, str], ...] = (
    ("be", "VERB", "PRES_1SG", "am"),
    ("be", "VERB", "PRES_3SG", "is"),
    ("be", "VERB", "PRES_PL", "are"),
    ("be", "VERB", "PAST", "was"),
    ("be", "VERB", "PAST_PL", "were"),
    ("be", "VERB", "PAST_PART", "been"),
    ("be", "VERB", "PROG", "being"),
    ("have", "VERB", "PRES_3SG", "has"),
    ("have", "VERB", "PAST", "had"),
    ("have", "VERB", "PAST_PART", "had"),
    ("have", "VERB", "PROG", "having"),
    ("do", "VERB", "PRES_3SG", "does"),
    ("do", "VERB", "PAST", "did"),
    ("do", "VERB", "PAST_PART", "done"),
    ("go", "VERB", "PRES_3SG", "goes"),
    ("go", "VERB", "PAST", "went"),
    ("go", "VERB", "PAST_PART", "gone"),
    ("eat", "VERB", "PAST", "ate"),
    ("eat", "VERB", "PAST_PART", "eaten"),
    ("run", "VERB", "PAST", "ran"),
    ("run", "VERB", "PAST_PART", "run"),
    ("run", "VERB", "PROG", "running"),
    ("child", "NOUN", "PLURAL", "children"),
    ("man", "NOUN", "PLURAL", "men"),
    ("woman", "NOUN", "PLURAL", "women"),
    ("person", "NOUN", "PLURAL", "people"),
    ("mouse", "NOUN", "PLURAL", "mice"),
    ("sheep", "NOUN", "PLURAL", "sheep"),
    ("fish", "NOUN", "PLURAL", "fish"),
    ("deer", "NOUN", "PLURAL", "deer"),
    ("leaf", "NOUN", "PLURAL", "leaves"),
    ("knife", "NOUN", "PLURAL", "knives"),
    ("wolf", "NOUN", "PLURAL", "wolves"),
    ("foot", "NOUN", "PLURAL", "feet"),
    ("tooth", "NOUN", "PLURAL", "teeth"),
    ("goose", "NOUN", "PLURAL", "geese"),
    ("box", "NOUN", "PLURAL", "boxes"),
    ("good", "ADJ", "COMP", "better"),
    ("good", "ADJ", "SUPER", "best"),
    ("bad", "ADJ", "COMP", "worse"),
    ("bad", "ADJ", "SUPER", "worst"),
    ("far", "ADJ", "COMP", "farther"),
    ("far", "ADJ", "SUPER", "farthest"),
)

_AUX_ONLY_FALLBACK: dict[tuple[str, str], str] = {
    (lemma, form_tag): infl
    for lemma, pos, form_tag, infl in _BUILTIN_IRREGULAR_ROWS
    if pos == "VERB" and lemma in {"be", "have", "do"}
}


def _count_vowel_groups(word: str) -> int:
    return len(re.findall(r"[aeiouy]+", word))


def _should_double_final_consonant(lemma: str) -> bool:
    if len(lemma) < 3:
        return False
    c3, c2, c1 = lemma[-3], lemma[-2], lemma[-1]
    if c1 in _VOWELS or c1 in _NO_DOUBLE_FINAL:
        return False
    if c2 not in _VOWELS:
        return False
    if c3 in _VOWELS:
        # Exception: 'qu' + vowel + consonant (e.g. 'quit', 'equip')
        if not (len(lemma) >= 4 and lemma[-4:-2] == "qu"):
            return False
    if lemma in _STRESSED_FINAL_TWO_SYL:
        return True
    # Only double monosyllabic CVC stems (avoids 'open' -> 'openned', 'visit' -> 'visitted')
    return _count_vowel_groups(lemma) == 1


def _prefers_silent_e(stem: str) -> bool:
    """Heuristic ranking helper for whether ``stem + 'e'`` precedes bare ``stem``."""
    if len(stem) < 2:
        return False
    if stem[-1] in {"v", "c", "z"}:
        return True
    if len(stem) >= 3 and stem.endswith(("bl", "pl", "tl", "dl", "gl", "kl", "fl", "cl", "nc", "rg")):
        return True
    # Single-syllable CVC stem (e.g. mak->make, tak->take, mov->move, clos->close, writ->write)
    if (
        len(stem) >= 3
        and stem[-1] not in _VOWELS
        and stem[-1] not in {"w", "x", "y", "h"}
        and stem[-2] in _VOWELS
        and stem[-3] not in _VOWELS
        and _count_vowel_groups(stem) == 1
    ):
        return True
    # Two-letter VC stems like 'us' -> 'use'
    return len(stem) == 2 and stem[0] in _VOWELS and stem[1] not in _VOWELS


class EnglishMorphology:
    """English lemmatizer & inflector backed by ``morphology_irregular`` in ``MemoryStore``."""

    def __init__(self, store: MemoryStore | None = None) -> None:
        self.store = store
        self._builtin_by_inflected: dict[str, list[tuple[str, str, str]]] = {}
        self._builtin_by_lemma: dict[tuple[str, str, str], str] = {}
        for lemma, pos, form_tag, infl in _BUILTIN_IRREGULAR_ROWS:
            self._builtin_by_inflected.setdefault(infl, []).append((lemma, pos, form_tag))
            self._builtin_by_lemma[(lemma, pos, form_tag)] = infl

    def reload(self) -> None:
        """No-op hook: store queries read live SQLite tables including attached packs."""

    def _lookup_irreg_lemma(self, word: str, pos_name: str | None) -> list[tuple[str, str, str]]:
        if self.store is not None:
            rows = self.store.lookup_irregular_lemma(word, lang="EN", pos=pos_name)
            return [
                (str(r["lemma"]).lower(), str(r["pos"]).upper(), str(r["form_tag"]).upper())
                for r in rows
            ]
        hits = self._builtin_by_inflected.get(word, [])
        if pos_name is None:
            return list(hits)
        return [h for h in hits if h[1] == pos_name]

    def _lookup_irreg_inflected(self, lemma: str, pos_name: str, form_tag: str) -> str | None:
        if self.store is not None:
            forms = self.store.get_irregular_forms(
                lemma, lang="EN", pos=pos_name, form_tag=form_tag
            )
            if forms:
                return str(forms[0]["inflected"]).lower()
            if pos_name == "VERB":
                return _AUX_ONLY_FALLBACK.get((lemma, form_tag))
            return None
        return self._builtin_by_lemma.get((lemma, pos_name, form_tag))

    def lemmatize(
        self,
        word: str,
        pos_hint: PosTag | None = None,
    ) -> list[tuple[str, tuple[str, ...]]]:
        """Return prioritized candidate ``(lemma, morph_tags)`` pairs for an English word."""
        w = normalize_nfc(word).strip().lower()
        if not w or not any(ch.isalpha() for ch in w):
            return []

        pos_name: str | None = None
        if pos_hint in {PosTag.VERB, PosTag.NOUN, PosTag.ADJ}:
            pos_name = pos_hint.name

        results: list[tuple[str, tuple[str, ...]]] = []
        seen: set[tuple[str, tuple[str, ...]]] = set()

        def _add(lemma: str, tags: tuple[str, ...]) -> None:
            if not lemma:
                return
            key = (lemma, tags)
            if key not in seen:
                seen.add(key)
                results.append(key)

        # 1. Irregular table first (highest priority)
        irreg_hits = self._lookup_irreg_lemma(w, pos_name)
        for lemma, _pos, form_tag in irreg_hits:
            _add(lemma, (form_tag,))

        # 2. Regular plural / 3sg present rules
        allow_noun = pos_hint in {None, PosTag.NOUN}
        allow_verb = pos_hint in {None, PosTag.VERB}
        allow_adj = pos_hint in {None, PosTag.ADJ, PosTag.ADV}

        def _add_reg(lemma: str, tags: tuple[str, ...]) -> None:
            if lemma and _has_vowel(lemma):
                _add(lemma, tags)

        if (allow_noun or allow_verb) and len(w) > 2 and w not in _NO_STRIP_S_WORDS:
            s_tags: tuple[str, ...]
            if pos_hint == PosTag.NOUN:
                s_tags = ("PLURAL",)
            elif pos_hint == PosTag.VERB:
                s_tags = ("PRES_3SG",)
            else:
                s_tags = ("PRES_3SG", "PLURAL")

            if len(w) > 3 and w.endswith("ies") and w[-4] not in _VOWELS:
                if len(w) == 4:
                    # Short -ies: dies->die, lies->lie, ties->tie, pies->pie
                    _add_reg(w[:-1], s_tags)
                else:
                    _add_reg(w[:-3] + "y", s_tags)
                    _add_reg(w[:-1], s_tags)
            elif len(w) > 3 and w.endswith("ves"):
                if allow_noun:
                    _add_reg(w[:-3] + "f", ("PLURAL",))
                    _add_reg(w[:-3] + "fe", ("PLURAL",))
                if allow_verb:
                    _add_reg(w[:-1], ("PRES_3SG",))
            elif len(w) > 3 and w.endswith(("ses", "xes", "zes", "ches", "shes", "oes")):
                if w.endswith("oes"):
                    if len(w) <= 5:
                        # shoes->shoe, toes->toe, foes->foe, hoes->hoe
                        _add_reg(w[:-1], s_tags)
                        _add_reg(w[:-2], s_tags)
                    else:
                        _add_reg(w[:-2], s_tags)
                        _add_reg(w[:-1], s_tags)
                else:
                    _add_reg(w[:-2], s_tags)
                    if w.endswith("ses"):
                        _add_reg(w[:-1], s_tags)
            elif w.endswith("s") and not w.endswith(("ss", "us", "is")):
                _add_reg(w[:-1], s_tags)

        # 3. Regular past / past participle (-ed)
        if allow_verb and len(w) > 3 and w.endswith("ed"):
            ed_tags = ("PAST", "PAST_PART")
            if w.endswith("eed"):
                if w not in _NO_STRIP_EED_WORDS and len(w) >= 5:
                    # agreed->agree, freed->free, treed->tree, decreed->decree
                    _add_reg(w[:-1], ed_tags)
            elif len(w) > 4 and w.endswith("ied") and w[-4] not in _VOWELS:
                _add_reg(w[:-3] + "y", ed_tags)
            elif w.endswith("cked") and len(w) > 4:
                _add_reg(w[:-3], ed_tags)
                _add_reg(w[:-2], ed_tags)
            else:
                stem = w[:-2]
                if _has_vowel(stem):
                    if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in _VOWELS:
                        if stem[-1] in _DOUBLE_KEEP_FINAL:
                            _add_reg(stem, ed_tags)
                            _add_reg(stem[:-1], ed_tags)
                        else:
                            _add_reg(stem[:-1], ed_tags)
                            _add_reg(stem, ed_tags)
                    elif _prefers_silent_e(stem):
                        _add_reg(stem + "e", ed_tags)
                        _add_reg(stem, ed_tags)
                    else:
                        _add_reg(stem, ed_tags)
                        _add_reg(stem + "e", ed_tags)

        # 4. Regular progressive (-ing)
        if allow_verb and len(w) > 4 and w.endswith("ing"):
            ing_tags = ("PROG",)
            if w.endswith("ying") and len(w) >= 5 and w[-5] not in _VOWELS:
                # lying -> lie, dying -> die, tying -> tie; carrying -> carry
                stem_y = w[:-3]
                if len(stem_y) <= 2:
                    _add_reg(w[:-4] + "ie", ing_tags)
                    _add_reg(stem_y, ing_tags)
                else:
                    _add_reg(stem_y, ing_tags)
                    _add_reg(w[:-4] + "ie", ing_tags)
            elif w.endswith("cking") and len(w) > 5:
                _add_reg(w[:-4], ing_tags)
                _add_reg(w[:-3], ing_tags)
            else:
                stem = w[:-3]
                if _has_vowel(stem):
                    if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in _VOWELS:
                        if stem[-1] in _DOUBLE_KEEP_FINAL:
                            _add_reg(stem, ing_tags)
                            _add_reg(stem[:-1], ing_tags)
                        else:
                            _add_reg(stem[:-1], ing_tags)
                            _add_reg(stem, ing_tags)
                    elif _prefers_silent_e(stem):
                        _add_reg(stem + "e", ing_tags)
                        _add_reg(stem, ing_tags)
                    else:
                        _add_reg(stem, ing_tags)
                        if not stem.endswith("e"):
                            _add_reg(stem + "e", ing_tags)

        # 5. Regular comparative / superlative (-er / -est)
        if allow_adj and len(w) > 4 and w.endswith("est"):
            sup_tags = ("SUPER",)
            if w.endswith("iest") and len(w) > 5 and w[-5] not in _VOWELS:
                _add_reg(w[:-4] + "y", sup_tags)
            else:
                stem = w[:-3]
                if _has_vowel(stem):
                    if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in _VOWELS:
                        _add_reg(stem[:-1] if stem[-1] not in _DOUBLE_KEEP_FINAL else stem, sup_tags)
                        _add_reg(stem if stem[-1] not in _DOUBLE_KEEP_FINAL else stem[:-1], sup_tags)
                    elif _prefers_silent_e(stem):
                        _add_reg(stem + "e", sup_tags)
                        _add_reg(stem, sup_tags)
                    else:
                        _add_reg(stem, sup_tags)
                        _add_reg(stem + "e", sup_tags)
        elif allow_adj and len(w) > 3 and w.endswith("er"):
            comp_tags = ("COMP",)
            if w.endswith("ier") and len(w) > 4 and w[-4] not in _VOWELS:
                _add_reg(w[:-3] + "y", comp_tags)
            else:
                stem = w[:-2]
                if _has_vowel(stem):
                    if len(stem) >= 2 and stem[-1] == stem[-2] and stem[-1] not in _VOWELS:
                        _add_reg(stem[:-1] if stem[-1] not in _DOUBLE_KEEP_FINAL else stem, comp_tags)
                        _add_reg(stem if stem[-1] not in _DOUBLE_KEEP_FINAL else stem[:-1], comp_tags)
                    elif _prefers_silent_e(stem):
                        _add_reg(stem + "e", comp_tags)
                        _add_reg(stem, comp_tags)
                    else:
                        _add_reg(stem, comp_tags)
                        _add_reg(stem + "e", comp_tags)

        # Always allow base fallback if nothing matched (or if word itself wasn't emitted)
        if not results:
            _add(w, ())

        return results

    def inflect_verb(self, lemma: str, form_tag: str) -> str:
        """Inflect an English verb lemma (including phrasal verbs like ``'turn on'``)."""
        clean = _collapse_whitespace(normalize_nfc(lemma)).lower()
        if not clean:
            return ""
        tag = form_tag.strip().upper()
        if tag in {"BASE", "INF", "BARE"}:
            return clean

        if " " in clean:
            head, tail = clean.split(" ", 1)
            return f"{self.inflect_verb(head, tag)} {tail}"

        irreg = self._lookup_irreg_inflected(clean, "VERB", tag)
        if irreg is not None:
            return irreg

        if tag in {"PRES_1SG", "PRES_PL"}:
            return clean

        if tag == "PAST_PL":
            irreg_past = self._lookup_irreg_inflected(clean, "VERB", "PAST")
            if irreg_past is not None:
                return irreg_past
            tag = "PAST"

        if tag == "PRES_3SG":
            if clean == "quiz":
                return "quizzes"
            if len(clean) >= 2 and clean.endswith("y") and clean[-2] not in _VOWELS:
                return clean[:-1] + "ies"
            if clean.endswith(("s", "x", "z", "ch", "sh", "o")):
                return clean + "es"
            return clean + "s"

        if tag in {"PAST", "PAST_PART"}:
            if len(clean) >= 2 and clean.endswith("y") and clean[-2] not in _VOWELS:
                return clean[:-1] + "ied"
            if clean.endswith("e"):
                return clean + "d"
            if len(clean) >= 2 and clean.endswith("c") and clean[-2] in _VOWELS:
                return clean + "ked"
            if _should_double_final_consonant(clean):
                return clean + clean[-1] + "ed"
            return clean + "ed"

        if tag == "PROG":
            if clean.endswith("ie"):
                return clean[:-2] + "ying"
            if clean.endswith("e") and clean != "be" and not clean.endswith(("ee", "oe", "ye")):
                return clean[:-1] + "ing"
            if len(clean) >= 2 and clean.endswith("c") and clean[-2] in _VOWELS:
                return clean + "king"
            if _should_double_final_consonant(clean):
                return clean + clean[-1] + "ing"
            return clean + "ing"

        raise ValueError(f"Unsupported English verb form_tag: {form_tag!r}")

    def inflect_noun(self, lemma: str, plural: bool = False) -> str:
        """Inflect an English noun lemma (compound head noun is inflected when plural)."""
        clean = _collapse_whitespace(normalize_nfc(lemma)).lower()
        if not clean or not plural:
            return clean

        if " " in clean:
            prefix, head = clean.rsplit(" ", 1)
            return f"{prefix} {self.inflect_noun(head, plural=True)}"

        irreg = self._lookup_irreg_inflected(clean, "NOUN", "PLURAL")
        if irreg is not None:
            return irreg

        if clean == "quiz":
            return "quizzes"
        if len(clean) >= 2 and clean.endswith("y") and clean[-2] not in _VOWELS:
            return clean[:-1] + "ies"
        if clean.endswith(("s", "x", "z", "ch", "sh")):
            return clean + "es"
        return clean + "s"

    def choose_indefinite_article(self, next_word: str) -> str:
        """Choose ``'an'`` or ``'a'`` based on English onset sound & standard exceptions."""
        raw = normalize_nfc(next_word).strip().lstrip("\"'([{-–—")
        if not raw:
            return "a"
        first = raw.split()[0].rstrip("\"'.,!?;:)]}")
        if not first:
            return "a"
        # Evaluate leading segment of hyphenated compounds ("one-way", "hour-long", "x-ray", "F-16")
        lead = first.split("-", 1)[0] if "-" in first else first
        if not lead:
            lead = first

        low = lead.lower()
        if low in _PRONOUNCEABLE_A_ACRONYMS:
            return "a"
        # Single-letter or uppercase initialism ("MRI", "HTML", "HTTPS", "USA", "USB", "UK", "F")
        if lead.isalpha() and (len(lead) == 1 or (lead.isupper() and len(lead) <= 5)):
            if low == "a":
                return "an"
            if lead.isupper() and low not in _A_EXCEPTIONS_EXACT:
                if low[0] == "u":
                    return "a"
                return "an" if low[0] in _AN_ACRONYM_LETTERS else "a"
            if len(lead) == 1:
                return "an" if low in _AN_ACRONYM_LETTERS else "a"

        if low in _AN_EXCEPTIONS:
            return "an"
        if low in _A_EXCEPTIONS_EXACT:
            return "a"
        if re.match(r"^(?:8|11|18)(?:st|nd|rd|th)?$", low) or re.match(r"^8\d+(?:st|nd|rd|th)?$", low):
            return "an"
        return "an" if low[0] in _VOWELS else "a"


# ---------------------------------------------------------------------------
# English Neural-First Soft Surface Frontend
# ---------------------------------------------------------------------------


class EnglishSurfaceFrontend:
    """Neural-First English Soft Surface frontend (NO intent/role/predicate/coref rules)."""

    def __init__(self, store: MemoryStore, model_config: ModelConfig | None = None) -> None:
        self.store = store
        self.model_config = model_config or _get_default_model_config()
        self.morphology = EnglishMorphology(store=store)

    def normalize(self, text: str) -> str:
        """Normalize to Unicode NFC, expand contractions, and collapse whitespace."""
        return expand_contractions(text)

    def extract_wrappers(self, text: str) -> tuple[str, tuple[ExtractedWrapper, ...]]:
        """Extract configured English ``Pragmatic Wrapper``s from SQLite without emptying core."""
        return extract_pragmatic_wrappers(
            text,
            self.store,
            Lang.EN,
            comma_preferred_prefixes=frozenset({"well", "hey"}),
            comma_preferred_suffixes=frozenset({"right"}),
        )

    def _row_to_candidate(
        self,
        row: Mapping[str, Any],
        span_start: int,
        span_end: int,
        *,
        match_kind: str,
        morph_tags: tuple[str, ...] = (),
    ) -> LexiconCandidate:
        pos = _parse_pos_tag(row.get("pos"))
        concept_id = str(row["concept_id"])
        surface = str(row["surface"])
        lemma = str(row.get("lemma") or surface)
        morph_feats = _parse_json_field(row, "morph_features", "morph_features_json", {})
        func_tag: str | None = None
        if isinstance(morph_feats, Mapping) and morph_feats.get("function_tag"):
            func_tag = str(morph_feats["function_tag"])
        elif surface.lower() in _EN_LEXICAL_PARTICLES:
            func_tag = _EN_LEXICAL_PARTICLES[surface.lower()][1]
        is_func = concept_id.startswith("FUNC:") or pos in _FUNCTION_POS
        return LexiconCandidate(
            concept_id=concept_id,
            surface=surface,
            lemma=lemma,
            pos=pos,
            span_start=span_start,
            span_end=span_end,
            prior_prob=float(row.get("prior_prob", 1.0)),
            sense_rank=int(row.get("sense_rank", 1)),
            match_kind=match_kind,
            morph_tags=morph_tags,
            classifier=None,
            is_function_word=is_func,
            function_tag=func_tag,
        )

    def _lookup_en_rows(self, surface: str, *, by_lemma: bool = False) -> list[Mapping[str, Any]]:
        rows = self.store.lookup_lexicon_en(surface, by_lemma=by_lemma)
        return [r for r in rows if str(r.get("status", "SEED")).upper() != "REJECTED"]

    def analyze(
        self,
        text: str,
        *,
        max_candidates: int = MAX_LATTICE_CANDIDATES,
        max_surface_len: int | None = None,
        max_oov_bytes: int | None = None,
    ) -> SurfaceAnalysis:
        """Emit parallel UTF-8 byte stream + Soft Lexicon Lattice (``A <= 3``) for English text."""
        cap = _clamp_max_candidates(max_candidates)
        eff_oov_bytes = _resolve_oov_bytes(self.model_config, max_oov_bytes)

        normalized_text = self.normalize(text)
        core_text, wrappers = self.extract_wrappers(normalized_text)
        raw_tokens = tokenize_en(core_text)
        if max_surface_len is not None:
            raw_tokens = raw_tokens[:max_surface_len]

        n_tok = len(raw_tokens)
        norm_tokens = [tok.lower() for tok in raw_tokens]
        is_punct = [_is_punct_token(tok) for tok in raw_tokens]

        spans: list[LatticeSpan] = []
        covering: list[list[tuple[int, LexiconCandidate]]] = [[] for _ in range(n_tok)]

        # Check all contiguous non-punctuation spans of length 1..3 words
        for i in range(n_tok):
            if is_punct[i]:
                continue
            max_end = min(n_tok, i + 3)
            for j in range(i + 1, max_end + 1):
                if is_punct[j - 1]:
                    break
                span_len = j - i
                span_surface = " ".join(norm_tokens[i:j])
                span_items: list[tuple[int, LexiconCandidate]] = []
                seen_span: dict[tuple[str, PosTag], tuple[int, LexiconCandidate]] = {}

                def _record(
                    prio: int,
                    cand: LexiconCandidate,
                    bucket: dict[tuple[str, PosTag], tuple[int, LexiconCandidate]] = seen_span,
                ) -> None:
                    key = (cand.concept_id, cand.pos)
                    prev = bucket.get(key)
                    if prev is None or (prio, cand.sense_rank, -cand.prior_prob) < (
                        prev[0],
                        prev[1].sense_rank,
                        -prev[1].prior_prob,
                    ):
                        bucket[key] = (prio, cand)

                # Exact surface match
                for row in self._lookup_en_rows(span_surface):
                    cand = self._row_to_candidate(row, i, j, match_kind="exact")
                    _record(0, cand)

                if span_len == 1:
                    # Irregular & regular lemmatization candidates
                    irreg_lemmas = {
                        lem for lem, _p, _t in self.morphology._lookup_irreg_lemma(span_surface, None)
                    }
                    for lemma, morph_tags in self.morphology.lemmatize(span_surface):
                        if lemma == span_surface and not morph_tags:
                            continue
                        is_irreg = lemma in irreg_lemmas
                        prio = 1 if is_irreg else 2
                        mkind = "irregular" if is_irreg else "lemma"
                        lemma_rows = self._lookup_en_rows(lemma)
                        if not lemma_rows:
                            lemma_rows = self._lookup_en_rows(lemma, by_lemma=True)
                        for row in lemma_rows:
                            row_pos = _parse_pos_tag(row.get("pos"))
                            # Guard POS mismatches on regular inflection hypotheses
                            eff_tags = morph_tags
                            if not is_irreg:
                                if morph_tags == ("PLURAL",):
                                    if row_pos != PosTag.NOUN:
                                        continue
                                elif morph_tags == ("PRES_3SG",):
                                    if row_pos != PosTag.VERB:
                                        continue
                                elif morph_tags == ("PRES_3SG", "PLURAL"):
                                    if row_pos == PosTag.NOUN:
                                        eff_tags = ("PLURAL",)
                                    elif row_pos == PosTag.VERB:
                                        eff_tags = ("PRES_3SG",)
                                    else:
                                        continue
                                elif morph_tags == ("PROG",) and row_pos not in {
                                    PosTag.VERB,
                                    PosTag.ADJ,
                                }:
                                    continue
                                elif morph_tags in {("COMP",), ("SUPER",)} and row_pos not in {
                                    PosTag.ADJ,
                                    PosTag.ADV,
                                }:
                                    continue
                                elif morph_tags == ("PAST", "PAST_PART") and row_pos not in {
                                    PosTag.VERB,
                                    PosTag.ADJ,
                                }:
                                    continue
                            cand = self._row_to_candidate(
                                row, i, j, match_kind=mkind, morph_tags=eff_tags
                            )
                            _record(prio, cand)
                elif not seen_span:
                    # Light multi-word inflection: plural head noun or inflected first verb
                    last_word = norm_tokens[j - 1]
                    for lem, mtags in self.morphology.lemmatize(last_word, PosTag.NOUN):
                        if lem != last_word:
                            alt = " ".join([*norm_tokens[i : j - 1], lem])
                            for row in self._lookup_en_rows(alt):
                                _record(
                                    2,
                                    self._row_to_candidate(
                                        row, i, j, match_kind="lemma", morph_tags=mtags
                                    ),
                                )
                    first_word = norm_tokens[i]
                    for lem, mtags in self.morphology.lemmatize(first_word, PosTag.VERB):
                        if lem != first_word:
                            alt = " ".join([lem, *norm_tokens[i + 1 : j]])
                            for row in self._lookup_en_rows(alt):
                                _record(
                                    2,
                                    self._row_to_candidate(
                                        row, i, j, match_kind="lemma", morph_tags=mtags
                                    ),
                                )

                if seen_span:
                    span_items = sorted(
                        seen_span.values(),
                        key=lambda x: (x[0], x[1].sense_rank, -x[1].prior_prob, x[1].concept_id),
                    )
                    spans.append(
                        LatticeSpan(
                            start=i,
                            end=j,
                            surface=span_surface,
                            candidates=tuple(c for _, c in span_items),
                        )
                    )
                    for k in range(i, j):
                        covering[k].extend(span_items)

        surf_bytes, surf_mask = encode_sequence_bytes(
            raw_tokens,
            max_surface_len=max_surface_len,
            max_oov_bytes=eff_oov_bytes,
        )
        seq_len = int(surf_bytes.shape[0])
        cand_closed_ids = np.zeros((seq_len, 4), dtype=np.int32)
        cand_concept_ids_list: list[tuple[str | None, ...]] = []
        lattice_tokens: list[LatticeToken] = []

        for i in range(n_tok):
            raw_tok = raw_tokens[i]
            norm_tok = norm_tokens[i]
            if is_punct[i]:
                lt = LatticeToken(
                    index=i,
                    text=raw_tok,
                    normalized=norm_tok,
                    lemma_hint=norm_tok,
                    pos_hint=PosTag.PUNCT,
                    particle_id=int(ParticleHint.NONE),
                    is_oov=False,
                    candidates=(),
                    max_candidates=cap,
                )
                lattice_tokens.append(lt)
                cand_closed_ids[i] = (int(Lang.EN), int(PosTag.PUNCT), 0, 0)
                cand_concept_ids_list.append((None,) * cap)
                continue

            selected = select_diverse_token_candidates(covering[i], cap)
            tok_oov = is_oov_token(selected)
            if selected:
                top = selected[0]
                lemma_hint = top.lemma
                pos_hint = top.pos
            else:
                lem_guess = self.morphology.lemmatize(norm_tok)
                lemma_hint = lem_guess[0][0] if lem_guess else norm_tok
                pos_hint = PosTag.NUM if re.fullmatch(r"\d+(?:\.\d+)?", norm_tok) else PosTag.OOV
                if pos_hint == PosTag.NUM:
                    tok_oov = False

            particle_id = int(ParticleHint.NONE)
            if norm_tok in _EN_LEXICAL_PARTICLES:
                particle_id = _EN_LEXICAL_PARTICLES[norm_tok][0]
            else:
                for cand in selected:
                    if cand.function_tag and cand.function_tag.upper() in FUNCTION_TAG_TO_PARTICLE_ID:
                        particle_id = FUNCTION_TAG_TO_PARTICLE_ID[cand.function_tag.upper()]
                        break

            lt = LatticeToken(
                index=i,
                text=raw_tok,
                normalized=norm_tok,
                lemma_hint=lemma_hint,
                pos_hint=pos_hint,
                particle_id=particle_id,
                is_oov=tok_oov,
                candidates=selected,
                max_candidates=cap,
            )
            lattice_tokens.append(lt)
            cand_closed_ids[i] = (
                int(Lang.EN),
                int(pos_hint),
                int(particle_id),
                1 if tok_oov else 0,
            )
            padded_cids: list[str | None] = [c.concept_id for c in selected]
            while len(padded_cids) < cap:
                padded_cids.append(None)
            cand_concept_ids_list.append(tuple(padded_cids))

        # Pad cand_concept_ids when max_surface_len > n_tok
        while len(cand_concept_ids_list) < seq_len:
            cand_concept_ids_list.append((None,) * cap)

        return SurfaceAnalysis(
            lang=Lang.EN,
            raw_text=text,
            normalized_text=normalized_text,
            core_text=core_text,
            wrappers=wrappers,
            tokens=tuple(lattice_tokens),
            spans=tuple(spans),
            surf_bytes=surf_bytes,
            surf_mask=surf_mask,
            cand_closed_ids=cand_closed_ids,
            cand_concept_ids=tuple(cand_concept_ids_list),
        )


# ---------------------------------------------------------------------------
# English Nấc-1 Deterministic Surface Realizer (7-kind pattern DSL)
# ---------------------------------------------------------------------------

_EN_PRONOUN_SUBJ: dict[str, str] = {
    "CONCEPT:speaker": "I",
    "CONCEPT:listener": "you",
    "CONCEPT:third_sg_m": "he",
    "CONCEPT:third_sg_f": "she",
    "CONCEPT:third_sg_n": "it",
    "CONCEPT:speaker_pl": "we",
    "CONCEPT:third_pl": "they",
}
_EN_PRONOUN_OBJ: dict[str, str] = {
    "CONCEPT:speaker": "me",
    "CONCEPT:listener": "you",
    "CONCEPT:third_sg_m": "him",
    "CONCEPT:third_sg_f": "her",
    "CONCEPT:third_sg_n": "it",
    "CONCEPT:speaker_pl": "us",
    "CONCEPT:third_pl": "them",
}
_EN_PRONOUN_POSS: dict[str, str] = {
    "CONCEPT:speaker": "my",
    "CONCEPT:listener": "your",
    "CONCEPT:third_sg_m": "his",
    "CONCEPT:third_sg_f": "her",
    "CONCEPT:third_sg_n": "its",
    "CONCEPT:speaker_pl": "our",
    "CONCEPT:third_pl": "their",
}
_EN_SUBJECT_ROLES = frozenset(
    {EdgeType.AGENT, EdgeType.THEME, EdgeType.EXPERIENCER, EdgeType.TOPIC}
)
_EN_PRECEDING_PREPS = frozenset(
    {"for", "to", "from", "in", "on", "with", "at", "by", "of", "about", "into", "under", "near"}
)


def _is_query_entity(entity: FrameEntity) -> bool:
    return bool(entity.is_query or entity.kind == NodeKind.QUERY_VAR)
_EN_PREP_FALLBACK: dict[str, str] = {
    "CONCEPT:at_in": "in",
    "CONCEPT:at_on": "on",
    "CONCEPT:at_under": "under",
    "CONCEPT:at_near": "near",
    "CONCEPT:at_beside": "beside",
    "CONCEPT:at_behind": "behind",
    "CONCEPT:at_front": "in front of",
}
_EN_WH_BY_ROLE: dict[EdgeType, str] = {
    EdgeType.LOCATION: "where",
    EdgeType.SOURCE: "where",
    EdgeType.GOAL: "where",
    EdgeType.AGENT: "who",
    EdgeType.RECIPIENT: "who",
    EdgeType.POSSESSOR: "whose",
    EdgeType.QUANTITY: "how many",
    EdgeType.BECAUSE: "why",
    EdgeType.THEME: "what",
    EdgeType.PATIENT: "what",
    EdgeType.VALUE: "what",
    EdgeType.IS_A: "what",
    EdgeType.HAS_PROP: "what",
}
_EN_EDGE_PREP: dict[EdgeType, str] = {
    EdgeType.AT_IN: "in",
    EdgeType.AT_ON: "on",
    EdgeType.AT_UNDER: "under",
    EdgeType.AT_NEAR: "near",
    EdgeType.AT_BESIDE: "beside",
    EdgeType.LOCATION: "in",
    EdgeType.SOURCE: "from",
    EdgeType.GOAL: "to",
    EdgeType.PART_OF: "of",
    EdgeType.POSSESSOR: "of",
}
_EN_CONNECTOR_TEXT: dict[EdgeType, str] = {
    EdgeType.BECAUSE: "because",
    EdgeType.IF_THEN: "if",
    EdgeType.THEN: "then",
    EdgeType.AND: "and",
    EdgeType.OR: "or",
    EdgeType.BUT: "but",
    EdgeType.SUB_CLAUSE: "that",
}


def _fallback_concept_surface(concept_id: str | None) -> str:
    if not concept_id:
        return ""
    body = concept_id.split(":", 1)[1] if ":" in concept_id else concept_id
    for suffix in ("_adj", "_noun", "_obj", "_color", "_dir", "_mat", "_animal", "_stick", "_building"):
        if body.endswith(suffix) and len(body) > len(suffix):
            body = body[: -len(suffix)]
            break
    return body.replace("_", " ")


def _check_literal_requirements(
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
            # Emit literal iff at least one entity for this role is overt (not PRO_DROP)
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


def _is_plural_quantity(quantity: str | None) -> bool:
    if not quantity:
        return False
    q = quantity.strip().lower()
    if q in {"1", "one", "a", "an", "single", "một"}:
        return False
    if re.fullmatch(r"\d+(?:\.\d+)?", q):
        return float(q) != 1.0
    return q in {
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


def _lookup_surface_generic(
    store: MemoryStore,
    concept_id: str,
    lang: Lang,
    preferred_pos: str | None = None,
) -> str | None:
    """Lookup best surface form for ``concept_id`` from ``store``."""
    fn = getattr(store, "lookup_surface_for_concept", None)
    if callable(fn):
        try:
            res = fn(concept_id, lang=lang.name, pos=preferred_pos)
            if isinstance(res, str) and res:
                return res
            if isinstance(res, Mapping) and res.get("surface"):
                return str(res["surface"])
            if isinstance(res, Sequence) and not isinstance(res, (str, bytes)) and res:
                first = res[0]
                return str(first["surface"]) if isinstance(first, Mapping) else str(first)
        except TypeError:
            res = fn(concept_id, lang=lang.name)
            if isinstance(res, str) and res:
                return res
            if isinstance(res, Sequence) and not isinstance(res, (str, bytes)) and res:
                if preferred_pos:
                    for item in res:
                        if isinstance(item, Mapping) and str(item.get("pos", "")).upper() == preferred_pos:
                            return str(item["surface"])
                first = res[0]
                return str(first["surface"]) if isinstance(first, Mapping) else str(first)

        # Retry without POS filter if filtered lookup returned nothing
        if preferred_pos is not None:
            try:
                res = fn(concept_id, lang=lang.name, pos=None)
                if isinstance(res, str) and res:
                    return res
                if isinstance(res, Mapping) and res.get("surface"):
                    return str(res["surface"])
                if isinstance(res, Sequence) and not isinstance(res, (str, bytes)) and res:
                    first = res[0]
                    return str(first["surface"]) if isinstance(first, Mapping) else str(first)
            except TypeError:
                pass
    return None


class EnglishRealizer:
    """Deterministic Nấc-1 English realizer supporting the 7-kind construction DSL."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store
        self.morphology = EnglishMorphology(store=store)

    def lookup_surface(self, concept_id: str | None, preferred_pos: str | None = None) -> str:
        if not concept_id:
            return ""
        hit = _lookup_surface_generic(self.store, concept_id, Lang.EN, preferred_pos)
        if hit:
            return hit
        if preferred_pos == "ADP" and concept_id in _EN_PREP_FALLBACK:
            return _EN_PREP_FALLBACK[concept_id]
        return _fallback_concept_surface(concept_id)

    def _subject_person_number(self, entity: FrameEntity | None) -> str:
        """Return ``'1sg'``, ``'pl'`` (incl. 2nd person 'you'), or ``'3sg'``."""
        if entity is None:
            return "3sg"
        cid = entity.concept_id or ""
        if cid == "CONCEPT:speaker":
            return "1sg"
        if cid in {"CONCEPT:listener", "CONCEPT:speaker_pl", "CONCEPT:third_pl"}:
            return "pl"
        if entity.modifiers & int(ModifierFlag.PLURAL):
            return "pl"
        if _is_plural_quantity(entity.quantity):
            return "pl"
        return "3sg"

    def _agree_entity(
        self,
        frame: SemanticFrame,
        agree_role: str | None,
        pattern: Sequence[Mapping[str, Any]] | None = None,
    ) -> FrameEntity | None:
        if agree_role:
            try:
                ent = frame.get_arg(EdgeType[agree_role.upper()])
                if ent is not None:
                    return ent
            except KeyError:
                pass
        if pattern:
            for elem in pattern:
                ar = elem.get("agree_role")
                if ar:
                    try:
                        ent = frame.get_arg(EdgeType[str(ar).upper()])
                        if ent is not None:
                            return ent
                    except KeyError:
                        pass
        for fallback_role in (
            EdgeType.AGENT,
            EdgeType.POSSESSOR,
            EdgeType.THEME,
            EdgeType.EXPERIENCER,
            EdgeType.TOPIC,
        ):
            ent = frame.get_arg(fallback_role)
            if ent is not None:
                return ent
        return None

    def _is_uncountable_noun(self, concept_id: str | None) -> bool:
        if not concept_id:
            return False
        rows = self.store.lookup_surface_for_concept(concept_id, lang="EN", pos="NOUN")
        if not rows:
            return False
        feats = _parse_json_field(rows[0], "morph_features", "morph_features_json", {})
        return isinstance(feats, Mapping) and feats.get("countable") is False

    def render_np(
        self,
        entity: FrameEntity,
        *,
        role: EdgeType | None = None,
        pos_mode: str = "NP",
        is_subject: bool | None = None,
    ) -> str:
        """Render a ``FrameEntity`` into an English noun/adjective/number/concept phrase."""
        if entity.modifiers & int(ModifierFlag.PRO_DROP):
            return ""

        cid = entity.concept_id
        mods = int(entity.modifiers)

        if pos_mode == "NUM":
            if entity.quantity is not None:
                return str(entity.quantity)
            if entity.literal_value is not None:
                return str(entity.literal_value)
            return self.lookup_surface(cid, "NUM")

        if pos_mode == "ADJ":
            parts: list[str] = []
            if entity.literal_value:
                parts.append(entity.literal_value)
            elif cid:
                parts.append(self.lookup_surface(cid, "ADJ"))
            for prop in entity.properties:
                psurf = self.lookup_surface(prop, "ADJ")
                if psurf and psurf not in parts:
                    parts.append(psurf)
            return " ".join(parts)

        if pos_mode == "CONCEPT":
            if entity.literal_value is not None:
                return str(entity.literal_value)
            return self.lookup_surface(cid)

        # Bare literal or proper noun (e.g. "Nam", "Lan")
        if entity.kind == NodeKind.LITERAL and entity.literal_value is not None:
            return str(entity.literal_value)
        if entity.literal_value is not None and cid is None:
            return str(entity.literal_value)

        # Pronouns (nominative vs accusative from grammatical subject position)
        if (
            cid in _EN_PRONOUN_SUBJ
            and not entity.properties
            and not entity.quantity
            and entity.possessor is None
        ):
            use_subj = (role is None or role in _EN_SUBJECT_ROLES) if is_subject is None else is_subject
            return _EN_PRONOUN_SUBJ[cid] if use_subj else _EN_PRONOUN_OBJ[cid]

        # Proper name stored in literal_value alongside concept_id
        is_proper = False
        uncountable = False
        is_plural = bool(mods & int(ModifierFlag.PLURAL)) or _is_plural_quantity(entity.quantity)
        if entity.literal_value is not None and entity.literal_value[:1].isupper():
            head = entity.literal_value
            is_proper = True
        else:
            head_raw = self.lookup_surface(cid, "NOUN")
            uncountable = self._is_uncountable_noun(cid)
            if uncountable:
                is_plural = False
            head = self.morphology.inflect_noun(head_raw, plural=is_plural) if head_raw else ""

        adj_words = [self.lookup_surface(prop, "ADJ") for prop in entity.properties]
        adj_words = [w for w in adj_words if w]

        core_parts: list[str] = []
        if entity.quantity is not None:
            core_parts.append(str(entity.quantity))
        core_parts.extend(adj_words)
        if head:
            core_parts.append(head)
        core_np = " ".join(core_parts)

        # Determiner / demonstrative / possessor (skip bare determiner when core_np is empty)
        det = ""
        if entity.possessor is not None:
            pcid = entity.possessor.concept_id
            if pcid in _EN_PRONOUN_POSS and not entity.possessor.properties:
                det = _EN_PRONOUN_POSS[pcid]
            else:
                poss_str = self.render_np(
                    entity.possessor, role=EdgeType.POSSESSOR, is_subject=False
                )
                if poss_str:
                    det = f"{poss_str}'" if poss_str.endswith("s") else f"{poss_str}'s"
        elif not is_proper and core_np:
            if mods & int(ModifierFlag.PROXIMAL):
                det = "these" if is_plural else "this"
            elif mods & int(ModifierFlag.DISTAL):
                det = "those" if is_plural else "that"
            elif mods & int(ModifierFlag.DEF):
                det = "the"
            elif (
                (mods & int(ModifierFlag.INDEF))
                and not is_plural
                and not uncountable
                and entity.quantity is None
            ):
                det = self.morphology.choose_indefinite_article(core_np)

        np_parts: list[str] = []
        if det:
            np_parts.append(det)
        if core_np:
            np_parts.append(core_np)

        # Nested relations attached directly to the entity (e.g. "the key in the box")
        for rel_edge, child in entity.relations:
            prep = _EN_EDGE_PREP.get(rel_edge)
            child_str = self.render_np(child, role=rel_edge, is_subject=False)
            if child_str:
                if prep:
                    np_parts.append(f"{prep} {child_str}")
                else:
                    np_parts.append(child_str)

        return " ".join(np_parts)

    def _inflect_be(self, mods: int, person_num: str) -> str:
        if mods & int(ModifierFlag.PAST):
            return "were" if person_num == "pl" else "was"
        if person_num == "1sg":
            return "am"
        if person_num == "pl":
            return "are"
        return "is"

    def _inflect_do(self, mods: int, person_num: str) -> str:
        if mods & int(ModifierFlag.PAST):
            return "did"
        return "does" if person_num == "3sg" else "do"

    def _inflect_have(self, mods: int, person_num: str) -> str:
        if mods & int(ModifierFlag.PAST):
            return "had"
        return "has" if person_num == "3sg" else "have"

    def _modal_word(self, mods: int) -> str | None:
        if mods & int(ModifierFlag.FUT):
            return "will"
        if mods & int(ModifierFlag.CAN):
            return "can"
        if mods & int(ModifierFlag.MUST):
            return "must"
        if mods & int(ModifierFlag.SHOULD):
            return "should"
        return None

    def _compose_verb_after_aux(
        self,
        lemma: str,
        mods: int,
        aux_kind: str,
    ) -> str:
        has_perf = bool(mods & int(ModifierFlag.PERF))
        has_prog = bool(mods & int(ModifierFlag.PROG))
        has_pass = bool(mods & int(ModifierFlag.PASSIVE))
        if aux_kind == "modal":
            if has_perf and has_prog:
                return f"have been {self.morphology.inflect_verb(lemma, 'PROG')}"
            if has_perf and has_pass:
                return f"have been {self.morphology.inflect_verb(lemma, 'PAST_PART')}"
            if has_perf:
                return f"have {self.morphology.inflect_verb(lemma, 'PAST_PART')}"
            if has_prog and has_pass:
                return f"be being {self.morphology.inflect_verb(lemma, 'PAST_PART')}"
            if has_prog:
                return f"be {self.morphology.inflect_verb(lemma, 'PROG')}"
            if has_pass:
                return f"be {self.morphology.inflect_verb(lemma, 'PAST_PART')}"
            return lemma
        if aux_kind == "have":
            if has_prog:
                return f"been {self.morphology.inflect_verb(lemma, 'PROG')}"
            if has_pass:
                return f"been {self.morphology.inflect_verb(lemma, 'PAST_PART')}"
            return self.morphology.inflect_verb(lemma, "PAST_PART")
        if aux_kind == "be":
            if has_prog and has_pass:
                return f"being {self.morphology.inflect_verb(lemma, 'PAST_PART')}"
            if has_pass:
                return self.morphology.inflect_verb(lemma, "PAST_PART")
            if has_prog:
                return self.morphology.inflect_verb(lemma, "PROG")
            return lemma
        # aux_kind == "do"
        if (mods & int(ModifierFlag.WANT)) and lemma != "want":
            return f"want to {lemma}"
        return lemma

    def _compose_finite_verb_no_aux(
        self,
        lemma: str,
        mods: int,
        person_num: str,
        *,
        need_neg: bool,
        allow_modal: bool,
    ) -> tuple[str, bool]:
        """Compose a full EN finite verb phrase when no preceding ``aux`` emitted one."""
        neg_used = False
        neg_str = " not" if need_neg else ""
        modal = self._modal_word(mods)
        has_perf = bool(mods & int(ModifierFlag.PERF))
        has_prog = bool(mods & int(ModifierFlag.PROG))
        has_pass = bool(mods & int(ModifierFlag.PASSIVE))

        if modal and allow_modal:
            tail = self._compose_verb_after_aux(lemma, mods, "modal")
            neg_used = need_neg
            return f"{modal}{neg_str} {tail}", neg_used
        if (mods & int(ModifierFlag.WANT)) and lemma != "want":
            if need_neg:
                return f"{self._inflect_do(mods, person_num)} not want to {lemma}", True
            wt = (
                "PAST"
                if (mods & int(ModifierFlag.PAST))
                else ("PRES_3SG" if person_num == "3sg" else "BASE")
            )
            return f"{self.morphology.inflect_verb('want', wt)} to {lemma}", False
        if has_perf:
            hv_w = self._inflect_have(mods, person_num)
            tail = self._compose_verb_after_aux(lemma, mods, "have")
            return f"{hv_w}{neg_str} {tail}", need_neg
        if has_prog or has_pass:
            be_w = self._inflect_be(mods, person_num)
            tail = self._compose_verb_after_aux(lemma, mods, "be")
            return f"{be_w}{neg_str} {tail}", need_neg
        if need_neg:
            if lemma == "be":
                return f"{self._inflect_be(mods, person_num)} not", True
            if lemma.startswith("be "):
                return f"{self._inflect_be(mods, person_num)} not {lemma[3:]}", True
            return f"{self._inflect_do(mods, person_num)} not {lemma}", True
        if mods & int(ModifierFlag.PAST):
            ftag = "PAST_PL" if person_num == "pl" else "PAST"
        elif person_num == "1sg":
            ftag = "PRES_1SG"
        elif person_num == "pl":
            ftag = "PRES_PL"
        else:
            ftag = "PRES_3SG"
        return self.morphology.inflect_verb(lemma, ftag), False

    def _render_pattern_tokens(
        self,
        frame: SemanticFrame,
        pattern: Sequence[Mapping[str, Any]],
        sub_realizer: Any,
    ) -> list[str]:
        mods = int(frame.predicate_modifiers)
        has_neg = bool(mods & int(ModifierFlag.NEG))
        pattern_has_neg = any(str(e.get("kind", "")).lower() == "neg" for e in pattern)
        pattern_has_aux = any(str(e.get("kind", "")).lower() == "aux" for e in pattern)
        pattern_agree_roles = {
            str(e["agree_role"]).upper()
            for e in pattern
            if e.get("agree_role")
        }
        has_expletive_there = bool(
            pattern
            and str(pattern[0].get("kind", "")).lower() == "literal"
            and str(pattern[0].get("text", "")).strip().lower() == "there"
        )

        out: list[str] = []
        aux_emitted_kind: str | None = None  # "modal" | "be" | "do" | "have"
        neg_emitted = False
        pending_be_after_neg = False
        pending_be_subject_role: str | None = None
        rendered_connectors: set[EdgeType] = set()

        def _flush_pending_be() -> None:
            nonlocal pending_be_after_neg
            if pending_be_after_neg:
                out.append("be")
                pending_be_after_neg = False

        for idx, elem in enumerate(pattern):
            kind = str(elem.get("kind", "")).lower()
            optional = bool(elem.get("optional", False))

            if kind == "literal":
                if not _check_literal_requirements(elem, frame, lang=Lang.EN):
                    continue
                text = str(elem.get("text", "")).strip()
                if text:
                    _flush_pending_be()
                    if text == "i":
                        text = "I"
                    out.append(text)

            elif kind == "slot":
                role_name = str(elem.get("role", "")).upper()
                pos_mode = str(elem.get("pos", "NP")).upper()
                try:
                    role = EdgeType[role_name]
                except KeyError:
                    continue
                entities = frame.get_args(role)
                if not entities:
                    if optional:
                        continue
                    continue
                # Determine nominative vs accusative pronoun case from structural slot role
                prev_word = out[-1].split()[-1].lower().rstrip(",;:") if out else ""
                after_prep = prev_word in _EN_PRECEDING_PREPS
                if after_prep:
                    slot_is_subject = False
                elif has_expletive_there and role_name == "THEME":
                    slot_is_subject = False
                elif pattern_agree_roles:
                    slot_is_subject = role_name in pattern_agree_roles
                else:
                    slot_is_subject = role in {EdgeType.AGENT, EdgeType.EXPERIENCER}

                rendered_list: list[str] = []
                for ent in entities:
                    if _is_query_entity(ent) and any(
                        str(p.get("kind", "")).lower() == "wh"
                        and str(p.get("role", "")).upper() == role_name
                        for p in pattern
                    ):
                        continue
                    r = self.render_np(
                        ent, role=role, pos_mode=pos_mode, is_subject=slot_is_subject
                    )
                    if r and out and out[-1].lower() in {"how many", "how much"}:
                        for art_pref in ("the ", "a ", "an "):
                            if r.lower().startswith(art_pref):
                                r = r[len(art_pref) :]
                                break
                    if r:
                        rendered_list.append(r)
                if rendered_list:
                    out.append(" and ".join(rendered_list))
                # For inverted "Will [the cat] [not] be ..." questions, wait past optional neg
                if pending_be_subject_role == role_name:
                    pending_be_subject_role = None
                    next_is_neg = (
                        idx + 1 < len(pattern)
                        and str(pattern[idx + 1].get("kind", "")).lower() == "neg"
                        and has_neg
                    )
                    if has_neg and not neg_emitted and not pattern_has_neg:
                        out.append("not")
                        neg_emitted = True
                        out.append("be")
                        pending_be_after_neg = False
                    elif next_is_neg:
                        pending_be_after_neg = True
                    else:
                        out.append("be")
                        pending_be_after_neg = False
                elif (
                    has_neg
                    and not neg_emitted
                    and not pattern_has_neg
                    and aux_emitted_kind is not None
                    and role_name in pattern_agree_roles
                    and frame.intent in {Intent.ASK_YN, Intent.ASK_WH}
                ):
                    # Inject "not" right after inverted subject in ASK_YN/ASK_WH if pattern lacks neg slot
                    out.append("not")
                    neg_emitted = True

            elif kind == "wh":
                role_name = str(elem.get("role", "")).upper()
                default_text = str(elem.get("default_text", "")).strip()
                if default_text:
                    out.append(default_text)
                else:
                    try:
                        role = EdgeType[role_name]
                        out.append(_EN_WH_BY_ROLE.get(role, "what"))
                    except KeyError:
                        out.append("what")

            elif kind == "aux":
                aux_type = str(elem.get("aux_type", "be")).lower()
                agree_role_raw = elem.get("agree_role")
                agree_role_name = str(agree_role_raw).upper() if agree_role_raw else None
                agree_ent = self._agree_entity(frame, agree_role_raw, pattern)
                pnum = self._subject_person_number(agree_ent)
                modal = self._modal_word(mods)
                next_is_neg = (
                    idx + 1 < len(pattern)
                    and str(pattern[idx + 1].get("kind", "")).lower() == "neg"
                    and has_neg
                )
                # Check if subject slot follows this aux (subject-aux inversion in ASK_YN / ASK_WH)
                subj_follows = bool(
                    agree_role_name
                    and any(
                        str(p.get("kind", "")).lower() == "slot"
                        and str(p.get("role", "")).upper() == agree_role_name
                        for p in pattern[idx + 1 :]
                    )
                    and not has_expletive_there
                )

                if aux_type == "be":
                    if modal:
                        out.append(modal)
                        if subj_follows and frame.get_arg(EdgeType[agree_role_name]):  # type: ignore[index]
                            pending_be_subject_role = agree_role_name
                            pending_be_after_neg = True
                        elif next_is_neg:
                            pending_be_after_neg = True
                        elif has_neg and not neg_emitted and not pattern_has_neg:
                            out.append("not")
                            neg_emitted = True
                            out.append("be")
                        else:
                            out.append("be")
                        aux_emitted_kind = "be"
                    else:
                        out.append(self._inflect_be(mods, pnum))
                        aux_emitted_kind = "be"
                        if (
                            has_neg
                            and not neg_emitted
                            and not pattern_has_neg
                            and not subj_follows
                        ):
                            out.append("not")
                            neg_emitted = True
                elif aux_type == "modal":
                    if modal:
                        out.append(modal)
                        aux_emitted_kind = "modal"
                    elif mods & int(ModifierFlag.WANT) and frame.predicate != "CONCEPT:want":
                        if has_neg and not next_is_neg:
                            out.append(f"{self._inflect_do(mods, pnum)} not want to")
                            neg_emitted = True
                        elif has_neg and next_is_neg:
                            out.append(self._inflect_do(mods, pnum))
                            aux_emitted_kind = "do"
                        else:
                            w_form = (
                                "PAST"
                                if (mods & int(ModifierFlag.PAST))
                                else ("PRES_3SG" if pnum == "3sg" else "BASE")
                            )
                            out.append(f"{self.morphology.inflect_verb('want', w_form)} to")
                            aux_emitted_kind = "modal"
                    elif not optional:
                        out.append("can")
                        aux_emitted_kind = "modal"
                elif aux_type == "do":
                    if modal:
                        out.append(modal)
                        aux_emitted_kind = "modal"
                    elif mods & int(ModifierFlag.PERF):
                        out.append(self._inflect_have(mods, pnum))
                        aux_emitted_kind = "have"
                    elif (mods & int(ModifierFlag.PROG)) or (mods & int(ModifierFlag.PASSIVE)):
                        out.append(self._inflect_be(mods, pnum))
                        aux_emitted_kind = "be"
                    elif frame.predicate == "CONCEPT:be":
                        out.append(self._inflect_be(mods, pnum))
                        aux_emitted_kind = "be"
                    elif not optional or has_neg:
                        out.append(self._inflect_do(mods, pnum))
                        aux_emitted_kind = "do"

            elif kind == "neg":
                if (not has_neg and optional) or neg_emitted:
                    if pending_be_subject_role is None:
                        _flush_pending_be()
                    continue
                style = str(elem.get("style", "en_not")).lower()
                if style == "en_do_not" and aux_emitted_kind is None:
                    agree_ent = self._agree_entity(frame, elem.get("agree_role"), pattern)
                    pnum = self._subject_person_number(agree_ent)
                    modal = self._modal_word(mods)
                    if modal:
                        out.append(f"{modal} not")
                        aux_emitted_kind = "modal"
                    elif mods & int(ModifierFlag.PERF):
                        out.append(f"{self._inflect_have(mods, pnum)} not")
                        aux_emitted_kind = "have"
                    elif (mods & int(ModifierFlag.PROG)) or (mods & int(ModifierFlag.PASSIVE)):
                        out.append(f"{self._inflect_be(mods, pnum)} not")
                        aux_emitted_kind = "be"
                    elif frame.intent == Intent.COMMAND:
                        out.append("do not")
                        aux_emitted_kind = "do"
                    else:
                        out.append(f"{self._inflect_do(mods, pnum)} not")
                        aux_emitted_kind = "do"
                else:
                    out.append("not")
                    if pending_be_subject_role is None:
                        _flush_pending_be()
                neg_emitted = True

            elif kind == "pred":
                if pending_be_subject_role is None:
                    _flush_pending_be()
                if not frame.predicate:
                    continue
                pred_pos = str(elem.get("pos", "VERB")).upper()
                form = str(elem.get("form", "finite")).lower()

                if pred_pos == "PREP":
                    has_loc_slot = any(
                        str(p.get("kind", "")).lower() == "slot"
                        and str(p.get("role", "")).upper() == "LOCATION"
                        for p in pattern[idx + 1 :]
                    )
                    has_overt_loc = any(
                        not (ent.modifiers & int(ModifierFlag.PRO_DROP))
                        for ent in frame.get_args(EdgeType.LOCATION)
                    )
                    if optional and (
                        frame.predicate in {"CONCEPT:be", "CONCEPT:exist"}
                        or (has_loc_slot and not has_overt_loc)
                        or (
                            not has_overt_loc
                            and not self.store.lookup_surface_for_concept(
                                frame.predicate, lang="EN", pos="ADP"
                            )
                        )
                    ):
                        continue
                    out.append(self.lookup_surface(frame.predicate, "ADP"))
                elif pred_pos == "ADJ":
                    out.append(self.lookup_surface(frame.predicate, "ADJ"))
                else:
                    verb_rows = self.store.lookup_surface_for_concept(
                        frame.predicate, lang="EN", pos="VERB"
                    )
                    if not verb_rows:
                        adj_rows = self.store.lookup_surface_for_concept(
                            frame.predicate, lang="EN", pos="ADJ"
                        )
                        if adj_rows and str(adj_rows[0]["surface"]).lower() == "born":
                            lemma = "be born"
                        else:
                            lemma = self.lookup_surface(frame.predicate, "VERB")
                    else:
                        lemma = str(verb_rows[0]["surface"])
                    agree_ent = self._agree_entity(frame, elem.get("agree_role"), pattern)
                    pnum = self._subject_person_number(agree_ent)

                    if form in {"base", "bare"}:
                        if aux_emitted_kind is not None:
                            out.append(
                                self._compose_verb_after_aux(lemma, mods, aux_emitted_kind)
                            )
                        else:
                            out.append(lemma)
                    elif form == "prog":
                        out.append(self.morphology.inflect_verb(lemma, "PROG"))
                    elif form == "part":
                        out.append(self.morphology.inflect_verb(lemma, "PAST_PART"))
                    else:
                        if aux_emitted_kind is not None:
                            if (
                                aux_emitted_kind == "modal"
                                and has_neg
                                and not neg_emitted
                                and not pattern_has_neg
                            ):
                                out.append("not")
                                neg_emitted = True
                            out.append(
                                self._compose_verb_after_aux(lemma, mods, aux_emitted_kind)
                            )
                        else:
                            need_neg = has_neg and not neg_emitted and not pattern_has_neg
                            vp, used_neg = self._compose_finite_verb_no_aux(
                                lemma,
                                mods,
                                pnum,
                                need_neg=need_neg,
                                allow_modal=not pattern_has_aux,
                            )
                            out.append(vp)
                            if used_neg:
                                neg_emitted = True

            elif kind == "clause":
                conn_name = str(elem.get("connector", "")).upper()
                try:
                    conn = EdgeType[conn_name]
                except KeyError:
                    continue
                matched = [sc for sc in frame.sub_clauses if sc.connector == conn]
                if not matched:
                    if optional:
                        continue
                    continue
                rendered_connectors.add(conn)
                sub_texts = [
                    t
                    for sc in matched
                    if (t := sub_realizer._realize_clause(sc.frame, Lang.EN))
                ]
                if sub_texts:
                    conn_w = _EN_CONNECTOR_TEXT.get(conn, "and")
                    if conn in {EdgeType.AND, EdgeType.OR, EdgeType.BUT, EdgeType.THEN}:
                        out.append(f" {conn_w} ".join(sub_texts))
                    else:
                        out.append(f" and {conn_w} ".join(sub_texts))

        _flush_pending_be()

        # Append any remaining sub-clauses not explicitly matched by pattern so none are dropped
        for sc in frame.sub_clauses:
            if sc.connector in rendered_connectors:
                continue
            sub_txt = sub_realizer._realize_clause(sc.frame, Lang.EN)
            if sub_txt:
                conn_w = _EN_CONNECTOR_TEXT.get(sc.connector, "and")
                out.append(conn_w)
                out.append(sub_txt)

        return out

    def realize(
        self,
        frame: SemanticFrame,
        construction: Mapping[str, Any] | None = None,
        *,
        wrapper_ids: Sequence[str] | None = None,
        attach_wrappers: bool = True,
        sub_realizer: SurfaceRealizer | None = None,
        capitalize: bool = True,
    ) -> str:
        """Realize a ``SemanticFrame`` into English surface text."""
        helper = sub_realizer or SurfaceRealizer(self.store)
        cx = dict(construction) if construction is not None else helper.select_construction(frame, Lang.EN)
        pattern = _parse_json_field(cx, "pattern", "pattern_json", [])
        template = _parse_json_field(cx, "frame_template", "frame_template_json", {})
        punct = str(template.get("punctuation", "")) if isinstance(template, Mapping) else ""
        if not punct:
            if frame.intent in {Intent.ASK_WH, Intent.ASK_YN, Intent.CLARIFY}:
                punct = "?"
            elif frame.intent in {Intent.COMMAND, Intent.GREET}:
                punct = "!"
            else:
                punct = "."

        tokens = self._render_pattern_tokens(frame, pattern, helper)
        if not tokens:
            tokens = self._fallback_tokens(frame, helper)

        wrappers = _resolve_wrappers_for_frame(
            self.store, frame, Lang.EN, wrapper_ids, attach_wrappers
        )
        if wrappers:
            raw_core = finalize_sentence_text(tokens, punctuation=punct, capitalize=False)
            return attach_pragmatic_wrappers_text(raw_core, wrappers, Lang.EN, lower_core=False)
        return finalize_sentence_text(tokens, punctuation=punct, capitalize=capitalize)

    def _fallback_tokens(self, frame: SemanticFrame, helper: SurfaceRealizer) -> list[str]:
        if frame.intent == Intent.ABSTAIN:
            return ["I", "do", "not", "know"]
        if frame.intent == Intent.GREET:
            return ["hello"]
        if frame.intent == Intent.ACK:
            return ["okay"]
        if frame.intent == Intent.CLARIFY:
            return ["could", "you", "clarify"]
        parts: list[str] = []
        mods = int(frame.predicate_modifiers)
        subj = self._agree_entity(frame, None)
        pnum = self._subject_person_number(subj)
        if subj is not None:
            s_txt = self.render_np(subj, role=EdgeType.AGENT, is_subject=True)
            if s_txt:
                parts.append(s_txt)
        if frame.predicate:
            if frame.predicate in _EN_PREP_FALLBACK:
                vp, _ = self._compose_finite_verb_no_aux(
                    "be",
                    mods,
                    pnum,
                    need_neg=bool(mods & int(ModifierFlag.NEG)),
                    allow_modal=True,
                )
                parts.append(vp)
                parts.append(self.lookup_surface(frame.predicate, "ADP"))
            else:
                lemma = self.lookup_surface(frame.predicate, "VERB")
                vp, _ = self._compose_finite_verb_no_aux(
                    lemma,
                    mods,
                    pnum,
                    need_neg=bool(mods & int(ModifierFlag.NEG)),
                    allow_modal=True,
                )
                parts.append(vp)
        for arg in frame.arguments:
            if arg.entity is subj:
                continue
            r = self.render_np(arg.entity, role=arg.role, is_subject=False)
            if r:
                parts.append(r)
        for sc in frame.sub_clauses:
            conn_w = _EN_CONNECTOR_TEXT.get(sc.connector, "and")
            sub_txt = helper._realize_clause(sc.frame, Lang.EN)
            if sub_txt:
                parts.append(conn_w)
                parts.append(sub_txt)
        return parts


# ---------------------------------------------------------------------------
# Unified Bilingual SurfaceRealizer (EN + VI)
# ---------------------------------------------------------------------------


def _score_construction(
    cx: Mapping[str, Any],
    frame: SemanticFrame,
) -> tuple[int, int, int, int, int, float] | None:
    """Return match score tuple if ``cx`` is compatible with ``frame``, else ``None``."""
    status = str(cx.get("status", "SEED")).upper()
    if status == "REJECTED":
        return None
    if str(cx.get("intent", "")).upper() != frame.intent.name:
        return None

    tmpl = _parse_json_field(cx, "frame_template", "frame_template_json", {})
    if not isinstance(tmpl, Mapping):
        tmpl = {}
    pattern = _parse_json_field(cx, "pattern", "pattern_json", [])

    req_roles = {str(r).upper() for r in (tmpl.get("required_roles") or ())}
    opt_roles = {str(r).upper() for r in (tmpl.get("optional_roles") or ())}
    frame_roles = {arg.role.name for arg in frame.arguments}
    # Both is_query=True and kind==QUERY_VAR denote queried roles
    query_roles = {arg.role.name for arg in frame.arguments if _is_query_entity(arg.entity)}

    if not req_roles.issubset(frame_roles):
        return None

    # Predicate constraint check
    pred_list = [str(p) for p in (tmpl.get("predicates") or ())]
    pred_match = 0
    if pred_list:
        if frame.predicate not in pred_list:
            return None
        pred_match = 1

    # Connector constraint check
    conn_list = [str(c).upper() for c in (tmpl.get("connectors") or ())]
    frame_conns = {sc.connector.name for sc in frame.sub_clauses}
    conn_match = 0
    if conn_list:
        if not any(c in frame_conns for c in conn_list):
            return None
        conn_match = sum(1 for c in conn_list if c in frame_conns)
    elif frame_conns:
        clause_conns_in_pat = {
            str(e.get("connector", "")).upper()
            for e in pattern
            if str(e.get("kind", "")).lower() == "clause"
        }
        conn_match = sum(1 for c in frame_conns if c in clause_conns_in_pat)

    # WH role alignment check for ASK_WH: reject wrong WH role rather than flipping meaning
    wh_match = 0
    if frame.intent == Intent.ASK_WH:
        pat_wh_roles = {
            str(e.get("role", "")).upper()
            for e in pattern
            if str(e.get("kind", "")).lower() == "wh"
        }
        if query_roles and pat_wh_roles:
            if not (query_roles & pat_wh_roles):
                return None
            wh_match = 1

    covered_roles = len((req_roles | opt_roles) & frame_roles)
    req_count = len(req_roles)
    topic_bonus = 1 if ("TOPIC" in frame_roles and "TOPIC" in (req_roles | opt_roles)) else 0
    priority = float(cx.get("priority", 1.0))

    return (conn_match, pred_match, wh_match, covered_roles + topic_bonus, req_count, priority)


class SurfaceRealizer:
    """Unified bilingual Nấc-1 realizer dispatching to ``EnglishRealizer`` / ``VietnameseRealizer``."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store
        self.en = EnglishRealizer(store)
        self._vi: Any = None

    @property
    def vi(self) -> Any:
        if self._vi is None:
            from src.representation.vi_surface import VietnameseRealizer

            self._vi = VietnameseRealizer(self.store)
        return self._vi

    def select_construction(self, frame: SemanticFrame, lang: Lang) -> dict[str, Any]:
        """Select the highest-scoring compatible SQLite construction for ``(frame, lang)``."""
        if lang not in {Lang.EN, Lang.VI}:
            raise ValueError(f"Realization requires Lang.EN or Lang.VI, got {lang!r}")

        rows = [dict(r) for r in self.store.get_constructions(lang=lang.name, intent=frame.intent.name)]
        # Deterministic ordering by construction_id for tie-breaking
        rows.sort(key=lambda r: str(r.get("construction_id", "")))

        best_row: dict[str, Any] | None = None
        best_score: tuple[int, int, int, int, int, float] | None = None

        for row in rows:
            score = _score_construction(row, frame)
            if score is None:
                continue
            if best_score is None or score > best_score:
                best_score = score
                best_row = row

        if best_row is not None:
            return best_row

        # Relaxed fallback when no strict construction fits: NEVER pick a clause requiring
        # a missing SubClause connector (prevents "Ins because.") and prefer matching WH/pred/roles.
        active_rows = [r for r in rows if str(r.get("status", "SEED")).upper() != "REJECTED"]
        if active_rows:
            frame_roles = {arg.role.name for arg in frame.arguments}
            frame_conns = {sc.connector.name for sc in frame.sub_clauses}
            query_roles = {
                arg.role.name for arg in frame.arguments if _is_query_entity(arg.entity)
            }

            def _relaxed_key(r: Mapping[str, Any]) -> tuple[int, int, int, int, int, float]:
                tmpl = _parse_json_field(r, "frame_template", "frame_template_json", {})
                if not isinstance(tmpl, Mapping):
                    tmpl = {}
                pat = _parse_json_field(r, "pattern", "pattern_json", [])
                reqs = {str(x).upper() for x in (tmpl.get("required_roles") or ())}
                opts = {str(x).upper() for x in (tmpl.get("optional_roles") or ())}
                conns = {str(c).upper() for c in (tmpl.get("connectors") or ())}
                missing_conns = 1 if (conns and not (conns & frame_conns)) else 0
                preds = [str(p) for p in (tmpl.get("predicates") or ())]
                pred_ok = 1 if (not preds or frame.predicate in preds) else 0
                wh_ok = 0
                if frame.intent == Intent.ASK_WH and query_roles:
                    pat_wh = {
                        str(e.get("role", "")).upper()
                        for e in pat
                        if str(e.get("kind", "")).lower() == "wh"
                    }
                    if pat_wh:
                        wh_ok = 1 if (query_roles & pat_wh) else -1
                covered = len((reqs | opts) & frame_roles)
                missing = len(reqs - frame_roles)
                return (-missing_conns, wh_ok, -missing, covered, pred_ok, float(r.get("priority", 1.0)))

            # active_rows is pre-sorted ascending by construction_id; strict '>' keeps smallest ID on ties
            best_rel: dict[str, Any] = active_rows[0]
            best_rel_key = _relaxed_key(best_rel)
            for row in active_rows[1:]:
                rk = _relaxed_key(row)
                if rk > best_rel_key:
                    best_rel_key = rk
                    best_rel = row
            return best_rel

        raise LookupError(
            f"No construction found in store for lang={lang.name}, intent={frame.intent.name}"
        )

    def _realize_clause(self, frame: SemanticFrame, lang: Lang) -> str:
        """Realize an embedded sub-clause without outer punctuation, wrappers, or forced cap."""
        try:
            cx = self.select_construction(frame, lang)
        except LookupError:
            cx = {"pattern": [], "frame_template": {"punctuation": ""}}
        if lang == Lang.EN:
            text = self.en.realize(
                frame, cx, attach_wrappers=False, sub_realizer=self, capitalize=False
            )
        else:
            text = self.vi.realize(
                frame, cx, attach_wrappers=False, sub_realizer=self, capitalize=False
            )
        body, _ = _split_trailing_punct(text)
        return body

    def realize(
        self,
        frame_or_graph: SemanticFrame | BinGraph,
        *,
        lang: Lang | None = None,
        construction_id: str | None = None,
        construction: Mapping[str, Any] | None = None,
        wrapper_ids: Sequence[str] | None = None,
        attach_wrappers: bool = True,
    ) -> str:
        """Realize a ``SemanticFrame`` or ``BinGraph`` into English or Vietnamese text."""
        frame = (
            SemanticFrame.from_bin_graph(frame_or_graph)
            if isinstance(frame_or_graph, BinGraph)
            else frame_or_graph
        )

        # Use explicit ``is not None`` so falsy ``Lang.UNKNOWN`` (== 0) is NOT silently ignored
        if lang is not None:
            target_lang: Lang | str = lang
        elif frame.target_lang is not None:
            target_lang = frame.target_lang
        elif frame.source_lang is not None:
            target_lang = frame.source_lang
        else:
            target_lang = Lang.EN
        if isinstance(target_lang, str):
            target_lang = Lang[target_lang.upper()]

        cx_map: Mapping[str, Any] | None = construction
        if cx_map is None and construction_id is not None:
            fetched = self.store.get_construction(construction_id)
            if fetched is None:
                raise KeyError(f"Unknown construction_id: {construction_id!r}")
            cx_map = dict(fetched)
            if lang is None and fetched.get("lang"):
                target_lang = Lang[str(fetched["lang"]).upper()]

        if cx_map is not None and lang is None and cx_map.get("lang"):
            target_lang = Lang[str(cx_map["lang"]).upper()]

        if target_lang == Lang.EN:
            return self.en.realize(
                frame,
                cx_map,
                wrapper_ids=wrapper_ids,
                attach_wrappers=attach_wrappers,
                sub_realizer=self,
            )
        if target_lang == Lang.VI:
            return self.vi.realize(
                frame,
                cx_map,
                wrapper_ids=wrapper_ids,
                attach_wrappers=attach_wrappers,
                sub_realizer=self,
            )
        raise ValueError(f"Unsupported realization target language: {target_lang!r}")


__all__ = [
    "EnglishMorphology",
    "EnglishRealizer",
    "EnglishSurfaceFrontend",
    "FUNCTION_TAG_TO_PARTICLE_ID",
    "ParticleHint",
    "SurfaceRealizer",
    "expand_contractions",
    "tokenize_en",
]
