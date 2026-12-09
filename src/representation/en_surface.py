"""English Neural-First Soft Surface frontend and Nấc-1 realizer.

CRITICAL ARCHITECTURAL RULE (Neural-First Soft Surface, AI_RESEARCH_FOUNDATIONS §3.1):
- ``EnglishSurfaceFrontend`` ONLY normalizes text (NFC + contraction expansion),
  strips configured ``Pragmatic Wrapper``s from SQLite, and emits a parallel
  UTF-8 byte stream + Soft Lexicon Lattice (``A <= 3`` candidate concepts per token).
- It NEVER predicts or assigns ``Intent``, ``predicate``, semantic ``role``,
  or ``coreference`` — comprehension belongs solely to the M3 neural Prelude.
- ``EnglishRealizer`` performs deterministic Nấc-1 realization from
  ``(SemanticFrame, Construction)`` + wrappers.

Backward compatibility: shared symbols (``ParticleHint``, ``FUNCTION_TAG_TO_PARTICLE_ID``,
``EnglishMorphology``, ``extract_pragmatic_wrappers``, ``attach_pragmatic_wrappers_text``,
``finalize_sentence_text``, ``select_diverse_token_candidates``, and ``SurfaceRealizer``)
remain importable from this module with zero circular imports.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from src.config import ModelConfig, get_default_model_config
from src.representation.en_morphology import NO_STRIP_EED_WORDS, EnglishMorphology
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
    LatticeSpan,
    LatticeToken,
    LexiconCandidate,
    SurfaceAnalysis,
    encode_sequence_bytes,
    is_oov_token,
    normalize_nfc,
)
from src.representation.surface_common import (
    FUNCTION_POS,
    FUNCTION_TAG_TO_PARTICLE_ID,
    ParticleHint,
    attach_pragmatic_wrappers_text,
    cached_lookup_lexicon_en,
    cached_lookup_surface_rows,
    check_literal_requirements,
    clamp_max_candidates,
    coerce_pos_tag,
    collapse_whitespace,
    extract_pragmatic_wrappers,
    fallback_concept_surface,
    finalize_sentence_text,
    is_plural_quantity,
    is_punct_token,
    is_query_entity,
    lookup_surface_generic,
    normalize_smart_quotes,
    render_clause_with_realizer,
    render_embedded_clause,
    resolve_oov_bytes,
    scoped_store_cache,
    select_diverse_token_candidates,
)

if TYPE_CHECKING:
    from src.memory.store import MemoryStore
    from src.representation.realizer import SurfaceRealizer


# ---------------------------------------------------------------------------
# Closed-class English lexical function / particle hints (NOT intent/role)
# ---------------------------------------------------------------------------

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
_EN_NOT_ED_PARTICIPLE = (
    NO_STRIP_EED_WORDS - {"greed", "indeed", "reed", "steed", "tweed"}
) | frozenset({"shed", "fled", "wed", "sled", "embed", "shred"})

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

_EN_NUM_PATTERN = r"\d+(?:,\d{3})*(?:\.\d+)?"
_EN_NUM_RE = re.compile(_EN_NUM_PATTERN)
_EN_ASCII_WORD_RE = re.compile(r"[A-Za-z]+")
_EN_TOKEN_RE = re.compile(
    rf"'s\b|(?<=[A-Za-z]s)'(?!\w)|{_EN_NUM_PATTERN}|[A-Za-z]+(?:-[A-Za-z]+)*"
    r"|[^\W\d_]+|[.?!,;:()\[\]{}\"…—–\-]"
)


def _match_case(source: str, replacement: str) -> str:
    letters = [c for c in source if c.isalpha()]
    if len(letters) > 1 and all(c.isupper() for c in letters):
        return replacement.upper()
    if source and source[0].isupper():
        return replacement[0].upper() + replacement[1:]
    return replacement


def _peek_next_content_word(text: str, end_pos: int) -> str:
    words = _EN_ASCII_WORD_RE.findall(text[end_pos : end_pos + 48])
    for idx, w in enumerate(words):
        lw = w.lower()
        if idx == 0 and lw in _EN_SKIP_ADVERBS:
            continue
        return lw
    return ""


def _peek_prev_word(text: str, start_pos: int) -> str:
    words = _EN_ASCII_WORD_RE.findall(text[max(0, start_pos - 32) : start_pos])
    return words[-1].lower() if words else ""


def expand_contractions(text: str) -> str:
    """Expand EN apostrophe contractions, ``cannot``, curly apostrophes, and spaced typos."""
    norm = normalize_smart_quotes(normalize_nfc(text))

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
        return _match_case(raw, _EN_APOSTROPHE_CONTRACTIONS[low])

    def _replace_spaced(match: re.Match[str]) -> str:
        raw = match.group(1)
        parts = raw.split()
        if len(parts) == 2:
            first, second = parts
            if not second.islower() and not (
                first.isupper() and len(first) >= 2 and second.isupper()
            ):
                return raw
        key = collapse_whitespace(raw.lower())
        apos_key = key.replace(" ", "'")
        if apos_key in _EN_AMBIG_S:
            nxt = _peek_next_content_word(norm, match.end())
            if nxt in _EN_HAS_PARTICIPLES:
                return _match_case(raw, f"{key.split()[0]} has")
        return _match_case(raw, _EN_SPACED_CONTRACTIONS[key])

    norm = _EN_APOS_RE.sub(_replace_apos, norm)
    norm = _EN_SPACED_RE.sub(_replace_spaced, norm)
    return collapse_whitespace(norm)


def tokenize_en(text: str) -> list[str]:
    """Tokenize normalized English text into word, possessive ``'s``, number, and punctuation tokens."""
    cleaned = collapse_whitespace(normalize_smart_quotes(normalize_nfc(text)))
    if not cleaned:
        return []
    return _EN_TOKEN_RE.findall(cleaned)


# ---------------------------------------------------------------------------
# English Neural-First Soft Surface Frontend
# ---------------------------------------------------------------------------


class EnglishSurfaceFrontend:
    """Neural-First English Soft Surface frontend (NO intent/role/predicate/coref rules)."""

    def __init__(self, store: MemoryStore, model_config: ModelConfig | None = None) -> None:
        self.store = store
        self.model_config = model_config or get_default_model_config()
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
        pos = coerce_pos_tag(row.get("pos"))
        concept_id = str(row["concept_id"])
        surface = str(row["surface"])
        lemma = str(row.get("lemma") or surface)
        morph_feats = row.get("morph_features")
        func_tag: str | None = None
        if isinstance(morph_feats, Mapping) and morph_feats.get("function_tag"):
            func_tag = str(morph_feats["function_tag"])
        elif surface.lower() in _EN_LEXICAL_PARTICLES:
            func_tag = _EN_LEXICAL_PARTICLES[surface.lower()][1]
        is_func = concept_id.startswith("FUNC:") or pos in FUNCTION_POS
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

    def _lookup_en_rows(self, surface: str, *, by_lemma: bool = False) -> tuple[dict[str, Any], ...]:
        return cached_lookup_lexicon_en(self.store, surface, by_lemma=by_lemma)

    def analyze(
        self,
        text: str,
        *,
        max_candidates: int = MAX_LATTICE_CANDIDATES,
        max_surface_len: int | None = None,
        max_oov_bytes: int | None = None,
    ) -> SurfaceAnalysis:
        """Emit parallel UTF-8 byte stream + Soft Lexicon Lattice (``A <= 3``) for English text."""
        with scoped_store_cache(self.store):
            return self._analyze_inner(
                text,
                max_candidates=max_candidates,
                max_surface_len=max_surface_len,
                max_oov_bytes=max_oov_bytes,
            )

    def _analyze_inner(
        self,
        text: str,
        *,
        max_candidates: int,
        max_surface_len: int | None,
        max_oov_bytes: int | None,
    ) -> SurfaceAnalysis:
        cap = clamp_max_candidates(max_candidates)
        eff_oov_bytes = resolve_oov_bytes(self.model_config, max_oov_bytes)

        normalized_text = self.normalize(text)
        core_text, wrappers = self.extract_wrappers(normalized_text)
        raw_tokens = tokenize_en(core_text)
        if max_surface_len is not None:
            raw_tokens = raw_tokens[:max_surface_len]

        n_tok = len(raw_tokens)
        norm_tokens = [tok.lower() for tok in raw_tokens]
        is_punct = [is_punct_token(tok) for tok in raw_tokens]

        # Per-call memo avoids duplicate irregular/lemmatize work even on uncached mock stores.
        lem_memo: dict[tuple[str, PosTag | None], list[tuple[str, tuple[str, ...], bool]]] = {}

        def _get_lemmas(
            word: str, pos_hint: PosTag | None = None
        ) -> list[tuple[str, tuple[str, ...], bool]]:
            key = (word, pos_hint)
            cached = lem_memo.get(key)
            if cached is None:
                cached = self.morphology.lemmatize_with_origin(word, pos_hint)
                lem_memo[key] = cached
            return cached

        spans: list[LatticeSpan] = []
        covering: list[list[tuple[int, LexiconCandidate]]] = [[] for _ in range(n_tok)]

        for i in range(n_tok):
            if is_punct[i]:
                continue
            max_end = min(n_tok, i + 3)
            for j in range(i + 1, max_end + 1):
                if is_punct[j - 1]:
                    break
                span_len = j - i
                span_surface = " ".join(norm_tokens[i:j])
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

                for row in self._lookup_en_rows(span_surface):
                    _record(0, self._row_to_candidate(row, i, j, match_kind="exact"))

                if span_len == 1:
                    for lemma, morph_tags, is_irreg in _get_lemmas(span_surface, None):
                        if lemma == span_surface and not morph_tags:
                            continue
                        prio = 1 if is_irreg else 2
                        mkind = "irregular" if is_irreg else "lemma"
                        lemma_rows = self._lookup_en_rows(lemma)
                        if not lemma_rows:
                            lemma_rows = self._lookup_en_rows(lemma, by_lemma=True)
                        for row in lemma_rows:
                            row_pos = coerce_pos_tag(row.get("pos"))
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
                    last_word = norm_tokens[j - 1]
                    for lem, mtags, _ in _get_lemmas(last_word, PosTag.NOUN):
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
                    for lem, mtags, _ in _get_lemmas(first_word, PosTag.VERB):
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
                lattice_tokens.append(
                    LatticeToken(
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
                )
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
                lem_guess = _get_lemmas(norm_tok, None)
                lemma_hint = lem_guess[0][0] if lem_guess else norm_tok
                pos_hint = PosTag.NUM if _EN_NUM_RE.fullmatch(norm_tok) else PosTag.OOV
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

            lattice_tokens.append(
                LatticeToken(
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
            )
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
_EN_UNMAPPED_ROLES: frozenset[EdgeType] = frozenset(
    {
        EdgeType.THEME,
        EdgeType.IS_A,
        EdgeType.LOCATION,
        EdgeType.RECIPIENT,
        EdgeType.INSTRUMENT,
        EdgeType.BENEFICIARY,
        EdgeType.LOCKED_BY,
    }
)
_EN_UNMAPPED_ROLE_PREP: dict[EdgeType, str] = {
    EdgeType.LOCATION: "in",
    EdgeType.RECIPIENT: "to",
    EdgeType.INSTRUMENT: "with",
    EdgeType.BENEFICIARY: "for",
}


class EnglishRealizer:
    """Deterministic Nấc-1 English realizer supporting the 7-kind construction DSL."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store
        self.morphology = EnglishMorphology(store=store)

    def lookup_surface(self, concept_id: str | None, preferred_pos: str | None = None) -> str:
        if not concept_id:
            return ""
        hit = lookup_surface_generic(self.store, concept_id, Lang.EN, preferred_pos)
        if hit:
            return hit
        if preferred_pos == "ADP" and concept_id in _EN_PREP_FALLBACK:
            return _EN_PREP_FALLBACK[concept_id]
        return fallback_concept_surface(concept_id)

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
        if is_plural_quantity(entity.quantity):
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
        rows = cached_lookup_surface_rows(self.store, concept_id, Lang.EN, "NOUN")
        if not rows:
            return False
        feats = rows[0].get("morph_features")
        return isinstance(feats, Mapping) and feats.get("countable") is False

    def _is_be_predicate(self, predicate: str | None) -> bool:
        if not predicate:
            return False
        if predicate == "CONCEPT:be":
            return True
        if cached_lookup_surface_rows(self.store, predicate, Lang.EN, "VERB"):
            return False
        adj_rows = cached_lookup_surface_rows(self.store, predicate, Lang.EN, "ADJ")
        return bool(adj_rows and str(adj_rows[0]["surface"]).lower() == "born")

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

        if entity.kind == NodeKind.LITERAL and entity.literal_value is not None:
            return str(entity.literal_value)
        if entity.literal_value is not None and cid is None:
            return str(entity.literal_value)

        if (
            cid in _EN_PRONOUN_SUBJ
            and not entity.properties
            and not entity.quantity
            and entity.possessor is None
            and not entity.relations
        ):
            use_subj = (
                (role is None or role in _EN_SUBJECT_ROLES) if is_subject is None else is_subject
            )
            return _EN_PRONOUN_SUBJ[cid] if use_subj else _EN_PRONOUN_OBJ[cid]

        is_proper = False
        uncountable = False
        is_plural = bool(mods & int(ModifierFlag.PLURAL)) or is_plural_quantity(entity.quantity)
        if entity.literal_value is not None and entity.literal_value[:1].isupper():
            head = entity.literal_value
            is_proper = True
        elif (
            cid in _EN_PRONOUN_SUBJ
            and not entity.properties
            and not entity.quantity
            and entity.possessor is None
        ):
            use_subj = (
                (role is None or role in _EN_SUBJECT_ROLES) if is_subject is None else is_subject
            )
            head = _EN_PRONOUN_SUBJ[cid] if use_subj else _EN_PRONOUN_OBJ[cid]
            is_proper = True
        else:
            # Single cached NOUN lookup yields both surface form and countability flag.
            noun_rows = (
                cached_lookup_surface_rows(self.store, cid, Lang.EN, "NOUN") if cid else ()
            )
            if noun_rows:
                head_raw = str(noun_rows[0]["surface"])
                feats = noun_rows[0].get("morph_features")
                uncountable = isinstance(feats, Mapping) and feats.get("countable") is False
            else:
                head_raw = self.lookup_surface(cid, None) if cid else ""
            if uncountable:
                is_plural = False
            head = self.morphology.inflect_noun(head_raw, plural=is_plural) if head_raw else ""

        adj_words = [w for prop in entity.properties if (w := self.lookup_surface(prop, "ADJ"))]

        core_parts: list[str] = []
        if entity.quantity is not None:
            core_parts.append(str(entity.quantity))
        core_parts.extend(adj_words)
        if head:
            core_parts.append(head)
        core_np = " ".join(core_parts)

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

        for rel_edge, child in entity.relations:
            prep = _EN_EDGE_PREP.get(rel_edge)
            child_str = self.render_np(child, role=rel_edge, is_subject=False)
            if child_str:
                np_parts.append(f"{prep} {child_str}" if prep else child_str)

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

    def _modal_parts(self, mods: int, *, inverted: bool = False) -> tuple[str | None, str]:
        """Return ``(finite_modal_aux, periphrastic_chain)`` preserving stacked modals.

        Examples: ``FUT | CAN`` -> ``("will", "be able to")``,
        ``FUT | MUST`` -> ``("will", "have to")``,
        ``MUST | CAN`` -> ``("must", "be able to")``.
        """
        has_fut = bool(mods & int(ModifierFlag.FUT))
        has_past = bool(mods & int(ModifierFlag.PAST))
        has_can = bool(mods & int(ModifierFlag.CAN))
        has_must = bool(mods & int(ModifierFlag.MUST))
        has_should = bool(mods & int(ModifierFlag.SHOULD))

        if has_fut:
            chain: list[str] = []
            if has_must:
                chain.append("have to")
            if has_can:
                chain.append("be able to")
            return "will", " ".join(chain)
        if has_must:
            if has_past:
                if inverted or (mods & int(ModifierFlag.NEG)):
                    return "did", ("have to be able to" if has_can else "have to")
                return "had to", ("be able to" if has_can else "")
            return "must", ("be able to" if has_can else "")
        if has_should:
            return "should", ("be able to" if has_can else "")
        if has_can:
            return ("could" if has_past else "can"), ""
        return None, ""

    def _modal_word(self, mods: int) -> str | None:
        return self._modal_parts(mods)[0]

    def _compose_verb_after_aux(
        self,
        lemma: str,
        mods: int,
        aux_kind: str,
        *,
        inverted: bool = False,
    ) -> str:
        has_perf = bool(mods & int(ModifierFlag.PERF))
        has_prog = bool(mods & int(ModifierFlag.PROG))
        has_pass = bool(mods & int(ModifierFlag.PASSIVE))
        if aux_kind == "modal":
            _, chain = self._modal_parts(mods, inverted=inverted)
            if has_perf and has_prog:
                core = f"have been {self.morphology.inflect_verb(lemma, 'PROG')}"
            elif has_perf and has_pass:
                core = f"have been {self.morphology.inflect_verb(lemma, 'PAST_PART')}"
            elif has_perf:
                core = f"have {self.morphology.inflect_verb(lemma, 'PAST_PART')}"
            elif has_prog and has_pass:
                core = f"be being {self.morphology.inflect_verb(lemma, 'PAST_PART')}"
            elif has_prog:
                core = f"be {self.morphology.inflect_verb(lemma, 'PROG')}"
            elif has_pass:
                core = f"be {self.morphology.inflect_verb(lemma, 'PAST_PART')}"
            else:
                core = lemma
            return f"{chain} {core}" if chain else core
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
            if lemma == "be":
                return ""
            if lemma.startswith("be "):
                return lemma[3:]
            return lemma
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
        neg_str = " not" if need_neg else ""
        modal, _ = self._modal_parts(mods)
        has_perf = bool(mods & int(ModifierFlag.PERF))
        has_prog = bool(mods & int(ModifierFlag.PROG))
        has_pass = bool(mods & int(ModifierFlag.PASSIVE))

        if modal and allow_modal:
            tail = self._compose_verb_after_aux(lemma, mods, "modal")
            return f"{modal}{neg_str} {tail}", need_neg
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
            str(e["agree_role"]).upper() for e in pattern if e.get("agree_role")
        }
        has_inverted_there = bool(
            len(pattern) >= 2
            and str(pattern[0].get("kind", "")).lower() == "aux"
            and str(pattern[0].get("aux_type", "be")).lower() == "be"
            and str(pattern[1].get("kind", "")).lower() == "literal"
            and str(pattern[1].get("text", "")).strip().lower() == "there"
        )
        has_expletive_there = has_inverted_there or bool(
            pattern
            and str(pattern[0].get("kind", "")).lower() == "literal"
            and str(pattern[0].get("text", "")).strip().lower() == "there"
        )
        pattern_roles: set[EdgeType] = set()
        for pe in pattern:
            if str(pe.get("kind", "")).lower() in {"slot", "wh"}:
                try:
                    pattern_roles.add(EdgeType[str(pe.get("role", "")).upper()])
                except KeyError:
                    pass

        out: list[str] = []
        aux_emitted_kind: str | None = None
        aux_inverted = False
        neg_emitted = False
        pending_be_text: str | None = None
        pending_be_subject_role: str | None = None
        rendered_connectors: set[EdgeType] = set()

        def _flush_pending_be() -> None:
            nonlocal pending_be_text, pending_be_subject_role
            if pending_be_text is not None:
                out.append(pending_be_text)
                pending_be_text = None
            pending_be_subject_role = None

        for idx, elem in enumerate(pattern):
            kind = str(elem.get("kind", "")).lower()
            optional = bool(elem.get("optional", False))

            if kind == "literal":
                if not check_literal_requirements(elem, frame, lang=Lang.EN):
                    continue
                text = str(elem.get("text", "")).strip()
                if text:
                    is_inv_there = has_inverted_there and idx == 1 and text.lower() == "there"
                    if not is_inv_there:
                        _flush_pending_be()
                    if text == "i":
                        text = "I"
                    out.append(text)
                    if is_inv_there:
                        next_is_neg_lit = (
                            idx + 1 < len(pattern)
                            and str(pattern[idx + 1].get("kind", "")).lower() == "neg"
                            and has_neg
                        )
                        if has_neg and not neg_emitted and not pattern_has_neg:
                            out.append("not")
                            neg_emitted = True
                            _flush_pending_be()
                        elif not next_is_neg_lit:
                            _flush_pending_be()

            elif kind == "slot":
                role_name = str(elem.get("role", "")).upper()
                pos_mode = str(elem.get("pos", "NP")).upper()
                try:
                    role = EdgeType[role_name]
                except KeyError:
                    continue
                entities = frame.get_args(role)
                if not entities:
                    continue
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
                    if is_query_entity(ent) and any(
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
                if pending_be_subject_role == role_name:
                    pending_be_subject_role = None
                    be_phrase = pending_be_text or "be"
                    next_is_neg = (
                        idx + 1 < len(pattern)
                        and str(pattern[idx + 1].get("kind", "")).lower() == "neg"
                        and has_neg
                    )
                    if has_neg and not neg_emitted and not pattern_has_neg:
                        out.append("not")
                        neg_emitted = True
                        out.append(be_phrase)
                        pending_be_text = None
                    elif next_is_neg:
                        pending_be_text = be_phrase
                    else:
                        out.append(be_phrase)
                        pending_be_text = None
                elif (
                    has_neg
                    and not neg_emitted
                    and not pattern_has_neg
                    and aux_emitted_kind is not None
                    and role_name in pattern_agree_roles
                    and frame.intent in {Intent.ASK_YN, Intent.ASK_WH}
                ):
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
                next_is_neg = (
                    idx + 1 < len(pattern)
                    and str(pattern[idx + 1].get("kind", "")).lower() == "neg"
                    and has_neg
                )
                there_follows = bool(
                    idx + 1 < len(pattern)
                    and str(pattern[idx + 1].get("kind", "")).lower() == "literal"
                    and str(pattern[idx + 1].get("text", "")).strip().lower() == "there"
                )
                subj_follows = bool(
                    agree_role_name
                    and any(
                        str(p.get("kind", "")).lower() == "slot"
                        and str(p.get("role", "")).upper() == agree_role_name
                        for p in pattern[idx + 1 :]
                    )
                    and not has_expletive_there
                )
                is_inverted = bool(subj_follows or there_follows)
                modal, modal_chain = self._modal_parts(mods, inverted=is_inverted)

                if aux_type == "be":
                    has_perf = bool(mods & int(ModifierFlag.PERF))
                    if modal or has_perf:
                        if modal:
                            lead_aux = modal
                            be_core = "have been" if has_perf else "be"
                            be_tail = f"{modal_chain} {be_core}" if modal_chain else be_core
                        else:
                            lead_aux = self._inflect_have(mods, pnum)
                            be_tail = "been"
                        out.append(lead_aux)
                        if there_follows:
                            pending_be_text = be_tail
                        elif subj_follows and frame.get_arg(EdgeType[agree_role_name]):  # type: ignore[index]
                            pending_be_subject_role = agree_role_name
                            pending_be_text = be_tail
                        elif next_is_neg:
                            pending_be_text = be_tail
                        elif has_neg and not neg_emitted and not pattern_has_neg:
                            out.append("not")
                            neg_emitted = True
                            out.append(be_tail)
                        else:
                            out.append(be_tail)
                        aux_emitted_kind = "be"
                    else:
                        out.append(self._inflect_be(mods, pnum))
                        aux_emitted_kind = "be"
                        if (
                            has_neg
                            and not neg_emitted
                            and not pattern_has_neg
                            and not subj_follows
                            and not there_follows
                        ):
                            out.append("not")
                            neg_emitted = True
                elif aux_type == "modal":
                    if modal:
                        out.append(modal)
                        aux_emitted_kind = "modal"
                        aux_inverted = is_inverted
                    elif mods & int(ModifierFlag.WANT) and frame.predicate != "CONCEPT:want":
                        if has_neg and not next_is_neg:
                            out.append(f"{self._inflect_do(mods, pnum)} not want to")
                            aux_emitted_kind = "modal"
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
                        aux_inverted = is_inverted
                    elif mods & int(ModifierFlag.PERF):
                        out.append(self._inflect_have(mods, pnum))
                        aux_emitted_kind = "have"
                    elif (mods & int(ModifierFlag.PROG)) or (mods & int(ModifierFlag.PASSIVE)):
                        out.append(self._inflect_be(mods, pnum))
                        aux_emitted_kind = "be"
                    elif self._is_be_predicate(frame.predicate):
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
                    modal, _ = self._modal_parts(mods)
                    if modal:
                        out.append(f"{modal} not")
                        aux_emitted_kind = "modal"
                    elif mods & int(ModifierFlag.PERF):
                        out.append(f"{self._inflect_have(mods, pnum)} not")
                        aux_emitted_kind = "have"
                    elif frame.intent == Intent.COMMAND:
                        out.append("do not")
                        aux_emitted_kind = "do"
                    elif (mods & int(ModifierFlag.PROG)) or (mods & int(ModifierFlag.PASSIVE)):
                        out.append(f"{self._inflect_be(mods, pnum)} not")
                        aux_emitted_kind = "be"
                    elif self._is_be_predicate(frame.predicate):
                        out.append(f"{self._inflect_be(mods, pnum)} not")
                        aux_emitted_kind = "be"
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
                            and not cached_lookup_surface_rows(
                                self.store, frame.predicate, Lang.EN, "ADP"
                            )
                        )
                    ):
                        continue
                    out.append(self.lookup_surface(frame.predicate, "ADP"))
                elif pred_pos == "ADJ":
                    out.append(self.lookup_surface(frame.predicate, "ADJ"))
                else:
                    verb_rows = cached_lookup_surface_rows(
                        self.store, frame.predicate, Lang.EN, "VERB"
                    )
                    if not verb_rows:
                        adj_rows = cached_lookup_surface_rows(
                            self.store, frame.predicate, Lang.EN, "ADJ"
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
                            vp_aux = self._compose_verb_after_aux(
                                lemma, mods, aux_emitted_kind, inverted=aux_inverted
                            )
                            if vp_aux:
                                out.append(vp_aux)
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
                            vp_aux = self._compose_verb_after_aux(
                                lemma, mods, aux_emitted_kind, inverted=aux_inverted
                            )
                            if vp_aux:
                                out.append(vp_aux)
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

        if out and pattern_roles and not rendered_connectors:
            for arg in frame.arguments:
                if (
                    arg.role in _EN_UNMAPPED_ROLES
                    and arg.role not in pattern_roles
                    and not is_query_entity(arg.entity)
                ):
                    r = self.render_np(arg.entity, role=arg.role, is_subject=False)
                    if r:
                        prep = _EN_UNMAPPED_ROLE_PREP.get(arg.role)
                        out.append(f"{prep} {r}" if prep else r)

        for sc in frame.sub_clauses:
            if sc.connector in rendered_connectors:
                continue
            sub_txt = sub_realizer._realize_clause(sc.frame, Lang.EN)
            if sub_txt:
                out.append(_EN_CONNECTOR_TEXT.get(sc.connector, "and"))
                out.append(sub_txt)

        return out

    def _realize_clause(self, frame: SemanticFrame, lang: Lang = Lang.EN) -> str:
        del lang
        return render_embedded_clause(self, self.store, frame, Lang.EN)

    def realize(
        self,
        frame: SemanticFrame,
        construction: Mapping[str, Any] | None = None,
        *,
        wrapper_ids: Sequence[str] | None = None,
        attach_wrappers: bool = True,
        sub_realizer: Any = None,
        capitalize: bool = True,
    ) -> str:
        """Realize a ``SemanticFrame`` into English surface text."""
        return render_clause_with_realizer(
            self,
            self.store,
            frame,
            Lang.EN,
            construction=construction,
            wrapper_ids=wrapper_ids,
            attach_wrappers=attach_wrappers,
            sub_realizer=sub_realizer,
            capitalize=capitalize,
        )

    def _fallback_tokens(self, frame: SemanticFrame, helper: Any) -> list[str]:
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
        subj: FrameEntity | None = None
        subj_idx: int | None = None
        for fallback_role in (
            EdgeType.AGENT,
            EdgeType.POSSESSOR,
            EdgeType.THEME,
            EdgeType.EXPERIENCER,
            EdgeType.TOPIC,
        ):
            for idx, arg in enumerate(frame.arguments):
                if arg.role != fallback_role:
                    continue
                if subj is None:
                    subj = arg.entity
                s_txt = self.render_np(arg.entity, role=arg.role, is_subject=True)
                if s_txt:
                    subj = arg.entity
                    subj_idx = idx
                    parts.append(s_txt)
                    break
            if subj_idx is not None:
                break
        pnum = self._subject_person_number(subj)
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
        for idx, arg in enumerate(frame.arguments):
            if idx == subj_idx:
                continue
            r = self.render_np(arg.entity, role=arg.role, is_subject=False)
            if r:
                parts.append(r)
        for sc in frame.sub_clauses:
            sub_txt = helper._realize_clause(sc.frame, Lang.EN)
            if sub_txt:
                parts.append(_EN_CONNECTOR_TEXT.get(sc.connector, "and"))
                parts.append(sub_txt)
        return parts


def __getattr__(name: str) -> Any:
    if name == "SurfaceRealizer":
        from src.representation.realizer import SurfaceRealizer

        return SurfaceRealizer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [  # noqa: F822 — SurfaceRealizer resolved via PEP 562 __getattr__
    "EnglishMorphology",
    "EnglishRealizer",
    "EnglishSurfaceFrontend",
    "FUNCTION_TAG_TO_PARTICLE_ID",
    "ParticleHint",
    "SurfaceRealizer",
    "attach_pragmatic_wrappers_text",
    "expand_contractions",
    "extract_pragmatic_wrappers",
    "finalize_sentence_text",
    "select_diverse_token_candidates",
    "tokenize_en",
]
