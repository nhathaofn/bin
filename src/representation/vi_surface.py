"""Vietnamese Neural-First Soft Surface frontend and Nấc-1 CxG 3-tier realizer.

CRITICAL ARCHITECTURAL RULE (Neural-First Soft Surface, AI_RESEARCH_FOUNDATIONS §3.1 & §3.5):
- ``VietnameseSurfaceFrontend`` ONLY normalizes text (Unicode NFC + lightweight
  unaccented lookup fallback), strips configured ``Pragmatic Wrapper``s from SQLite,
  and emits a parallel UTF-8 byte stream + Soft Lexicon Lattice keeping ALL overlapping
  multi-word compounds (length 1..4 syllables) and up to ``A <= 3`` candidate concepts
  per token (including homonyms/polysemy).
- It NEVER commits to a single longest-match segmentation and NEVER predicts or assigns
  ``Intent``, ``predicate``, semantic ``role``, or ``coreference``.
- ``VietnameseRealizer`` performs deterministic Nấc-1 realization from
  ``(SemanticFrame, Construction)`` + re-attaching ``Pragmatic Wrapper``s.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from src.config import ModelConfig, get_default_model_config
from src.representation.frames import FrameEntity, SemanticFrame
from src.representation.graph import EdgeType, Intent, Lang, ModifierFlag, NodeKind, PosTag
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
    strip_vi_accents,
)
from src.representation.surface_common import (
    FUNCTION_POS,
    FUNCTION_TAG_TO_PARTICLE_ID,
    ParticleHint,
    cached_get_concept,
    cached_lookup_lexicon_vi_exact,
    cached_lookup_lexicon_vi_no_accent,
    cached_lookup_surface_rows,
    check_literal_requirements,
    clamp_max_candidates,
    coerce_pos_tag,
    collapse_whitespace,
    extract_pragmatic_wrappers,
    fallback_concept_surface,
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
# Closed-class Vietnamese lexical function / particle hints (NOT intent/role)
# ---------------------------------------------------------------------------

_VI_CLASSIFIERS = frozenset(
    {
        "con",
        "quả",
        "trái",
        "cái",
        "chiếc",
        "quyển",
        "cuốn",
        "ngôi",
        "căn",
        "ly",
        "cốc",
        "tờ",
        "bức",
        "bông",
        "viên",
        "hạt",
        "tấm",
        "thanh",
        "bộ",
        "đôi",
        "hòn",
        "tòa",
        "bài",
        "bản",
        "sợi",
        "giọt",
        "chai",
        "bát",
        "chén",
        "đĩa",
        "cánh",
        "cây",
        "khu",
        "người",
        "nơi",
        "đứa",
    }
)

_VI_PREFIX_COMPOUND_BLOCK = frozenset(
    {
        ("dạ", "dày"),
        ("dạ", "hội"),
        ("dạ", "tiệc"),
        ("dạ", "quang"),
        ("dạ", "khúc"),
        ("vâng", "lời"),
        ("vâng", "lệnh"),
        ("vâng", "mệnh"),
    }
)

_VI_DEICTIC_SUFFIX_PRECEDERS = frozenset(
    {
        "ở",
        "là",
        "như",
        "nghĩ",
        "nói",
        "đã",
        "đang",
        "sẽ",
        "phải",
        "vừa",
        "mới",
        "không",
        "chưa",
        "bị",
        "được",
        "tới",
        "đến",
        "vào",
        "ra",
        "từ",
        "cho",
        "về",
        "làm",
        "thấy",
        "biết",
        "cảm",
        "tưởng",
        "bảo",
        "kể",
        "hỏi",
        "viết",
        "chỉ",
        "cũng",
        "vẫn",
        "còn",
    }
)
_VI_SUFFIX_PRECEDER_BLOCK: dict[str, frozenset[str]] = {
    "đấy": _VI_DEICTIC_SUFFIX_PRECEDERS,
    "vậy": _VI_DEICTIC_SUFFIX_PRECEDERS,
    "thôi": _VI_DEICTIC_SUFFIX_PRECEDERS,
}

_VI_LEXICAL_PARTICLES: dict[str, tuple[int, str]] = {
    "đã": (int(ParticleHint.TENSE_PAST), "TENSE_PAST"),
    "đang": (int(ParticleHint.ASPECT_PROG), "ASPECT_PROG"),
    "sẽ": (int(ParticleHint.TENSE_FUT), "TENSE_FUT"),
    "vừa": (int(ParticleHint.ASPECT_RECENT), "ASPECT_RECENT"),
    "mới": (int(ParticleHint.ASPECT_RECENT), "ASPECT_RECENT"),
    "rồi": (int(ParticleHint.ASPECT_PERF), "ASPECT_PERF"),
    "không": (int(ParticleHint.NEG), "NEG"),
    "chẳng": (int(ParticleHint.NEG), "NEG"),
    "chả": (int(ParticleHint.NEG), "NEG"),
    "đừng": (int(ParticleHint.NEG), "NEG"),
    "chưa": (int(ParticleHint.NEG_PERF), "NEG_PERF"),
    "những": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    "các": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    "mọi": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    "mỗi": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    "vài": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    "nhiều": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    "ít": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    "rất": (int(ParticleHint.INTENSIFIER), "INTENSIFIER"),
    "hơi": (int(ParticleHint.INTENSIFIER), "INTENSIFIER"),
    "quá": (int(ParticleHint.INTENSIFIER), "INTENSIFIER"),
    "lắm": (int(ParticleHint.INTENSIFIER), "INTENSIFIER"),
    "khá": (int(ParticleHint.INTENSIFIER), "INTENSIFIER"),
    "thì": (int(ParticleHint.TOPIC_MARKER), "TOPIC_MARKER"),
    "mà": (int(ParticleHint.TOPIC_MARKER), "TOPIC_MARKER"),
    "bị": (int(ParticleHint.PASSIVE), "PASSIVE"),
    "được": (int(ParticleHint.PASSIVE), "PASSIVE"),
    "phải": (int(ParticleHint.MODAL), "MODAL"),
    "muốn": (int(ParticleHint.MODAL), "MODAL"),
    "nên": (int(ParticleHint.MODAL), "MODAL"),
    "cần": (int(ParticleHint.MODAL), "MODAL"),
    "này": (int(ParticleHint.DEMONSTRATIVE), "DEMONSTRATIVE"),
    "kia": (int(ParticleHint.DEMONSTRATIVE), "DEMONSTRATIVE"),
    "ấy": (int(ParticleHint.DEMONSTRATIVE), "DEMONSTRATIVE"),
    "đó": (int(ParticleHint.DEMONSTRATIVE), "DEMONSTRATIVE"),
    "nọ": (int(ParticleHint.DEMONSTRATIVE), "DEMONSTRATIVE"),
    "của": (int(ParticleHint.POSSESSIVE), "POSSESSIVE"),
    "là": (int(ParticleHint.COPULA), "COPULA"),
    "và": (int(ParticleHint.CONJUNCTION), "CONJUNCTION"),
    "nhưng": (int(ParticleHint.CONJUNCTION), "CONJUNCTION"),
    "hoặc": (int(ParticleHint.CONJUNCTION), "CONJUNCTION"),
    "vì": (int(ParticleHint.CONJUNCTION), "CONJUNCTION"),
    "nếu": (int(ParticleHint.CONJUNCTION), "CONJUNCTION"),
    "gì": (int(ParticleHint.WH_WORD), "WH_WORD"),
    "ai": (int(ParticleHint.WH_WORD), "WH_WORD"),
    "đâu": (int(ParticleHint.WH_WORD), "WH_WORD"),
    "nào": (int(ParticleHint.WH_WORD), "WH_WORD"),
    "sao": (int(ParticleHint.WH_WORD), "WH_WORD"),
    "mấy": (int(ParticleHint.WH_WORD), "WH_WORD"),
    "à": (int(ParticleHint.PRAGMATIC_PART), "PRAGMATIC_PART"),
    "ạ": (int(ParticleHint.PRAGMATIC_PART), "PRAGMATIC_PART"),
    "nhé": (int(ParticleHint.PRAGMATIC_PART), "PRAGMATIC_PART"),
    "nha": (int(ParticleHint.PRAGMATIC_PART), "PRAGMATIC_PART"),
    "nhỉ": (int(ParticleHint.PRAGMATIC_PART), "PRAGMATIC_PART"),
    "đấy": (int(ParticleHint.PRAGMATIC_PART), "PRAGMATIC_PART"),
    "chứ": (int(ParticleHint.PRAGMATIC_PART), "PRAGMATIC_PART"),
    "thôi": (int(ParticleHint.PRAGMATIC_PART), "PRAGMATIC_PART"),
    "hả": (int(ParticleHint.PRAGMATIC_PART), "PRAGMATIC_PART"),
    "vậy": (int(ParticleHint.PRAGMATIC_PART), "PRAGMATIC_PART"),
}
for _clf in _VI_CLASSIFIERS:
    _VI_LEXICAL_PARTICLES.setdefault(_clf, (int(ParticleHint.CLASSIFIER), "CLASSIFIER"))

_VI_NUM_PATTERN = r"\d+(?:[.,]\d+)?"
_VI_NUM_RE = re.compile(_VI_NUM_PATTERN)
_VI_TOKEN_RE = re.compile(
    rf"{_VI_NUM_PATTERN}|[^\W\d_]+|[.?!,;:()\[\]{{}}\"'…—–\-]", flags=re.UNICODE
)


def normalize_vi(text: str) -> str:
    """Normalize Vietnamese text to Unicode NFC, standardize smart quotes & whitespace."""
    return collapse_whitespace(normalize_smart_quotes(normalize_nfc(text)))


def tokenize_vi(text: str) -> list[str]:
    """Split Vietnamese NFC text cleanly into syllables, numbers, and punctuation."""
    cleaned = normalize_vi(text)
    if not cleaned:
        return []
    return _VI_TOKEN_RE.findall(cleaned)


# ---------------------------------------------------------------------------
# Vietnamese Neural-First Soft Surface Frontend
# ---------------------------------------------------------------------------


class VietnameseSurfaceFrontend:
    """Neural-First Vietnamese Soft Surface frontend (NO single-cut segmentation, NO intent/role rules)."""

    MAX_SPAN_SYLLABLES = 4

    def __init__(self, store: MemoryStore, model_config: ModelConfig | None = None) -> None:
        self.store = store
        self.model_config = model_config or get_default_model_config()

    def normalize(self, text: str) -> str:
        """Normalize text to Unicode NFC with clean quotes & whitespace."""
        return normalize_vi(text)

    def extract_wrappers(self, text: str) -> tuple[str, tuple[ExtractedWrapper, ...]]:
        """Extract configured Vietnamese ``Pragmatic Wrapper``s (prefix/suffix/circumfix)."""
        norm_low = normalize_vi(text).lower()
        is_unaccented = bool(norm_low) and norm_low == strip_vi_accents(norm_low)
        # In unaccented VI, sentence-final "nha" collides with "nhà" (house), so require
        # an explicit clause boundary separator (comma/semicolon/colon) before stripping.
        comma_suffixes = frozenset({"nha"}) if is_unaccented else frozenset()
        return extract_pragmatic_wrappers(
            text,
            self.store,
            Lang.VI,
            comma_preferred_prefixes=frozenset({"này"}),
            comma_preferred_suffixes=comma_suffixes,
            blocked_prefix_bigrams=_VI_PREFIX_COMPOUND_BLOCK,
            blocked_suffix_preceders=_VI_SUFFIX_PRECEDER_BLOCK,
            check_lexicon_prefix_compound=True,
        )

    def _lookup_vi_exact(self, surface: str) -> tuple[dict[str, Any], ...]:
        return cached_lookup_lexicon_vi_exact(self.store, surface)

    def _lookup_vi_no_accent(self, surface_no_accent: str) -> tuple[dict[str, Any], ...]:
        return cached_lookup_lexicon_vi_no_accent(self.store, surface_no_accent)

    def _row_to_candidate(
        self,
        row: Mapping[str, Any],
        span_start: int,
        span_end: int,
        *,
        match_kind: str,
    ) -> LexiconCandidate:
        pos = coerce_pos_tag(row.get("pos"))
        concept_id = str(row["concept_id"])
        surface = normalize_nfc(str(row["surface"]))
        feats = row.get("features")
        func_tag: str | None = None
        if isinstance(feats, Mapping) and feats.get("function_tag"):
            func_tag = str(feats["function_tag"])
        elif pos == PosTag.CLF:
            func_tag = "CLASSIFIER"
        elif surface.lower() in _VI_LEXICAL_PARTICLES:
            func_tag = _VI_LEXICAL_PARTICLES[surface.lower()][1]

        is_func = concept_id.startswith("FUNC:") or pos in FUNCTION_POS
        clf = row.get("classifier")
        return LexiconCandidate(
            concept_id=concept_id,
            surface=surface,
            lemma=surface,
            pos=pos,
            span_start=span_start,
            span_end=span_end,
            prior_prob=float(row.get("prior_prob", 1.0)),
            sense_rank=int(row.get("sense_rank", 1)),
            match_kind=match_kind,
            morph_tags=(),
            classifier=str(clf) if clf else None,
            is_function_word=is_func,
            function_tag=func_tag,
        )

    def analyze(
        self,
        text: str,
        *,
        max_candidates: int = MAX_LATTICE_CANDIDATES,
        max_surface_len: int | None = None,
        max_oov_bytes: int | None = None,
    ) -> SurfaceAnalysis:
        """Emit parallel UTF-8 byte stream + overlapping Soft Lexicon Lattice (``A <= 3``)."""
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
        raw_tokens = tokenize_vi(core_text)
        if max_surface_len is not None:
            raw_tokens = raw_tokens[:max_surface_len]

        n_tok = len(raw_tokens)
        norm_tokens = [normalize_nfc(tok).lower() for tok in raw_tokens]
        no_accent_tokens = [strip_vi_accents(tok) for tok in norm_tokens]
        is_punct = [is_punct_token(tok) for tok in raw_tokens]
        alpha_indices = [
            k
            for k in range(n_tok)
            if not is_punct[k] and any(ch.isalpha() for ch in norm_tokens[k])
        ]
        clause_fully_unaccented = len(alpha_indices) >= 2 and all(
            norm_tokens[k] == no_accent_tokens[k] for k in alpha_indices
        )

        spans: list[LatticeSpan] = []
        covering: list[list[tuple[int, LexiconCandidate]]] = [[] for _ in range(n_tok)]

        for i in range(n_tok):
            if is_punct[i]:
                continue
            max_end = min(n_tok, i + self.MAX_SPAN_SYLLABLES)
            for j in range(i + 1, max_end + 1):
                if is_punct[j - 1]:
                    break
                span_len = j - i
                span_surface = " ".join(norm_tokens[i:j])
                span_no_acc = " ".join(no_accent_tokens[i:j])

                exact_rows = self._lookup_vi_exact(span_surface)
                span_items: list[tuple[int, LexiconCandidate]] = []
                if exact_rows:
                    for row in exact_rows:
                        span_items.append((0, self._row_to_candidate(row, i, j, match_kind="exact")))
                    if clause_fully_unaccented and span_len == 1 and span_surface == span_no_acc:
                        for row in self._lookup_vi_no_accent(span_no_acc):
                            row_surf = normalize_nfc(str(row["surface"])).lower()
                            if row_surf == span_surface:
                                continue
                            span_items.append(
                                (1, self._row_to_candidate(row, i, j, match_kind="no_accent"))
                            )
                else:
                    if span_len == 1:
                        allow_fb = norm_tokens[i] == no_accent_tokens[i]
                    else:
                        allow_fb = (span_surface == span_no_acc) or any(
                            norm_tokens[k] == no_accent_tokens[k] for k in range(i, j)
                        )
                    if allow_fb:
                        for row in self._lookup_vi_no_accent(span_no_acc):
                            row_surf = normalize_nfc(str(row["surface"])).lower()
                            if span_len > 1 and span_surface != span_no_acc:
                                row_syls = row_surf.split()
                                if len(row_syls) != span_len:
                                    continue
                                if any(
                                    norm_tokens[i + off] != no_accent_tokens[i + off]
                                    and row_syls[off] != norm_tokens[i + off]
                                    for off in range(span_len)
                                ):
                                    continue
                            span_items.append(
                                (1, self._row_to_candidate(row, i, j, match_kind="no_accent"))
                            )

                if span_items:
                    dedup: dict[tuple[str, PosTag], tuple[int, LexiconCandidate]] = {}
                    for prio, cand in span_items:
                        key = (cand.concept_id, cand.pos)
                        prev = dedup.get(key)
                        if prev is None or (prio, cand.sense_rank, -cand.prior_prob) < (
                            prev[0],
                            prev[1].sense_rank,
                            -prev[1].prior_prob,
                        ):
                            dedup[key] = (prio, cand)
                    ordered = sorted(
                        dedup.values(),
                        key=lambda x: (x[0], x[1].sense_rank, -x[1].prior_prob, x[1].concept_id),
                    )
                    spans.append(
                        LatticeSpan(
                            start=i,
                            end=j,
                            surface=span_surface,
                            candidates=tuple(c for _, c in ordered),
                        )
                    )
                    for k in range(i, j):
                        covering[k].extend(ordered)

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
                cand_closed_ids[i] = (int(Lang.VI), int(PosTag.PUNCT), 0, 0)
                cand_concept_ids_list.append((None,) * cap)
                continue

            selected = select_diverse_token_candidates(covering[i], cap)
            tok_oov = is_oov_token(selected)
            if selected:
                top = selected[0]
                lemma_hint = top.lemma
                pos_hint = top.pos
            else:
                lemma_hint = norm_tok
                pos_hint = PosTag.NUM if _VI_NUM_RE.fullmatch(norm_tok) else PosTag.OOV
                if pos_hint == PosTag.NUM:
                    tok_oov = False

            particle_id = int(ParticleHint.NONE)
            if norm_tok in _VI_LEXICAL_PARTICLES:
                particle_id = _VI_LEXICAL_PARTICLES[norm_tok][0]
            else:
                exact_selected = [c for c in selected if c.match_kind == "exact"]
                for cand in exact_selected:
                    if cand.span_end - cand.span_start == 1:
                        if (
                            cand.function_tag
                            and cand.function_tag.upper() in FUNCTION_TAG_TO_PARTICLE_ID
                        ):
                            particle_id = FUNCTION_TAG_TO_PARTICLE_ID[cand.function_tag.upper()]
                            break
                        if cand.pos == PosTag.CLF:
                            particle_id = int(ParticleHint.CLASSIFIER)
                            break
                        if cand.surface.lower() in _VI_LEXICAL_PARTICLES:
                            particle_id = _VI_LEXICAL_PARTICLES[cand.surface.lower()][0]
                            break
                if particle_id == int(ParticleHint.NONE):
                    for cand in exact_selected:
                        if (
                            cand.function_tag
                            and cand.function_tag.upper() in FUNCTION_TAG_TO_PARTICLE_ID
                        ):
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
                int(Lang.VI),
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
            lang=Lang.VI,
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
# Vietnamese Nấc-1 Deterministic CxG 3-Tier Realizer
# ---------------------------------------------------------------------------

_VI_PRONOUNS = frozenset(
    {
        "CONCEPT:speaker",
        "CONCEPT:listener",
        "CONCEPT:third_sg_m",
        "CONCEPT:third_sg_f",
        "CONCEPT:third_sg_n",
        "CONCEPT:speaker_pl",
        "CONCEPT:third_pl",
    }
)
_VI_PREP_FALLBACK: dict[str, str] = {
    "CONCEPT:at_in": "ở trong",
    "CONCEPT:at_on": "ở trên",
    "CONCEPT:at_under": "ở dưới",
    "CONCEPT:at_near": "ở gần",
    "CONCEPT:at_beside": "ở bên cạnh",
    "CONCEPT:at_behind": "ở sau",
    "CONCEPT:at_front": "ở trước",
}
_VI_EDGE_PREP: dict[EdgeType, str] = {
    EdgeType.AT_IN: "trong",
    EdgeType.AT_ON: "trên",
    EdgeType.AT_UNDER: "dưới",
    EdgeType.AT_NEAR: "gần",
    EdgeType.AT_BESIDE: "bên cạnh",
    EdgeType.LOCATION: "ở",
    EdgeType.SOURCE: "từ",
    EdgeType.GOAL: "đến",
    EdgeType.PART_OF: "của",
    EdgeType.POSSESSOR: "của",
}
_VI_WH_BY_ROLE: dict[EdgeType, str] = {
    EdgeType.LOCATION: "ở đâu",
    EdgeType.SOURCE: "từ đâu",
    EdgeType.GOAL: "đâu",
    EdgeType.AGENT: "ai",
    EdgeType.RECIPIENT: "ai",
    EdgeType.POSSESSOR: "của ai",
    EdgeType.QUANTITY: "bao nhiêu",
    EdgeType.BECAUSE: "tại sao",
    EdgeType.THEME: "cái gì",
    EdgeType.PATIENT: "cái gì",
    EdgeType.VALUE: "gì",
    EdgeType.IS_A: "gì",
    EdgeType.HAS_PROP: "như thế nào",
}
_VI_UNMAPPED_ROLES: frozenset[EdgeType] = frozenset(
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
_VI_UNMAPPED_ROLE_PREP: dict[EdgeType, str] = {
    EdgeType.LOCATION: "ở",
    EdgeType.RECIPIENT: "cho",
    EdgeType.BENEFICIARY: "cho",
}
_VI_TENSE_TOKENS: frozenset[str] = frozenset({"đã", "đang", "sẽ"})
_VI_CONNECTOR_TEXT: dict[EdgeType, str] = {
    EdgeType.BECAUSE: "vì",
    EdgeType.IF_THEN: "nếu",
    EdgeType.THEN: "rồi",
    EdgeType.AND: "và",
    EdgeType.OR: "hoặc",
    EdgeType.BUT: "nhưng",
    EdgeType.SUB_CLAUSE: "rằng",
}


class VietnameseRealizer:
    """Deterministic Nấc-1 Vietnamese realizer supporting CxG 3-tier & 7-kind DSL."""

    def __init__(self, store: MemoryStore) -> None:
        self.store = store

    def lookup_surface(self, concept_id: str | None, preferred_pos: str | None = None) -> str:
        if not concept_id:
            return ""
        hit = lookup_surface_generic(self.store, concept_id, Lang.VI, preferred_pos)
        if hit:
            return normalize_nfc(hit)
        if preferred_pos == "ADP" and concept_id in _VI_PREP_FALLBACK:
            return _VI_PREP_FALLBACK[concept_id]
        return fallback_concept_surface(concept_id)

    def lookup_classifier(self, concept_id: str | None) -> str | None:
        if not concept_id or concept_id in _VI_PRONOUNS:
            return None
        concept_row = cached_get_concept(self.store, concept_id)
        if concept_row is not None and concept_row.get("vi_classifier"):
            return normalize_nfc(str(concept_row["vi_classifier"])).strip()
        return None

    def render_np(
        self,
        entity: FrameEntity,
        *,
        pos_mode: str = "NP",
        classifier_mode: str = "auto",
    ) -> str:
        """Render a ``FrameEntity`` into Vietnamese NP order."""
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
                parts.append(normalize_nfc(str(entity.literal_value)))
            elif cid:
                parts.append(self.lookup_surface(cid, "ADJ"))
            for prop in entity.properties:
                psurf = self.lookup_surface(prop, "ADJ")
                if psurf and psurf not in parts:
                    parts.append(psurf)
            return " ".join(parts)

        if pos_mode == "CONCEPT":
            if entity.literal_value is not None:
                return normalize_nfc(str(entity.literal_value))
            return self.lookup_surface(cid)

        if entity.kind == NodeKind.LITERAL and entity.literal_value is not None:
            return normalize_nfc(str(entity.literal_value))
        if entity.literal_value is not None and cid is None:
            return normalize_nfc(str(entity.literal_value))

        if entity.literal_value is not None and entity.literal_value[:1].isupper():
            head = normalize_nfc(entity.literal_value)
            is_proper = True
        else:
            head = self.lookup_surface(cid, "NOUN")
            is_proper = False

        if (
            cid in _VI_PRONOUNS
            and not entity.properties
            and not entity.quantity
            and entity.possessor is None
            and not entity.relations
        ):
            return head

        np_parts: list[str] = []
        has_quant = entity.quantity is not None
        is_plural = bool(mods & int(ModifierFlag.PLURAL))

        if has_quant:
            np_parts.append(normalize_nfc(str(entity.quantity)))
        elif is_plural and not is_proper and cid not in _VI_PRONOUNS:
            np_parts.append("các" if (mods & int(ModifierFlag.DEF)) else "những")
        elif (
            (mods & int(ModifierFlag.INDEF))
            and not is_proper
            and cid not in _VI_PRONOUNS
            and not is_plural_quantity(entity.quantity)
        ):
            np_parts.append("một")

        cmode = (classifier_mode or "auto").lower()
        if not is_proper and cmode != "none" and cid not in _VI_PRONOUNS:
            clf = self.lookup_classifier(cid)
            if clf:
                head_first = head.split(" ", 1)[0].lower() if head else ""
                already_has = head_first == clf.lower()
                should_emit = cmode == "force" or (
                    cmode == "auto"
                    and (
                        has_quant
                        or is_plural
                        or bool(
                            mods
                            & int(
                                ModifierFlag.DEF
                                | ModifierFlag.INDEF
                                | ModifierFlag.PROXIMAL
                                | ModifierFlag.DISTAL
                            )
                        )
                        or bool(entity.properties)
                        or clf == "con"
                    )
                )
                if should_emit and not already_has:
                    np_parts.append(clf)

        if head:
            np_parts.append(head)

        for prop in entity.properties:
            psurf = self.lookup_surface(prop, "ADJ")
            if psurf:
                np_parts.append(psurf)

        if entity.possessor is not None:
            poss_str = self.render_np(entity.possessor, classifier_mode="auto")
            if poss_str:
                np_parts.append(f"của {poss_str}")

        for rel_edge, child in entity.relations:
            prep = _VI_EDGE_PREP.get(rel_edge)
            child_str = self.render_np(child, classifier_mode="auto")
            if child_str:
                np_parts.append(f"{prep} {child_str}" if prep else child_str)

        if mods & int(ModifierFlag.PROXIMAL):
            np_parts.append("này")
        elif mods & int(ModifierFlag.DISTAL):
            np_parts.append("kia")

        return " ".join(np_parts)

    def _modal_markers(
        self,
        mods: int,
        predicate: str | None,
        *,
        after_neg: bool = False,
        after_co: bool = False,
    ) -> list[str]:
        """Return ordered Vietnamese modal markers preserving stacked modal flags."""
        markers: list[str] = []
        if mods & int(ModifierFlag.MUST):
            markers.append("phải")
        if mods & int(ModifierFlag.SHOULD):
            markers.append("nên")
        if mods & int(ModifierFlag.CAN):
            markers.append("thể" if (not markers and (after_neg or after_co)) else "có thể")
        if (mods & int(ModifierFlag.WANT)) and predicate != "CONCEPT:want":
            markers.append("muốn")
        return markers

    def _modal_marker(
        self,
        mods: int,
        predicate: str | None,
        *,
        after_neg: bool = False,
        after_co: bool = False,
    ) -> str | None:
        markers = self._modal_markers(mods, predicate, after_neg=after_neg, after_co=after_co)
        return " ".join(markers) if markers else None

    def _tense_markers(
        self,
        mods: int,
        *,
        include_modal: bool,
        predicate: str | None,
        include_prog: bool = True,
    ) -> list[str]:
        """Emit compatible Vietnamese tense + aspect markers (no silent drops on combos)."""
        markers: list[str] = []
        has_neg = bool(mods & int(ModifierFlag.NEG))
        has_perf = bool(mods & int(ModifierFlag.PERF))
        has_past = bool(mods & int(ModifierFlag.PAST))
        has_fut = bool(mods & int(ModifierFlag.FUT))
        has_prog = bool(mods & int(ModifierFlag.PROG))

        if has_fut:
            markers.append("sẽ")
        if has_past and not (has_neg and has_perf):
            markers.append("đã")
        elif has_perf and not has_neg and not has_past:
            markers.append("đã")
        if has_prog and include_prog:
            markers.append("đang")

        if include_modal:
            markers.extend(self._modal_markers(mods, predicate))
        return markers

    def _compose_vi_neg_word(self, mods: int, intent: Intent, style: str = "vi_khong") -> str:
        if style == "vi_dung" or (intent == Intent.COMMAND and style == "vi_khong"):
            return "đừng"
        if style == "vi_chua" or (mods & int(ModifierFlag.PERF)):
            return "chưa"
        return "không"

    def _render_pattern_tokens(
        self,
        frame: SemanticFrame,
        pattern: Sequence[Mapping[str, Any]],
        sub_realizer: Any,
    ) -> list[str]:
        mods = int(frame.predicate_modifiers)
        has_neg = bool(mods & int(ModifierFlag.NEG))
        has_separate_modal = any(
            str(e.get("kind", "")).lower() == "aux"
            and str(e.get("aux_type", "")).lower() == "modal"
            for e in pattern
        )
        has_aux = any(str(e.get("kind", "")).lower() == "aux" for e in pattern)
        has_neg_slot = any(str(e.get("kind", "")).lower() == "neg" for e in pattern)

        pattern_roles: set[EdgeType] = set()
        for pe in pattern:
            if str(pe.get("kind", "")).lower() in {"slot", "wh"}:
                try:
                    pattern_roles.add(EdgeType[str(pe.get("role", "")).upper()])
                except KeyError:
                    pass

        out: list[str] = []
        tense_emitted = False
        neg_emitted = False
        pending_modal_after_neg = False
        pending_prog_after_neg = False
        rendered_connectors: set[EdgeType] = set()

        def _pop_preceding_yn_co(end_idx: int) -> int:
            co_idx = end_idx - 1
            while co_idx >= 0 and out[co_idx] in _VI_TENSE_TOKENS:
                co_idx -= 1
            if co_idx >= 0 and out[co_idx] == "có":
                out.pop(co_idx)
                return end_idx - 1
            return end_idx

        def _flush_pending_after_neg(*, after_neg: bool) -> None:
            nonlocal pending_modal_after_neg, pending_prog_after_neg
            if pending_modal_after_neg:
                after_co = bool(out and out[-1] == "có")
                out.extend(
                    self._modal_markers(
                        mods, frame.predicate, after_neg=after_neg, after_co=after_co
                    )
                )
                pending_modal_after_neg = False
            if pending_prog_after_neg:
                out.append("đang")
                pending_prog_after_neg = False

        for idx, elem in enumerate(pattern):
            kind = str(elem.get("kind", "")).lower()
            optional = bool(elem.get("optional", False))

            if kind == "literal":
                if not check_literal_requirements(elem, frame, lang=Lang.VI):
                    continue
                text = normalize_nfc(str(elem.get("text", ""))).strip()
                if not text:
                    continue
                low_t = text.lower()
                if frame.intent == Intent.ASK_YN and low_t == "có":
                    if out and out[-1] == "có thể":
                        continue
                    if out and out[-1] in {"đã", "đang", "sẽ"}:
                        trailing_tense: list[str] = []
                        while out and out[-1] in {"đã", "đang", "sẽ"}:
                            trailing_tense.append(out.pop())
                        trailing_tense.reverse()
                        out.append(text)
                        out.extend(trailing_tense)
                        continue
                if (
                    frame.intent == Intent.ASK_YN
                    and low_t == "không"
                    and idx == len(pattern) - 1
                    and (mods & int(ModifierFlag.NEG))
                    and ("không" in out or "chưa" in out)
                ):
                    out.append("phải không")
                    continue
                if low_t == "là" and (
                    elem.get("requires_role") == "IS_A"
                    or frame.get_arg(EdgeType.IS_A) is not None
                ):
                    if out and out[-1] in {"không", "chưa"}:
                        out.append("phải là")
                        continue
                    if frame.intent == Intent.ASK_YN and out and out[-1] == "có":
                        out.append("phải là")
                        continue
                if low_t == "là" and has_neg and not has_neg_slot and not neg_emitted:
                    nw = self._compose_vi_neg_word(mods, frame.intent)
                    if nw == "chưa" and out and out[-1] == "đã":
                        out.pop()
                    out.append(nw)
                    out.append("phải là")
                    neg_emitted = True
                    continue
                out.append(text)

            elif kind == "slot":
                role_name = str(elem.get("role", "")).upper()
                pos_mode = str(elem.get("pos", "NP")).upper()
                clf_mode = str(elem.get("classifier", "auto")).lower()
                try:
                    role = EdgeType[role_name]
                except KeyError:
                    continue
                entities = frame.get_args(role)
                if not entities:
                    continue
                if (
                    role in {EdgeType.HAS_PROP, EdgeType.VALUE}
                    and has_neg
                    and not has_neg_slot
                    and not neg_emitted
                ):
                    nw = self._compose_vi_neg_word(mods, frame.intent)
                    if nw == "chưa" and out and out[-1] == "đã":
                        out.pop()
                    out.append(nw)
                    neg_emitted = True
                rendered_list: list[str] = []
                for ent in entities:
                    if is_query_entity(ent) and any(
                        str(p.get("kind", "")).lower() == "wh"
                        and str(p.get("role", "")).upper() == role_name
                        for p in pattern
                    ):
                        continue
                    r = self.render_np(ent, pos_mode=pos_mode, classifier_mode=clf_mode)
                    if r and out and out[-1].lower() in {"bao nhiêu", "mấy"}:
                        for q_pref in ("những ", "các ", "một "):
                            if r.lower().startswith(q_pref):
                                r = r[len(q_pref) :]
                                break
                    if r:
                        rendered_list.append(r)
                if rendered_list:
                    out.append(" và ".join(rendered_list))

            elif kind == "wh":
                role_name = str(elem.get("role", "")).upper()
                default_text = normalize_nfc(str(elem.get("default_text", ""))).strip()
                if default_text:
                    out.append(default_text)
                else:
                    try:
                        role = EdgeType[role_name]
                        out.append(_VI_WH_BY_ROLE.get(role, "gì"))
                    except KeyError:
                        out.append("gì")

            elif kind == "aux":
                aux_type = str(elem.get("aux_type", "tense_vi")).lower()
                if aux_type == "tense_vi":
                    neg_follows = has_neg and any(
                        str(p.get("kind", "")).lower() == "neg" for p in pattern[idx + 1 :]
                    )
                    defer_modal = (
                        neg_follows
                        and not has_separate_modal
                        and bool(self._modal_marker(mods, frame.predicate))
                    )
                    defer_prog = neg_follows and bool(
                        (mods & int(ModifierFlag.FUT)) and (mods & int(ModifierFlag.PROG))
                    )
                    markers = self._tense_markers(
                        mods,
                        include_modal=(not has_separate_modal and not defer_modal),
                        predicate=frame.predicate,
                        include_prog=not defer_prog,
                    )
                    for mk in markers:
                        if mk == "có thể" and out and out[-1] == "có":
                            out.append("thể")
                        else:
                            out.append(mk)
                    if markers or defer_modal or defer_prog:
                        tense_emitted = True
                    if defer_modal:
                        pending_modal_after_neg = True
                    if defer_prog:
                        pending_prog_after_neg = True
                elif aux_type == "modal":
                    after_neg = bool(out and out[-1] in {"không", "chưa"})
                    after_co = bool(out and out[-1] == "có")
                    mws = self._modal_markers(
                        mods, frame.predicate, after_neg=after_neg, after_co=after_co
                    )
                    if mws:
                        out.extend(mws)
                    elif not optional:
                        out.append("thể" if (after_neg or after_co) else "có thể")
                elif aux_type == "be":
                    out.append("phải là" if (out and out[-1] in {"không", "chưa"}) else "là")

            elif kind == "neg":
                if (not has_neg and optional) or neg_emitted:
                    _flush_pending_after_neg(after_neg=False)
                    continue
                style = str(elem.get("style", "vi_khong")).lower()
                nw = self._compose_vi_neg_word(mods, frame.intent, style)
                if nw == "chưa" and out and out[-1] == "đã":
                    out.pop()
                if frame.intent == Intent.ASK_YN and nw in {"không", "chưa"} and out:
                    _pop_preceding_yn_co(len(out))
                out.append(nw)
                neg_emitted = True
                _flush_pending_after_neg(after_neg=True)

            elif kind == "pred":
                pred_pos = str(elem.get("pos", "VERB")).upper()
                if pred_pos == "PREP" and optional:
                    has_loc_slot = any(
                        str(p.get("kind", "")).lower() == "slot"
                        and str(p.get("role", "")).upper() == "LOCATION"
                        for p in pattern[idx + 1 :]
                    )
                    has_overt_loc = any(
                        not (ent.modifiers & int(ModifierFlag.PRO_DROP))
                        for ent in frame.get_args(EdgeType.LOCATION)
                    )
                    if (
                        not frame.predicate
                        or frame.predicate in {"CONCEPT:be", "CONCEPT:exist"}
                        or (has_loc_slot and not has_overt_loc)
                        or (
                            not has_overt_loc
                            and not cached_lookup_surface_rows(
                                self.store, frame.predicate, Lang.VI, "ADP"
                            )
                        )
                    ):
                        continue
                _flush_pending_after_neg(after_neg=bool(out and out[-1] in {"không", "chưa"}))
                if not frame.predicate:
                    continue
                injected: list[str] = []
                if not has_aux and not tense_emitted:
                    defer_modal = (
                        has_neg
                        and not has_neg_slot
                        and not neg_emitted
                        and bool(self._modal_markers(mods, frame.predicate))
                    )
                    defer_prog = (
                        has_neg
                        and not has_neg_slot
                        and not neg_emitted
                        and bool((mods & int(ModifierFlag.FUT)) and (mods & int(ModifierFlag.PROG)))
                    )
                    injected.extend(
                        self._tense_markers(
                            mods,
                            include_modal=not defer_modal,
                            predicate=frame.predicate,
                            include_prog=not defer_prog,
                        )
                    )
                    tense_emitted = True
                    if has_neg and not has_neg_slot and not neg_emitted:
                        nw = self._compose_vi_neg_word(mods, frame.intent)
                        if nw == "chưa" and injected and injected[-1] == "đã":
                            injected.pop()
                        injected.append(nw)
                        neg_emitted = True
                        if defer_modal:
                            injected.extend(
                                self._modal_markers(mods, frame.predicate, after_neg=True)
                            )
                        if defer_prog:
                            injected.append("đang")
                elif has_neg and not has_neg_slot and not neg_emitted:
                    nw = self._compose_vi_neg_word(mods, frame.intent)
                    if nw == "chưa" and out and out[-1] == "đã":
                        out.pop()
                    injected.append(nw)
                    neg_emitted = True

                if injected:
                    insert_at = len(out)
                    if insert_at > 0 and out[insert_at - 1].lower() == "ở":
                        insert_at -= 1
                    if insert_at > 0 and out[insert_at - 1] == "có" and injected[0] == "có thể":
                        injected[0] = "thể"
                    elif frame.intent == Intent.ASK_YN and any(
                        tok in {"không", "chưa"} for tok in injected
                    ):
                        insert_at = _pop_preceding_yn_co(insert_at)
                    out[insert_at:insert_at] = injected

                pref = "ADP" if pred_pos == "PREP" else pred_pos
                surf = self.lookup_surface(frame.predicate, pref)
                if surf:
                    if (
                        pred_pos == "VERB"
                        and (mods & int(ModifierFlag.PASSIVE))
                        and not (out and out[-1] in {"bị", "được"})
                        and not surf.lower().startswith(("bị ", "được "))
                    ):
                        out.append("bị")
                    if out and out[-1].lower() == "ở" and surf.lower().startswith("ở "):
                        surf = surf[2:].strip()
                    out.append(surf)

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
                    if (t := sub_realizer._realize_clause(sc.frame, Lang.VI))
                ]
                if sub_texts:
                    conn_w = _VI_CONNECTOR_TEXT.get(conn, "và")
                    if conn in {EdgeType.AND, EdgeType.OR, EdgeType.BUT, EdgeType.THEN}:
                        out.append(f" {conn_w} ".join(sub_texts))
                    else:
                        out.append(f" và {conn_w} ".join(sub_texts))

        _flush_pending_after_neg(after_neg=bool(out and out[-1] in {"không", "chưa"}))

        if out and pattern_roles and not rendered_connectors:
            extra_tokens: list[str] = []
            for arg in frame.arguments:
                if (
                    arg.role in _VI_UNMAPPED_ROLES
                    and arg.role not in pattern_roles
                    and not is_query_entity(arg.entity)
                ):
                    r = self.render_np(arg.entity)
                    if r:
                        prep = _VI_UNMAPPED_ROLE_PREP.get(arg.role)
                        extra_tokens.append(f"{prep} {r}" if prep else r)
            if extra_tokens:
                if frame.intent == Intent.ASK_YN and out[-1] in {"không", "phải không"}:
                    out[-1:-1] = extra_tokens
                else:
                    out.extend(extra_tokens)

        for sc in frame.sub_clauses:
            if sc.connector in rendered_connectors:
                continue
            sub_txt = sub_realizer._realize_clause(sc.frame, Lang.VI)
            if sub_txt:
                out.append(_VI_CONNECTOR_TEXT.get(sc.connector, "và"))
                out.append(sub_txt)

        return out

    def _realize_clause(self, frame: SemanticFrame, lang: Lang = Lang.VI) -> str:
        del lang
        return render_embedded_clause(self, self.store, frame, Lang.VI)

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
        """Realize a ``SemanticFrame`` into Unicode NFC Vietnamese surface text."""
        return render_clause_with_realizer(
            self,
            self.store,
            frame,
            Lang.VI,
            construction=construction,
            wrapper_ids=wrapper_ids,
            attach_wrappers=attach_wrappers,
            sub_realizer=sub_realizer,
            capitalize=capitalize,
        )

    def _fallback_tokens(self, frame: SemanticFrame, helper: Any) -> list[str]:
        if frame.intent == Intent.ABSTAIN:
            return ["tôi", "chưa", "biết"]
        if frame.intent == Intent.GREET:
            return ["xin", "chào"]
        if frame.intent == Intent.ACK:
            return ["vâng"]
        if frame.intent == Intent.CLARIFY:
            return ["bạn", "có thể", "nói", "rõ", "hơn", "không"]
        parts: list[str] = []
        mods = int(frame.predicate_modifiers)
        has_neg = bool(mods & int(ModifierFlag.NEG))
        emitted_idxs: set[int] = set()
        for idx, arg in enumerate(frame.arguments):
            if arg.role == EdgeType.TOPIC:
                t_str = self.render_np(arg.entity)
                if t_str:
                    parts.extend([t_str, "thì"])
                    emitted_idxs.add(idx)
                    break
        subj_idx: int | None = None
        for role in (EdgeType.AGENT, EdgeType.THEME, EdgeType.EXPERIENCER):
            for idx, arg in enumerate(frame.arguments):
                if arg.role != role or idx in emitted_idxs:
                    continue
                s = self.render_np(arg.entity)
                if s:
                    parts.append(s)
                    subj_idx = idx
                    emitted_idxs.add(idx)
                    break
            if subj_idx is not None:
                break
        if has_neg:
            defer_prog = bool((mods & int(ModifierFlag.FUT)) and (mods & int(ModifierFlag.PROG)))
            parts.extend(
                self._tense_markers(
                    mods,
                    include_modal=False,
                    predicate=frame.predicate,
                    include_prog=not defer_prog,
                )
            )
            nw = self._compose_vi_neg_word(mods, frame.intent)
            if nw == "chưa" and parts and parts[-1] == "đã":
                parts.pop()
            parts.append(nw)
            parts.extend(self._modal_markers(mods, frame.predicate, after_neg=True))
            if defer_prog:
                parts.append("đang")
        else:
            parts.extend(self._tense_markers(mods, include_modal=True, predicate=frame.predicate))
        if frame.predicate:
            v_surf = self.lookup_surface(frame.predicate, "VERB")
            if (
                v_surf
                and (mods & int(ModifierFlag.PASSIVE))
                and not (parts and parts[-1] in {"bị", "được"})
                and not v_surf.lower().startswith(("bị ", "được "))
            ):
                parts.append("bị")
            parts.append(v_surf)
        for idx, arg in enumerate(frame.arguments):
            if idx in emitted_idxs:
                continue
            s = self.render_np(arg.entity)
            if s:
                parts.append(s)
        for sc in frame.sub_clauses:
            sub_txt = helper._realize_clause(sc.frame, Lang.VI)
            if sub_txt:
                parts.append(_VI_CONNECTOR_TEXT.get(sc.connector, "và"))
                parts.append(sub_txt)
        return parts


def __getattr__(name: str) -> Any:
    if name == "SurfaceRealizer":
        from src.representation.realizer import SurfaceRealizer

        return SurfaceRealizer
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")


__all__ = [  # noqa: F822 — SurfaceRealizer resolved via PEP 562 __getattr__
    "SurfaceRealizer",
    "VietnameseRealizer",
    "VietnameseSurfaceFrontend",
    "normalize_vi",
    "tokenize_vi",
]
