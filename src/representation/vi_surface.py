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
  ``(SemanticFrame | BinGraph, Construction)`` + re-attaching ``Pragmatic Wrapper``s.
"""

from __future__ import annotations

import re
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np

from src.config import ModelConfig
from src.representation.en_surface import (
    FUNCTION_TAG_TO_PARTICLE_ID,
    ParticleHint,
    SurfaceRealizer,
    _check_literal_requirements,
    _clamp_max_candidates,
    _collapse_whitespace,
    _fallback_concept_surface,
    _get_default_model_config,
    _is_plural_quantity,
    _is_punct_token,
    _is_query_entity,
    _lookup_surface_generic,
    _normalize_smart_quotes,
    _parse_json_field,
    _parse_pos_tag,
    _resolve_oov_bytes,
    _resolve_wrappers_for_frame,
    attach_pragmatic_wrappers_text,
    extract_pragmatic_wrappers,
    finalize_sentence_text,
    select_diverse_token_candidates,
)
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

if TYPE_CHECKING:
    from src.memory.store import MemoryStore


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
    # Tense / aspect markers
    "đã": (int(ParticleHint.TENSE_PAST), "TENSE_PAST"),
    "đang": (int(ParticleHint.ASPECT_PROG), "ASPECT_PROG"),
    "sẽ": (int(ParticleHint.TENSE_FUT), "TENSE_FUT"),
    "vừa": (int(ParticleHint.ASPECT_RECENT), "ASPECT_RECENT"),
    "mới": (int(ParticleHint.ASPECT_RECENT), "ASPECT_RECENT"),
    "rồi": (int(ParticleHint.ASPECT_PERF), "ASPECT_PERF"),
    # Negation markers
    "không": (int(ParticleHint.NEG), "NEG"),
    "chẳng": (int(ParticleHint.NEG), "NEG"),
    "chả": (int(ParticleHint.NEG), "NEG"),
    "đừng": (int(ParticleHint.NEG), "NEG"),
    "chưa": (int(ParticleHint.NEG_PERF), "NEG_PERF"),
    # Quantifiers / plural markers
    "những": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    "các": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    "mọi": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    "mỗi": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    "vài": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    "nhiều": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    "ít": (int(ParticleHint.QUANTIFIER), "QUANTIFIER"),
    # Intensifiers
    "rất": (int(ParticleHint.INTENSIFIER), "INTENSIFIER"),
    "hơi": (int(ParticleHint.INTENSIFIER), "INTENSIFIER"),
    "quá": (int(ParticleHint.INTENSIFIER), "INTENSIFIER"),
    "lắm": (int(ParticleHint.INTENSIFIER), "INTENSIFIER"),
    "khá": (int(ParticleHint.INTENSIFIER), "INTENSIFIER"),
    # Topic markers
    "thì": (int(ParticleHint.TOPIC_MARKER), "TOPIC_MARKER"),
    "mà": (int(ParticleHint.TOPIC_MARKER), "TOPIC_MARKER"),
    # Passive markers
    "bị": (int(ParticleHint.PASSIVE), "PASSIVE"),
    "được": (int(ParticleHint.PASSIVE), "PASSIVE"),
    # Modals
    "phải": (int(ParticleHint.MODAL), "MODAL"),
    "muốn": (int(ParticleHint.MODAL), "MODAL"),
    "nên": (int(ParticleHint.MODAL), "MODAL"),
    "cần": (int(ParticleHint.MODAL), "MODAL"),
    # Demonstratives & possessive & copula
    "này": (int(ParticleHint.DEMONSTRATIVE), "DEMONSTRATIVE"),
    "kia": (int(ParticleHint.DEMONSTRATIVE), "DEMONSTRATIVE"),
    "ấy": (int(ParticleHint.DEMONSTRATIVE), "DEMONSTRATIVE"),
    "đó": (int(ParticleHint.DEMONSTRATIVE), "DEMONSTRATIVE"),
    "nọ": (int(ParticleHint.DEMONSTRATIVE), "DEMONSTRATIVE"),
    "của": (int(ParticleHint.POSSESSIVE), "POSSESSIVE"),
    "là": (int(ParticleHint.COPULA), "COPULA"),
    # Conjunctions
    "và": (int(ParticleHint.CONJUNCTION), "CONJUNCTION"),
    "nhưng": (int(ParticleHint.CONJUNCTION), "CONJUNCTION"),
    "hoặc": (int(ParticleHint.CONJUNCTION), "CONJUNCTION"),
    "vì": (int(ParticleHint.CONJUNCTION), "CONJUNCTION"),
    "nếu": (int(ParticleHint.CONJUNCTION), "CONJUNCTION"),
    # WH lexical markers (POS hint only — NOT intent classification)
    "gì": (int(ParticleHint.WH_WORD), "WH_WORD"),
    "ai": (int(ParticleHint.WH_WORD), "WH_WORD"),
    "đâu": (int(ParticleHint.WH_WORD), "WH_WORD"),
    "nào": (int(ParticleHint.WH_WORD), "WH_WORD"),
    "sao": (int(ParticleHint.WH_WORD), "WH_WORD"),
    "mấy": (int(ParticleHint.WH_WORD), "WH_WORD"),
    # Residual pragmatic particles (when not stripped as outer wrapper)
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

_FUNCTION_POS = frozenset(
    {PosTag.DET, PosTag.AUX, PosTag.PART, PosTag.CLF, PosTag.CONJ, PosTag.WH, PosTag.ADP}
)

_VI_TOKEN_RE = re.compile(r"\d+(?:[.,]\d+)?|[^\W\d_]+|[.?!,;:()\[\]{}\"'…—–\-]", flags=re.UNICODE)


def normalize_vi(text: str) -> str:
    """Normalize Vietnamese text to Unicode NFC, standardize smart quotes & whitespace."""
    return _collapse_whitespace(_normalize_smart_quotes(normalize_nfc(text)))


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
        self.model_config = model_config or _get_default_model_config()

    def normalize(self, text: str) -> str:
        """Normalize text to Unicode NFC with clean quotes & whitespace."""
        return normalize_vi(text)

    def extract_wrappers(self, text: str) -> tuple[str, tuple[ExtractedWrapper, ...]]:
        """Extract configured Vietnamese ``Pragmatic Wrapper``s (prefix/suffix/circumfix)."""
        return extract_pragmatic_wrappers(
            text,
            self.store,
            Lang.VI,
            comma_preferred_prefixes=frozenset({"này"}),
            blocked_prefix_bigrams=_VI_PREFIX_COMPOUND_BLOCK,
            blocked_suffix_preceders=_VI_SUFFIX_PRECEDER_BLOCK,
            check_lexicon_prefix_compound=True,
        )

    def _lookup_vi_exact(self, surface: str) -> list[Mapping[str, Any]]:
        rows = self.store.lookup_lexicon_vi(surface, allow_no_accent=False)
        return [r for r in rows if str(r.get("status", "SEED")).upper() != "REJECTED"]

    def _lookup_vi_no_accent(self, surface_no_accent: str) -> list[Mapping[str, Any]]:
        rows = self.store.lookup_lexicon_vi(surface_no_accent, no_accent_only=True)
        return [r for r in rows if str(r.get("status", "SEED")).upper() != "REJECTED"]

    def _row_to_candidate(
        self,
        row: Mapping[str, Any],
        span_start: int,
        span_end: int,
        *,
        match_kind: str,
    ) -> LexiconCandidate:
        pos = _parse_pos_tag(row.get("pos"))
        concept_id = str(row["concept_id"])
        surface = normalize_nfc(str(row["surface"]))
        feats = _parse_json_field(row, "features", "features_json", {})
        func_tag: str | None = None
        if isinstance(feats, Mapping) and feats.get("function_tag"):
            func_tag = str(feats["function_tag"])
        elif pos == PosTag.CLF:
            func_tag = "CLASSIFIER"
        elif surface.lower() in _VI_LEXICAL_PARTICLES:
            func_tag = _VI_LEXICAL_PARTICLES[surface.lower()][1]

        is_func = concept_id.startswith("FUNC:") or pos in _FUNCTION_POS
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
        cap = _clamp_max_candidates(max_candidates)
        eff_oov_bytes = _resolve_oov_bytes(self.model_config, max_oov_bytes)

        normalized_text = self.normalize(text)
        core_text, wrappers = self.extract_wrappers(normalized_text)
        raw_tokens = tokenize_vi(core_text)
        if max_surface_len is not None:
            raw_tokens = raw_tokens[:max_surface_len]

        n_tok = len(raw_tokens)
        norm_tokens = [normalize_nfc(tok).lower() for tok in raw_tokens]
        no_accent_tokens = [strip_vi_accents(tok) for tok in norm_tokens]
        is_punct = [_is_punct_token(tok) for tok in raw_tokens]
        alpha_indices = [
            k
            for k in range(n_tok)
            if not is_punct[k] and any(ch.isalpha() for ch in norm_tokens[k])
        ]
        # True only for multi-token inputs with ZERO Vietnamese diacritics (e.g. "con cho")
        clause_fully_unaccented = len(alpha_indices) >= 2 and all(
            norm_tokens[k] == no_accent_tokens[k] for k in alpha_indices
        )

        spans: list[LatticeSpan] = []
        covering: list[list[tuple[int, LexiconCandidate]]] = [[] for _ in range(n_tok)]

        # Enumerate ALL contiguous non-punctuation spans of length 1..4 syllables.
        # NEVER commit to a single longest-match segmentation!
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
                        cand = self._row_to_candidate(row, i, j, match_kind="exact")
                        span_items.append((0, cand))
                    # In fully unaccented multi-token inputs (e.g. "con cho"), append
                    # lower-priority no_accent alternatives (e.g. "chó" -> CONCEPT:dog)
                    # behind exact unaccented matches ("cho" -> give), without ever
                    # polluting normal accented Vietnamese ("Tôi cho bạn sách.").
                    if clause_fully_unaccented and span_len == 1 and span_surface == span_no_acc:
                        for row in self._lookup_vi_no_accent(span_no_acc):
                            row_surf = normalize_nfc(str(row["surface"])).lower()
                            if row_surf == span_surface:
                                continue
                            cand = self._row_to_candidate(row, i, j, match_kind="no_accent")
                            span_items.append((1, cand))
                else:
                    # Lightweight unaccented fallback:
                    # - Single syllable: STRICTLY unaccented input only (norm == no_accent)
                    #   so accented OOV words ("chợ", "bán", "cà", "méo", "má", "đà") stay OOV!
                    # - Multi-syllable span: requires >= 1 unaccented syllable AND exact
                    #   agreement on every accented syllable in the span.
                    if span_len == 1:
                        allow_fb = norm_tokens[i] == no_accent_tokens[i]
                    else:
                        allow_fb = (span_surface == span_no_acc) or any(
                            norm_tokens[k] == no_accent_tokens[k] for k in range(i, j)
                        )
                    if allow_fb:
                        fb_rows = self._lookup_vi_no_accent(span_no_acc)
                        for row in fb_rows:
                            row_surf = normalize_nfc(str(row["surface"])).lower()
                            if span_len > 1 and span_surface != span_no_acc:
                                row_syls = row_surf.split()
                                if len(row_syls) != span_len:
                                    continue
                                mismatch = False
                                for off in range(span_len):
                                    t_orig = norm_tokens[i + off]
                                    t_plain = no_accent_tokens[i + off]
                                    if t_orig != t_plain and row_syls[off] != t_orig:
                                        mismatch = True
                                        break
                                if mismatch:
                                    continue
                            cand = self._row_to_candidate(row, i, j, match_kind="no_accent")
                            span_items.append((1, cand))

                if span_items:
                    # Deduplicate inside span by (concept_id, pos)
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
                pos_hint = PosTag.NUM if re.fullmatch(r"\d+(?:[.,]\d+)?", norm_tok) else PosTag.OOV
                if pos_hint == PosTag.NUM:
                    tok_oov = False

            # Resolve lexical particle / function hint ID (0 = NONE).
            # NEVER copy particle_id from match_kind == "no_accent" candidates!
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
                    # Also pick up exact multi-syllable function compounds like "có thể" (MODAL_CAN)
                    for cand in exact_selected:
                        if (
                            cand.function_tag
                            and cand.function_tag.upper() in FUNCTION_TAG_TO_PARTICLE_ID
                        ):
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
        hit = _lookup_surface_generic(self.store, concept_id, Lang.VI, preferred_pos)
        if hit:
            return normalize_nfc(hit)
        if preferred_pos == "ADP" and concept_id in _VI_PREP_FALLBACK:
            return _VI_PREP_FALLBACK[concept_id]
        return _fallback_concept_surface(concept_id)

    def lookup_classifier(self, concept_id: str | None) -> str | None:
        if not concept_id or concept_id in _VI_PRONOUNS:
            return None
        concept_row = self.store.get_concept(concept_id)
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
        """Render a ``FrameEntity`` into Vietnamese NP order:

        ``[quantifier/plural/num] + [classifier] + noun + [adjectives] + [của possessor] + [demonstrative]``
        """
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

        # Proper name in literal_value (e.g. "Nam", "Lan") — no classifier
        if entity.literal_value is not None and entity.literal_value[:1].isupper():
            head = normalize_nfc(entity.literal_value)
            is_proper = True
        else:
            head = self.lookup_surface(cid, "NOUN")
            is_proper = False

        if cid in _VI_PRONOUNS and not entity.properties and not entity.quantity and entity.possessor is None:
            return head

        np_parts: list[str] = []
        has_quant = entity.quantity is not None
        is_plural = bool(mods & int(ModifierFlag.PLURAL))

        # 1. Quantifier / plural marker / numeral
        if has_quant:
            np_parts.append(normalize_nfc(str(entity.quantity)))
        elif is_plural and not is_proper:
            np_parts.append("các" if (mods & int(ModifierFlag.DEF)) else "những")
        elif (mods & int(ModifierFlag.INDEF)) and not is_proper and not _is_plural_quantity(entity.quantity):
            np_parts.append("một")

        # 2. Classifier (avoid doubling if head noun already starts with the classifier)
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

        # 3. Head noun
        if head:
            np_parts.append(head)

        # 4. Post-nominal adjectives / properties
        for prop in entity.properties:
            psurf = self.lookup_surface(prop, "ADJ")
            if psurf:
                np_parts.append(psurf)

        # 5. Possessor ("của ...")
        if entity.possessor is not None:
            poss_str = self.render_np(entity.possessor, classifier_mode="auto")
            if poss_str:
                np_parts.append(f"của {poss_str}")

        # 6. Nested entity relations
        for rel_edge, child in entity.relations:
            prep = _VI_EDGE_PREP.get(rel_edge)
            child_str = self.render_np(child, classifier_mode="auto")
            if child_str:
                if prep:
                    np_parts.append(f"{prep} {child_str}")
                else:
                    np_parts.append(child_str)

        # 7. Final demonstrative ("này" / "kia")
        if mods & int(ModifierFlag.PROXIMAL):
            np_parts.append("này")
        elif mods & int(ModifierFlag.DISTAL):
            np_parts.append("kia")

        return " ".join(np_parts)

    def _modal_marker(
        self,
        mods: int,
        predicate: str | None,
        *,
        after_neg: bool = False,
        after_co: bool = False,
    ) -> str | None:
        if mods & int(ModifierFlag.CAN):
            return "thể" if (after_neg or after_co) else "có thể"
        if mods & int(ModifierFlag.MUST):
            return "phải"
        if mods & int(ModifierFlag.SHOULD):
            return "nên"
        if (mods & int(ModifierFlag.WANT)) and predicate != "CONCEPT:want":
            return "muốn"
        return None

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
            mod_w = self._modal_marker(mods, predicate)
            if mod_w:
                markers.append(mod_w)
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
        sub_realizer: SurfaceRealizer,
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

        out: list[str] = []
        tense_emitted = False
        neg_emitted = False
        pending_modal_after_neg = False
        pending_prog_after_neg = False
        rendered_connectors: set[EdgeType] = set()

        def _flush_pending_after_neg(*, after_neg: bool) -> None:
            nonlocal pending_modal_after_neg, pending_prog_after_neg
            if pending_modal_after_neg:
                after_co = bool(out and out[-1] == "có")
                mw = self._modal_marker(
                    mods, frame.predicate, after_neg=after_neg, after_co=after_co
                )
                if mw:
                    out.append(mw)
                pending_modal_after_neg = False
            if pending_prog_after_neg:
                out.append("đang")
                pending_prog_after_neg = False

        for idx, elem in enumerate(pattern):
            kind = str(elem.get("kind", "")).lower()
            optional = bool(elem.get("optional", False))

            if kind == "literal":
                if not _check_literal_requirements(elem, frame, lang=Lang.VI):
                    continue
                text = normalize_nfc(str(elem.get("text", ""))).strip()
                if not text:
                    continue
                low_t = text.lower()
                # Avoid "đã có", "đang có", "sẽ có", "có thể có" when ASK_YN puts tense before "có"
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
                # Avoid "có phải không ... không?" / double "không ... không" at end of ASK_YN
                if (
                    frame.intent == Intent.ASK_YN
                    and low_t == "không"
                    and idx == len(pattern) - 1
                    and (mods & int(ModifierFlag.NEG))
                    and "không" in out
                ):
                    out.append("phải không")
                    continue
                # VI IS_A copula: "không là" -> "không phải là"; ASK_YN "có là" -> "có phải là"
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
                # Inject missing NEG before "là" on teach/correct constructions lacking a neg slot
                if (
                    low_t == "là"
                    and has_neg
                    and not has_neg_slot
                    and not neg_emitted
                ):
                    nw = self._compose_vi_neg_word(mods, frame.intent)
                    if nw == "chưa" and out and out[-1] == "đã":
                        out.pop()
                    out.append(nw)
                    out.append("phải là")
                    neg_emitted = True
                    continue
                # Avoid "có không" in ASK_YN by leaving "không" before predicate cleanly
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
                    if optional:
                        continue
                    continue
                # Inject missing tense/neg before predicative ADJ/IS_A when pattern lacks them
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
                    if _is_query_entity(ent) and any(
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
                    # Defer modal past following NEG so modal+NEG renders "không thể" / "không muốn"
                    defer_modal = neg_follows and not has_separate_modal and bool(
                        self._modal_marker(mods, frame.predicate)
                    )
                    # For FUT + NEG + PROG, emit "sẽ" before "không" and "đang" after "không"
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
                        # Avoid "có có thể" right after ASK_YN literal "có"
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
                    mw = self._modal_marker(
                        mods, frame.predicate, after_neg=after_neg, after_co=after_co
                    )
                    if mw:
                        out.append(mw)
                    elif not optional:
                        out.append("thể" if (after_neg or after_co) else "có thể")
                elif aux_type == "be":
                    if out and out[-1] in {"không", "chưa"}:
                        out.append("phải là")
                    else:
                        out.append("là")

            elif kind == "neg":
                if (not has_neg and optional) or neg_emitted:
                    _flush_pending_after_neg(after_neg=False)
                    continue
                style = str(elem.get("style", "vi_khong")).lower()
                nw = self._compose_vi_neg_word(mods, frame.intent, style)
                if nw == "chưa" and out and out[-1] == "đã":
                    out.pop()
                # Avoid awkward "có không" in ASK_YN by replacing leading "có" when negating directly
                if frame.intent == Intent.ASK_YN and nw == "không" and out and out[-1] == "có":
                    out.pop()
                out.append(nw)
                neg_emitted = True
                _flush_pending_after_neg(after_neg=True)

            elif kind == "pred":
                _flush_pending_after_neg(after_neg=bool(out and out[-1] in {"không", "chưa"}))
                if not frame.predicate:
                    continue
                # If construction omitted aux/neg slots, inject frame modifiers cleanly BEFORE "ở"
                injected: list[str] = []
                if not has_aux and not tense_emitted:
                    defer_modal = has_neg and not has_neg_slot and not neg_emitted and bool(
                        self._modal_marker(mods, frame.predicate)
                    )
                    defer_prog = has_neg and not has_neg_slot and not neg_emitted and bool(
                        (mods & int(ModifierFlag.FUT)) and (mods & int(ModifierFlag.PROG))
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
                            mw = self._modal_marker(mods, frame.predicate, after_neg=True)
                            if mw:
                                injected.append(mw)
                        if defer_prog:
                            injected.append("đang")
                elif has_neg and not has_neg_slot and not neg_emitted:
                    nw = self._compose_vi_neg_word(mods, frame.intent)
                    if nw == "chưa" and out and out[-1] == "đã":
                        out.pop()
                    injected.append(nw)
                    neg_emitted = True

                if injected:
                    # Never inject tense/neg AFTER literal "ở" (avoids "có ở đã trong")
                    insert_at = len(out)
                    if insert_at > 0 and out[insert_at - 1].lower() == "ở":
                        insert_at -= 1
                    # Avoid "có có thể" or "có không" in ASK_YN
                    if insert_at > 0 and out[insert_at - 1] == "có":
                        if injected[0] == "có thể":
                            injected[0] = "thể"
                        elif frame.intent == Intent.ASK_YN and injected[0] == "không":
                            out.pop(insert_at - 1)
                            insert_at -= 1
                    out[insert_at:insert_at] = injected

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
                        frame.predicate in {"CONCEPT:be", "CONCEPT:exist"}
                        or (has_loc_slot and not has_overt_loc)
                        or (
                            not has_overt_loc
                            and not self.store.lookup_surface_for_concept(
                                frame.predicate, lang="VI", pos="ADP"
                            )
                        )
                    ):
                        continue
                pref = "ADP" if pred_pos == "PREP" else pred_pos
                surf = self.lookup_surface(frame.predicate, pref)
                if surf:
                    # Avoid duplicating preceding literal "ở" if lookup returned "ở trong"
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
                    if optional:
                        continue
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

        # Append any remaining sub-clauses not explicitly matched by pattern so none are dropped
        for sc in frame.sub_clauses:
            if sc.connector in rendered_connectors:
                continue
            sub_txt = sub_realizer._realize_clause(sc.frame, Lang.VI)
            if sub_txt:
                conn_w = _VI_CONNECTOR_TEXT.get(sc.connector, "và")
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
        """Realize a ``SemanticFrame`` into Unicode NFC Vietnamese surface text."""
        helper = sub_realizer or SurfaceRealizer(self.store)
        cx = dict(construction) if construction is not None else helper.select_construction(frame, Lang.VI)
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
            self.store, frame, Lang.VI, wrapper_ids, attach_wrappers
        )
        if wrappers:
            raw_core = finalize_sentence_text(tokens, punctuation=punct, capitalize=False)
            return attach_pragmatic_wrappers_text(raw_core, wrappers, Lang.VI, lower_core=False)
        return finalize_sentence_text(tokens, punctuation=punct, capitalize=capitalize)

    def _fallback_tokens(self, frame: SemanticFrame, helper: SurfaceRealizer) -> list[str]:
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
        topic = frame.get_arg(EdgeType.TOPIC)
        if topic is not None:
            t_str = self.render_np(topic)
            if t_str:
                parts.extend([t_str, "thì"])
        for role in (EdgeType.AGENT, EdgeType.THEME, EdgeType.EXPERIENCER):
            ent = frame.get_arg(role)
            if ent is not None:
                s = self.render_np(ent)
                if s:
                    parts.append(s)
                break
        if has_neg:
            defer_prog = bool((mods & int(ModifierFlag.FUT)) and (mods & int(ModifierFlag.PROG)))
            parts.extend(
                self._tense_markers(
                    mods, include_modal=False, predicate=frame.predicate, include_prog=not defer_prog
                )
            )
            nw = self._compose_vi_neg_word(mods, frame.intent)
            if nw == "chưa" and parts and parts[-1] == "đã":
                parts.pop()
            parts.append(nw)
            mw = self._modal_marker(mods, frame.predicate, after_neg=True)
            if mw:
                parts.append(mw)
            if defer_prog:
                parts.append("đang")
        else:
            parts.extend(self._tense_markers(mods, include_modal=True, predicate=frame.predicate))
        if frame.predicate:
            parts.append(self.lookup_surface(frame.predicate, "VERB"))
        for arg in frame.arguments:
            if arg.role in {EdgeType.TOPIC, EdgeType.AGENT, EdgeType.THEME, EdgeType.EXPERIENCER}:
                continue
            s = self.render_np(arg.entity)
            if s:
                parts.append(s)
        for sc in frame.sub_clauses:
            conn_w = _VI_CONNECTOR_TEXT.get(sc.connector, "và")
            sub_txt = helper._realize_clause(sc.frame, Lang.VI)
            if sub_txt:
                parts.append(conn_w)
                parts.append(sub_txt)
        return parts


__all__ = [
    "SurfaceRealizer",
    "VietnameseRealizer",
    "VietnameseSurfaceFrontend",
    "normalize_vi",
    "tokenize_vi",
]
