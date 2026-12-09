"""Typed curriculum dataclasses, fast canonical keys, triple extractors, and ``_OverlayStore``.

All mutable mapping fields on frozen dataclasses (``CurriculumExample.world_snapshot``,
``CurriculumExample.metadata``, ``SplitAuditReport.*`` dicts) are defensively frozen into
``MappingProxyType`` via :func:`src.utils.freeze_value` and converted back to plain ``dict``s
via :func:`src.utils.unfreeze_value` inside ``to_dict()`` (avoiding ``copy.deepcopy`` on
``MappingProxyType``, which raises ``TypeError`` in Python 3.13).
"""

from __future__ import annotations

import hashlib
import itertools
import math
import random
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field, replace
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from src.config import ModelConfig, auto_select_hardware_profile
from src.env.curriculum.catalogs import (
    _SPATIAL_PREDS,
    _UNRENDERED_PLACEHOLDER_RE,
    _WORD_SPAN_RE,
    VALID_LEVELS,
    VARIATION_TYPES,
)
from src.env.interface import Observation
from src.env.mini_world import HopChain
from src.representation.en_surface import tokenize_en
from src.representation.frames import FrameEntity, SemanticFrame, SubClause
from src.representation.graph import (
    BinGraph,
    Domain,
    EdgeType,
    Lang,
    NodeKind,
    graphs_isomorphic,
    is_arbitrary_var_name,
)
from src.representation.vi_surface import tokenize_vi
from src.utils import freeze_value, normalize_nfc, strip_vi_accents, unfreeze_value

if TYPE_CHECKING:
    from src.memory.store import MemoryStore


_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})
_OVERLAY_COUNTER = itertools.count(1)

_SPATIAL_EDGE_SET = frozenset(
    {
        EdgeType.AT_IN,
        EdgeType.AT_ON,
        EdgeType.AT_UNDER,
        EdgeType.AT_NEAR,
        EdgeType.AT_BESIDE,
    }
)


# ---------------------------------------------------------------------------
# Pure deterministic helpers
# ---------------------------------------------------------------------------


def _resolve_max_surface_len(cfg: ModelConfig, profile_name: str | None = None) -> int:
    name = profile_name or cfg.active.hardware_profile
    if name == "auto":
        name = auto_select_hardware_profile(cfg.hardware_profiles, cuda_available=False)
    if name not in cfg.hardware_profiles:
        raise ValueError(f"Unknown hardware profile: {name!r}")
    return int(cfg.hardware_profiles[name].max_surface_len)


def _derive_seed(base_seed: int, *tags: Any) -> int:
    """Derive an independent deterministic 64-bit integer seed without touching global RNG."""
    h = hashlib.sha256()
    h.update(str(int(base_seed)).encode("utf-8"))
    for tag in tags:
        h.update(b"|")
        h.update(str(tag).encode("utf-8"))
    return int.from_bytes(h.digest()[:8], byteorder="little", signed=False)


def _direction_str(input_lang: Lang, target_lang: Lang) -> str:
    return f"{input_lang.name}->{target_lang.name}"


def _is_nonce_concept(concept_id: str) -> bool:
    return concept_id.startswith("CONCEPT:nonce_")


def has_unrendered_placeholder(text: str) -> bool:
    """Return True if *text* leaks raw template braces or internal ``CONCEPT:``/``FUNC:`` IDs."""
    if not text:
        return True
    if "{" in text or "}" in text:
        return True
    return bool(_UNRENDERED_PLACEHOLDER_RE.search(text))


def _assert_clean_surface(
    text: str,
    *,
    max_surface_len: int,
    lang: Lang,
    label: str = "",
) -> str:
    nfc = normalize_nfc(text).strip()
    if not nfc:
        raise ValueError(f"Empty realized surface text ({label}, lang={lang.name})")
    if has_unrendered_placeholder(nfc):
        raise ValueError(f"Unrendered placeholder leaked in surface text ({label}): {nfc!r}")
    toks = tokenize_en(nfc) if lang == Lang.EN else tokenize_vi(nfc)
    if len(toks) > max_surface_len:
        raise ValueError(
            f"Realized surface length {len(toks)} exceeds max_surface_len={max_surface_len} "
            f"({label}): {nfc!r}"
        )
    return nfc


def apply_partial_unaccented_vi(
    text: str,
    rng: random.Random,
    *,
    drop_ratio: float = 0.45,
) -> tuple[str, tuple[int, ...]]:
    """Drop Vietnamese diacritics on a random non-empty subset of accented tokens.

    When at least 2 accented alphabetic tokens exist, strictly preserves at least 1 accented
    token so the output is genuinely *partial* unaccented Vietnamese (NFC-normalized).
    Returns ``(modified_text, dropped_word_indices)``.
    """
    nfc = normalize_nfc(text)
    matches = list(_WORD_SPAN_RE.finditer(nfc))
    accented_positions: list[int] = [
        idx for idx, m in enumerate(matches) if strip_vi_accents(m.group(0)) != m.group(0)
    ]
    if not accented_positions:
        return nfc, ()

    n_acc = len(accented_positions)
    if n_acc == 1:
        k = 1
    else:
        raw_k = round(n_acc * max(0.1, min(0.9, drop_ratio)))
        k = max(1, min(n_acc - 1, raw_k))

    chosen = sorted(rng.sample(accented_positions, k=k))
    chosen_set = set(chosen)

    pieces: list[str] = []
    cursor = 0
    for idx, m in enumerate(matches):
        pieces.append(nfc[cursor : m.start()])
        tok = m.group(0)
        pieces.append(strip_vi_accents(tok) if idx in chosen_set else tok)
        cursor = m.end()
    pieces.append(nfc[cursor:])
    out = normalize_nfc("".join(pieces))
    return out, tuple(chosen)


def _compute_bounded_quota(
    total: int,
    target_rate: float,
    bounds: tuple[float, float] | None = None,
    *,
    even_only: bool = False,
) -> int:
    """Compute integer quota closest to ``total * target_rate`` inside *bounds* when feasible."""
    if total <= 0 or target_rate <= 0.0:
        return 0
    if target_rate >= 1.0:
        return total if (not even_only or total % 2 == 0) else max(0, total - 1)

    ideal = total * target_rate
    lo, hi = 0, total
    if bounds is not None:
        b_lo, b_hi = bounds
        if b_lo <= target_rate <= b_hi:
            c_lo = math.ceil(total * b_lo - 1e-12)
            c_hi = math.floor(total * b_hi + 1e-12)
            if c_lo <= c_hi:
                lo, hi = max(0, c_lo), min(total, c_hi)

    candidates = [k for k in range(lo, hi + 1) if (not even_only or k % 2 == 0)]
    if not candidates:
        candidates = [k for k in range(0, total + 1) if (not even_only or k % 2 == 0)]
    if not candidates:
        return 0
    return min(candidates, key=lambda k: (abs(k - ideal), k))


# ---------------------------------------------------------------------------
# Fast direct tuple canonical keys (no BinGraph / JSON round-trips)
# ---------------------------------------------------------------------------


def _canonical_entity_tuple(
    entity: FrameEntity,
    *,
    strip_meta: bool,
) -> tuple[Any, ...]:
    cid = entity.concept_id
    if (
        strip_meta
        and entity.literal_value is not None
        and entity.kind == NodeKind.ENTITY
        and (cid is None or not _is_nonce_concept(cid))
    ):
        cid = None

    props: list[str] = list(entity.properties)
    qtys: list[str] = [entity.quantity] if entity.quantity is not None else []
    poss_list: list[tuple[Any, ...]] = (
        [_canonical_entity_tuple(entity.possessor, strip_meta=strip_meta)]
        if entity.possessor is not None
        else []
    )
    rel_list: list[tuple[int, tuple[Any, ...]]] = []
    for rel, child in entity.relations:
        # Mirror canonical leaf PROPERTY/QUANTITY folding without constructing BinGraph
        if (
            rel == EdgeType.HAS_PROP
            and child.kind == NodeKind.PROPERTY
            and child.concept_id is not None
            and int(child.modifiers) == 0
            and child.literal_value is None
            and not child.metadata
            and not child.is_query
            and not child.properties
            and child.quantity is None
            and child.possessor is None
            and not child.relations
        ):
            props.append(child.concept_id)
        elif (
            rel == EdgeType.QUANTITY
            and child.kind == NodeKind.QUANTITY
            and child.concept_id is None
            and child.literal_value is not None
            and child.literal_value.strip() != ""
            and int(child.modifiers) == 0
            and not child.metadata
            and not child.is_query
            and not child.properties
            and child.quantity is None
            and child.possessor is None
            and not child.relations
        ):
            qtys.append(child.literal_value)
        elif rel == EdgeType.POSSESSOR:
            poss_list.append(_canonical_entity_tuple(child, strip_meta=strip_meta))
        else:
            rel_list.append((int(rel), _canonical_entity_tuple(child, strip_meta=strip_meta)))

    props.sort()
    qtys.sort()
    main_qty = qtys[0] if qtys else None
    for extra_q in qtys[1:]:
        rel_list.append(
            (
                int(EdgeType.QUANTITY),
                (int(NodeKind.QUANTITY), False, "", 0, True, extra_q, False, (), (), False, "", (), ()),
            )
        )
    poss_list.sort()
    main_poss: tuple[Any, ...] = (1, poss_list[0]) if poss_list else ()
    for extra_p in poss_list[1:]:
        rel_list.append((int(EdgeType.POSSESSOR), extra_p))
    rel_list.sort()

    return (
        int(entity.kind),
        cid is not None,
        "" if cid is None else cid,
        int(entity.modifiers),
        entity.literal_value is not None,
        "" if entity.literal_value is None else entity.literal_value,
        bool(entity.is_query or entity.kind == NodeKind.QUERY_VAR),
        () if strip_meta else tuple(sorted(entity.metadata)),
        tuple(props),
        main_qty is not None,
        "" if main_qty is None else main_qty,
        main_poss,
        tuple(rel_list),
    )


def _canonical_frame_tuple(
    frame: SemanticFrame,
    *,
    strip_meta: bool,
) -> tuple[Any, ...]:
    args = tuple(
        sorted(
            (int(a.role), _canonical_entity_tuple(a.entity, strip_meta=strip_meta))
            for a in frame.arguments
        )
    )
    subs = tuple(
        sorted(
            (int(sc.connector), _canonical_frame_tuple(sc.frame, strip_meta=strip_meta))
            for sc in frame.sub_clauses
        )
    )
    return (
        int(frame.intent),
        frame.predicate is not None,
        "" if frame.predicate is None else frame.predicate,
        int(frame.predicate_modifiers),
        bool(frame.predicate_is_query),
        frame.predicate_literal_value is not None,
        "" if frame.predicate_literal_value is None else frame.predicate_literal_value,
        () if strip_meta else tuple(sorted(frame.predicate_metadata)),
        args,
        subs,
    )


def _hash_canonical_tuple(tup: tuple[Any, ...]) -> str:
    return hashlib.blake2b(repr(tup).encode("utf-8"), digest_size=16).hexdigest()


def _canonical_frame_key(frame: SemanticFrame) -> str:
    """Produce a fast deterministic 128-bit digest of canonical language-neutral meaning."""
    return _hash_canonical_tuple(_canonical_frame_tuple(frame, strip_meta=False))


def _canonical_qa_key(input_frame: SemanticFrame, target_frame: SemanticFrame) -> str:
    """Return a seed-free, instance-metadata-free canonical QA signature key."""
    in_h = _hash_canonical_tuple(_canonical_frame_tuple(input_frame, strip_meta=True))
    out_h = _hash_canonical_tuple(_canonical_frame_tuple(target_frame, strip_meta=True))
    return f"QA|{in_h}|{out_h}"


def _canonical_proposition_key(target_frame: SemanticFrame) -> str:
    """Return a seed-free, intent-independent canonical key for a target proposition frame."""
    out_h = _hash_canonical_tuple(_canonical_frame_tuple(target_frame, strip_meta=True))
    return f"PROP|{out_h}"


def _collect_entity_concepts(entity: FrameEntity, out: set[str]) -> None:
    if entity.concept_id is not None and entity.concept_id.startswith("CONCEPT:"):
        out.add(entity.concept_id)
    for prop in entity.properties:
        if prop.startswith("CONCEPT:"):
            out.add(prop)
    if entity.possessor is not None:
        _collect_entity_concepts(entity.possessor, out)
    for _, child in entity.relations:
        _collect_entity_concepts(child, out)


def _collect_frame_concepts(frame: SemanticFrame) -> tuple[str, ...]:
    found: set[str] = set()
    if frame.predicate is not None and frame.predicate.startswith("CONCEPT:"):
        found.add(frame.predicate)
    for arg in frame.arguments:
        _collect_entity_concepts(arg.entity, found)
    for sc in frame.sub_clauses:
        found.update(_collect_frame_concepts(sc.frame))
    return tuple(sorted(found))


def _strip_lang_and_pragmatics(frame: SemanticFrame) -> SemanticFrame:
    """Return a language-neutral, pragmatics-free copy of *frame* for canonical meaning graphs."""
    if (
        frame.target_lang is None
        and frame.source_lang is None
        and frame.nuance_vec_ref is None
        and not frame.pragmatic_tags
        and not frame.sub_clauses
    ):
        return frame
    return replace(
        frame,
        target_lang=None,
        source_lang=None,
        nuance_vec_ref=None,
        pragmatic_tags=(),
        sub_clauses=tuple(
            SubClause(sc.connector, _strip_lang_and_pragmatics(sc.frame))
            for sc in frame.sub_clauses
        ),
    )


def _concrete_concept(entity: FrameEntity | None) -> str | None:
    if entity is None or entity.is_query or entity.kind == NodeKind.QUERY_VAR:
        return None
    cid = entity.concept_id
    if cid is not None and cid.startswith("CONCEPT:") and not _is_nonce_concept(cid):
        return cid
    return None


def _collect_entity_combo_triples(
    entity: FrameEntity,
    out: set[tuple[str, str, str]],
) -> None:
    cid = _concrete_concept(entity)
    if cid is not None:
        for prop in entity.properties:
            if prop.startswith("CONCEPT:") and not _is_nonce_concept(prop):
                out.add(("CONCEPT:be", cid, prop))
    if entity.possessor is not None:
        pcid = _concrete_concept(entity.possessor)
        if cid is not None and pcid is not None:
            out.add(("CONCEPT:have", pcid, cid))
        _collect_entity_combo_triples(entity.possessor, out)
    for rel, child in entity.relations:
        ccid = _concrete_concept(child)
        if cid is not None and ccid is not None:
            if rel in _SPATIAL_EDGE_SET:
                out.add((f"CONCEPT:{rel.name.lower()}", cid, ccid))
            elif rel == EdgeType.HAS_PROP:
                out.add(("CONCEPT:be", cid, ccid))
            elif rel == EdgeType.POSSESSOR:
                out.add(("CONCEPT:have", ccid, cid))
        _collect_entity_combo_triples(child, out)


def _extract_frame_combo_triples(frame: SemanticFrame) -> set[tuple[str, str, str]]:
    """Extract canonical ``(pred, subj_concept, obj_or_prop)`` triples recursively."""
    out: set[tuple[str, str, str]] = set()
    pred = frame.predicate
    for arg in frame.arguments:
        _collect_entity_combo_triples(arg.entity, out)

    if pred is not None and pred.startswith("CONCEPT:") and not _is_nonce_concept(pred):
        theme_c = _concrete_concept(frame.get_arg(EdgeType.THEME))
        loc_c = _concrete_concept(frame.get_arg(EdgeType.LOCATION))
        agent_c = _concrete_concept(frame.get_arg(EdgeType.AGENT))
        pat_c = _concrete_concept(frame.get_arg(EdgeType.PATIENT))
        poss_c = _concrete_concept(frame.get_arg(EdgeType.POSSESSOR))
        prop_c = _concrete_concept(frame.get_arg(EdgeType.HAS_PROP))
        isa_c = _concrete_concept(frame.get_arg(EdgeType.IS_A))
        goal_c = _concrete_concept(frame.get_arg(EdgeType.GOAL))
        src_c = _concrete_concept(frame.get_arg(EdgeType.SOURCE))
        rec_c = _concrete_concept(frame.get_arg(EdgeType.RECIPIENT))

        if pred in _SPATIAL_PREDS and theme_c is not None and loc_c is not None:
            out.add((pred, theme_c, loc_c))
        elif pred == "CONCEPT:exist" and theme_c is not None and loc_c is not None:
            out.add(("CONCEPT:exist", theme_c, loc_c))
            out.add(("CONCEPT:at_in", theme_c, loc_c))
        elif pred == "CONCEPT:be" and theme_c is not None:
            if prop_c is not None:
                out.add(("CONCEPT:be", theme_c, prop_c))
            if isa_c is not None:
                out.add(("CONCEPT:be", theme_c, isa_c))
        elif pred == "CONCEPT:have" and poss_c is not None and theme_c is not None:
            out.add(("CONCEPT:have", poss_c, theme_c))
        elif agent_c is not None:
            if pat_c is not None:
                out.add((pred, agent_c, pat_c))
            if theme_c is not None:
                out.add((pred, agent_c, theme_c))
            if pred in {"CONCEPT:go", "CONCEPT:move", "CONCEPT:come"}:
                if goal_c is not None:
                    out.add((pred, agent_c, goal_c))
                if src_c is not None:
                    out.add((pred, agent_c, src_c))

        # Implied post-state triples (captured even if AGENT is omitted via pro-drop)
        if pred == "CONCEPT:put" and theme_c is not None and goal_c is not None:
            out.add(("CONCEPT:at_in", theme_c, goal_c))
        elif pred == "CONCEPT:give" and rec_c is not None and theme_c is not None:
            out.add(("CONCEPT:have", rec_c, theme_c))

    for sc in frame.sub_clauses:
        out.update(_extract_frame_combo_triples(sc.frame))
    return out


def _extract_example_combo_triples(
    ex: CurriculumExample,
    *,
    frame_cache: dict[int, set[tuple[str, str, str]]] | None = None,
) -> set[tuple[str, str, str]]:
    """Extract all compositional triples exposed by *ex* (with optional frame-ID memo)."""

    def _for_frame(fr: SemanticFrame) -> set[tuple[str, str, str]]:
        if frame_cache is None:
            return _extract_frame_combo_triples(fr)
        fid = id(fr)
        hit = frame_cache.get(fid)
        if hit is None:
            hit = _extract_frame_combo_triples(fr)
            frame_cache[fid] = hit
        return hit

    out = set(_for_frame(ex.input_frame))
    out.update(_for_frame(ex.target_frame))
    for ct in ex.context_turns:
        out.update(_for_frame(ct.frame))
    if ex.combo_key is not None:
        out.add(ex.combo_key)
    return out


def _extract_split_combo_triples(split: CurriculumSplit) -> set[tuple[str, str, str]]:
    """Extract all compositional triples across ALL levels (0-3) and MLC episodes in *split*."""
    out: set[tuple[str, str, str]] = set()
    fcache: dict[int, set[tuple[str, str, str]]] = {}
    for ex in split.examples:
        out.update(_extract_example_combo_triples(ex, frame_cache=fcache))
    for ep in split.mlc_episodes:
        for st in ep.support_turns:
            fid = id(st.frame)
            hit = fcache.get(fid)
            if hit is None:
                hit = _extract_frame_combo_triples(st.frame)
                fcache[fid] = hit
            out.update(hit)
        for qex in ep.query_examples:
            for fr in (qex.input_frame, qex.target_frame):
                fid = id(fr)
                hit = fcache.get(fid)
                if hit is None:
                    hit = _extract_frame_combo_triples(fr)
                    fcache[fid] = hit
                out.update(hit)
    return out


def _freeze_mapping_or_empty(val: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if not val:
        return _EMPTY_MAPPING
    if isinstance(val, MappingProxyType):
        return val
    return freeze_value(val)


# ---------------------------------------------------------------------------
# Ephemeral read-only MemoryStore overlay (for MLC nonces & polysemy ranking)
# ---------------------------------------------------------------------------


class _OverlayStore:
    """Read-only proxy over ``MemoryStore`` for MLC nonce lexemes and polysemy ranking.

    Exposes a distinct ``knowledge_epoch`` combining its unique overlay ID with the
    base store's ``knowledge_epoch`` so ``SurfaceRealizer``'s epoch-stamped cache
    accelerates MLC episodes & polysemy realization with zero cross-episode pollution.
    """

    def __init__(
        self,
        base: MemoryStore,
        *,
        nonce_lexemes: Sequence[NonceLexeme] = (),
        preferred_surfaces: Mapping[tuple[str, str], str] | None = None,
    ) -> None:
        self._base = base
        self._overlay_id = next(_OVERLAY_COUNTER)
        self._nonce_concepts: dict[str, dict[str, Any]] = {}
        self._nonce_en: dict[str, list[dict[str, Any]]] = {}
        self._nonce_vi: dict[str, list[dict[str, Any]]] = {}
        self._preferred: dict[tuple[str, str], str] = {
            (cid, lg.upper()): normalize_nfc(surf).lower()
            for (cid, lg), surf in (preferred_surfaces or {}).items()
        }

        for nl in nonce_lexemes:
            self._nonce_concepts[nl.concept_id] = {
                "concept_id": nl.concept_id,
                "onto_type": nl.onto_type,
                "parent_id": nl.parent_id,
                "gloss_en": nl.en_surface,
                "gloss_vi": nl.vi_surface,
                "vi_classifier": nl.vi_classifier,
                "default_props": list(nl.properties),
                "status": "VERIFIED",
            }
            self._nonce_en[nl.concept_id] = [
                {
                    "surface": nl.en_surface,
                    "lemma": nl.en_surface,
                    "pos": nl.pos,
                    "concept_id": nl.concept_id,
                    "sense_rank": 1,
                    "prior_prob": 1.0,
                    "morph_features": {"number": "sg"},
                    "status": "VERIFIED",
                }
            ]
            self._nonce_vi[nl.concept_id] = [
                {
                    "surface": nl.vi_surface,
                    "surface_no_accent": strip_vi_accents(nl.vi_surface),
                    "pos": nl.pos,
                    "concept_id": nl.concept_id,
                    "classifier": nl.vi_classifier,
                    "sense_rank": 1,
                    "prior_prob": 1.0,
                    "features": {},
                    "status": "VERIFIED",
                }
            ]

    @property
    def knowledge_epoch(self) -> tuple[Any, ...]:
        return ("overlay", self._overlay_id, getattr(self._base, "knowledge_epoch", None))

    def __getattr__(self, name: str) -> Any:
        return getattr(self._base, name)

    def get_concept(
        self, concept_id: str, *, include_packs: bool = True
    ) -> dict[str, Any] | None:
        if concept_id in self._nonce_concepts:
            return dict(self._nonce_concepts[concept_id])
        return self._base.get_concept(concept_id, include_packs=include_packs)

    def lookup_surface_for_concept(
        self,
        concept_id: str,
        lang: str,
        *,
        pos: str | None = None,
        include_packs: bool = True,
    ) -> list[dict[str, Any]]:
        lg = str(lang).upper()
        if lg == "EN" and concept_id in self._nonce_en:
            rows = self._nonce_en[concept_id]
            return [dict(r) for r in rows if pos is None or str(r["pos"]).upper() == pos.upper()]
        if lg == "VI" and concept_id in self._nonce_vi:
            rows = self._nonce_vi[concept_id]
            return [dict(r) for r in rows if pos is None or str(r["pos"]).upper() == pos.upper()]

        rows = list(
            self._base.lookup_surface_for_concept(
                concept_id, lang=lg, pos=pos, include_packs=include_packs
            )
        )
        pref = self._preferred.get((concept_id, lg))
        if pref and len(rows) > 1:
            matching = [
                r for r in rows if normalize_nfc(str(r.get("surface", ""))).lower() == pref
            ]
            if matching:
                rest = [
                    r for r in rows if normalize_nfc(str(r.get("surface", ""))).lower() != pref
                ]
                return matching + rest
        return rows


# ---------------------------------------------------------------------------
# Public typed dataclasses
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class ContextTurn:
    """Single preceding dialogue, world-state, or MLC support turn attached to an example."""

    role: str
    lang: Lang
    text: str
    frame: SemanticFrame
    graph: BinGraph
    tick: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "role": self.role,
            "lang": self.lang.name,
            "text": self.text,
            "frame": self.frame.to_dict(),
            "graph": self.graph.to_dict(),
            "tick": self.tick,
        }


@dataclass(frozen=True)
class NonceLexeme:
    """Fresh deterministic OOV nonce concept introduced inside an ``MLCEpisode``."""

    concept_id: str
    parent_id: str
    onto_type: str
    en_surface: str
    vi_surface: str
    pos: str = "NOUN"
    vi_classifier: str | None = None
    properties: tuple[str, ...] = ()

    def __post_init__(self) -> None:
        if is_arbitrary_var_name(self.concept_id):
            raise ValueError(
                f"NonceLexeme.concept_id {self.concept_id!r} violates ReCOGS guard"
            )
        if not self.en_surface or not self.vi_surface:
            raise ValueError("NonceLexeme surfaces must be non-empty")

    def to_dict(self) -> dict[str, Any]:
        return {
            "concept_id": self.concept_id,
            "parent_id": self.parent_id,
            "onto_type": self.onto_type,
            "en_surface": self.en_surface,
            "vi_surface": self.vi_surface,
            "pos": self.pos,
            "vi_classifier": self.vi_classifier,
            "properties": list(self.properties),
        }


@dataclass(frozen=True)
class CurriculumExample:
    """Single realized bilingual curriculum example grounded in ``BinGraph`` & realizer."""

    example_id: str
    split: str
    level: int
    task_type: str
    input_lang: Lang
    target_lang: Lang
    direction: str
    input_text: str
    target_text: str
    input_frame: SemanticFrame
    target_frame: SemanticFrame
    input_graph: BinGraph
    target_graph: BinGraph
    surface_frame: SemanticFrame
    surface_graph: BinGraph
    construction_id: str
    target_construction_id: str | None = None
    context_turns: tuple[ContextTurn, ...] = ()
    signature: str = ""
    combo_key: tuple[str, str, str] | None = None
    atomic_concepts: tuple[str, ...] = ()
    variation_tags: tuple[str, ...] = ()
    is_natural_variant: bool = False
    is_ood: bool = False
    is_unknown: bool = False
    hop_chain: HopChain | None = None
    hop_depth: int = 0
    world_seed: int | None = None
    world_snapshot: Mapping[str, Any] | None = None
    sync_world_to_store: Callable[[MemoryStore], HopChain] | None = field(
        default=None, repr=False, compare=False
    )
    oov_tokens: tuple[str, ...] = ()
    wrapper_ids: tuple[str, ...] = ()
    metadata: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAPPING)

    def __post_init__(self) -> None:
        if self.level not in VALID_LEVELS:
            raise ValueError(f"Invalid curriculum level: {self.level!r}")
        if self.is_natural_variant != bool(self.variation_tags):
            object.__setattr__(self, "is_natural_variant", bool(self.variation_tags))
        for tag in self.variation_tags:
            if tag not in VARIATION_TYPES:
                raise ValueError(f"Unknown variation tag: {tag!r}")
        if self.world_snapshot is not None and not isinstance(
            self.world_snapshot, MappingProxyType
        ):
            object.__setattr__(self, "world_snapshot", freeze_value(self.world_snapshot))
        if not isinstance(self.metadata, MappingProxyType):
            object.__setattr__(self, "metadata", _freeze_mapping_or_empty(self.metadata))

    def to_observation(self, *, tick: int = 0, episode_id: str | None = None) -> Observation:
        """Convert this example's input side into an :class:`src.env.interface.Observation`."""
        return Observation(
            text=self.input_text,
            lang=self.input_lang,
            domain=Domain.NL,
            tick=tick,
            episode_id=episode_id or self.example_id,
            graph=self.input_graph,
            frame=self.input_frame,
            metadata={
                "example_id": self.example_id,
                "split": self.split,
                "level": self.level,
                "task_type": self.task_type,
                "direction": self.direction,
                "target_lang": self.target_lang.name,
                "is_ood": self.is_ood,
                "is_unknown": self.is_unknown,
                "variation_tags": list(self.variation_tags),
                "hop_depth": self.hop_depth,
            },
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "example_id": self.example_id,
            "split": self.split,
            "level": self.level,
            "task_type": self.task_type,
            "input_lang": self.input_lang.name,
            "target_lang": self.target_lang.name,
            "direction": self.direction,
            "input_text": self.input_text,
            "target_text": self.target_text,
            "input_frame": self.input_frame.to_dict(),
            "target_frame": self.target_frame.to_dict(),
            "input_graph": self.input_graph.to_dict(),
            "target_graph": self.target_graph.to_dict(),
            "surface_frame": self.surface_frame.to_dict(),
            "surface_graph": self.surface_graph.to_dict(),
            "construction_id": self.construction_id,
            "target_construction_id": self.target_construction_id,
            "context_turns": [ct.to_dict() for ct in self.context_turns],
            "signature": self.signature,
            "combo_key": list(self.combo_key) if self.combo_key is not None else None,
            "atomic_concepts": list(self.atomic_concepts),
            "variation_tags": list(self.variation_tags),
            "is_natural_variant": self.is_natural_variant,
            "is_ood": self.is_ood,
            "is_unknown": self.is_unknown,
            "hop_chain": self.hop_chain.to_dict() if self.hop_chain is not None else None,
            "hop_depth": self.hop_depth,
            "world_seed": self.world_seed,
            "world_snapshot": (
                unfreeze_value(self.world_snapshot) if self.world_snapshot is not None else None
            ),
            "oov_tokens": list(self.oov_tokens),
            "wrapper_ids": list(self.wrapper_ids),
            "metadata": unfreeze_value(self.metadata),
        }


@dataclass(frozen=True)
class BilingualPair:
    """Symmetric EN <-> VI pair sharing isomorphic canonical ``BinGraph`` representations."""

    pair_id: str
    split: str
    level: int
    task_type: str
    en: CurriculumExample
    vi: CurriculumExample
    signature: str
    combo_key: tuple[str, str, str] | None = None
    is_ood: bool = False
    is_unknown: bool = False

    def is_isomorphic(self) -> bool:
        """Return True iff EN and VI share exact isomorphic canonical input and target graphs."""
        in_ok = (self.en.input_graph is self.vi.input_graph) or graphs_isomorphic(
            self.en.input_graph, self.vi.input_graph
        )
        if not in_ok:
            return False
        return (self.en.target_graph is self.vi.target_graph) or graphs_isomorphic(
            self.en.target_graph, self.vi.target_graph
        )

    def to_dict(self) -> dict[str, Any]:
        return {
            "pair_id": self.pair_id,
            "split": self.split,
            "level": self.level,
            "task_type": self.task_type,
            "en": self.en.to_dict(),
            "vi": self.vi.to_dict(),
            "signature": self.signature,
            "combo_key": list(self.combo_key) if self.combo_key is not None else None,
            "is_ood": self.is_ood,
            "is_unknown": self.is_unknown,
        }


@dataclass(frozen=True)
class MLCEpisode:
    """Dynamic Meta-Learning for Compositionality episode (Lake & Baroni, *Nature* 2023)."""

    episode_id: str
    split: str
    seed: int
    nonce_lexemes: tuple[NonceLexeme, ...]
    support_turns: tuple[ContextTurn, ...]
    support_pairs: tuple[BilingualPair, ...]
    query_examples: tuple[CurriculumExample, ...]
    query_pairs: tuple[BilingualPair, ...]
    signature: str

    def register_in_store(
        self,
        store: MemoryStore,
        *,
        status: str = "VERIFIED",
        created_tick: int = 0,
    ) -> None:
        """Explicitly insert this episode's nonce concepts/lexemes into a caller-owned store."""
        for nl in self.nonce_lexemes:
            store.upsert_concept(
                nl.concept_id,
                nl.onto_type,
                parent_id=nl.parent_id,
                gloss_en=nl.en_surface,
                gloss_vi=nl.vi_surface,
                vi_classifier=nl.vi_classifier,
                default_props=nl.properties,
                status=status,
                created_tick=created_tick,
            )
            store.upsert_lexicon_en(
                nl.en_surface,
                nl.en_surface,
                nl.pos,
                nl.concept_id,
                sense_rank=1,
                prior_prob=1.0,
                morph_features={"number": "sg", "nonce": True},
                status=status,
            )
            store.upsert_lexicon_vi(
                nl.vi_surface,
                nl.pos,
                nl.concept_id,
                classifier=nl.vi_classifier,
                sense_rank=1,
                prior_prob=1.0,
                features={"nonce": True},
                status=status,
            )
            store.add_semantic_fact(
                nl.concept_id,
                "IS_A",
                nl.parent_id,
                fact_kind="DEFINITIONAL",
                valid_from_tick=created_tick,
                source="mlc_episode",
                status=status,
                exclusive=True,
            )
            for prop in nl.properties:
                store.add_semantic_fact(
                    nl.concept_id,
                    "HAS_PROP",
                    prop,
                    fact_kind="DEFINITIONAL",
                    valid_from_tick=created_tick,
                    source="mlc_episode",
                    status=status,
                    exclusive=False,
                )

    def to_dict(self) -> dict[str, Any]:
        return {
            "episode_id": self.episode_id,
            "split": self.split,
            "seed": self.seed,
            "nonce_lexemes": [nl.to_dict() for nl in self.nonce_lexemes],
            "support_turns": [ct.to_dict() for ct in self.support_turns],
            "support_pairs": [p.to_dict() for p in self.support_pairs],
            "query_examples": [ex.to_dict() for ex in self.query_examples],
            "query_pairs": [p.to_dict() for p in self.query_pairs],
            "signature": self.signature,
        }


@dataclass(frozen=True)
class CurriculumSplit:
    """Named dataset split (``train``, ``eval_id``, ``eval_ood``, or ``calibration``)."""

    name: str
    examples: tuple[CurriculumExample, ...]
    pairs: tuple[BilingualPair, ...]
    mlc_episodes: tuple[MLCEpisode, ...] = ()
    conformal_alpha: float | None = None

    @property
    def size(self) -> int:
        return len(self.examples)

    @property
    def natural_variation_rate(self) -> float:
        if not self.examples:
            return 0.0
        return sum(1 for ex in self.examples if ex.is_natural_variant) / len(self.examples)

    @property
    def level_1_to_3_variation_rate(self) -> float:
        sub = [ex for ex in self.examples if ex.level in (1, 2, 3)]
        if not sub:
            return 0.0
        return sum(1 for ex in sub if ex.is_natural_variant) / len(sub)

    @property
    def variation_counts(self) -> dict[str, int]:
        counts = {vt: 0 for vt in VARIATION_TYPES}
        for ex in self.examples:
            for tag in ex.variation_tags:
                counts[tag] = counts.get(tag, 0) + 1
        return counts

    @property
    def unknown_rate(self) -> float:
        if not self.examples:
            return 0.0
        return sum(1 for ex in self.examples if ex.is_unknown) / len(self.examples)

    @property
    def signatures(self) -> frozenset[str]:
        sigs = {ex.signature for ex in self.examples if ex.signature}
        for ep in self.mlc_episodes:
            if ep.signature:
                sigs.add(ep.signature)
            for qex in ep.query_examples:
                if qex.signature:
                    sigs.add(qex.signature)
            for sp in ep.support_pairs:
                if sp.en.signature:
                    sigs.add(sp.en.signature)
                if sp.vi.signature:
                    sigs.add(sp.vi.signature)
        return frozenset(sigs)

    @property
    def combo_keys(self) -> frozenset[tuple[str, str, str]]:
        return frozenset(ex.combo_key for ex in self.examples if ex.combo_key is not None)

    @property
    def atomic_concepts(self) -> frozenset[str]:
        out: set[str] = set()
        for ex in self.examples:
            for cid in ex.atomic_concepts:
                if not _is_nonce_concept(cid):
                    out.add(cid)
        return frozenset(out)

    def by_level(self, level: int) -> tuple[CurriculumExample, ...]:
        return tuple(ex for ex in self.examples if ex.level == level)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "size": self.size,
            "conformal_alpha": self.conformal_alpha,
            "natural_variation_rate": self.natural_variation_rate,
            "unknown_rate": self.unknown_rate,
            "variation_counts": self.variation_counts,
            "examples": [ex.to_dict() for ex in self.examples],
            "pairs": [p.to_dict() for p in self.pairs],
            "mlc_episodes": [ep.to_dict() for ep in self.mlc_episodes],
        }


@dataclass(frozen=True)
class SplitAuditReport:
    """Comprehensive leakage, coverage, symmetry, variation, and calibration audit report."""

    passed: bool
    train_eval_id_overlap: int
    train_eval_ood_overlap: int
    train_calibration_overlap: int
    eval_id_eval_ood_overlap: int
    eval_id_calibration_overlap: int
    eval_ood_calibration_overlap: int
    ood_combo_leakage_train: int
    ood_combo_leakage_calibration: int
    train_calibration_combo_overlap: int
    missing_ood_atomic_concepts: tuple[str, ...]
    overall_variation_rate: float
    level_1_to_3_variation_rate: float
    split_variation_rates: Mapping[str, float]
    level_variation_rates: Mapping[int, float]
    variation_type_counts: Mapping[str, int]
    missing_variation_types: tuple[str, ...]
    calibration_size: int
    calibration_unknown_rate: float
    level_3_unknown_rate: float
    conformal_alpha: float
    bilingual_pair_count: int
    bilingual_isomorphic_count: int
    bilingual_isomorphism_rate: float
    mlc_oov_leakage_count: int
    unrendered_placeholder_count: int
    issues: tuple[str, ...] = ()
    ood_combo_leakage_eval_id: int = 0
    eval_id_calibration_combo_overlap: int = 0
    train_calibration_triple_overlap: int = 0
    eval_id_calibration_triple_overlap: int = 0
    cross_split_text_overlap: int = 0
    cross_split_qa_overlap: int = 0
    mlc_nonce_overlap_count: int = 0

    def __post_init__(self) -> None:
        if not isinstance(self.split_variation_rates, MappingProxyType):
            object.__setattr__(
                self, "split_variation_rates", freeze_value(self.split_variation_rates)
            )
        if not isinstance(self.level_variation_rates, MappingProxyType):
            object.__setattr__(
                self, "level_variation_rates", freeze_value(self.level_variation_rates)
            )
        if not isinstance(self.variation_type_counts, MappingProxyType):
            object.__setattr__(
                self, "variation_type_counts", freeze_value(self.variation_type_counts)
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "train_eval_id_overlap": self.train_eval_id_overlap,
            "train_eval_ood_overlap": self.train_eval_ood_overlap,
            "train_calibration_overlap": self.train_calibration_overlap,
            "eval_id_eval_ood_overlap": self.eval_id_eval_ood_overlap,
            "eval_id_calibration_overlap": self.eval_id_calibration_overlap,
            "eval_ood_calibration_overlap": self.eval_ood_calibration_overlap,
            "ood_combo_leakage_train": self.ood_combo_leakage_train,
            "ood_combo_leakage_calibration": self.ood_combo_leakage_calibration,
            "train_calibration_combo_overlap": self.train_calibration_combo_overlap,
            "missing_ood_atomic_concepts": list(self.missing_ood_atomic_concepts),
            "overall_variation_rate": self.overall_variation_rate,
            "level_1_to_3_variation_rate": self.level_1_to_3_variation_rate,
            "split_variation_rates": unfreeze_value(self.split_variation_rates),
            "level_variation_rates": {
                str(k): v for k, v in self.level_variation_rates.items()
            },
            "variation_type_counts": unfreeze_value(self.variation_type_counts),
            "missing_variation_types": list(self.missing_variation_types),
            "calibration_size": self.calibration_size,
            "calibration_unknown_rate": self.calibration_unknown_rate,
            "level_3_unknown_rate": self.level_3_unknown_rate,
            "conformal_alpha": self.conformal_alpha,
            "bilingual_pair_count": self.bilingual_pair_count,
            "bilingual_isomorphic_count": self.bilingual_isomorphic_count,
            "bilingual_isomorphism_rate": self.bilingual_isomorphism_rate,
            "mlc_oov_leakage_count": self.mlc_oov_leakage_count,
            "unrendered_placeholder_count": self.unrendered_placeholder_count,
            "ood_combo_leakage_eval_id": self.ood_combo_leakage_eval_id,
            "eval_id_calibration_combo_overlap": self.eval_id_calibration_combo_overlap,
            "train_calibration_triple_overlap": self.train_calibration_triple_overlap,
            "eval_id_calibration_triple_overlap": self.eval_id_calibration_triple_overlap,
            "cross_split_text_overlap": self.cross_split_text_overlap,
            "cross_split_qa_overlap": self.cross_split_qa_overlap,
            "mlc_nonce_overlap_count": self.mlc_nonce_overlap_count,
            "issues": list(self.issues),
        }


@dataclass(frozen=True)
class CurriculumBundle:
    """Complete deterministic curriculum bundle containing all 4 disjoint splits + audit."""

    seed: int
    train: CurriculumSplit
    eval_id: CurriculumSplit
    eval_ood: CurriculumSplit
    calibration: CurriculumSplit
    conformal_alpha: float
    natural_variation_target: float
    unknown_target: float
    max_surface_len: int
    max_entity_slots: int
    max_frame_depth: int
    held_out_combo_keys: frozenset[tuple[str, str, str]]
    calibration_combo_keys: frozenset[tuple[str, str, str]]
    audit: SplitAuditReport

    def to_dict(self) -> dict[str, Any]:
        return {
            "seed": self.seed,
            "conformal_alpha": self.conformal_alpha,
            "natural_variation_target": self.natural_variation_target,
            "unknown_target": self.unknown_target,
            "max_surface_len": self.max_surface_len,
            "max_entity_slots": self.max_entity_slots,
            "max_frame_depth": self.max_frame_depth,
            "held_out_combo_keys": [list(k) for k in sorted(self.held_out_combo_keys)],
            "calibration_combo_keys": [list(k) for k in sorted(self.calibration_combo_keys)],
            "train": self.train.to_dict(),
            "eval_id": self.eval_id.to_dict(),
            "eval_ood": self.eval_ood.to_dict(),
            "calibration": self.calibration.to_dict(),
            "audit": self.audit.to_dict(),
        }


@dataclass(frozen=True)
class _ComboSpec:
    combo_key: tuple[str, str, str]
    kind: str  # "spatial" | "property" | "action" | "possession"
    predicate: str
    subj_concept: str
    obj_or_prop: str
    subj_prop: str | None = None
    loc_prop: str | None = None
