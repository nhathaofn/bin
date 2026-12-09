"""Natural variation engine covering all 5 categories from §3.1."""

from __future__ import annotations

import random
import re
from collections.abc import Collection
from dataclasses import replace
from typing import Any

from src.env.curriculum.catalogs import (
    _SPATIAL_PREDS,
    _TOPIC_BLOCKED_ROLES,
    _VI_PRO_DROP_CONSTRUCTIONS,
    DEFAULT_VARIATION_BOUNDS,
)
from src.env.curriculum.models import (
    BilingualPair,
    ContextTurn,
    CurriculumExample,
    _collect_frame_concepts,
    _compute_bounded_quota,
    _OverlayStore,
    apply_partial_unaccented_vi,
)
from src.representation.frames import FrameArgument, FrameEntity, SemanticFrame
from src.representation.graph import EdgeType, Intent, Lang, ModifierFlag, NodeKind
from src.representation.realizer import SurfaceRealizer
from src.representation.vi_surface import tokenize_vi
from src.utils import normalize_nfc

_POLY_TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)


def _poly_tokens(text: str) -> list[str]:
    return _POLY_TOKEN_RE.findall(normalize_nfc(text).lower())


def _en_token_matches_base(tok: str, base: str) -> bool:
    if tok == base:
        return True
    if len(base) < 3:
        return False
    forms = {f"{base}s", f"{base}es", f"{base}ed", f"{base}ing"}
    if base.endswith("e"):
        forms.update({f"{base}d", f"{base[:-1]}ing"})
    elif (
        base[-1] not in "aeiouwxy"
        and base[-2] in "aeiou"
        and base[-3] not in "aeiou"
    ):
        forms.update({f"{base}{base[-1]}ed", f"{base}{base[-1]}ing"})
    elif base.endswith("y") and base[-2] not in "aeiou":
        forms.update({f"{base[:-1]}ies", f"{base[:-1]}ied"})
    return tok in forms


def _has_standalone_poly_surface(
    text: str,
    target_surf: str,
    lang: Lang,
    longer_compounds: Collection[tuple[str, ...]] = (),
) -> bool:
    """Return True iff *target_surf* appears as a whole token span outside longer compounds."""
    text_toks = _poly_tokens(text)
    target_toks = _poly_tokens(target_surf)
    t_len = len(target_toks)
    if not text_toks or t_len == 0 or t_len > len(text_toks):
        return False
    n_toks = len(text_toks)
    for start in range(n_toks - t_len + 1):
        end = start + t_len
        if lang == Lang.EN and t_len == 1:
            matched = _en_token_matches_base(text_toks[start], target_toks[0])
        else:
            matched = text_toks[start:end] == target_toks
        if not matched:
            continue
        inside_compound = False
        for comp in longer_compounds:
            c_len = len(comp)
            lo = max(0, end - c_len)
            hi = min(start, n_toks - c_len)
            for c_start in range(lo, hi + 1):
                if tuple(text_toks[c_start : c_start + c_len]) == comp:
                    inside_compound = True
                    break
            if inside_compound:
                break
        if not inside_compound:
            return True
    return False

_PRONOUN_CONCEPTS = frozenset(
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
_NON_TOPIC_ACTION_PREDS = frozenset(
    {
        "CONCEPT:be",
        "CONCEPT:exist",
        "CONCEPT:have",
        "CONCEPT:put",
        "CONCEPT:give",
        "CONCEPT:take",
    }
)


class _VariationsMixin:
    """Mixin implementing the 5 natural variation transforms for :class:`CurriculumGenerator`."""

    store: Any
    realizer: SurfaceRealizer
    max_entity_slots: int
    max_frame_depth: int
    _polysemous_by_concept_lang: dict[tuple[str, Lang], list[str]]
    _wrappers_by_lang_intent: dict[tuple[Lang, Intent], list[dict[str, Any]]]
    _polysemy_realizers: dict[tuple[str, str, str], SurfaceRealizer]

    def _realize_with_id(self, *args: Any, **kwargs: Any) -> tuple[str, str]:
        raise NotImplementedError

    def _get_polysemy_realizer(
        self,
        base_store: Any,
        cid: str,
        lang: Lang,
        target_surf: str,
    ) -> SurfaceRealizer:
        if base_store is self.store:
            key = (cid, lang.name, target_surf)
            cached = self._polysemy_realizers.get(key)
            if cached is not None:
                return cached
            overlay = _OverlayStore(
                base_store,
                preferred_surfaces={(cid, lang.name): target_surf},
            )
            rz = SurfaceRealizer(overlay)  # type: ignore[arg-type]
            self._polysemy_realizers[key] = rz
            return rz
        overlay = _OverlayStore(
            base_store,
            preferred_surfaces={(cid, lang.name): target_surf},
        )
        return SurfaceRealizer(overlay)  # type: ignore[arg-type]

    def _build_subject_intro_turn(
        self,
        subj: FrameEntity,
        lang: Lang,
        realizer: SurfaceRealizer,
    ) -> ContextTurn:
        """Realize a clean preceding context turn introducing *subj* for pro-drop resolution."""
        clean_subj = replace(
            subj,
            modifiers=int(subj.modifiers) & ~int(ModifierFlag.PRO_DROP),
        )
        intro_frame = SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:exist",
            arguments=(FrameArgument(EdgeType.THEME, clean_subj),),
        )
        intro_graph = intro_frame.to_bin_graph(
            max_entity_slots=self.max_entity_slots,
            max_frame_depth=self.max_frame_depth,
        )
        intro_text, _ = self._realize_with_id(
            intro_frame, lang, realizer=realizer, attach_wrappers=False, label="pro_drop_ctx"
        )
        return ContextTurn(
            role="context",
            lang=lang,
            text=intro_text,
            frame=intro_frame,
            graph=intro_graph,
            tick=0,
        )

    def _try_pro_drop(
        self,
        ex: CurriculumExample,
        realizer: SurfaceRealizer,
    ) -> CurriculumExample | None:
        if ex.input_lang != Lang.VI or ex.is_unknown:
            return None
        if ex.construction_id not in _VI_PRO_DROP_CONSTRUCTIONS:
            return None
        frame = ex.surface_frame
        if frame.get_arg(EdgeType.TOPIC) is not None:
            return None

        subj_role: EdgeType | None = None
        for cand_role in (EdgeType.AGENT, EdgeType.THEME, EdgeType.POSSESSOR):
            ent = frame.get_arg(cand_role)
            if (
                ent is not None
                and not ent.is_query
                and ent.kind != NodeKind.QUERY_VAR
                and not (int(ent.modifiers) & int(ModifierFlag.PRO_DROP))
            ):
                subj_role = cand_role
                break
        if subj_role is None:
            return None

        if subj_role == EdgeType.THEME and frame.predicate not in _SPATIAL_PREDS:
            return None

        omitted_ent: FrameEntity | None = None
        new_args: list[FrameArgument] = []
        dropped = False
        for arg in frame.arguments:
            if not dropped and arg.role == subj_role:
                omitted_ent = arg.entity
                dropped_mods = int(arg.entity.modifiers) | int(ModifierFlag.PRO_DROP)
                new_args.append(
                    FrameArgument(arg.role, replace(arg.entity, modifiers=dropped_mods))
                )
                dropped = True
            else:
                new_args.append(arg)
        if not dropped or omitted_ent is None:
            return None

        new_surf = replace(frame, arguments=tuple(new_args))
        try:
            new_text, new_cx_id = self._realize_with_id(
                new_surf,
                Lang.VI,
                realizer=realizer,
                attach_wrappers=bool(new_surf.pragmatic_tags),
                label=f"{ex.example_id}:pro_drop",
            )
        except (ValueError, LookupError):
            return None
        if new_text == ex.input_text or len(tokenize_vi(new_text)) < 2:
            return None

        ctx = list(ex.context_turns)
        has_subj_in_ctx = any(
            (
                omitted_ent.concept_id is not None
                and omitted_ent.concept_id in _collect_frame_concepts(ct.frame)
            )
            or (omitted_ent.literal_value is not None and omitted_ent.literal_value in ct.text)
            for ct in ctx
        )
        if not has_subj_in_ctx:
            ctx.append(self._build_subject_intro_turn(omitted_ent, Lang.VI, realizer))

        new_meta = dict(ex.metadata)
        new_meta["omitted_subject_role"] = subj_role.name
        new_meta["omitted_subject_concept"] = omitted_ent.concept_id
        new_meta["overt_input_text"] = ex.input_text
        return replace(
            ex,
            input_text=new_text,
            surface_frame=new_surf,
            surface_graph=new_surf.to_bin_graph(
                max_entity_slots=self.max_entity_slots,
                max_frame_depth=self.max_frame_depth,
            ),
            construction_id=new_cx_id,
            context_turns=tuple(ctx),
            variation_tags=(*ex.variation_tags, "pro_drop"),
            is_natural_variant=True,
            metadata=new_meta,
        )

    def _try_topic_comment(
        self,
        ex: CurriculumExample,
        realizer: SurfaceRealizer,
    ) -> CurriculumExample | None:
        if ex.is_unknown:
            return None
        frame = ex.surface_frame
        if frame.intent != Intent.ASSERT or frame.sub_clauses:
            return None
        if frame.get_arg(EdgeType.TOPIC) is not None:
            return None

        roles = {a.role for a in frame.arguments}
        if roles & _TOPIC_BLOCKED_ROLES:
            return None

        new_args: list[FrameArgument] | None = None
        topic_cid: str | None = None

        if (
            frame.predicate in _SPATIAL_PREDS
            and EdgeType.THEME in roles
            and EdgeType.LOCATION in roles
        ):
            theme_ent = frame.get_arg(EdgeType.THEME)
            loc_ent = frame.get_arg(EdgeType.LOCATION)
            if (
                theme_ent is None
                or loc_ent is None
                or (int(theme_ent.modifiers) & int(ModifierFlag.PRO_DROP))
                or theme_ent.concept_id in _PRONOUN_CONCEPTS
            ):
                return None
            topic_cid = theme_ent.concept_id
            if ex.input_lang == Lang.EN:
                resumptive_cid = (
                    "CONCEPT:third_pl"
                    if (int(theme_ent.modifiers) & int(ModifierFlag.PLURAL))
                    else "CONCEPT:third_sg_n"
                )
                new_args = [
                    FrameArgument(EdgeType.TOPIC, theme_ent),
                    FrameArgument(EdgeType.THEME, FrameEntity(resumptive_cid)),
                    FrameArgument(EdgeType.LOCATION, loc_ent),
                ]
            else:
                new_args = [
                    FrameArgument(EdgeType.TOPIC, theme_ent),
                    FrameArgument(EdgeType.LOCATION, loc_ent),
                ]

        elif (
            frame.predicate not in _NON_TOPIC_ACTION_PREDS
            and EdgeType.AGENT in roles
            and EdgeType.PATIENT in roles
        ):
            agent_ent = frame.get_arg(EdgeType.AGENT)
            pat_ent = frame.get_arg(EdgeType.PATIENT)
            loc_ent = frame.get_arg(EdgeType.LOCATION)
            if agent_ent is None or pat_ent is None:
                return None
            if int(agent_ent.modifiers) & int(ModifierFlag.PRO_DROP):
                return None
            topic_cid = pat_ent.concept_id
            new_args = [
                FrameArgument(EdgeType.TOPIC, pat_ent),
                FrameArgument(EdgeType.AGENT, agent_ent),
            ]
            if ex.input_lang == Lang.EN:
                resumptive_cid = (
                    "CONCEPT:third_pl"
                    if (int(pat_ent.modifiers) & int(ModifierFlag.PLURAL))
                    else "CONCEPT:third_sg_n"
                )
                new_args.append(FrameArgument(EdgeType.PATIENT, FrameEntity(resumptive_cid)))
            if loc_ent is not None:
                new_args.append(FrameArgument(EdgeType.LOCATION, loc_ent))

        elif (
            ex.input_lang == Lang.VI
            and frame.predicate == "CONCEPT:be"
            and EdgeType.THEME in roles
            and (EdgeType.HAS_PROP in roles or EdgeType.IS_A in roles)
        ):
            theme_ent = frame.get_arg(EdgeType.THEME)
            if theme_ent is None or (int(theme_ent.modifiers) & int(ModifierFlag.PRO_DROP)):
                return None
            topic_cid = theme_ent.concept_id
            resumptive_cid = (
                "CONCEPT:third_pl"
                if (int(theme_ent.modifiers) & int(ModifierFlag.PLURAL))
                else "CONCEPT:third_sg_n"
            )
            new_args = [
                FrameArgument(EdgeType.TOPIC, theme_ent),
                FrameArgument(EdgeType.THEME, FrameEntity(resumptive_cid)),
            ]
            for a in frame.arguments:
                if a.role not in {EdgeType.TOPIC, EdgeType.THEME}:
                    new_args.append(a)

        if new_args is None:
            return None

        new_surf = replace(frame, arguments=tuple(new_args))
        try:
            new_text, new_cx_id = self._realize_with_id(
                new_surf,
                ex.input_lang,
                realizer=realizer,
                attach_wrappers=bool(new_surf.pragmatic_tags),
                label=f"{ex.example_id}:topic",
            )
        except (ValueError, LookupError):
            return None
        if new_text == ex.input_text:
            return None
        if "topic" not in new_cx_id and new_cx_id != "vi_assert_copula":
            return None

        new_meta = dict(ex.metadata)
        new_meta["topic_concept"] = topic_cid
        new_meta["canonical_input_text"] = ex.input_text
        return replace(
            ex,
            input_text=new_text,
            surface_frame=new_surf,
            surface_graph=new_surf.to_bin_graph(
                max_entity_slots=self.max_entity_slots,
                max_frame_depth=self.max_frame_depth,
            ),
            construction_id=new_cx_id,
            variation_tags=(*ex.variation_tags, "topic_comment"),
            is_natural_variant=True,
            metadata=new_meta,
        )

    def _try_polysemy_homonym(
        self,
        ex: CurriculumExample,
        rng: random.Random,
        base_store: Any,
    ) -> CurriculumExample | None:
        if ex.is_unknown:
            return None
        lang = ex.input_lang
        concepts = _collect_frame_concepts(ex.surface_frame)
        candidates: list[tuple[str, str]] = []
        for cid in concepts:
            surfs = self._polysemous_by_concept_lang.get((cid, lang))
            if surfs:
                for s in surfs:
                    candidates.append((cid, s))
        if not candidates:
            return None

        rng.shuffle(candidates)
        comp_cache: dict[tuple[Lang, str], tuple[tuple[str, ...], ...]] = getattr(
            self, "_poly_compound_cache", None
        )
        if comp_cache is None:
            comp_cache = {}
            self._poly_compound_cache = comp_cache  # type: ignore[attr-defined]
        known_surfs = (
            getattr(self, "_known_surfaces_en", ())
            if lang == Lang.EN
            else getattr(self, "_known_surfaces_vi", ())
        )
        for cid, target_surf in candidates:
            ov_realizer = self._get_polysemy_realizer(base_store, cid, lang, target_surf)
            try:
                new_text, new_cx_id = self._realize_with_id(
                    ex.surface_frame,
                    lang,
                    realizer=ov_realizer,
                    attach_wrappers=bool(ex.surface_frame.pragmatic_tags),
                    label=f"{ex.example_id}:poly",
                )
            except (ValueError, LookupError):
                continue

            if new_text == ex.input_text:
                continue
            cache_key = (lang, target_surf)
            longer_comps = comp_cache.get(cache_key)
            if longer_comps is None:
                t_toks = tuple(_poly_tokens(target_surf))
                t_len = len(t_toks)
                found_comps: list[tuple[str, ...]] = []
                if t_len > 0:
                    for ks in known_surfs:
                        k_toks = tuple(_poly_tokens(ks))
                        if len(k_toks) <= t_len:
                            continue
                        if any(
                            k_toks[idx : idx + t_len] == t_toks
                            for idx in range(len(k_toks) - t_len + 1)
                        ):
                            found_comps.append(k_toks)
                longer_comps = tuple(found_comps)
                comp_cache[cache_key] = longer_comps

            if not _has_standalone_poly_surface(new_text, target_surf, lang, longer_comps):
                continue
            new_meta = dict(ex.metadata)
            new_meta["polysemous_concept"] = cid
            new_meta["polysemous_surface"] = target_surf
            new_meta["default_input_text"] = ex.input_text
            return replace(
                ex,
                input_text=new_text,
                construction_id=new_cx_id,
                variation_tags=(*ex.variation_tags, "polysemy_homonym"),
                is_natural_variant=True,
                metadata=new_meta,
            )
        return None

    def _try_partial_unaccented_vi(
        self,
        ex: CurriculumExample,
        rng: random.Random,
    ) -> CurriculumExample | None:
        if ex.input_lang != Lang.VI:
            return None
        new_text, dropped_idx = apply_partial_unaccented_vi(
            ex.input_text, rng, drop_ratio=rng.uniform(0.35, 0.65)
        )
        if not dropped_idx or new_text == ex.input_text:
            return None
        new_meta = dict(ex.metadata)
        new_meta["accented_input_text"] = ex.input_text
        new_meta["unaccented_word_indices"] = list(dropped_idx)
        return replace(
            ex,
            input_text=new_text,
            variation_tags=(*ex.variation_tags, "partial_unaccented_vi"),
            is_natural_variant=True,
            metadata=new_meta,
        )

    def _try_pragmatic_wrapper(
        self,
        ex: CurriculumExample,
        rng: random.Random,
        realizer: SurfaceRealizer,
    ) -> CurriculumExample | None:
        wrappers = self._wrappers_by_lang_intent.get((ex.input_lang, ex.surface_frame.intent))
        if not wrappers:
            return None
        pool = list(wrappers)
        rng.shuffle(pool)
        for row in pool:
            wid = str(row["wrapper_id"])
            nuance_ref = int(row.get("nuance_vec_ref", 0))
            new_surf = replace(
                ex.surface_frame,
                pragmatic_tags=(wid,),
                nuance_vec_ref=nuance_ref if nuance_ref > 0 else ex.surface_frame.nuance_vec_ref,
            )
            try:
                new_text, new_cx_id = self._realize_with_id(
                    new_surf,
                    ex.input_lang,
                    realizer=realizer,
                    attach_wrappers=True,
                    label=f"{ex.example_id}:wrap",
                )
            except (ValueError, LookupError):
                continue
            if new_text == ex.input_text:
                continue
            new_meta = dict(ex.metadata)
            new_meta["wrapper_nuance_tag"] = str(row.get("nuance_tag", ""))
            new_meta["unwrapped_input_text"] = ex.input_text
            return replace(
                ex,
                input_text=new_text,
                surface_frame=new_surf,
                surface_graph=new_surf.to_bin_graph(
                    max_entity_slots=self.max_entity_slots,
                    max_frame_depth=self.max_frame_depth,
                ),
                construction_id=new_cx_id,
                wrapper_ids=(*ex.wrapper_ids, wid),
                variation_tags=(*ex.variation_tags, "pragmatic_wrapper"),
                is_natural_variant=True,
                metadata=new_meta,
            )
        return None

    def _apply_variations_to_pairs(
        self,
        pairs: list[BilingualPair],
        *,
        target_rate: float,
        rng: random.Random,
        bounds: tuple[float, float] | None = DEFAULT_VARIATION_BOUNDS,
        overlay_store: Any | None = None,
        extra_examples: list[CurriculumExample] | None = None,
    ) -> tuple[list[CurriculumExample], list[BilingualPair]]:
        """Apply stratified natural variations to reach exact target rate across all 5 types."""
        flat: list[CurriculumExample] = []
        pair_slots: list[tuple[int, str]] = []
        for p_idx, p in enumerate(pairs):
            flat.append(p.en)
            pair_slots.append((p_idx, "en"))
            flat.append(p.vi)
            pair_slots.append((p_idx, "vi"))
        extra_start = len(flat)
        if extra_examples:
            flat.extend(extra_examples)

        n = len(flat)
        target_k = _compute_bounded_quota(n, target_rate, bounds)
        if target_k == 0 or n == 0:
            return flat, list(pairs)

        base_store = overlay_store or self.store
        rz = SurfaceRealizer(base_store) if overlay_store is not None else self.realizer

        chosen_indices: set[int] = set()
        priority_order: tuple[str, ...] = (
            "pro_drop",
            "topic_comment",
            "polysemy_homonym",
            "partial_unaccented_vi",
            "pragmatic_wrapper",
        )

        def _attempt(idx: int, vtype: str) -> CurriculumExample | None:
            ex = flat[idx]
            if vtype == "pro_drop":
                return self._try_pro_drop(ex, rz)
            if vtype == "topic_comment":
                return self._try_topic_comment(ex, rz)
            if vtype == "polysemy_homonym":
                return self._try_polysemy_homonym(ex, rng, base_store)
            if vtype == "partial_unaccented_vi":
                return self._try_partial_unaccented_vi(ex, rng)
            if vtype == "pragmatic_wrapper":
                return self._try_pragmatic_wrapper(ex, rng, rz)
            return None

        all_idxs = list(range(n))
        for vtype in priority_order:
            if len(chosen_indices) >= target_k:
                break
            rng.shuffle(all_idxs)
            for idx in all_idxs:
                if idx in chosen_indices:
                    continue
                updated = _attempt(idx, vtype)
                if updated is not None:
                    flat[idx] = updated
                    chosen_indices.add(idx)
                    break

        rr_types = list(priority_order)
        rng.shuffle(rr_types)
        stalled_rounds = 0
        cursor = 0
        while len(chosen_indices) < target_k and stalled_rounds < len(rr_types):
            vtype = rr_types[cursor % len(rr_types)]
            cursor += 1
            rng.shuffle(all_idxs)
            hit = False
            for idx in all_idxs:
                if idx in chosen_indices:
                    continue
                updated = _attempt(idx, vtype)
                if updated is not None:
                    flat[idx] = updated
                    chosen_indices.add(idx)
                    hit = True
                    break
            stalled_rounds = 0 if hit else (stalled_rounds + 1)

        new_en: dict[int, CurriculumExample] = {}
        new_vi: dict[int, CurriculumExample] = {}
        for flat_idx, (p_idx, side) in enumerate(pair_slots):
            if side == "en":
                new_en[p_idx] = flat[flat_idx]
            else:
                new_vi[p_idx] = flat[flat_idx]
        updated_pairs = [
            replace(p, en=new_en[i], vi=new_vi[i]) for i, p in enumerate(pairs)
        ]
        if extra_examples is not None:
            extra_examples[:] = flat[extra_start:]
        return flat, updated_pairs
