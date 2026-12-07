"""Dynamic MLC episode generator (Lake & Baroni, *Nature* 2023) and OOV word minting."""

from __future__ import annotations

import random
from collections.abc import Collection
from typing import Any

from src.env.curriculum.catalogs import (
    _EN_CODAS,
    _EN_MID,
    _EN_NUCLEI,
    _EN_ONSETS,
    _MLC_PARENT_SPECS,
    _VI_ONSETS,
    _VI_PLAIN_VOWELS,
    _VI_TAILS,
    _VI_VOWELS_NFC,
)
from src.env.curriculum.models import (
    BilingualPair,
    ContextTurn,
    MLCEpisode,
    NonceLexeme,
    _derive_seed,
    _OverlayStore,
)
from src.representation.frames import FrameArgument, FrameEntity, SemanticFrame
from src.representation.graph import (
    EdgeType,
    Intent,
    Lang,
    ModifierFlag,
    NodeKind,
    is_arbitrary_var_name,
)
from src.representation.realizer import SurfaceRealizer
from src.utils import normalize_nfc, strip_vi_accents

_MLC_LOCATIONS: tuple[str, ...] = (
    "CONCEPT:box",
    "CONCEPT:bag",
    "CONCEPT:cabinet",
    "CONCEPT:kitchen",
    "CONCEPT:garden",
    "CONCEPT:bedroom",
)
_MLC_LOC_COLORS: tuple[str, ...] = (
    "CONCEPT:red",
    "CONCEPT:blue",
    "CONCEPT:green",
    "CONCEPT:yellow",
    "CONCEPT:white",
    "CONCEPT:brown",
)
_COLORABLE_CONTAINERS = frozenset({"CONCEPT:box", "CONCEPT:bag", "CONCEPT:cabinet"})


class _MLCMixin:
    """Mixin implementing guaranteed-OOV nonce minting and dynamic MLC episode generation."""

    store: Any
    seed: int
    max_oov_bytes: int
    _en_fe: Any
    _vi_fe: Any
    _concepts_by_id: dict[str, dict[str, Any]]
    _known_surfaces_en: set[str]
    _known_surfaces_vi: set[str]
    _known_no_accent_vi: set[str]

    def _make_pair(self, **kwargs: Any) -> BilingualPair:
        raise NotImplementedError

    def _is_true_oov(self, word: str) -> bool:
        w = normalize_nfc(word).strip().lower()
        if not w or not w.isalpha():
            return False
        nonce_cid = f"CONCEPT:nonce_{strip_vi_accents(w)}"
        if is_arbitrary_var_name(w) or is_arbitrary_var_name(nonce_cid):
            return False
        if len(w.encode("utf-8")) > max(1, self.max_oov_bytes - 2):
            return False
        plain = strip_vi_accents(w)
        if w in self._known_surfaces_en or plain in self._known_surfaces_en:
            return False
        if w in self._known_surfaces_vi or plain in self._known_no_accent_vi:
            return False
        if self.store.lookup_lexicon_en(w, by_lemma=True):
            return False
        if self.store.lookup_lexicon_vi(w, allow_no_accent=True):
            return False
        en_an = self._en_fe.analyze(w)
        if not en_an.tokens or any(not t.is_oov for t in en_an.tokens):
            return False
        vi_an = self._vi_fe.analyze(w)
        if not vi_an.tokens or any(not t.is_oov for t in vi_an.tokens):
            return False
        return True

    def _mint_en_oov(self, rng: random.Random, used: set[str]) -> str:
        for _ in range(500):
            cand = (
                rng.choice(_EN_ONSETS)
                + rng.choice(_EN_NUCLEI)
                + rng.choice(_EN_MID)
                + rng.choice(_EN_CODAS)
            ).lower()
            if cand in used or strip_vi_accents(cand) in used:
                continue
            if self._is_true_oov(cand):
                used.add(cand)
                return cand
        raise RuntimeError("Failed to mint a fresh guaranteed-OOV English nonce word")

    def _mint_vi_oov(self, rng: random.Random, used: set[str]) -> str:
        for _ in range(500):
            vowel = (
                rng.choice(_VI_VOWELS_NFC) if rng.random() < 0.75 else rng.choice(_VI_PLAIN_VOWELS)
            )
            cand = normalize_nfc((rng.choice(_VI_ONSETS) + vowel + rng.choice(_VI_TAILS)).lower())
            plain = strip_vi_accents(cand)
            if cand in used or plain in used:
                continue
            if self._is_true_oov(cand):
                used.add(cand)
                used.add(plain)
                return cand
        raise RuntimeError("Failed to mint a fresh guaranteed-OOV Vietnamese nonce word")

    def generate_mlc_episode(
        self,
        episode_index: int = 0,
        *,
        split: str = "train",
        seed: int | None = None,
        num_nonces: int = 2,
        used_oov_words: set[str] | None = None,
        reserved_signatures: set[str] | None = None,
        forbidden_combo_keys: Collection[tuple[str, str, str]] = (),
    ) -> MLCEpisode:
        """Generate a dynamic MLC episode without mutating ``store``.

        Uses an ephemeral :class:`_OverlayStore` carrying its own ``knowledge_epoch`` so
        ``SurfaceRealizer`` caches constructions/lexemes inside the episode with zero
        cross-episode pollution.
        """
        if num_nonces < 1:
            raise ValueError(f"num_nonces must be >= 1, got {num_nonces!r}")
        base_seed = self.seed if seed is None else seed
        ep_seed = _derive_seed(base_seed, "mlc_ep", split, episode_index)
        rng = random.Random(ep_seed)
        used = used_oov_words if used_oov_words is not None else set()
        reserved = reserved_signatures if reserved_signatures is not None else set()
        forbidden = frozenset(forbidden_combo_keys)

        parent_choices = list(_MLC_PARENT_SPECS)
        rng.shuffle(parent_choices)

        nonces: list[NonceLexeme] = []
        for n_idx in range(num_nonces):
            parent_cid, default_clf, prop_pool = parent_choices[n_idx % len(parent_choices)]
            en_w = self._mint_en_oov(rng, used)
            vi_w = self._mint_vi_oov(rng, used)
            slug = strip_vi_accents(en_w)
            cid = f"CONCEPT:nonce_{slug}"
            p_row = self._concepts_by_id.get(parent_cid, {})
            onto = str(p_row.get("onto_type", "OBJECT"))
            clf = p_row.get("vi_classifier") or default_clf
            prop = rng.choice(prop_pool)
            nonces.append(
                NonceLexeme(
                    concept_id=cid,
                    parent_id=parent_cid,
                    onto_type=onto,
                    en_surface=en_w,
                    vi_surface=vi_w,
                    pos="NOUN",
                    vi_classifier=str(clf) if clf else None,
                    properties=(prop,),
                )
            )

        overlay = _OverlayStore(self.store, nonce_lexemes=nonces)
        ov_realizer = SurfaceRealizer(overlay)  # type: ignore[arg-type]

        ep_id = f"{split}_mlc_{episode_index:04d}"
        ep_sig = f"MLC|{split}|{episode_index}|" + "+".join(nl.concept_id for nl in nonces)

        support_pairs: list[BilingualPair] = []
        support_turns_en: list[ContextTurn] = []
        support_turns_vi: list[ContextTurn] = []
        all_support_turns: list[ContextTurn] = []

        locs = rng.sample(_MLC_LOCATIONS, k=min(num_nonces, len(_MLC_LOCATIONS)))
        loc_colors = rng.sample(_MLC_LOC_COLORS, k=min(num_nonces, len(_MLC_LOC_COLORS)))

        grounded_locs: list[tuple[str, tuple[str, ...]]] = []
        turn_tick = 0
        for idx, nl in enumerate(nonces):
            canon_tw = SemanticFrame(
                intent=Intent.TEACH_WORD,
                arguments=(
                    FrameArgument(EdgeType.THEME, FrameEntity(nl.concept_id)),
                    FrameArgument(EdgeType.TRANSLATION_OF, FrameEntity(nl.concept_id)),
                ),
            )
            en_surf_tw = SemanticFrame(
                intent=Intent.TEACH_WORD,
                arguments=(
                    FrameArgument(
                        EdgeType.THEME,
                        FrameEntity(nl.concept_id, literal_value=nl.en_surface),
                    ),
                    FrameArgument(
                        EdgeType.TRANSLATION_OF,
                        FrameEntity(nl.concept_id, literal_value=nl.vi_surface),
                    ),
                ),
            )
            vi_surf_tw = SemanticFrame(
                intent=Intent.TEACH_WORD,
                arguments=(
                    FrameArgument(
                        EdgeType.THEME,
                        FrameEntity(nl.concept_id, literal_value=nl.vi_surface),
                    ),
                    FrameArgument(
                        EdgeType.TRANSLATION_OF,
                        FrameEntity(nl.concept_id, literal_value=nl.en_surface),
                    ),
                ),
            )
            p_tw = self._make_pair(
                pair_id=f"{ep_id}_sup_tw_{idx}",
                split=split,
                level=2,
                task_type="mlc_teach_word",
                input_frame=canon_tw,
                target_frame=canon_tw,
                en_surface_input=en_surf_tw,
                vi_surface_input=vi_surf_tw,
                en_surface_target=en_surf_tw,
                vi_surface_target=vi_surf_tw,
                signature=f"{ep_sig}|sup_tw|{nl.concept_id}",
                realizer=ov_realizer,
                oov_tokens_en=(nl.en_surface, nl.vi_surface),
                oov_tokens_vi=(nl.vi_surface, nl.en_surface),
                metadata={"episode_id": ep_id, "nonce_concept": nl.concept_id},
            )
            support_pairs.append(p_tw)

            isa_f = SemanticFrame(
                intent=Intent.TEACH_FACT,
                arguments=(
                    FrameArgument(
                        EdgeType.THEME,
                        FrameEntity(nl.concept_id, modifiers=int(ModifierFlag.INDEF)),
                    ),
                    FrameArgument(
                        EdgeType.IS_A,
                        FrameEntity(nl.parent_id, modifiers=int(ModifierFlag.INDEF)),
                    ),
                ),
            )
            p_isa = self._make_pair(
                pair_id=f"{ep_id}_sup_isa_{idx}",
                split=split,
                level=2,
                task_type="mlc_teach_isa",
                input_frame=isa_f,
                target_frame=isa_f,
                signature=f"{ep_sig}|sup_isa|{nl.concept_id}|{nl.parent_id}",
                realizer=ov_realizer,
                oov_tokens_en=(nl.en_surface,),
                oov_tokens_vi=(nl.vi_surface,),
                metadata={"episode_id": ep_id, "nonce_concept": nl.concept_id},
            )
            support_pairs.append(p_isa)

            prop = nl.properties[0]
            prop_f = SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:be",
                arguments=(
                    FrameArgument(
                        EdgeType.THEME,
                        FrameEntity(nl.concept_id, modifiers=int(ModifierFlag.DEF)),
                    ),
                    FrameArgument(EdgeType.HAS_PROP, FrameEntity(prop, kind=NodeKind.PROPERTY)),
                ),
            )
            p_prop = self._make_pair(
                pair_id=f"{ep_id}_sup_prop_{idx}",
                split=split,
                level=2,
                task_type="mlc_teach_prop",
                input_frame=prop_f,
                target_frame=prop_f,
                signature=f"{ep_sig}|sup_prop|{nl.concept_id}|{prop}",
                realizer=ov_realizer,
                oov_tokens_en=(nl.en_surface,),
                oov_tokens_vi=(nl.vi_surface,),
                metadata={"episode_id": ep_id, "nonce_concept": nl.concept_id},
            )
            support_pairs.append(p_prop)

            loc_cid = locs[idx % len(locs)]
            if loc_cid in _COLORABLE_CONTAINERS:
                color_order = [
                    loc_colors[(idx + k) % len(loc_colors)] for k in range(len(loc_colors))
                ]
                chosen_color = next(
                    (c for c in color_order if ("CONCEPT:be", loc_cid, c) not in forbidden),
                    None,
                )
                l_props: tuple[str, ...] = (chosen_color,) if chosen_color is not None else ()
            else:
                l_props = ()
            grounded_locs.append((loc_cid, l_props))
            loc_f = SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:at_in",
                arguments=(
                    FrameArgument(
                        EdgeType.THEME,
                        FrameEntity(
                            nl.concept_id,
                            modifiers=int(ModifierFlag.DEF),
                            properties=(prop,),
                        ),
                    ),
                    FrameArgument(
                        EdgeType.LOCATION,
                        FrameEntity(
                            loc_cid,
                            modifiers=int(ModifierFlag.DEF),
                            properties=l_props,
                        ),
                    ),
                ),
            )
            p_loc = self._make_pair(
                pair_id=f"{ep_id}_sup_loc_{idx}",
                split=split,
                level=2,
                task_type="mlc_ground_loc",
                input_frame=loc_f,
                target_frame=loc_f,
                signature=f"{ep_sig}|sup_loc|{nl.concept_id}|{loc_cid}",
                realizer=ov_realizer,
                oov_tokens_en=(nl.en_surface,),
                oov_tokens_vi=(nl.vi_surface,),
                metadata={"episode_id": ep_id, "nonce_concept": nl.concept_id},
            )
            support_pairs.append(p_loc)

            for sp in (p_tw, p_isa, p_prop, p_loc):
                ct_en = ContextTurn(
                    "context", Lang.EN, sp.en.input_text, sp.en.input_frame, sp.en.input_graph,
                    tick=turn_tick,
                )
                ct_vi = ContextTurn(
                    "context", Lang.VI, sp.vi.input_text, sp.vi.input_frame, sp.vi.input_graph,
                    tick=turn_tick,
                )
                support_turns_en.append(ct_en)
                support_turns_vi.append(ct_vi)
                all_support_turns.extend((ct_en, ct_vi))
                turn_tick += 1

        query_pairs: list[BilingualPair] = []
        q_seq = 0
        for idx, nl in enumerate(nonces):
            prop = nl.properties[0]
            loc_cid, l_props = grounded_locs[idx]

            q_isa = SemanticFrame(
                intent=Intent.ASK_WH,
                predicate="CONCEPT:be",
                arguments=(
                    FrameArgument(
                        EdgeType.THEME,
                        FrameEntity(nl.concept_id, modifiers=int(ModifierFlag.INDEF)),
                    ),
                    FrameArgument(EdgeType.IS_A, FrameEntity(kind=NodeKind.QUERY_VAR, is_query=True)),
                ),
            )
            a_isa = SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:be",
                arguments=(
                    FrameArgument(
                        EdgeType.THEME,
                        FrameEntity(nl.concept_id, modifiers=int(ModifierFlag.INDEF)),
                    ),
                    FrameArgument(
                        EdgeType.IS_A,
                        FrameEntity(nl.parent_id, modifiers=int(ModifierFlag.INDEF)),
                    ),
                ),
            )
            sig1 = f"L2|mlc_q_isa|{ep_id}|{nl.concept_id}"
            reserved.add(sig1)
            query_pairs.append(
                self._make_pair(
                    pair_id=f"{ep_id}_q_{q_seq:02d}",
                    split=split,
                    level=2,
                    task_type="mlc_query",
                    input_frame=q_isa,
                    target_frame=a_isa,
                    signature=sig1,
                    cross_lingual=False,
                    realizer=ov_realizer,
                    en_context=support_turns_en,
                    vi_context=support_turns_vi,
                    is_ood=(split == "eval_ood"),
                    oov_tokens_en=(nl.en_surface,),
                    oov_tokens_vi=(nl.vi_surface,),
                    metadata={
                        "episode_id": ep_id,
                        "query_kind": "isa",
                        "nonce_concept": nl.concept_id,
                    },
                )
            )
            q_seq += 1

            q_prop = SemanticFrame(
                intent=Intent.ASK_WH,
                predicate="CONCEPT:be",
                arguments=(
                    FrameArgument(
                        EdgeType.THEME,
                        FrameEntity(nl.concept_id, modifiers=int(ModifierFlag.DEF)),
                    ),
                    FrameArgument(
                        EdgeType.HAS_PROP, FrameEntity(kind=NodeKind.QUERY_VAR, is_query=True)
                    ),
                ),
            )
            a_prop = SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:be",
                arguments=(
                    FrameArgument(
                        EdgeType.THEME,
                        FrameEntity(nl.concept_id, modifiers=int(ModifierFlag.DEF)),
                    ),
                    FrameArgument(EdgeType.HAS_PROP, FrameEntity(prop, kind=NodeKind.PROPERTY)),
                ),
            )
            sig2 = f"L2|mlc_q_prop_xling|{ep_id}|{nl.concept_id}"
            reserved.add(sig2)
            query_pairs.append(
                self._make_pair(
                    pair_id=f"{ep_id}_q_{q_seq:02d}",
                    split=split,
                    level=2,
                    task_type="mlc_query",
                    input_frame=q_prop,
                    target_frame=a_prop,
                    signature=sig2,
                    cross_lingual=True,
                    realizer=ov_realizer,
                    en_context=all_support_turns,
                    vi_context=all_support_turns,
                    is_ood=(split == "eval_ood"),
                    oov_tokens_en=(nl.en_surface,),
                    oov_tokens_vi=(nl.vi_surface,),
                    metadata={
                        "episode_id": ep_id,
                        "query_kind": "prop_xling",
                        "nonce_concept": nl.concept_id,
                    },
                )
            )
            q_seq += 1

            comp_ent = FrameEntity(
                nl.concept_id, modifiers=int(ModifierFlag.DEF), properties=(prop,)
            )
            loc_ent = FrameEntity(loc_cid, modifiers=int(ModifierFlag.DEF), properties=l_props)
            q_loc = SemanticFrame(
                intent=Intent.ASK_WH,
                predicate="CONCEPT:at_in",
                arguments=(
                    FrameArgument(EdgeType.THEME, comp_ent),
                    FrameArgument(
                        EdgeType.LOCATION, FrameEntity(kind=NodeKind.QUERY_VAR, is_query=True)
                    ),
                ),
            )
            a_loc = SemanticFrame(
                intent=Intent.ASSERT,
                predicate="CONCEPT:at_in",
                arguments=(
                    FrameArgument(EdgeType.THEME, comp_ent),
                    FrameArgument(EdgeType.LOCATION, loc_ent),
                ),
            )
            use_xling = idx % 2 == 1
            sig3 = f"L2|mlc_q_loc|{ep_id}|{nl.concept_id}|{loc_cid}"
            reserved.add(sig3)
            query_pairs.append(
                self._make_pair(
                    pair_id=f"{ep_id}_q_{q_seq:02d}",
                    split=split,
                    level=2,
                    task_type="mlc_query",
                    input_frame=q_loc,
                    target_frame=a_loc,
                    signature=sig3,
                    cross_lingual=use_xling,
                    realizer=ov_realizer,
                    en_context=all_support_turns if use_xling else support_turns_en,
                    vi_context=all_support_turns if use_xling else support_turns_vi,
                    is_ood=(split == "eval_ood"),
                    oov_tokens_en=(nl.en_surface,),
                    oov_tokens_vi=(nl.vi_surface,),
                    metadata={
                        "episode_id": ep_id,
                        "query_kind": "comp_location",
                        "nonce_concept": nl.concept_id,
                    },
                )
            )
            q_seq += 1

            q_cont = SemanticFrame(
                intent=Intent.ASK_WH,
                predicate="CONCEPT:at_in",
                arguments=(
                    FrameArgument(
                        EdgeType.THEME, FrameEntity(kind=NodeKind.QUERY_VAR, is_query=True)
                    ),
                    FrameArgument(EdgeType.LOCATION, loc_ent),
                ),
            )
            sig4 = f"L2|mlc_q_contents|{ep_id}|{nl.concept_id}|{loc_cid}"
            reserved.add(sig4)
            query_pairs.append(
                self._make_pair(
                    pair_id=f"{ep_id}_q_{q_seq:02d}",
                    split=split,
                    level=2,
                    task_type="mlc_query",
                    input_frame=q_cont,
                    target_frame=a_loc,
                    signature=sig4,
                    cross_lingual=not use_xling,
                    realizer=ov_realizer,
                    en_context=all_support_turns,
                    vi_context=all_support_turns,
                    is_ood=(split == "eval_ood"),
                    oov_tokens_en=(nl.en_surface,),
                    oov_tokens_vi=(nl.vi_surface,),
                    metadata={
                        "episode_id": ep_id,
                        "query_kind": "comp_contents",
                        "nonce_concept": nl.concept_id,
                    },
                )
            )
            q_seq += 1

        query_examples = tuple(ex for p in query_pairs for ex in (p.en, p.vi))
        return MLCEpisode(
            episode_id=ep_id,
            split=split,
            seed=ep_seed,
            nonce_lexemes=tuple(nonces),
            support_turns=tuple(all_support_turns),
            support_pairs=tuple(support_pairs),
            query_examples=query_examples,
            query_pairs=tuple(query_pairs),
            signature=ep_sig,
        )

    def generate_mlc_episodes(
        self,
        count: int = 6,
        *,
        split: str = "train",
        seed: int | None = None,
        num_nonces: int = 2,
        used_oov_words: set[str] | None = None,
        reserved_signatures: set[str] | None = None,
        forbidden_combo_keys: Collection[tuple[str, str, str]] = (),
    ) -> tuple[MLCEpisode, ...]:
        """Generate *count* deterministic MLC dynamic episodes with mutually distinct nonces."""
        used = used_oov_words if used_oov_words is not None else set()
        reserved = reserved_signatures if reserved_signatures is not None else set()
        return tuple(
            self.generate_mlc_episode(
                idx,
                split=split,
                seed=seed,
                num_nonces=num_nonces,
                used_oov_words=used,
                reserved_signatures=reserved,
                forbidden_combo_keys=forbidden_combo_keys,
            )
            for idx in range(max(0, count))
        )
