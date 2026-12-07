"""Main :class:`CurriculumGenerator` orchestrating Levels 0-3, calibration, and audit."""

from __future__ import annotations

import json
import math
import random
from collections import defaultdict
from collections.abc import Callable, Collection, Mapping, Sequence
from contextlib import nullcontext
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from src.config import ModelConfig, RetrievalConfig, get_default_model_config
from src.env.curriculum.audit import verify_split_disjointness
from src.env.curriculum.catalogs import (
    _NATURAL_WRAPPERS_BY_LANG_INTENT,
    DEFAULT_CALIBRATION_SIZE,
    DEFAULT_EVAL_ID_COUNTS,
    DEFAULT_NATURAL_VARIATION_RATE,
    DEFAULT_TRAIN_COUNTS,
    DEFAULT_UNKNOWN_BOUNDS,
    DEFAULT_UNKNOWN_RATE,
    DEFAULT_VARIATION_BOUNDS,
)
from src.env.curriculum.levels import _LevelsMixin
from src.env.curriculum.mlc import _MLCMixin
from src.env.curriculum.models import (
    BilingualPair,
    ContextTurn,
    CurriculumBundle,
    CurriculumExample,
    CurriculumSplit,
    _assert_clean_surface,
    _collect_frame_concepts,
    _ComboSpec,
    _compute_bounded_quota,
    _derive_seed,
    _direction_str,
    _extract_split_combo_triples,
    _freeze_mapping_or_empty,
    _resolve_max_surface_len,
    _strip_lang_and_pragmatics,
)
from src.env.curriculum.variations import _VariationsMixin
from src.env.mini_world import HopChain
from src.representation.en_surface import EnglishSurfaceFrontend
from src.representation.frames import FrameEntity, SemanticFrame, validate_frame
from src.representation.graph import BinGraph, Intent, Lang
from src.representation.realizer import SurfaceRealizer
from src.representation.surface_common import scoped_store_cache
from src.representation.vi_surface import VietnameseSurfaceFrontend
from src.utils import freeze_value, is_strict_int, normalize_nfc, strip_vi_accents

if TYPE_CHECKING:
    from src.memory.store import MemoryStore


class CurriculumGenerator(_VariationsMixin, _MLCMixin, _LevelsMixin):
    """Deterministic bilingual EN-VI curriculum generator (Levels 0-3 + OOD + MLC + Calibration)."""

    def __init__(
        self,
        store: MemoryStore,
        *,
        seed: int | None = None,
        model_config: ModelConfig | None = None,
        hardware_profile: str | None = None,
        natural_variation_rate: float = DEFAULT_NATURAL_VARIATION_RATE,
        unknown_rate: float = DEFAULT_UNKNOWN_RATE,
        distractor_count: int = 0,
        include_world_snapshots: bool = True,
    ) -> None:
        if not (0.0 <= natural_variation_rate <= 1.0):
            raise ValueError(
                f"natural_variation_rate must be in [0.0, 1.0], got {natural_variation_rate!r}"
            )
        if not (0.0 <= unknown_rate <= 1.0):
            raise ValueError(f"unknown_rate must be in [0.0, 1.0], got {unknown_rate!r}")
        if not is_strict_int(distractor_count) or distractor_count < 0:
            raise ValueError(f"distractor_count must be int >= 0, got {distractor_count!r}")

        self.store = store
        self.model_config: ModelConfig = model_config or get_default_model_config()
        self.seed: int = int(self.model_config.runtime.seed if seed is None else seed)
        self.conformal_alpha: float = float(self.model_config.training.conformal_alpha)
        self.max_entity_slots: int = int(self.model_config.structure.max_entity_slots)
        self.max_oov_bytes: int = int(self.model_config.structure.max_oov_bytes)
        self.max_frame_depth: int = int(self.model_config.structure.max_frame_depth)
        self.retrieval_config: RetrievalConfig = self.model_config.memory.retrieval
        self.max_surface_len: int = _resolve_max_surface_len(self.model_config, hardware_profile)
        self.natural_variation_rate: float = float(natural_variation_rate)
        self.unknown_rate: float = float(unknown_rate)
        self.distractor_count: int = int(distractor_count)
        self.include_world_snapshots: bool = bool(include_world_snapshots)

        self.realizer = SurfaceRealizer(self.store)
        self._en_fe = EnglishSurfaceFrontend(self.store, model_config=self.model_config)
        self._vi_fe = VietnameseSurfaceFrontend(self.store, model_config=self.model_config)
        self._polysemy_realizers: dict[tuple[str, str, str], SurfaceRealizer] = {}

        # Read-only lexicon / ontology / wrapper discovery from live SQLite store (single pass)
        with scoped_store_cache(self.store):
            self._concepts_by_id: dict[str, dict[str, Any]] = {
                str(row["concept_id"]): dict(row) for row in self.store.list_concepts()
            }
            self._known_surfaces_en: set[str] = set()
            self._known_surfaces_vi: set[str] = set()
            self._known_no_accent_vi: set[str] = set()
            self._polysemous_by_concept_lang: dict[tuple[str, Lang], list[str]] = (
                self._index_lexicon_surfaces()
            )
            self._wrappers_by_lang_intent: dict[tuple[Lang, Intent], list[dict[str, Any]]] = (
                self._discover_wrappers()
            )
        self._all_combo_specs: tuple[_ComboSpec, ...] = self._build_combo_universe()

    # ------------------------------------------------------------------
    # Read-only seed index discovery
    # ------------------------------------------------------------------

    def _index_lexicon_surfaces(self) -> dict[tuple[str, Lang], list[str]]:
        """Populate known EN/VI surface sets and discover polysemous lexemes in one pass."""
        by_surface_en: dict[str, set[str]] = defaultdict(set)
        by_surface_vi: dict[str, set[str]] = defaultdict(set)

        for cid in sorted(self._concepts_by_id):
            is_concept = cid.startswith("CONCEPT:")
            for row in self.store.lookup_surface_for_concept(cid, lang="EN"):
                surf = normalize_nfc(str(row.get("surface", ""))).strip().lower()
                lemma = normalize_nfc(str(row.get("lemma", ""))).strip().lower()
                if surf:
                    self._known_surfaces_en.add(surf)
                    if is_concept and str(row.get("status", "SEED")).upper() != "REJECTED":
                        by_surface_en[surf].add(cid)
                if lemma:
                    self._known_surfaces_en.add(lemma)

            for row in self.store.lookup_surface_for_concept(cid, lang="VI"):
                surf = normalize_nfc(str(row.get("surface", ""))).strip().lower()
                if surf:
                    self._known_surfaces_vi.add(surf)
                    self._known_no_accent_vi.add(strip_vi_accents(surf))
                    if is_concept and str(row.get("status", "SEED")).upper() != "REJECTED":
                        by_surface_vi[surf].add(cid)

        result: dict[tuple[str, Lang], list[str]] = defaultdict(list)
        for lang, by_surface in ((Lang.EN, by_surface_en), (Lang.VI, by_surface_vi)):
            for surf in sorted(by_surface):
                cids = by_surface[surf]
                if len(cids) < 2:
                    continue
                if lang == Lang.VI and surf == "có":
                    continue
                for cid in sorted(cids):
                    if surf not in result[(cid, lang)]:
                        result[(cid, lang)].append(surf)
        return dict(result)

    def _discover_wrappers(self) -> dict[tuple[Lang, Intent], list[dict[str, Any]]]:
        """Index active SQLite pragmatic wrappers by ``(Lang, Intent)``."""
        out: dict[tuple[Lang, Intent], list[dict[str, Any]]] = defaultdict(list)
        for lang in (Lang.EN, Lang.VI):
            rows = [
                dict(r)
                for r in self.store.get_pragmatic_wrappers(lang=lang.name)
                if str(r.get("status", "SEED")).upper() != "REJECTED"
            ]
            by_id = {str(r["wrapper_id"]): r for r in rows}
            for intent in Intent:
                preferred_ids = _NATURAL_WRAPPERS_BY_LANG_INTENT.get((lang, intent), ())
                for wid in preferred_ids:
                    row = by_id.get(wid)
                    if row is None:
                        continue
                    allowed = row.get("allowed_intents")
                    if allowed is None:
                        raw_a = row.get("allowed_intents_json")
                        allowed = (
                            json.loads(raw_a)
                            if isinstance(raw_a, str) and raw_a.strip()
                            else []
                        )
                    if not allowed or intent.name in allowed:
                        out[(lang, intent)].append(row)
        return dict(out)

    def _has_concept(self, cid: str) -> bool:
        return cid in self._concepts_by_id

    # ------------------------------------------------------------------
    # Realization helpers (100% routed through M1 SurfaceRealizer)
    # ------------------------------------------------------------------

    def _realize_with_id(
        self,
        frame: SemanticFrame,
        lang: Lang,
        *,
        realizer: SurfaceRealizer | None = None,
        wrapper_ids: Sequence[str] | None = None,
        attach_wrappers: bool = True,
        label: str = "",
        skip_validate: bool = False,
    ) -> tuple[str, str]:
        rz = realizer or self.realizer
        if not skip_validate:
            validate_frame(
                frame,
                max_entity_slots=self.max_entity_slots,
                max_frame_depth=self.max_frame_depth,
            )
        cx = rz.select_construction(frame, lang)
        cx_id = str(cx["construction_id"])
        text = rz.realize(
            frame,
            lang=lang,
            construction=cx,
            wrapper_ids=wrapper_ids,
            attach_wrappers=attach_wrappers,
        )
        clean = _assert_clean_surface(
            text, max_surface_len=self.max_surface_len, lang=lang, label=f"{label}:{cx_id}"
        )
        return clean, cx_id

    def _make_example(
        self,
        *,
        example_id: str,
        split: str,
        level: int,
        task_type: str,
        input_lang: Lang,
        target_lang: Lang,
        input_frame: SemanticFrame,
        target_frame: SemanticFrame,
        signature: str,
        surface_input_frame: SemanticFrame | None = None,
        surface_target_frame: SemanticFrame | None = None,
        target_bare_concept: FrameEntity | None = None,
        realizer: SurfaceRealizer | None = None,
        context_turns: Sequence[ContextTurn] = (),
        combo_key: tuple[str, str, str] | None = None,
        extra_atoms: Sequence[str] = (),
        is_ood: bool = False,
        is_unknown: bool = False,
        hop_chain: HopChain | None = None,
        world_seed: int | None = None,
        world_snapshot: Mapping[str, Any] | None = None,
        sync_world_to_store: Callable[[MemoryStore], HopChain] | None = None,
        oov_tokens: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
        _precomputed_canon_in: SemanticFrame | None = None,
        _precomputed_canon_out: SemanticFrame | None = None,
        _precomputed_in_graph: BinGraph | None = None,
        _precomputed_out_graph: BinGraph | None = None,
        _precomputed_atoms: tuple[str, ...] | None = None,
    ) -> CurriculumExample:
        rz = realizer or self.realizer
        canon_in = (
            _strip_lang_and_pragmatics(input_frame)
            if _precomputed_canon_in is None
            else _precomputed_canon_in
        )
        canon_out = (
            (canon_in if target_frame is input_frame else _strip_lang_and_pragmatics(target_frame))
            if _precomputed_canon_out is None
            else _precomputed_canon_out
        )
        in_graph = (
            canon_in.to_bin_graph(
                max_entity_slots=self.max_entity_slots,
                max_frame_depth=self.max_frame_depth,
            )
            if _precomputed_in_graph is None
            else _precomputed_in_graph
        )
        if _precomputed_out_graph is not None:
            out_graph = _precomputed_out_graph
        elif canon_out is canon_in:
            out_graph = in_graph
        else:
            out_graph = canon_out.to_bin_graph(
                max_entity_slots=self.max_entity_slots,
                max_frame_depth=self.max_frame_depth,
            )

        surf_in = canon_in if surface_input_frame is None else surface_input_frame
        if surf_in is canon_in:
            surf_graph = in_graph
        else:
            surf_graph = surf_in.to_bin_graph(
                max_entity_slots=self.max_entity_slots,
                max_frame_depth=self.max_frame_depth,
            )
        in_text, in_cx_id = self._realize_with_id(
            surf_in,
            input_lang,
            realizer=rz,
            attach_wrappers=bool(surf_in.pragmatic_tags),
            label=example_id,
            skip_validate=True,
        )

        if target_bare_concept is not None:
            raw_t = (
                rz.en.render_np(target_bare_concept, pos_mode="CONCEPT")
                if target_lang == Lang.EN
                else rz.vi.render_np(target_bare_concept, pos_mode="CONCEPT")
            )
            out_text = _assert_clean_surface(
                raw_t,
                max_surface_len=self.max_surface_len,
                lang=target_lang,
                label=f"{example_id}:tgt",
            )
            out_cx_id: str | None = None
        else:
            surf_out = canon_out if surface_target_frame is None else surface_target_frame
            out_text, out_cx_id = self._realize_with_id(
                surf_out,
                target_lang,
                realizer=rz,
                attach_wrappers=bool(surf_out.pragmatic_tags),
                label=f"{example_id}:tgt",
                skip_validate=(surf_out is canon_out),
            )

        if _precomputed_atoms is not None:
            atoms = _precomputed_atoms
        else:
            atom_set = set(_collect_frame_concepts(canon_in))
            if canon_out is not canon_in:
                atom_set.update(_collect_frame_concepts(canon_out))
            atom_set.update(a for a in extra_atoms if a.startswith("CONCEPT:"))
            if combo_key is not None:
                for item in combo_key:
                    if item.startswith("CONCEPT:"):
                        atom_set.add(item)
            atoms = tuple(sorted(atom_set))

        frozen_snap: Mapping[str, Any] | None
        if world_snapshot is None:
            frozen_snap = None
        elif isinstance(world_snapshot, MappingProxyType):
            frozen_snap = world_snapshot
        else:
            frozen_snap = freeze_value(world_snapshot)

        depth = int(hop_chain.depth) if hop_chain is not None else 0
        return CurriculumExample(
            example_id=example_id,
            split=split,
            level=level,
            task_type=task_type,
            input_lang=input_lang,
            target_lang=target_lang,
            direction=_direction_str(input_lang, target_lang),
            input_text=in_text,
            target_text=out_text,
            input_frame=canon_in,
            target_frame=canon_out,
            input_graph=in_graph,
            target_graph=out_graph,
            surface_frame=surf_in,
            surface_graph=surf_graph,
            construction_id=in_cx_id,
            target_construction_id=out_cx_id,
            context_turns=tuple(context_turns),
            signature=signature,
            combo_key=combo_key,
            atomic_concepts=atoms,
            variation_tags=(),
            is_natural_variant=False,
            is_ood=is_ood,
            is_unknown=is_unknown,
            hop_chain=hop_chain,
            hop_depth=depth,
            world_seed=world_seed,
            world_snapshot=frozen_snap,
            sync_world_to_store=sync_world_to_store,
            oov_tokens=tuple(oov_tokens),
            wrapper_ids=(),
            metadata=_freeze_mapping_or_empty(metadata),
        )

    def _make_pair(
        self,
        *,
        pair_id: str,
        split: str,
        level: int,
        task_type: str,
        input_frame: SemanticFrame,
        target_frame: SemanticFrame,
        signature: str,
        cross_lingual: bool = False,
        en_surface_input: SemanticFrame | None = None,
        vi_surface_input: SemanticFrame | None = None,
        en_surface_target: SemanticFrame | None = None,
        vi_surface_target: SemanticFrame | None = None,
        target_bare_concept: FrameEntity | None = None,
        realizer: SurfaceRealizer | None = None,
        en_context: Sequence[ContextTurn] = (),
        vi_context: Sequence[ContextTurn] = (),
        combo_key: tuple[str, str, str] | None = None,
        is_ood: bool = False,
        is_unknown: bool = False,
        hop_chain: HopChain | None = None,
        world_seed: int | None = None,
        world_snapshot: Mapping[str, Any] | None = None,
        sync_world_to_store: Callable[[MemoryStore], HopChain] | None = None,
        oov_tokens_en: Sequence[str] = (),
        oov_tokens_vi: Sequence[str] = (),
        metadata: Mapping[str, Any] | None = None,
    ) -> BilingualPair:
        # Compute canonical frames, BinGraphs, atoms, and frozen snapshot/metadata ONCE per pair
        canon_in = _strip_lang_and_pragmatics(input_frame)
        canon_out = (
            canon_in if target_frame is input_frame else _strip_lang_and_pragmatics(target_frame)
        )
        in_graph = canon_in.to_bin_graph(
            max_entity_slots=self.max_entity_slots,
            max_frame_depth=self.max_frame_depth,
        )
        out_graph = (
            in_graph
            if canon_out is canon_in
            else canon_out.to_bin_graph(
                max_entity_slots=self.max_entity_slots,
                max_frame_depth=self.max_frame_depth,
            )
        )
        atom_set = set(_collect_frame_concepts(canon_in))
        if canon_out is not canon_in:
            atom_set.update(_collect_frame_concepts(canon_out))
        if combo_key is not None:
            for item in combo_key:
                if item.startswith("CONCEPT:"):
                    atom_set.add(item)
        atoms = tuple(sorted(atom_set))

        shared_snapshot: Mapping[str, Any] | None = (
            None
            if world_snapshot is None
            else (
                world_snapshot
                if isinstance(world_snapshot, MappingProxyType)
                else freeze_value(world_snapshot)
            )
        )
        shared_meta = _freeze_mapping_or_empty(metadata)

        en_tlang = Lang.VI if cross_lingual else Lang.EN
        vi_tlang = Lang.EN if cross_lingual else Lang.VI
        en_ex = self._make_example(
            example_id=f"{pair_id}_en",
            split=split,
            level=level,
            task_type=task_type,
            input_lang=Lang.EN,
            target_lang=en_tlang,
            input_frame=input_frame,
            target_frame=target_frame,
            signature=signature,
            surface_input_frame=en_surface_input,
            surface_target_frame=en_surface_target,
            target_bare_concept=target_bare_concept,
            realizer=realizer,
            context_turns=en_context,
            combo_key=combo_key,
            is_ood=is_ood,
            is_unknown=is_unknown,
            hop_chain=hop_chain,
            world_seed=world_seed,
            world_snapshot=shared_snapshot,
            sync_world_to_store=sync_world_to_store,
            oov_tokens=oov_tokens_en,
            metadata=shared_meta,
            _precomputed_canon_in=canon_in,
            _precomputed_canon_out=canon_out,
            _precomputed_in_graph=in_graph,
            _precomputed_out_graph=out_graph,
            _precomputed_atoms=atoms,
        )
        vi_ex = self._make_example(
            example_id=f"{pair_id}_vi",
            split=split,
            level=level,
            task_type=task_type,
            input_lang=Lang.VI,
            target_lang=vi_tlang,
            input_frame=input_frame,
            target_frame=target_frame,
            signature=signature,
            surface_input_frame=vi_surface_input,
            surface_target_frame=vi_surface_target,
            target_bare_concept=target_bare_concept,
            realizer=realizer,
            context_turns=vi_context,
            combo_key=combo_key,
            is_ood=is_ood,
            is_unknown=is_unknown,
            hop_chain=hop_chain,
            world_seed=world_seed,
            world_snapshot=shared_snapshot,
            sync_world_to_store=sync_world_to_store,
            oov_tokens=oov_tokens_vi,
            metadata=shared_meta,
            _precomputed_canon_in=canon_in,
            _precomputed_canon_out=canon_out,
            _precomputed_in_graph=in_graph,
            _precomputed_out_graph=out_graph,
            _precomputed_atoms=atoms,
        )
        pair = BilingualPair(
            pair_id=pair_id,
            split=split,
            level=level,
            task_type=task_type,
            en=en_ex,
            vi=vi_ex,
            signature=signature,
            combo_key=combo_key,
            is_ood=is_ood,
            is_unknown=is_unknown,
        )
        if not pair.is_isomorphic():
            raise RuntimeError(f"Non-isomorphic BilingualPair constructed: {pair_id}")
        return pair

    # ------------------------------------------------------------------
    # Independent Split Conformal Calibration Split (§4.4(8))
    # ------------------------------------------------------------------

    def generate_calibration_split(
        self,
        size: int = DEFAULT_CALIBRATION_SIZE,
        *,
        seed: int | None = None,
        unknown_rate: float | None = None,
        variation_rate: float | None = None,
        distractor_count: int | None = None,
        exclude_signatures: Collection[str] = (),
        exclude_combo_keys: Collection[tuple[str, str, str]] = (),
        sync_store: MemoryStore | None = None,
        include_world_snapshots: bool | None = None,
    ) -> CurriculumSplit:
        """Generate an independent calibration split for Split Conformal Prediction (§4.4(8)).

        Guaranteed 0% signature and combo-key overlap against *exclude_signatures* and
        *exclude_combo_keys*, with configurable ``size`` (default 300 in 200-500),
        15-20% ``UNKNOWN`` abstention items, and ``conformal_alpha`` from ``src/config.py``.
        """
        if not is_strict_int(size) or size < 1:
            raise ValueError(f"calibration size must be int >= 1, got {size!r}")

        cache_ctx = (
            nullcontext() if sync_store is self.store else scoped_store_cache(self.store)
        )
        with cache_ctx:
            base_seed = self.seed if seed is None else int(seed)
            cal_seed = _derive_seed(base_seed, "calibration_split_v1")
            rng = random.Random(cal_seed)
            eff_unk = self.unknown_rate if unknown_rate is None else float(unknown_rate)
            eff_var = (
                self.natural_variation_rate if variation_rate is None else float(variation_rate)
            )
            eff_dist = (
                self.distractor_count if distractor_count is None else int(distractor_count)
            )
            eff_snap = (
                self.include_world_snapshots
                if include_world_snapshots is None
                else bool(include_world_snapshots)
            )

            reserved = set(exclude_signatures)
            for sig in list(reserved):
                if sig.endswith("|xling"):
                    reserved.add(sig[:-6])
            excluded_ck = frozenset(exclude_combo_keys)

            n_unk_examples = _compute_bounded_quota(
                size,
                eff_unk,
                DEFAULT_UNKNOWN_BOUNDS,
                even_only=(size >= 40 and size % 2 == 0),
            )
            n_known_examples = size - n_unk_examples
            n_unk_pairs = (n_unk_examples + 1) // 2
            n_known_pairs = (n_known_examples + 1) // 2

            n_l2_p = round(n_known_pairs * 0.40)
            n_l3_p = round(n_known_pairs * 0.40)
            n_l1_p = max(0, n_known_pairs - n_l2_p - n_l3_p)

            _, _, _, cal_specs_all = self._partition_combo_universe(base_seed)
            cal_specs = [sp for sp in cal_specs_all if sp.combo_key not in excluded_ck]

            known_pairs: list[BilingualPair] = []
            if n_l1_p > 0:
                _, l1_pairs = self.generate_level_1(
                    n_l1_p,
                    split="calibration",
                    seed=cal_seed,
                    variation_rate=0.0,
                    variation_bounds=None,
                    reserved_signatures=reserved,
                    forbidden_combo_keys=excluded_ck,
                )
                known_pairs.extend(l1_pairs)

            if n_l2_p > 0 and cal_specs:
                _, l2_pairs, _ = self._generate_level_2_from_specs(
                    cal_specs,
                    n_l2_p,
                    split="calibration",
                    seed=cal_seed,
                    is_ood=False,
                    include_cross_lingual=True,
                    variation_rate=0.0,
                    variation_bounds=None,
                    mlc_episode_count=0,
                    reserved_signatures=reserved,
                    used_oov_words=set(),
                    forbidden_combo_keys=excluded_ck,
                )
                known_pairs.extend(l2_pairs)

            need_l3_known = n_known_pairs - len(known_pairs)
            if need_l3_known > 0:
                _, l3_pairs = self.generate_level_3(
                    need_l3_known,
                    split="calibration",
                    seed=cal_seed,
                    variation_rate=0.0,
                    variation_bounds=None,
                    unknown_rate=0.0,
                    unknown_bounds=None,
                    distractor_count=eff_dist,
                    sync_store=sync_store,
                    reserved_signatures=reserved,
                    forbidden_combo_keys=excluded_ck,
                    include_world_snapshots=eff_snap,
                )
                known_pairs.extend(l3_pairs)

            # Top-up fallback if heavy exclusion filtering trimmed L2/L3 yield (e.g. size=500)
            topup_round = 0
            while len(known_pairs) < n_known_pairs and topup_round < 6:
                deficit = n_known_pairs - len(known_pairs)
                t_seed = _derive_seed(cal_seed, "cal_topup", topup_round)
                topup_round += 1
                _, extra_l1 = self.generate_level_1(
                    deficit,
                    split="calibration",
                    seed=t_seed,
                    variation_rate=0.0,
                    variation_bounds=None,
                    reserved_signatures=reserved,
                    forbidden_combo_keys=excluded_ck,
                )
                known_pairs.extend(extra_l1)
                if len(known_pairs) >= n_known_pairs:
                    break
                _, extra_l3 = self.generate_level_3(
                    n_known_pairs - len(known_pairs),
                    split="calibration",
                    seed=t_seed,
                    variation_rate=0.0,
                    variation_bounds=None,
                    unknown_rate=0.0,
                    unknown_bounds=None,
                    distractor_count=eff_dist,
                    sync_store=sync_store,
                    reserved_signatures=reserved,
                    forbidden_combo_keys=excluded_ck,
                    include_world_snapshots=eff_snap,
                )
                known_pairs.extend(extra_l3)

            unk_pairs: list[BilingualPair] = []
            u_att = 0
            while len(unk_pairs) < n_unk_pairs and u_att < max(1600, n_unk_pairs * 60):
                w_seed = _derive_seed(cal_seed, "cal_unk", u_att) % (2**31 - 1)
                u_att += 1
                pair = self._build_unknown_pair(
                    pair_id=f"calibration_unk_{len(unk_pairs):04d}",
                    split="calibration",
                    world_seed=w_seed,
                    variant_idx=len(unk_pairs) + u_att,
                    distractor_count=eff_dist,
                    sync_store=sync_store,
                    reserved=reserved,
                    forbidden_combo_keys=excluded_ck,
                    include_world_snapshot=eff_snap,
                )
                if pair is not None:
                    unk_pairs.append(pair)

            full_known_pairs = known_pairs[: n_known_examples // 2]
            extra_examples: list[CurriculumExample] = []
            if n_known_examples % 2 == 1 and len(known_pairs) > len(full_known_pairs):
                extra_examples.append(known_pairs[len(full_known_pairs)].en)

            full_unk_pairs = unk_pairs[: n_unk_examples // 2]
            if n_unk_examples % 2 == 1 and len(unk_pairs) > len(full_unk_pairs):
                extra_examples.append(unk_pairs[len(full_unk_pairs)].vi)

            all_pairs = full_known_pairs + full_unk_pairs
            rng.shuffle(all_pairs)

            pairs_by_lv: dict[int, list[BilingualPair]] = {1: [], 2: [], 3: []}
            extra_by_lv: dict[int, list[CurriculumExample]] = {1: [], 2: [], 3: []}
            for p in all_pairs:
                pairs_by_lv.setdefault(p.level, []).append(p)
            for ex in extra_examples:
                extra_by_lv.setdefault(ex.level, []).append(ex)

            lv_order = [lv for lv in (1, 2, 3) if pairs_by_lv[lv] or extra_by_lv[lv]]
            total_exs = sum(
                2 * len(pairs_by_lv[lv]) + len(extra_by_lv[lv]) for lv in lv_order
            )
            var_bounds = DEFAULT_VARIATION_BOUNDS if total_exs >= 20 else None
            total_target_k = _compute_bounded_quota(total_exs, eff_var, var_bounds)

            raw_quotas: dict[int, float] = {}
            lv_caps: dict[int, int] = {}
            lv_quotas: dict[int, int] = {}
            for lv in lv_order:
                cap = 2 * len(pairs_by_lv[lv]) + len(extra_by_lv[lv])
                lv_caps[lv] = cap
                q = (total_target_k * cap / total_exs) if total_exs > 0 else 0.0
                raw_quotas[lv] = q
                lv_quotas[lv] = min(cap, int(math.floor(q)))
            rem = total_target_k - sum(lv_quotas.values())
            for lv in sorted(lv_order, key=lambda x: (-(raw_quotas[x] - lv_quotas[x]), x)):
                if rem <= 0:
                    break
                if lv_quotas[lv] < lv_caps[lv]:
                    lv_quotas[lv] += 1
                    rem -= 1

            updated_pairs_all: list[BilingualPair] = []
            updated_extras_all: list[CurriculumExample] = []
            for lv in lv_order:
                cap = lv_caps[lv]
                lv_rate = (lv_quotas[lv] / cap) if cap > 0 else 0.0
                lv_extras = list(extra_by_lv[lv])
                _, lv_upd_pairs = self._apply_variations_to_pairs(
                    pairs_by_lv[lv],
                    target_rate=lv_rate,
                    rng=rng,
                    bounds=None,
                    extra_examples=lv_extras,
                )
                updated_pairs_all.extend(lv_upd_pairs)
                updated_extras_all.extend(lv_extras)

            rng.shuffle(updated_pairs_all)
            flat = [ex for p in updated_pairs_all for ex in (p.en, p.vi)] + updated_extras_all
            return CurriculumSplit(
                name="calibration",
                examples=tuple(flat),
                pairs=tuple(updated_pairs_all),
                mlc_episodes=(),
                conformal_alpha=self.conformal_alpha,
            )

    # ------------------------------------------------------------------
    # Full 4-Split Deterministic Bundle Generator + Audit
    # ------------------------------------------------------------------

    def generate_bundle(
        self,
        *,
        seed: int | None = None,
        train_counts: Mapping[int, int] | None = None,
        eval_id_counts: Mapping[int, int] | None = None,
        eval_ood_pairs: int = 60,
        calibration_size: int = DEFAULT_CALIBRATION_SIZE,
        mlc_train_episodes: int = 6,
        mlc_eval_episodes: int = 4,
        natural_variation_rate: float | None = None,
        unknown_rate: float | None = None,
        distractor_count: int | None = None,
        sync_store: MemoryStore | None = None,
        include_world_snapshots: bool | None = None,
    ) -> CurriculumBundle:
        """Generate all 4 disjoint splits (``train``, ``eval_id``, ``eval_ood``, ``calibration``)
        plus a complete :class:`SplitAuditReport`.
        """
        base_seed = self.seed if seed is None else int(seed)
        t_counts = {**DEFAULT_TRAIN_COUNTS, **(dict(train_counts) if train_counts else {})}
        e_counts = {**DEFAULT_EVAL_ID_COUNTS, **(dict(eval_id_counts) if eval_id_counts else {})}
        eff_var = (
            self.natural_variation_rate
            if natural_variation_rate is None
            else float(natural_variation_rate)
        )
        eff_unk = self.unknown_rate if unknown_rate is None else float(unknown_rate)
        eff_dist = self.distractor_count if distractor_count is None else int(distractor_count)
        eff_snap = (
            self.include_world_snapshots
            if include_world_snapshots is None
            else bool(include_world_snapshots)
        )

        if not (0.0 <= eff_var <= 1.0):
            raise ValueError(
                f"natural_variation_rate must be in [0.0, 1.0], got {eff_var!r}"
            )
        if not (0.0 <= eff_unk <= 1.0):
            raise ValueError(f"unknown_rate must be in [0.0, 1.0], got {eff_unk!r}")

        def _l13_rate(counts: Mapping[int, int]) -> float:
            if not (DEFAULT_VARIATION_BOUNDS[0] <= eff_var <= DEFAULT_VARIATION_BOUNDS[1]):
                return eff_var
            l0 = max(0, int(counts.get(0, 0)))
            l13 = sum(max(0, int(counts.get(lv, 0))) for lv in (1, 2, 3))
            if l0 == 0 or l13 == 0:
                return eff_var
            compensated = eff_var * (l0 + l13) / l13
            return min(0.275, max(0.22, compensated))

        cache_ctx = (
            nullcontext() if sync_store is self.store else scoped_store_cache(self.store)
        )
        with cache_ctx:
            tr_specs, eid_specs, ood_specs, cal_specs = self._partition_combo_universe(base_seed)
            held_out_set = frozenset(sp.combo_key for sp in ood_specs)
            reserved_sigs: set[str] = set()
            used_oov: set[str] = set()

            # ---------------- TRAIN ----------------
            tr_l13_var = _l13_rate(t_counts)
            tr_l0_ex, tr_l0_p = self.generate_level_0(
                int(t_counts.get(0, 0)),
                split="train",
                seed=base_seed,
                reserved_signatures=reserved_sigs,
                used_oov_words=used_oov,
                forbidden_combo_keys=held_out_set,
            )
            tr_l1_ex, tr_l1_p = self.generate_level_1(
                int(t_counts.get(1, 0)),
                split="train",
                seed=base_seed,
                variation_rate=tr_l13_var,
                reserved_signatures=reserved_sigs,
                forbidden_combo_keys=held_out_set,
            )
            tr_l2_ex, tr_l2_p, tr_mlc = self._generate_level_2_from_specs(
                tr_specs,
                int(t_counts.get(2, 0)),
                split="train",
                seed=base_seed,
                is_ood=False,
                include_cross_lingual=True,
                variation_rate=tr_l13_var,
                variation_bounds=DEFAULT_VARIATION_BOUNDS,
                mlc_episode_count=mlc_train_episodes,
                reserved_signatures=reserved_sigs,
                used_oov_words=used_oov,
                forbidden_combo_keys=held_out_set,
            )
            tr_l3_ex, tr_l3_p = self.generate_level_3(
                int(t_counts.get(3, 0)),
                split="train",
                seed=base_seed,
                variation_rate=tr_l13_var,
                unknown_rate=eff_unk,
                distractor_count=eff_dist,
                sync_store=sync_store,
                reserved_signatures=reserved_sigs,
                forbidden_combo_keys=held_out_set,
                include_world_snapshots=eff_snap,
            )
            train_split = CurriculumSplit(
                name="train",
                examples=tuple(tr_l0_ex + tr_l1_ex + tr_l2_ex + tr_l3_ex),
                pairs=tuple(tr_l0_p + tr_l1_p + tr_l2_p + tr_l3_p),
                mlc_episodes=tuple(tr_mlc),
            )

            # ---------------- EVAL_ID ----------------
            eid_l13_var = _l13_rate(e_counts)
            eid_l0_ex, eid_l0_p = self.generate_level_0(
                int(e_counts.get(0, 0)),
                split="eval_id",
                seed=base_seed,
                reserved_signatures=reserved_sigs,
                used_oov_words=used_oov,
                forbidden_combo_keys=held_out_set,
            )
            eid_l1_ex, eid_l1_p = self.generate_level_1(
                int(e_counts.get(1, 0)),
                split="eval_id",
                seed=base_seed,
                variation_rate=eid_l13_var,
                reserved_signatures=reserved_sigs,
                forbidden_combo_keys=held_out_set,
            )
            eid_l2_ex, eid_l2_p, _ = self._generate_level_2_from_specs(
                eid_specs,
                int(e_counts.get(2, 0)),
                split="eval_id",
                seed=base_seed,
                is_ood=False,
                include_cross_lingual=True,
                variation_rate=eid_l13_var,
                variation_bounds=DEFAULT_VARIATION_BOUNDS,
                mlc_episode_count=0,
                reserved_signatures=reserved_sigs,
                used_oov_words=used_oov,
                forbidden_combo_keys=held_out_set,
            )
            eid_l3_ex, eid_l3_p = self.generate_level_3(
                int(e_counts.get(3, 0)),
                split="eval_id",
                seed=base_seed,
                variation_rate=eid_l13_var,
                unknown_rate=eff_unk,
                distractor_count=eff_dist,
                sync_store=sync_store,
                reserved_signatures=reserved_sigs,
                forbidden_combo_keys=held_out_set,
                include_world_snapshots=eff_snap,
            )
            eval_id_split = CurriculumSplit(
                name="eval_id",
                examples=tuple(eid_l0_ex + eid_l1_ex + eid_l2_ex + eid_l3_ex),
                pairs=tuple(eid_l0_p + eid_l1_p + eid_l2_p + eid_l3_p),
                mlc_episodes=(),
            )

            # Restrict eval_ood specs to atoms in train and triples absent from train/eval_id
            train_atoms = train_split.atomic_concepts
            non_ood_triples = _extract_split_combo_triples(
                train_split
            ) | _extract_split_combo_triples(eval_id_split)
            eligible_ood_specs = [
                sp
                for sp in ood_specs
                if all(a in train_atoms for a in sp.combo_key)
                and sp.combo_key not in non_ood_triples
            ]

            # ---------------- EVAL_OOD ----------------
            ood_l2_ex, ood_l2_p, ood_mlc = self._generate_level_2_from_specs(
                eligible_ood_specs,
                int(eval_ood_pairs),
                split="eval_ood",
                seed=base_seed,
                is_ood=True,
                include_cross_lingual=True,
                variation_rate=eff_var,
                variation_bounds=DEFAULT_VARIATION_BOUNDS,
                mlc_episode_count=mlc_eval_episodes,
                reserved_signatures=reserved_sigs,
                used_oov_words=used_oov,
            )
            eval_ood_split = CurriculumSplit(
                name="eval_ood",
                examples=tuple(ood_l2_ex),
                pairs=tuple(ood_l2_p),
                mlc_episodes=tuple(ood_mlc),
            )

            # ---------------- CALIBRATION (§4.4(8)) ----------------
            exclude_ck = (
                train_split.combo_keys
                | eval_id_split.combo_keys
                | eval_ood_split.combo_keys
                | held_out_set
                | _extract_split_combo_triples(eval_ood_split)
            )
            calibration_split = self.generate_calibration_split(
                size=calibration_size,
                seed=base_seed,
                unknown_rate=eff_unk,
                variation_rate=eff_var,
                distractor_count=eff_dist,
                exclude_signatures=reserved_sigs,
                exclude_combo_keys=exclude_ck,
                sync_store=sync_store,
                include_world_snapshots=eff_snap,
            )

            check_var = DEFAULT_VARIATION_BOUNDS[0] <= eff_var <= DEFAULT_VARIATION_BOUNDS[1]
            check_unk = DEFAULT_UNKNOWN_BOUNDS[0] <= eff_unk <= DEFAULT_UNKNOWN_BOUNDS[1]
            audit = verify_split_disjointness(
                train=train_split,
                eval_id=eval_id_split,
                eval_ood=eval_ood_split,
                calibration=calibration_split,
                store=self.store,
                check_variation_bounds=check_var,
                check_unknown_bounds=check_unk,
                model_config=self.model_config,
            )
        return CurriculumBundle(
            seed=base_seed,
            train=train_split,
            eval_id=eval_id_split,
            eval_ood=eval_ood_split,
            calibration=calibration_split,
            conformal_alpha=self.conformal_alpha,
            natural_variation_target=eff_var,
            unknown_target=eff_unk,
            max_surface_len=self.max_surface_len,
            max_entity_slots=self.max_entity_slots,
            max_frame_depth=self.max_frame_depth,
            held_out_combo_keys=frozenset(sp.combo_key for sp in ood_specs),
            calibration_combo_keys=frozenset(sp.combo_key for sp in cal_specs),
            audit=audit,
        )
