"""Split disjointness, cross-level OOD leakage, symmetry, variation, and calibration audit."""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from src.config import ModelConfig, get_default_model_config
from src.env.curriculum.catalogs import (
    DEFAULT_UNKNOWN_BOUNDS,
    DEFAULT_VARIATION_BOUNDS,
    VALID_LEVELS,
    VARIATION_TYPES,
)
from src.env.curriculum.models import (
    CurriculumBundle,
    CurriculumSplit,
    SplitAuditReport,
    _canonical_qa_key,
    _extract_split_combo_triples,
    _is_nonce_concept,
    has_unrendered_placeholder,
)
from src.representation.en_surface import EnglishSurfaceFrontend
from src.representation.vi_surface import VietnameseSurfaceFrontend
from src.utils import normalize_nfc, strip_vi_accents

if TYPE_CHECKING:
    from src.memory.store import MemoryStore


def verify_split_disjointness(
    bundle: CurriculumBundle | None = None,
    *,
    train: CurriculumSplit | None = None,
    eval_id: CurriculumSplit | None = None,
    eval_ood: CurriculumSplit | None = None,
    calibration: CurriculumSplit | None = None,
    store: MemoryStore | None = None,
    variation_bounds: tuple[float, float] = DEFAULT_VARIATION_BOUNDS,
    unknown_bounds: tuple[float, float] = DEFAULT_UNKNOWN_BOUNDS,
    check_variation_bounds: bool = True,
    check_unknown_bounds: bool = True,
    expected_conformal_alpha: float | None = None,
    model_config: ModelConfig | None = None,
) -> SplitAuditReport:
    """Audit train / eval_id / eval_ood / calibration for zero leakage and spec compliance."""
    if bundle is not None:
        s_train = bundle.train
        s_eval_id = bundle.eval_id
        s_eval_ood = bundle.eval_ood
        s_cal = bundle.calibration
        alpha = bundle.conformal_alpha
    else:
        if train is None or eval_id is None or eval_ood is None or calibration is None:
            raise ValueError(
                "Pass either bundle=... or all four splits: "
                "train, eval_id, eval_ood, calibration"
            )
        s_train, s_eval_id, s_eval_ood, s_cal = train, eval_id, eval_ood, calibration
        cfg = model_config or get_default_model_config()
        alpha = (
            s_cal.conformal_alpha
            if s_cal.conformal_alpha is not None
            else float(cfg.training.conformal_alpha)
        )

    cfg_alpha = (
        float((model_config or get_default_model_config()).training.conformal_alpha)
        if expected_conformal_alpha is None
        else float(expected_conformal_alpha)
    )

    sig_train = s_train.signatures
    sig_eval_id = s_eval_id.signatures
    sig_eval_ood = s_eval_ood.signatures
    sig_cal = s_cal.signatures

    ov_tr_eid = len(sig_train & sig_eval_id)
    ov_tr_ood = len(sig_train & sig_eval_ood)
    ov_tr_cal = len(sig_train & sig_cal)
    ov_eid_ood = len(sig_eval_id & sig_eval_ood)
    ov_eid_cal = len(sig_eval_id & sig_cal)
    ov_ood_cal = len(sig_eval_ood & sig_cal)

    ck_eval_ood = s_eval_ood.combo_keys
    ck_cal = s_cal.combo_keys

    # Audit cross-level combo leakage (L0-L3 + sub_clauses + context_turns + MLC)
    triples_train = _extract_split_combo_triples(s_train)
    triples_eval_id = _extract_split_combo_triples(s_eval_id)
    triples_eval_ood = _extract_split_combo_triples(s_eval_ood)
    triples_cal = _extract_split_combo_triples(s_cal)

    ood_target = ck_eval_ood | triples_eval_ood
    ood_leak_train = len(triples_train & ood_target)
    ood_leak_cal = len(triples_cal & ood_target)
    ood_leak_eid = len(triples_eval_id & ood_target)
    tr_cal_ck = len(triples_train & ck_cal)
    eid_cal_ck = len(triples_eval_id & ck_cal)
    tr_cal_triples = len(triples_train & triples_cal)
    eid_cal_triples = len(triples_eval_id & triples_cal)

    # Memoize canonical QA keys across shared EN/VI canonical frame objects
    qa_memo: dict[tuple[int, int], str] = {}

    def _iter_split_examples(sp: CurriculumSplit):
        yield from sp.examples
        for ep in sp.mlc_episodes:
            for pair in ep.support_pairs:
                yield pair.en
                yield pair.vi
            yield from ep.query_examples

    def _norm_ws(text: str) -> str:
        return " ".join(normalize_nfc(text).strip().lower().split())

    def _norm_text_pairs(sp: CurriculumSplit) -> set[tuple[str, str, str, str]]:
        return {
            (
                ex.input_lang.name,
                ex.target_lang.name,
                _norm_ws(ex.input_text),
                _norm_ws(ex.target_text),
            )
            for ex in _iter_split_examples(sp)
        }

    def _qa_keys(sp: CurriculumSplit) -> set[str]:
        out: set[str] = set()
        for ex in _iter_split_examples(sp):
            pair_key = (id(ex.input_frame), id(ex.target_frame))
            qk = qa_memo.get(pair_key)
            if qk is None:
                qk = _canonical_qa_key(ex.input_frame, ex.target_frame)
                qa_memo[pair_key] = qk
            out.add(qk)
        return out

    split_objs = (s_train, s_eval_id, s_eval_ood, s_cal)
    text_sets = {sp.name: _norm_text_pairs(sp) for sp in split_objs}
    qa_sets = {sp.name: _qa_keys(sp) for sp in split_objs}
    cross_split_text_dups: list[tuple[str, int]] = []
    cross_split_qa_dups: list[tuple[str, int]] = []
    for i in range(len(split_objs)):
        for j in range(i + 1, len(split_objs)):
            n1, n2 = split_objs[i].name, split_objs[j].name
            t_ov = len(text_sets[n1] & text_sets[n2])
            if t_ov > 0:
                cross_split_text_dups.append((f"{n1} vs {n2} exact text pair overlap", t_ov))
            q_ov = len(qa_sets[n1] & qa_sets[n2])
            if q_ov > 0:
                cross_split_qa_dups.append((f"{n1} vs {n2} canonical QA overlap", q_ov))

    train_atoms = s_train.atomic_concepts
    ood_atoms: set[str] = set()
    for ex in s_eval_ood.examples:
        if ex.combo_key is not None:
            for item in ex.combo_key:
                if item.startswith("CONCEPT:") and not _is_nonce_concept(item):
                    ood_atoms.add(item)
            for cid in ex.atomic_concepts:
                if cid.startswith("CONCEPT:") and not _is_nonce_concept(cid):
                    ood_atoms.add(cid)
    missing_atoms = tuple(sorted(ood_atoms - train_atoms))

    all_splits = (s_train, s_eval_id, s_eval_ood, s_cal)
    all_examples = [ex for sp in all_splits for ex in sp.examples]
    all_mlc = [ep for sp in all_splits for ep in sp.mlc_episodes]
    all_pairs = (
        [p for sp in all_splits for p in sp.pairs]
        + [p for ep in all_mlc for p in ep.support_pairs]
        + [p for ep in all_mlc for p in ep.query_pairs]
    )

    overall_var = (
        sum(1 for ex in all_examples if ex.is_natural_variant) / len(all_examples)
        if all_examples
        else 0.0
    )
    l13_examples = [ex for ex in all_examples if ex.level in (1, 2, 3)]
    l13_var = (
        sum(1 for ex in l13_examples if ex.is_natural_variant) / len(l13_examples)
        if l13_examples
        else 0.0
    )

    split_var_rates = {sp.name: sp.natural_variation_rate for sp in all_splits}
    level_var_rates: dict[int, float] = {}
    for lv in VALID_LEVELS:
        lv_exs = [ex for ex in all_examples if ex.level == lv]
        level_var_rates[lv] = (
            sum(1 for ex in lv_exs if ex.is_natural_variant) / len(lv_exs) if lv_exs else 0.0
        )

    var_counts = {vt: 0 for vt in VARIATION_TYPES}
    for ex in all_examples:
        for tag in ex.variation_tags:
            var_counts[tag] = var_counts.get(tag, 0) + 1
    missing_var_types = tuple(vt for vt in VARIATION_TYPES if var_counts[vt] == 0)

    cal_size = s_cal.size
    cal_unk = s_cal.unknown_rate
    l3_non_cal = [ex for ex in (*s_train.examples, *s_eval_id.examples) if ex.level == 3]
    l3_unk = (
        sum(1 for ex in l3_non_cal if ex.is_unknown) / len(l3_non_cal) if l3_non_cal else 0.0
    )

    iso_count = sum(1 for p in all_pairs if p.is_isomorphic())
    iso_rate = (iso_count / len(all_pairs)) if all_pairs else 1.0

    mlc_oov_leaks = 0
    if store is not None and all_mlc:
        en_fe = EnglishSurfaceFrontend(store, model_config=model_config)
        vi_fe = VietnameseSurfaceFrontend(store, model_config=model_config)
        for ep in all_mlc:
            for nl in ep.nonce_lexemes:
                en_an = en_fe.analyze(nl.en_surface)
                vi_an = vi_fe.analyze(nl.vi_surface)
                if not en_an.tokens or any(not t.is_oov for t in en_an.tokens):
                    mlc_oov_leaks += 1
                if not vi_an.tokens or any(not t.is_oov for t in vi_an.tokens):
                    mlc_oov_leaks += 1
                if store.lookup_lexicon_vi(nl.en_surface, allow_no_accent=True):
                    mlc_oov_leaks += 1
                if store.lookup_lexicon_en(nl.vi_surface, by_lemma=True):
                    mlc_oov_leaks += 1
                if strip_vi_accents(nl.en_surface.lower()) == strip_vi_accents(
                    nl.vi_surface.lower()
                ):
                    mlc_oov_leaks += 1

    placeholder_leaks = 0
    for ex in all_examples:
        if has_unrendered_placeholder(ex.input_text) or has_unrendered_placeholder(ex.target_text):
            placeholder_leaks += 1
        for ct in ex.context_turns:
            if has_unrendered_placeholder(ct.text):
                placeholder_leaks += 1
    for ep in all_mlc:
        for st in ep.support_turns:
            if has_unrendered_placeholder(st.text):
                placeholder_leaks += 1
        for qex in ep.query_examples:
            if has_unrendered_placeholder(qex.input_text) or has_unrendered_placeholder(
                qex.target_text
            ):
                placeholder_leaks += 1

    mlc_nonce_by_split: dict[str, set[str]] = {}
    oov_surf_by_split: dict[str, set[str]] = {}
    for sp in all_splits:
        nkeys: set[str] = set()
        for ep in sp.mlc_episodes:
            for nl in ep.nonce_lexemes:
                en_n = _norm_ws(nl.en_surface)
                vi_n = _norm_ws(nl.vi_surface)
                nkeys.add(f"cid:{nl.concept_id}")
                if en_n:
                    nkeys.add(f"en:{en_n}")
                if vi_n:
                    nkeys.add(f"vi:{vi_n}")
                    nkeys.add(f"vi_na:{strip_vi_accents(vi_n)}")
        mlc_nonce_by_split[sp.name] = nkeys
        oov_surfs: set[str] = set()
        for ex in sp.examples:
            if ex.task_type == "oov_detect":
                for tok in ex.oov_tokens:
                    tn = _norm_ws(tok)
                    if tn:
                        oov_surfs.add(tn)
                        oov_surfs.add(strip_vi_accents(tn))
        oov_surf_by_split[sp.name] = oov_surfs

    split_names = [sp.name for sp in all_splits]
    mlc_nonce_overlap = 0
    for i in range(len(split_names)):
        ni = split_names[i]
        mlc_surfs_i = {
            k.split(":", 1)[1] for k in mlc_nonce_by_split[ni] if not k.startswith("cid:")
        }
        for j in range(i + 1, len(split_names)):
            nj = split_names[j]
            mlc_nonce_overlap += len(mlc_nonce_by_split[ni] & mlc_nonce_by_split[nj])
            mlc_surfs_j = {
                k.split(":", 1)[1] for k in mlc_nonce_by_split[nj] if not k.startswith("cid:")
            }
            mlc_nonce_overlap += len(mlc_surfs_i & oov_surf_by_split[nj])
            mlc_nonce_overlap += len(mlc_surfs_j & oov_surf_by_split[ni])

    total_text_dups = sum(cnt for _, cnt in cross_split_text_dups)
    total_qa_dups = sum(cnt for _, cnt in cross_split_qa_dups)

    issues: list[str] = []
    for label, count in (
        ("train vs eval_id signature overlap", ov_tr_eid),
        ("train vs eval_ood signature overlap", ov_tr_ood),
        ("train vs calibration signature overlap", ov_tr_cal),
        ("eval_id vs eval_ood signature overlap", ov_eid_ood),
        ("eval_id vs calibration signature overlap", ov_eid_cal),
        ("eval_ood vs calibration signature overlap", ov_ood_cal),
        ("train vs eval_ood combo_key leakage", ood_leak_train),
        ("eval_id vs eval_ood combo_key leakage", ood_leak_eid),
        ("eval_ood vs calibration combo_key leakage", ood_leak_cal),
        ("train vs calibration combo_key overlap", tr_cal_ck),
        ("eval_id vs calibration combo_key overlap", eid_cal_ck),
        ("train vs calibration triple overlap", tr_cal_triples),
        ("eval_id vs calibration triple overlap", eid_cal_triples),
        *cross_split_text_dups,
        *cross_split_qa_dups,
    ):
        if count > 0:
            issues.append(f"{label}: {count}")

    if missing_atoms:
        issues.append(f"eval_ood atomic concepts missing from train: {list(missing_atoms)}")
    if not math.isclose(alpha, cfg_alpha, rel_tol=1e-9, abs_tol=1e-12):
        issues.append(f"conformal_alpha {alpha} != expected config value {cfg_alpha}")
    if iso_count != len(all_pairs):
        failed = len(all_pairs) - iso_count
        issues.append(f"bilingual graph isomorphism failed on {failed}/{len(all_pairs)} pairs")
    if mlc_oov_leaks > 0:
        issues.append(f"MLC nonce OOV leakage count: {mlc_oov_leaks}")
    if mlc_nonce_overlap > 0:
        issues.append(f"MLC nonce cross-split overlap count: {mlc_nonce_overlap}")
    if placeholder_leaks > 0:
        issues.append(f"unrendered placeholder count: {placeholder_leaks}")

    if check_variation_bounds:
        v_lo, v_hi = variation_bounds
        if l13_examples and not (v_lo - 1e-9 <= l13_var <= v_hi + 1e-9):
            issues.append(
                f"level_1_to_3_variation_rate {l13_var:.4f} outside [{v_lo:.2f}, {v_hi:.2f}]"
            )
        if missing_var_types and len(l13_examples) >= 25:
            issues.append(f"missing natural variation types: {list(missing_var_types)}")
        l0_count = sum(1 for ex in all_examples if ex.level == 0)
        if all_examples and (l0_count / len(all_examples)) <= 0.25:
            if not (v_lo - 1e-9 <= overall_var <= v_hi + 1e-9):
                issues.append(
                    f"overall_variation_rate {overall_var:.4f} outside [{v_lo:.2f}, {v_hi:.2f}]"
                )

    if check_unknown_bounds:
        u_lo, u_hi = unknown_bounds
        if cal_size >= 20 and not (u_lo - 1e-9 <= cal_unk <= u_hi + 1e-9):
            issues.append(
                f"calibration_unknown_rate {cal_unk:.4f} outside [{u_lo:.2f}, {u_hi:.2f}]"
            )
        if len(l3_non_cal) >= 20 and not (u_lo - 1e-9 <= l3_unk <= u_hi + 1e-9):
            issues.append(
                f"level_3_unknown_rate {l3_unk:.4f} outside [{u_lo:.2f}, {u_hi:.2f}]"
            )

    return SplitAuditReport(
        passed=(len(issues) == 0),
        train_eval_id_overlap=ov_tr_eid,
        train_eval_ood_overlap=ov_tr_ood,
        train_calibration_overlap=ov_tr_cal,
        eval_id_eval_ood_overlap=ov_eid_ood,
        eval_id_calibration_overlap=ov_eid_cal,
        eval_ood_calibration_overlap=ov_ood_cal,
        ood_combo_leakage_train=ood_leak_train,
        ood_combo_leakage_calibration=ood_leak_cal,
        train_calibration_combo_overlap=tr_cal_ck,
        missing_ood_atomic_concepts=missing_atoms,
        overall_variation_rate=overall_var,
        level_1_to_3_variation_rate=l13_var,
        split_variation_rates=split_var_rates,
        level_variation_rates=level_var_rates,
        variation_type_counts=var_counts,
        missing_variation_types=missing_var_types,
        calibration_size=cal_size,
        calibration_unknown_rate=cal_unk,
        level_3_unknown_rate=l3_unk,
        conformal_alpha=alpha,
        bilingual_pair_count=len(all_pairs),
        bilingual_isomorphic_count=iso_count,
        bilingual_isomorphism_rate=iso_rate,
        mlc_oov_leakage_count=mlc_oov_leaks,
        unrendered_placeholder_count=placeholder_leaks,
        issues=tuple(issues),
        ood_combo_leakage_eval_id=ood_leak_eid,
        eval_id_calibration_combo_overlap=eid_cal_ck,
        train_calibration_triple_overlap=tr_cal_triples,
        eval_id_calibration_triple_overlap=eid_cal_triples,
        cross_split_text_overlap=total_text_dups,
        cross_split_qa_overlap=total_qa_dups,
        mlc_nonce_overlap_count=mlc_nonce_overlap,
    )
