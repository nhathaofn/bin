"""Shared upsert SQL templates & idempotent seed loader for `base_knowledge.db`."""

from __future__ import annotations

import pathlib
from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from src.utils import json_dumps, json_loads, normalize_nfc, strip_vi_accents

if TYPE_CHECKING:
    from src.memory.store import MemoryStore

__all__ = [
    "UPSERT_CONCEPT_SQL",
    "UPSERT_CONCEPT_REL_SQL",
    "UPSERT_LEXICON_EN_SQL",
    "UPSERT_LEXICON_VI_SQL",
    "UPSERT_MORPHOLOGY_SQL",
    "UPSERT_CONSTRUCTION_SQL",
    "UPSERT_WRAPPER_SQL",
    "UPSERT_COLLOCATION_SQL",
    "load_seed_dir_impl",
]

UPSERT_CONCEPT_SQL = """
INSERT INTO main.concepts (
    concept_id, onto_type, parent_id, gloss_en, gloss_vi,
    vi_classifier, default_props_json, embed, status, created_tick
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(concept_id) DO UPDATE SET
    onto_type = excluded.onto_type,
    parent_id = excluded.parent_id,
    gloss_en = excluded.gloss_en,
    gloss_vi = excluded.gloss_vi,
    vi_classifier = excluded.vi_classifier,
    default_props_json = excluded.default_props_json,
    embed = COALESCE(excluded.embed, main.concepts.embed),
    status = excluded.status
"""

UPSERT_CONCEPT_REL_SQL = """
INSERT INTO main.concept_relations (src_id, rel_type, dst_id, weight, status)
VALUES (?, ?, ?, ?, ?)
ON CONFLICT(src_id, rel_type, dst_id) DO UPDATE SET
    weight = excluded.weight,
    status = excluded.status
"""

UPSERT_LEXICON_EN_SQL = """
INSERT INTO main.lexicon_en (
    surface, lemma, pos, concept_id, sense_rank, prior_prob,
    morph_features_json, status
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(surface, pos, concept_id) DO UPDATE SET
    lemma = excluded.lemma,
    sense_rank = excluded.sense_rank,
    prior_prob = excluded.prior_prob,
    morph_features_json = excluded.morph_features_json,
    status = excluded.status
"""

UPSERT_LEXICON_VI_SQL = """
INSERT INTO main.lexicon_vi (
    surface, surface_no_accent, pos, concept_id, classifier,
    sense_rank, prior_prob, is_compound, syllable_count,
    features_json, status
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(surface, pos, concept_id) DO UPDATE SET
    surface_no_accent = excluded.surface_no_accent,
    classifier = excluded.classifier,
    sense_rank = excluded.sense_rank,
    prior_prob = excluded.prior_prob,
    is_compound = excluded.is_compound,
    syllable_count = excluded.syllable_count,
    features_json = excluded.features_json,
    status = excluded.status
"""

UPSERT_MORPHOLOGY_SQL = """
INSERT INTO main.morphology_irregular (lang, lemma, pos, form_tag, inflected)
VALUES (?, ?, ?, ?, ?)
ON CONFLICT(lang, lemma, pos, form_tag) DO UPDATE SET
    inflected = excluded.inflected
"""

UPSERT_CONSTRUCTION_SQL = """
INSERT INTO main.constructions (
    construction_id, lang, intent, name, pattern_json,
    frame_template_json, priority, status, mdl_gain, usage_count
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(construction_id) DO UPDATE SET
    lang = excluded.lang,
    intent = excluded.intent,
    name = excluded.name,
    pattern_json = excluded.pattern_json,
    frame_template_json = excluded.frame_template_json,
    priority = excluded.priority,
    status = excluded.status,
    mdl_gain = excluded.mdl_gain
"""

UPSERT_WRAPPER_SQL = """
INSERT INTO main.pragmatic_wrappers (
    wrapper_id, lang, position, prefix_text, suffix_text,
    nuance_tag, nuance_vec_ref, allowed_intents_json, priority, status
)
VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(wrapper_id) DO UPDATE SET
    lang = excluded.lang,
    position = excluded.position,
    prefix_text = excluded.prefix_text,
    suffix_text = excluded.suffix_text,
    nuance_tag = excluded.nuance_tag,
    nuance_vec_ref = excluded.nuance_vec_ref,
    allowed_intents_json = excluded.allowed_intents_json,
    priority = excluded.priority,
    status = excluded.status
"""

UPSERT_COLLOCATION_SQL = """
INSERT INTO main.collocations (
    lang, head_id, dep_id, rel_type, surface_hint, score, status
)
VALUES (?, ?, ?, ?, ?, ?, ?)
ON CONFLICT(lang, head_id, dep_id, rel_type) DO UPDATE SET
    surface_hint = excluded.surface_hint,
    score = excluded.score,
    status = excluded.status
"""


def nfc_recursive(obj: Any) -> Any:
    """Recursively normalize strings and mapping keys to Unicode NFC."""
    if isinstance(obj, str):
        return normalize_nfc(obj)
    if isinstance(obj, (list, tuple)):
        return [nfc_recursive(x) for x in obj]
    if isinstance(obj, Mapping):
        return {normalize_nfc(str(k)): nfc_recursive(v) for k, v in obj.items()}
    return obj


def _read_seed_array(root: pathlib.Path, filename: str) -> list[dict[str, Any]]:
    fp = root / filename
    if not fp.is_file():
        raise FileNotFoundError(f"Required seed file not found: {fp}")
    data = json_loads(fp.read_text(encoding="utf-8"))
    if not isinstance(data, list):
        raise ValueError(f"Seed file {fp} must contain a top-level JSON array")
    return data


def load_seed_dir_impl(
    store: MemoryStore,
    seed_dir: str | pathlib.Path | None = None,
    *,
    validate_status: Any,
    validate_lang: Any,
    valid_wrapper_positions: frozenset[str],
) -> dict[str, int]:
    """Idempotently load all 8 seed JSON arrays into `base_knowledge.db` via `executemany`."""
    store._ensure_open()
    root = pathlib.Path(
        seed_dir if seed_dir is not None else store.paths_config.storage["seed_dir"]
    ).expanduser().resolve()

    concepts = _read_seed_array(root, "concepts.json")
    lex_en = _read_seed_array(root, "lexicon_en.json")
    lex_vi = _read_seed_array(root, "lexicon_vi.json")
    morph_en = _read_seed_array(root, "morphology_en.json")
    cx_en = _read_seed_array(root, "constructions_en.json")
    cx_vi = _read_seed_array(root, "constructions_vi.json")
    wrappers = _read_seed_array(root, "pragmatic_wrappers.json")
    collocs = _read_seed_array(root, "collocations.json")

    concept_rows: list[tuple[Any, ...]] = []
    rel_rows: list[tuple[Any, ...]] = []
    seen_relations: set[tuple[str, str, str]] = set()
    for item in concepts:
        cid = str(item["concept_id"])
        parent_id = str(item["parent_id"]) if item.get("parent_id") is not None else None
        raw_cls = item.get("vi_classifier")
        raw_props = item.get("default_props", ())
        if isinstance(raw_props, str):
            raw_props = json_loads(raw_props)
        props = [str(p) for p in raw_props]
        concept_rows.append(
            (
                cid,
                str(item["onto_type"]),
                parent_id,
                str(item.get("gloss_en", "")),
                normalize_nfc(str(item.get("gloss_vi", ""))),
                normalize_nfc(str(raw_cls)) if raw_cls is not None else None,
                json_dumps(props),
                store._coerce_embed(item.get("embed")),
                validate_status(str(item.get("status", "SEED"))),
                int(item.get("created_tick", 0)),
            )
        )
        if parent_id is not None:
            rk = (cid, "IS_A", parent_id)
            if rk not in seen_relations:
                seen_relations.add(rk)
                rel_rows.append((cid, "IS_A", parent_id, 1.0, "SEED"))
        for prop_id in props:
            rk = (cid, "HAS_PROP", prop_id)
            if rk not in seen_relations:
                seen_relations.add(rk)
                rel_rows.append((cid, "HAS_PROP", prop_id, 1.0, "SEED"))

    lex_en_rows: list[tuple[Any, ...]] = []
    for item in lex_en:
        mf = item.get("morph_features", {})
        if isinstance(mf, str):
            mf = json_loads(mf)
        lex_en_rows.append(
            (
                normalize_nfc(str(item["surface"])).strip().lower(),
                normalize_nfc(str(item["lemma"])).strip().lower(),
                str(item["pos"]),
                str(item["concept_id"]),
                int(item.get("sense_rank", 1)),
                float(item.get("prior_prob", 1.0)),
                json_dumps(dict(mf)),
                validate_status(str(item.get("status", "SEED"))),
            )
        )

    lex_vi_rows: list[tuple[Any, ...]] = []
    for item in lex_vi:
        surf = normalize_nfc(str(item["surface"])).strip().lower()
        raw_no_acc = item.get("surface_no_accent")
        no_acc = (
            strip_vi_accents(surf).lower()
            if raw_no_acc is None
            else strip_vi_accents(str(raw_no_acc)).strip().lower()
        )
        syllables = [tok for tok in surf.split() if tok]
        syl_cnt = (
            max(1, len(syllables))
            if item.get("syllable_count") is None
            else int(item["syllable_count"])
        )
        is_comp = (
            (1 if syl_cnt > 1 else 0)
            if item.get("is_compound") is None
            else int(bool(item["is_compound"]))
        )
        raw_cls = item.get("classifier")
        feats = item.get("features", {})
        if isinstance(feats, str):
            feats = json_loads(feats)
        lex_vi_rows.append(
            (
                surf,
                no_acc,
                str(item["pos"]),
                str(item["concept_id"]),
                normalize_nfc(str(raw_cls)) if raw_cls is not None else None,
                int(item.get("sense_rank", 1)),
                float(item.get("prior_prob", 1.0)),
                is_comp,
                syl_cnt,
                json_dumps(nfc_recursive(dict(feats))),
                validate_status(str(item.get("status", "SEED"))),
            )
        )

    morph_rows = [
        (
            str(item.get("lang", "EN")).upper(),
            str(item["lemma"]).strip().lower(),
            str(item["pos"]),
            str(item["form_tag"]),
            str(item["inflected"]).strip().lower(),
        )
        for item in morph_en
    ]

    cx_rows: list[tuple[Any, ...]] = []
    for item in (*cx_en, *cx_vi):
        pat = item["pattern"] if "pattern" in item else json_loads(item["pattern_json"])
        tmpl = (
            item["frame_template"]
            if "frame_template" in item
            else json_loads(item["frame_template_json"])
        )
        cx_rows.append(
            (
                str(item["construction_id"]),
                validate_lang(str(item["lang"])),
                str(item["intent"]),
                normalize_nfc(str(item["name"])),
                json_dumps(nfc_recursive(list(pat))),
                json_dumps(nfc_recursive(dict(tmpl))),
                float(item.get("priority", 1.0)),
                validate_status(str(item.get("status", "SEED"))),
                float(item.get("mdl_gain", 0.0)),
                int(item.get("usage_count", 0)),
            )
        )

    wrapper_rows: list[tuple[Any, ...]] = []
    for item in wrappers:
        pos_up = str(item["position"]).upper()
        if pos_up not in valid_wrapper_positions:
            raise ValueError(f"Invalid wrapper position {pos_up!r}")
        intents = (
            item.get("allowed_intents", ())
            if "allowed_intents" in item
            else json_loads(item.get("allowed_intents_json", "[]"))
        )
        wrapper_rows.append(
            (
                str(item["wrapper_id"]),
                validate_lang(str(item["lang"])),
                pos_up,
                normalize_nfc(str(item.get("prefix_text", ""))),
                normalize_nfc(str(item.get("suffix_text", ""))),
                str(item["nuance_tag"]),
                int(item.get("nuance_vec_ref", 0)),
                json_dumps([str(i) for i in intents]),
                float(item.get("priority", 1.0)),
                validate_status(str(item.get("status", "SEED"))),
            )
        )

    colloc_rows = [
        (
            validate_lang(str(item["lang"])),
            str(item["head_id"]),
            str(item["dep_id"]),
            str(item.get("rel_type", "COLLOC")),
            normalize_nfc(str(item.get("surface_hint", ""))),
            float(item.get("score", 1.0)),
            validate_status(str(item.get("status", "SEED"))),
        )
        for item in collocs
    ]

    with store.transaction():
        store.conn.executemany(UPSERT_CONCEPT_SQL, concept_rows)
        store.conn.executemany(UPSERT_CONCEPT_REL_SQL, rel_rows)
        store.conn.executemany(UPSERT_LEXICON_EN_SQL, lex_en_rows)
        store.conn.executemany(UPSERT_LEXICON_VI_SQL, lex_vi_rows)
        store.conn.executemany(UPSERT_MORPHOLOGY_SQL, morph_rows)
        store.conn.executemany(UPSERT_CONSTRUCTION_SQL, cx_rows)
        store.conn.executemany(UPSERT_WRAPPER_SQL, wrapper_rows)
        store.conn.executemany(UPSERT_COLLOCATION_SQL, colloc_rows)

    store._bump_graph_version()
    return {
        "concepts": len(concepts),
        "concept_relations": len(seen_relations),
        "lexicon_en": len(lex_en),
        "lexicon_vi": len(lex_vi),
        "morphology_irregular": len(morph_en),
        "constructions_en": len(cx_en),
        "constructions_vi": len(cx_vi),
        "constructions": len(cx_en) + len(cx_vi),
        "pragmatic_wrappers": len(wrappers),
        "collocations": len(collocs),
    }
