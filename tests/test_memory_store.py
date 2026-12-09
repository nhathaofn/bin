"""M1 unit tests for dual-SQLite WAL MemoryStore, hybrid retrieval, conflicts & seed integrity."""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import shutil
import sqlite3
import statistics
import threading
import time
import unicodedata
from concurrent.futures import ThreadPoolExecutor
from typing import Any

import numpy as np
import pytest

from src.config import ModelConfig, load_model_config
from src.memory import (
    ACTIVE_FACT_STATUSES,
    MULTI_VALUED_REL_TYPES,
    SCHEMA_VERSION,
    MemoryStore,
    RetrievedFact,
    load_schema_parts,
    normalize_vi_nfc,
    pack_embed,
    pack_logits,
    strip_vi_accents,
    unpack_embed,
    unpack_logits,
)
from src.representation.graph import EdgeType, Intent, is_arbitrary_var_name

ROOT = pathlib.Path(__file__).resolve().parent.parent
SEED_DIR = ROOT / "data" / "seed"

BASE_TABLES = frozenset(
    {
        "schema_meta",
        "concepts",
        "concept_relations",
        "lexicon_en",
        "lexicon_vi",
        "morphology_irregular",
        "semantic_facts",
        "constructions",
        "pragmatic_wrappers",
        "collocations",
        "induction_candidates",
    }
)
USER_TABLES = frozenset(
    {
        "schema_meta",
        "sessions",
        "working_turns",
        "episodes",
        "corrections",
        "replay_buffer",
    }
)


def _base_model_config() -> ModelConfig:
    return load_model_config(ROOT, use_local_override=False)


def _make_store(
    tmp_path: pathlib.Path,
    name: str = "store",
    *,
    model_config: ModelConfig | None = None,
    preset_name: str | None = None,
    read_only_packs: Any = (),
) -> MemoryStore:
    sub = tmp_path / name
    return MemoryStore(
        base_db_path=sub / "base_knowledge.db",
        user_db_path=sub / "user_memory.db",
        model_config=model_config or _base_model_config(),
        preset_name=preset_name,
        read_only_packs=read_only_packs,
    )


def _raw_tables(db_path: pathlib.Path) -> set[str]:
    conn = sqlite3.connect(str(db_path))
    try:
        rows = conn.execute(
            "SELECT name FROM sqlite_master WHERE type='table' AND name NOT LIKE 'sqlite_%'"
        ).fetchall()
        return {str(r[0]) for r in rows}
    finally:
        conn.close()


def _unit_vec(dim: int, index: int, value: float = 1.0) -> np.ndarray:
    v = np.zeros(dim, dtype=np.float32)
    v[index] = value
    return v


def _iter_strings(obj: Any) -> list[str]:
    out: list[str] = []
    if isinstance(obj, str):
        out.append(obj)
    elif isinstance(obj, list):
        for item in obj:
            out.extend(_iter_strings(item))
    elif isinstance(obj, dict):
        for k, v in obj.items():
            out.append(str(k))
            out.extend(_iter_strings(v))
    return out


# ---------------------------------------------------------------------------
# 1. Dual-DB WAL isolation & schema_meta
# ---------------------------------------------------------------------------


def test_schema_parts_and_dual_db_wal_isolation(tmp_path: pathlib.Path) -> None:
    base_sql, user_sql = load_schema_parts()
    assert "CREATE TABLE" in base_sql and "semantic_facts" in base_sql
    assert "CREATE TABLE" in user_sql and "replay_buffer" in user_sql

    # Paths with spaces must also work cleanly on Windows URI handling.
    spaced_dir = tmp_path / "dual db with spaces"
    base_path = spaced_dir / "base_knowledge.db"
    user_path = spaced_dir / "user_memory.db"

    with pytest.raises(ValueError, match="separate SQLite files"):
        MemoryStore(base_db_path=base_path, user_db_path=base_path, model_config=_base_model_config())

    with MemoryStore(
        base_db_path=base_path,
        user_db_path=user_path,
        model_config=_base_model_config(),
    ) as store:
        assert base_path.is_file()
        assert user_path.is_file()
        assert base_path.resolve() != user_path.resolve()

        # Both DBs use WAL journal mode and are attached via ATTACH DATABASE.
        assert store.get_journal_mode("base") == "wal"
        assert store.get_journal_mode("user") == "wal"

        db_list = {
            str(r[1]): pathlib.Path(str(r[2])).resolve()
            for r in store.conn.execute("PRAGMA database_list").fetchall()
            if r[2]
        }
        assert db_list["main"] == base_path.resolve()
        assert db_list["user_mem"] == user_path.resolve()

        # schema_meta(version) verified on both DBs with distinct db_role.
        assert store.get_schema_version("base") == SCHEMA_VERSION
        assert store.get_schema_version("user") == SCHEMA_VERSION
        base_meta = store.conn.execute("SELECT version, db_role FROM main.schema_meta").fetchone()
        user_meta = store.conn.execute("SELECT version, db_role FROM user_mem.schema_meta").fetchone()
        assert (int(base_meta[0]), str(base_meta[1])) == (1, "base_knowledge")
        assert (int(user_meta[0]), str(user_meta[1])) == (1, "user_memory")

        # Write Semantic + Procedural data to base_knowledge.db.
        store.upsert_concept("CONCEPT:cat", "ANIMAL", gloss_en="cat", gloss_vi="mèo", vi_classifier="con")
        store.add_semantic_fact("CONCEPT:cat", "AT_IN", "CONCEPT:box", fact_kind="TRANSIENT", valid_from_tick=1)

        # Write Working + Episodic private data to user_memory.db.
        store.upsert_session(
            "sess-1",
            current_tick=5,
            active_lang="VI",
            state_blob=b"\x01\x02\x03\x04",
            coref_table={"nó": "CONCEPT:cat"},
            metadata={"topic": "pets"},
        )
        cfg = _base_model_config()
        total_turns = cfg.memory.local_window_turns + 3
        for idx in range(total_turns):
            store.append_working_turn(
                "sess-1",
                "user" if idx % 2 == 0 else "assistant",
                "VI",
                f"lượt số {idx} con mèo",
                turn_graph={"intent": "ASSERT", "turn": idx},
                tick=idx,
            )
        recent = store.get_recent_turns("sess-1")
        assert len(recent) == cfg.memory.local_window_turns
        assert [t["turn_index"] for t in recent] == list(range(3, total_turns))
        assert recent[-1]["turn_graph"]["turn"] == total_turns - 1

        ep_id = store.add_episode(
            "VI",
            "Con me\u0300o \u1edf \u0111\u00e2u?",
            output_text="Con mèo ở trong hộp.",
            session_id="sess-1",
            tick=10,
            reward=1.0,
            trace={"hops": 1},
        )
        corr_id = store.add_correction(
            "VI",
            "Mèo trong hộp",
            "Con mèo ở trong hộp ạ.",
            session_id="sess-1",
            episode_id=ep_id,
            tick=11,
        )
        assert corr_id > 0
        logits = np.linspace(-1.0, 1.0, 12, dtype=np.float32).reshape(3, 4)
        store.add_replay_item(
            {"text": "private secret phrase XYZ-999"},
            episode_id=ep_id,
            bucket="correction",
            level=1,
            surprise_score=2.5,
            teacher_logits=logits,
            created_tick=11,
        )

        # Verify session, episode, correction reads.
        sess = store.get_session("sess-1")
        assert sess is not None and sess["coref_table"] == {"nó": "CONCEPT:cat"}
        assert sess["state_blob"] == b"\x01\x02\x03\x04"
        eps = store.get_episodes(session_id="sess-1")
        assert len(eps) == 1
        assert unicodedata.is_normalized("NFC", eps[0]["input_text"])
        assert len(store.get_corrections(lang="VI", applied=False)) == 1

    # Strict physical isolation: inspect each SQLite file independently.
    assert _raw_tables(base_path) == BASE_TABLES
    assert _raw_tables(user_path) == USER_TABLES
    assert (BASE_TABLES - {"schema_meta"}).isdisjoint(USER_TABLES - {"schema_meta"})

    raw_base = sqlite3.connect(str(base_path))
    try:
        assert raw_base.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert raw_base.execute("SELECT COUNT(*) FROM concepts").fetchone()[0] == 1
        assert raw_base.execute("SELECT COUNT(*) FROM semantic_facts").fetchone()[0] == 1
        for tbl in ("sessions", "working_turns", "episodes", "corrections", "replay_buffer"):
            with pytest.raises(sqlite3.OperationalError):
                raw_base.execute(f"SELECT * FROM {tbl}")
    finally:
        raw_base.close()

    # Confirm private user payload string does not leak anywhere in base_knowledge.db bytes.
    assert b"XYZ-999" not in base_path.read_bytes()

    raw_user = sqlite3.connect(str(user_path))
    try:
        assert raw_user.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
        assert raw_user.execute("SELECT COUNT(*) FROM sessions").fetchone()[0] == 1
        assert raw_user.execute("SELECT COUNT(*) FROM working_turns").fetchone()[0] == total_turns
        assert raw_user.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 1
        assert raw_user.execute("SELECT COUNT(*) FROM corrections").fetchone()[0] == 1
        assert raw_user.execute("SELECT COUNT(*) FROM replay_buffer").fetchone()[0] == 1
    finally:
        raw_user.close()


# ---------------------------------------------------------------------------
# 2. Read-only Knowledge Pack attach / read / write-guard / detach
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("use_snapshot_pack", [True, False])
def test_read_only_knowledge_pack_lifecycle(
    tmp_path: pathlib.Path,
    use_snapshot_pack: bool,
) -> None:
    cfg = _base_model_config()
    d_c = cfg.presets["bin-base"].concept_vec_dim
    pack_vec = _unit_vec(d_c, 7)

    pack_builder_dir = tmp_path / "pack_build"
    pack_base = pack_builder_dir / "pack_astronomy.db"
    with MemoryStore(
        base_db_path=pack_base,
        user_db_path=pack_builder_dir / "pack_user.db",
        model_config=cfg,
        preset_name="bin-base",
    ) as pack_store:
        pack_store.upsert_concept(
            "CONCEPT:nebula",
            "NATURE",
            parent_id="CONCEPT:sky",
            gloss_en="interstellar cloud",
            gloss_vi="tinh vân",
            vi_classifier="đám",
            embed=pack_vec,
        )
        pack_store.upsert_lexicon_en("nebula", "nebula", "NOUN", "CONCEPT:nebula", prior_prob=0.95)
        pack_store.upsert_lexicon_vi("tinh vân", "NOUN", "CONCEPT:nebula", classifier="đám", prior_prob=0.95)
        pack_store.add_semantic_fact(
            "CONCEPT:nebula",
            "AT_IN",
            "CONCEPT:galaxy",
            fact_kind="DEFINITIONAL",
            embed=pack_vec,
            source="pack",
        )
        pack_store.upsert_pragmatic_wrapper(
            "WRP_PACK_ASTRO",
            "VI",
            "SUFFIX",
            "wonder",
            suffix_text="nhỉ ơi",
            nuance_vec_ref=99,
            allowed_intents=["ASSERT"],
        )
        pack_store.upsert_collocation(
            "EN",
            "CONCEPT:nebula",
            "CONCEPT:bright",
            rel_type="HAS_PROP",
            surface_hint="bright nebula",
            score=2.5,
        )
        if use_snapshot_pack:
            pack_path = pack_store.safe_snapshot(tmp_path / "pack_astro_snap.db", which="base")
        else:
            pack_path = pack_base

    with _make_store(tmp_path, "main_store", preset_name="bin-base") as store:
        store.upsert_concept("CONCEPT:cat", "ANIMAL", gloss_en="cat", gloss_vi="mèo")
        store.add_semantic_fact(
            "CONCEPT:cat",
            "AT_IN",
            "CONCEPT:box",
            fact_kind="TRANSIENT",
            embed=_unit_vec(d_c, 0),
        )

        # Invalid/reserved aliases rejected.
        for bad_alias in ("main", "user_mem", "temp", "bad-alias", "1digit"):
            with pytest.raises(ValueError):
                store.attach_pack(pack_path, alias=bad_alias)

        alias = store.attach_pack(pack_path, alias="pack_astro")
        assert alias == "pack_astro"
        assert "pack_astro" in store.attached_packs
        assert store.get_schema_version("pack_astro") == SCHEMA_VERSION

        # Reads surface pack entries cleanly with source_db == "pack_astro".
        c = store.get_concept("CONCEPT:nebula")
        assert c is not None
        assert c["source_db"] == "pack_astro"
        assert c["gloss_vi"] == "tinh vân"
        assert store.get_concept("CONCEPT:nebula", include_packs=False) is None

        en_hits = store.lookup_lexicon_en("nebula")
        assert len(en_hits) == 1 and en_hits[0]["source_db"] == "pack_astro"
        assert store.lookup_lexicon_en("nebula", include_packs=False) == []

        vi_hits = store.lookup_lexicon_vi("tinh vân")
        assert len(vi_hits) == 1 and vi_hits[0]["source_db"] == "pack_astro"
        vi_no_acc = store.lookup_lexicon_vi("tinh van", allow_no_accent=True)
        assert len(vi_no_acc) == 1 and vi_no_acc[0]["match_kind"] == "no_accent"

        hop_hits = store.query_hop("CONCEPT:nebula", "AT_IN", direction="out")
        assert len(hop_hits) == 1
        assert hop_hits[0]["dst_id"] == "CONCEPT:galaxy"
        assert hop_hits[0]["source_db"] == "pack_astro"
        assert store.query_hop("CONCEPT:nebula", "AT_IN", include_packs=False) == []

        ret_hits = store.hybrid_retrieve(
            seed_entities=("CONCEPT:nebula",),
            query_embed=pack_vec,
            top_k=5,
        )
        assert ret_hits and ret_hits[0].src_id == "CONCEPT:nebula"
        assert ret_hits[0].source_db == "pack_astro"
        assert all(
            f.source_db == "main"
            for f in store.hybrid_retrieve(seed_entities=("CONCEPT:nebula",), include_packs=False)
        )

        # Direct writes to attached read-only pack MUST fail with sqlite3.OperationalError.
        with pytest.raises(sqlite3.OperationalError):
            store.conn.execute(
                'INSERT INTO "pack_astro".concepts (concept_id, onto_type) VALUES (?, ?)',
                ("CONCEPT:illegal", "ENTITY"),
            )
        with pytest.raises(sqlite3.OperationalError):
            store.conn.execute(
                'UPDATE "pack_astro".concepts SET gloss_en = ? WHERE concept_id = ?',
                ("mutated", "CONCEPT:nebula"),
            )
        with pytest.raises(sqlite3.OperationalError):
            store.conn.execute('DELETE FROM "pack_astro".semantic_facts')
        # Clear Python sqlite3's implicit transaction opened before the rejected RO-pack DML (CM-06).
        store.conn.rollback()

        # Detach removes pack from all queries and invalidates retrieval cache.
        store.detach_pack("pack_astro")
        assert "pack_astro" not in store.attached_packs
        assert store.get_concept("CONCEPT:nebula") is None
        assert store.lookup_lexicon_en("nebula") == []
        assert store.lookup_lexicon_vi("tinh vân") == []
        assert store.query_hop("CONCEPT:nebula", "AT_IN") == []
        ret_after = store.hybrid_retrieve(seed_entities=("CONCEPT:nebula",), query_embed=pack_vec)
        assert all(f.source_db == "main" and f.src_id != "CONCEPT:nebula" for f in ret_after)

        with pytest.raises(KeyError):
            store.detach_pack("pack_astro")

        # Auto-derived alias & missing file check.
        auto_alias = store.attach_pack(pack_path)
        assert auto_alias.startswith("pack_")
        store.detach_pack(auto_alias)
        with pytest.raises(FileNotFoundError):
            store.attach_pack(tmp_path / "does_not_exist.db")


# ---------------------------------------------------------------------------
# 3. embed BLOB helpers (pack_embed / unpack_embed) & table round-trip
# ---------------------------------------------------------------------------


def test_embed_blob_packing_validation_and_persistence(tmp_path: pathlib.Path) -> None:
    cfg = _base_model_config()
    d_base = cfg.presets["bin-base"].concept_vec_dim
    assert d_base == 64
    assert cfg.memory.retrieval.embed_storage_dtype == "float16"

    rng = np.random.default_rng(42)
    vec = rng.normal(loc=0.0, scale=0.75, size=(d_base,)).astype(np.float32)

    blob_fp16 = pack_embed(vec, dim=d_base, dtype="float16")
    assert isinstance(blob_fp16, bytes)
    assert len(blob_fp16) == 128

    # Active config default pack_embed respects whichever preset/dtype load_model_config() resolves
    # (never assumes model.local.yaml keeps active.preset == "bin-base").
    active_cfg = load_model_config(ROOT)
    active_dim = active_cfg.presets[active_cfg.active.preset].concept_vec_dim
    active_itemsize = 4 if active_cfg.memory.retrieval.embed_storage_dtype == "float32" else 2
    assert len(pack_embed(np.zeros(active_dim, dtype=np.float32))) == active_dim * active_itemsize

    unpacked = unpack_embed(blob_fp16, dim=d_base, dtype="float16")
    assert unpacked.shape == (64,)
    assert unpacked.dtype == np.float32
    np.testing.assert_allclose(unpacked, vec, rtol=1e-3, atol=2e-3)

    # bfloat16 and float32 storage dtypes also round-trip cleanly.
    blob_bf16 = pack_embed(vec, dim=d_base, dtype="bfloat16")
    assert len(blob_bf16) == 128
    np.testing.assert_allclose(
        unpack_embed(blob_bf16, dim=d_base, dtype="bfloat16"),
        vec,
        rtol=1e-2,
        atol=1e-2,
    )
    blob_fp32 = pack_embed(vec, dim=d_base, dtype="float32")
    assert len(blob_fp32) == 256
    np.testing.assert_array_equal(unpack_embed(blob_fp32, dim=d_base, dtype="float32"), vec)

    # Wrong dims rejected.
    for bad_vec in (
        np.zeros(63, dtype=np.float32),
        np.zeros(65, dtype=np.float32),
        np.zeros((1, 64), dtype=np.float32),
        np.zeros((8, 8), dtype=np.float32),
        np.array([True] * 64),
        np.zeros(64, dtype=np.complex64),
    ):
        with pytest.raises(ValueError):
            pack_embed(bad_vec, dim=64, dtype="float16")

    # NaN / Inf / float16 overflow rejected.
    for bad_val in (float("nan"), float("inf"), float("-inf"), 1e5, -1e5):
        v_bad = vec.copy()
        v_bad[3] = bad_val
        with pytest.raises(ValueError):
            pack_embed(v_bad, dim=64, dtype="float16")

    # Wrong byte lengths & raw NaN/Inf bytes rejected on unpack.
    for bad_blob in (b"", b"\x00" * 64, b"\x00" * 126, b"\x00" * 130):
        with pytest.raises(ValueError):
            unpack_embed(bad_blob, dim=64, dtype="float16")

    with pytest.raises(TypeError):
        unpack_embed("not-bytes", dim=64, dtype="float16")  # type: ignore[arg-type]

    nan_fp16 = np.zeros(64, dtype="<f2")
    nan_fp16[0] = np.float16("nan")
    with pytest.raises(ValueError, match="NaN or Inf"):
        unpack_embed(nan_fp16.tobytes(), dim=64, dtype="float16")

    inf_fp16 = np.zeros(64, dtype="<f2")
    inf_fp16[5] = np.float16("inf")
    with pytest.raises(ValueError, match="NaN or Inf"):
        unpack_embed(inf_fp16.tobytes(), dim=64, dtype="float16")

    # Store & reload in concepts, semantic_facts, and episodes.
    with _make_store(tmp_path, "embed_store", preset_name="bin-base") as store:
        store.upsert_concept("CONCEPT:apple", "FOOD", gloss_en="apple", gloss_vi="táo", embed=vec)
        res = store.add_semantic_fact(
            "CONCEPT:apple", "HAS_PROP", "CONCEPT:red", fact_kind="DEFINITIONAL", embed=blob_fp16
        )
        ep_id = store.add_episode("EN", "The apple is red.", output_text="OK.", embed=vec)

        c_row = store.get_concept("CONCEPT:apple")
        f_row = store.get_fact(res.fact_id)
        e_rows = store.get_episodes()
        assert c_row is not None and f_row is not None and len(e_rows) == 1
        assert e_rows[0]["episode_id"] == ep_id

        for stored_blob in (c_row["embed"], f_row["embed"], e_rows[0]["embed"]):
            assert isinstance(stored_blob, bytes)
            assert len(stored_blob) == 128
            np.testing.assert_allclose(store.unpack_embed(stored_blob), vec, rtol=1e-3, atol=2e-3)

        # Reject corrupted BLOB length on write.
        with pytest.raises(ValueError):
            store.upsert_concept("CONCEPT:bad", "FOOD", embed=b"\x00" * 16)

    # Preset-specific dim respected (`bin-nano` has concept_vec_dim=32 -> 64 bytes).
    with _make_store(tmp_path, "nano_store", preset_name="bin-nano") as nano:
        assert nano.concept_vec_dim == cfg.presets["bin-nano"].concept_vec_dim == 32
        assert len(nano.pack_embed(np.ones(32, dtype=np.float32))) == 64


# ---------------------------------------------------------------------------
# 4. replay_buffer, teacher_logits, induction_candidates.mdl_gain & wrappers
# ---------------------------------------------------------------------------


def test_replay_buffer_logits_mdl_gain_and_wrappers_crud(tmp_path: pathlib.Path) -> None:
    cfg = _base_model_config()
    with _make_store(tmp_path, "crud_store", preset_name="bin-base") as store:
        # Verify schema columns explicitly.
        rb_cols = {
            str(r[1]): str(r[2]).upper()
            for r in store.conn.execute("PRAGMA user_mem.table_info(replay_buffer)").fetchall()
        }
        assert rb_cols["surprise_score"] == "REAL"
        assert rb_cols["teacher_logits"] == "BLOB"

        ic_cols = {
            str(r[1]): str(r[2]).upper()
            for r in store.conn.execute("PRAGMA main.table_info(induction_candidates)").fetchall()
        }
        assert ic_cols["mdl_gain"] == "REAL"

        # pack_logits / unpack_logits round-trips (1D, 2D, 3D + fp16/bf16/fp32).
        rng = np.random.default_rng(123)
        for shape in ((7,), (4, 15), (2, 3, 5)):
            arr = rng.normal(0.0, 1.5, size=shape).astype(np.float32)
            blob, shape_str, dtype = pack_logits(arr, dtype="float16")
            restored = unpack_logits(blob, shape_str, dtype)
            assert restored.shape == shape
            assert restored.dtype == np.float32
            np.testing.assert_allclose(restored, arr, rtol=2e-3, atol=4e-3)

        with pytest.raises(ValueError):
            pack_logits(np.array([1.0, float("nan")], dtype=np.float32))
        with pytest.raises(ValueError):
            unpack_logits(b"\x00" * 4, "2,3", "float16")

        # Replay buffer priority uses replay_priority_alpha & correction_priority_boost from config.
        logits_a = rng.normal(0.0, 1.0, size=(3, 8)).astype(np.float32)
        packed_b = pack_logits(logits_a * -0.5, dtype="bfloat16")
        id_new = store.add_replay_item(
            {"src": "Con mèo ở đây"},
            bucket="new",
            level=1,
            surprise_score=4.0,
            teacher_logits=logits_a,
            created_tick=1,
        )
        id_corr = store.add_replay_item(
            {"src": "Con mèo ở đây ạ"},
            bucket="correction",
            level=1,
            surprise_score=4.0,
            teacher_logits=packed_b,
            created_tick=2,
        )
        items = store.get_replay_items(level=1)
        assert [it["item_id"] for it in items] == [id_corr, id_new]
        expected_base = (4.0 + 1e-6) ** cfg.memory.replay_priority_alpha
        assert math.isclose(items[1]["priority"], expected_base, rel_tol=1e-6)
        assert math.isclose(
            items[0]["priority"],
            expected_base * cfg.memory.correction_priority_boost,
            rel_tol=1e-6,
        )
        assert math.isclose(items[0]["surprise_score"], 4.0)
        unpacked_corr = unpack_logits(
            items[0]["teacher_logits"],
            items[0]["teacher_logits_shape"],
            items[0]["teacher_logits_dtype"],
        )
        np.testing.assert_allclose(unpacked_corr, logits_a * -0.5, rtol=1e-2, atol=2e-2)

        # induction_candidates.mdl_gain REAL ordering.
        c_low = store.add_induction_candidate(
            "VI", "ASSERT", [{"kind": "literal", "text": "a"}], mdl_gain=1.25, match_count=3
        )
        c_high = store.add_induction_candidate(
            "VI", "ASSERT", [{"kind": "literal", "text": "b"}], mdl_gain=9.75, match_count=5
        )
        listed = store.list_induction_candidates(lang="VI")
        assert [c["candidate_id"] for c in listed] == [c_high, c_low]
        assert math.isclose(listed[0]["mdl_gain"], 9.75)
        assert math.isclose(listed[1]["mdl_gain"], 1.25)

        # pragmatic_wrappers CRUD + NFD->NFC normalization + idempotent upsert.
        store.upsert_pragmatic_wrapper(
            "W_VI_PRE", "VI", "PREFIX", "polite", prefix_text="da\u0323", nuance_vec_ref=1,
            allowed_intents=["ASSERT", "ASK_WH"], priority=1.5,
        )
        store.upsert_pragmatic_wrapper(
            "W_VI_SUF", "VI", "SUFFIX", "polite", suffix_text="a\u0323", nuance_vec_ref=2,
            allowed_intents=["ASSERT"], priority=1.0,
        )
        store.upsert_pragmatic_wrapper(
            "W_VI_CIR", "VI", "CIRCUMFIX", "very_polite", prefix_text="dạ", suffix_text="ạ",
            nuance_vec_ref=3, allowed_intents=["ASSERT"], priority=2.0,
        )
        # Update existing wrapper in place (no duplicate row).
        store.upsert_pragmatic_wrapper(
            "W_VI_SUF", "VI", "SUFFIX", "polite_soft", suffix_text="ạ", nuance_vec_ref=2,
            allowed_intents=["ASSERT", "ACK"], priority=1.2,
        )
        vi_wrps = store.get_pragmatic_wrappers(lang="VI")
        assert [w["wrapper_id"] for w in vi_wrps] == ["W_VI_CIR", "W_VI_PRE", "W_VI_SUF"]
        assert unicodedata.is_normalized("NFC", vi_wrps[1]["prefix_text"])
        assert vi_wrps[1]["prefix_text"] == "dạ"
        assert vi_wrps[2]["nuance_tag"] == "polite_soft"
        assert vi_wrps[2]["allowed_intents"] == ["ASSERT", "ACK"]
        assert len(store.get_pragmatic_wrappers(lang="VI", position="CIRCUMFIX")) == 1
        assert len(store.get_pragmatic_wrappers(nuance_tag="polite_soft")) == 1

        # Vietnamese helper sanity (`đ -> d`, `Đ -> D`).
        assert normalize_vi_nfc("me\u0300o") == "mèo"
        assert strip_vi_accents("Đồng hồ đẹp") == "Dong ho dep"


# ---------------------------------------------------------------------------
# 5. Conflict resolution: TRANSIENT vs DEFINITIONAL
# ---------------------------------------------------------------------------


def test_conflict_resolution_transient_and_definitional(tmp_path: pathlib.Path) -> None:
    with _make_store(tmp_path, "conflicts") as store:
        # TRANSIENT: (cat, AT_IN, box) @ tick 1 -> identical re-insert -> (cat, AT_IN, kitchen) @ tick 5.
        r1 = store.add_semantic_fact(
            "CONCEPT:cat", "AT_IN", "CONCEPT:box", fact_kind="TRANSIENT", valid_from_tick=1
        )
        assert r1.action == "inserted"
        assert r1.superseded_ids == ()

        r1_dup = store.add_semantic_fact(
            "CONCEPT:cat", "AT_IN", "CONCEPT:box", fact_kind="TRANSIENT", valid_from_tick=3
        )
        assert r1_dup.action == "unchanged"
        assert r1_dup.fact_id == r1.fact_id
        assert len(store.get_active_facts(src_id="CONCEPT:cat", active_only=False)) == 1

        r2 = store.add_semantic_fact(
            "CONCEPT:cat", "AT_IN", "CONCEPT:kitchen", fact_kind="TRANSIENT", valid_from_tick=5
        )
        assert r2.action == "superseded"
        assert r2.superseded_ids == (r1.fact_id,)
        assert r2.conflict_ids == ()

        old_row = store.get_fact(r1.fact_id)
        new_row = store.get_fact(r2.fact_id)
        assert old_row is not None and old_row["valid_to_tick"] == 5 and old_row["conflict_flag"] == 0
        assert new_row is not None and new_row["valid_to_tick"] is None and new_row["conflict_flag"] == 0

        active = store.get_active_facts(src_id="CONCEPT:cat", rel_type="AT_IN", active_only=True)
        assert [f["dst_id"] for f in active] == ["CONCEPT:kitchen"]
        hist = store.get_active_facts(src_id="CONCEPT:cat", rel_type="AT_IN", active_only=False)
        assert {f["dst_id"] for f in hist} == {"CONCEPT:box", "CONCEPT:kitchen"}

        # DEFINITIONAL value conflict: (cat, IS_A, mammal) vs (cat, IS_A, fish).
        d1 = store.add_semantic_fact(
            "CONCEPT:cat", "IS_A", "CONCEPT:mammal", fact_kind="DEFINITIONAL", valid_from_tick=1
        )
        assert d1.action == "inserted"
        d1_dup = store.add_semantic_fact(
            "CONCEPT:cat", "IS_A", "CONCEPT:mammal", fact_kind="DEFINITIONAL", valid_from_tick=2
        )
        assert d1_dup.action == "unchanged" and d1_dup.fact_id == d1.fact_id

        d2 = store.add_semantic_fact(
            "CONCEPT:cat", "IS_A", "CONCEPT:fish", fact_kind="DEFINITIONAL", valid_from_tick=4
        )
        assert d2.action == "conflict"
        assert d2.conflict_ids == (d1.fact_id,)
        assert d2.conflict_group == "CONCEPT:cat|IS_A"

        def_active = store.get_active_facts(src_id="CONCEPT:cat", rel_type="IS_A", active_only=True)
        assert len(def_active) == 2
        assert all(f["valid_to_tick"] is None for f in def_active)
        assert all(f["conflict_flag"] == 1 for f in def_active)
        assert {f["conflict_group"] for f in def_active} == {"CONCEPT:cat|IS_A"}

        # DEFINITIONAL polarity conflict: (bird, CAN_PROP, fly, +1) vs (-1) (even with exclusive=False).
        p1 = store.add_semantic_fact(
            "CONCEPT:bird", "CAN_PROP", "CONCEPT:fly", fact_kind="DEFINITIONAL", polarity=1, exclusive=False
        )
        p2 = store.add_semantic_fact(
            "CONCEPT:bird", "CAN_PROP", "CONCEPT:fly", fact_kind="DEFINITIONAL", polarity=-1, exclusive=False
        )
        assert p1.action == "inserted"
        assert p2.action == "conflict"
        assert p2.conflict_ids == (p1.fact_id,)
        assert p2.conflict_group == "CONCEPT:bird|CAN_PROP|CONCEPT:fly"

        bird_conflicts = store.get_conflicting_facts(
            conflict_group="CONCEPT:bird|CAN_PROP|CONCEPT:fly"
        )
        assert len(bird_conflicts) == 2
        assert {f["polarity"] for f in bird_conflicts} == {-1, 1}
        assert all(f["valid_to_tick"] is None and f["conflict_flag"] == 1 for f in bird_conflicts)

        # Non-exclusive DEFINITIONAL multi-value properties do NOT conflict.
        np1 = store.add_semantic_fact(
            "CONCEPT:cat", "HAS_PROP", "CONCEPT:furry", fact_kind="DEFINITIONAL", exclusive=False
        )
        np2 = store.add_semantic_fact(
            "CONCEPT:cat", "HAS_PROP", "CONCEPT:small", fact_kind="DEFINITIONAL", exclusive=False
        )
        assert np1.action == "inserted" and np2.action == "inserted"
        assert store.get_conflicting_facts(conflict_group="CONCEPT:cat|HAS_PROP") == []


# ---------------------------------------------------------------------------
# 6. Induction candidate queue: CANDIDATE -> VERIFIED / REJECTED
# ---------------------------------------------------------------------------


def test_induction_candidate_verification_gates_and_force(tmp_path: pathlib.Path) -> None:
    cfg = _base_model_config()
    min_count = cfg.memory.formula_induction_min_count
    min_acc = cfg.memory.formula_auto_verify_accuracy
    min_samples = cfg.memory.formula_auto_verify_samples
    sample_pat = [{"kind": "slot", "role": "THEME", "pos": "NP", "optional": False}]
    sample_tmpl = {"required_roles": ["THEME"], "optional_roles": [], "punctuation": "."}

    with _make_store(tmp_path, "ind_default", model_config=cfg) as store:
        bad_cases = [
            (
                "low_count",
                dict(match_count=min_count - 1, mdl_gain=2.5, conflicts=0, roundtrip_acc=min_acc, roundtrip_samples=min_samples),
            ),
            (
                "zero_mdl",
                dict(match_count=min_count, mdl_gain=0.0, conflicts=0, roundtrip_acc=min_acc, roundtrip_samples=min_samples),
            ),
            (
                "neg_mdl",
                dict(match_count=min_count, mdl_gain=-0.5, conflicts=0, roundtrip_acc=min_acc, roundtrip_samples=min_samples),
            ),
            (
                "has_conflict",
                dict(match_count=min_count, mdl_gain=2.5, conflicts=1, roundtrip_acc=min_acc, roundtrip_samples=min_samples),
            ),
            (
                "none_acc",
                dict(match_count=min_count, mdl_gain=2.5, conflicts=0, roundtrip_acc=None, roundtrip_samples=min_samples),
            ),
            (
                "low_acc",
                dict(match_count=min_count, mdl_gain=2.5, conflicts=0, roundtrip_acc=max(0.0, min_acc - 0.01), roundtrip_samples=min_samples),
            ),
            (
                "low_samples",
                dict(match_count=min_count, mdl_gain=2.5, conflicts=0, roundtrip_acc=min_acc, roundtrip_samples=min_samples - 1),
            ),
        ]
        bad_ids: dict[str, int] = {}
        for label, kwargs in bad_cases:
            cid = store.add_induction_candidate(
                "VI", "ASSERT", sample_pat, frame_template=sample_tmpl, **kwargs
            )
            bad_ids[label] = cid
            with pytest.raises(ValueError, match="failed verification gate"):
                store.verify_induction_candidate(cid)

        # Failed verifications must leave zero promoted constructions.
        assert store.get_constructions(status="VERIFIED") == []
        assert len(store.list_induction_candidates(status="CANDIDATE")) == len(bad_cases)

        # Valid candidate exactly at config thresholds promotes atomically.
        good_id = store.add_induction_candidate(
            "VI",
            "ASSERT",
            sample_pat,
            frame_template=sample_tmpl,
            match_count=min_count,
            mdl_gain=3.4,
            conflicts=0,
            roundtrip_acc=min_acc,
            roundtrip_samples=min_samples,
            sample_sentences=["Con mèo ngủ."],
        )
        cx_id = store.verify_induction_candidate(good_id, updated_tick=42)
        cx = store.get_construction(cx_id)
        assert cx is not None
        assert cx["status"] == "VERIFIED"
        assert cx["lang"] == "VI" and cx["intent"] == "ASSERT"
        assert cx["pattern"] == sample_pat
        assert math.isclose(cx["mdl_gain"], 3.4)

        verified_rows = store.list_induction_candidates(status="VERIFIED")
        assert len(verified_rows) == 1
        assert verified_rows[0]["promoted_construction_id"] == cx_id
        assert verified_rows[0]["roundtrip_samples"] == min_samples
        assert verified_rows[0]["updated_tick"] == 42

        # Double verify & rejecting an already-VERIFIED candidate (M8) rejected.
        with pytest.raises(ValueError, match="already VERIFIED"):
            store.verify_induction_candidate(good_id)
        with pytest.raises(ValueError, match="VERIFIED"):
            store.reject_induction_candidate(good_id, updated_tick=43)

        # REJECTED flow + manual force=True override on both low_count and REJECTED.
        store.reject_induction_candidate(bad_ids["has_conflict"], updated_tick=50)
        rej = store.list_induction_candidates(status="REJECTED")
        assert [r["candidate_id"] for r in rej] == [bad_ids["has_conflict"]]
        with pytest.raises(ValueError, match="REJECTED"):
            store.verify_induction_candidate(bad_ids["has_conflict"])

        forced_cx_1 = store.verify_induction_candidate(
            bad_ids["low_count"], construction_id="CX_VI_MANUAL_1", force=True, updated_tick=51
        )
        forced_cx_2 = store.verify_induction_candidate(
            bad_ids["has_conflict"], construction_id="CX_VI_MANUAL_2", force=True, updated_tick=52
        )
        assert forced_cx_1 == "CX_VI_MANUAL_1"
        assert forced_cx_2 == "CX_VI_MANUAL_2"
        assert store.get_construction("CX_VI_MANUAL_1")["status"] == "VERIFIED"  # type: ignore[index]
        assert store.get_construction("CX_VI_MANUAL_2")["status"] == "VERIFIED"  # type: ignore[index]

    # Prove thresholds (incl. formula_auto_verify_samples) come from ModelConfig (NOT hardcoded).
    stricter_mem = dataclasses.replace(
        cfg.memory,
        formula_induction_min_count=min_count + 5,
        formula_auto_verify_accuracy=min(0.999, min_acc + 0.04),
        formula_auto_verify_samples=min_samples + 10,
    )
    stricter_cfg = dataclasses.replace(cfg, memory=stricter_mem)
    with _make_store(tmp_path, "ind_strict", model_config=stricter_cfg) as strict_store:
        borderline = strict_store.add_induction_candidate(
            "EN",
            "ASSERT",
            sample_pat,
            frame_template=sample_tmpl,
            match_count=min_count,
            mdl_gain=2.0,
            conflicts=0,
            roundtrip_acc=min_acc,
            roundtrip_samples=min_samples,
        )
        with pytest.raises(ValueError, match="failed verification gate"):
            strict_store.verify_induction_candidate(borderline)

        only_samples_short = strict_store.add_induction_candidate(
            "EN",
            "ASSERT",
            sample_pat,
            frame_template=sample_tmpl,
            match_count=min_count + 5,
            mdl_gain=2.0,
            conflicts=0,
            roundtrip_acc=0.999,
            roundtrip_samples=min_samples,
        )
        with pytest.raises(ValueError, match="roundtrip_samples"):
            strict_store.verify_induction_candidate(only_samples_short)


# ---------------------------------------------------------------------------
# 7. query_hop (out / in / both, active-only vs historical, ontology)
# ---------------------------------------------------------------------------


def test_query_hop_directions_history_and_ontology(tmp_path: pathlib.Path) -> None:
    with _make_store(tmp_path, "hops") as store:
        store.add_semantic_fact("CONCEPT:key", "AT_IN", "CONCEPT:bag", fact_kind="TRANSIENT", valid_from_tick=1)
        store.add_semantic_fact("CONCEPT:key", "AT_IN", "CONCEPT:box", fact_kind="TRANSIENT", valid_from_tick=2)
        store.add_semantic_fact("CONCEPT:box", "AT_IN", "CONCEPT:kitchen", fact_kind="TRANSIENT", valid_from_tick=2)
        store.add_semantic_fact("CONCEPT:box", "HAS_PROP", "CONCEPT:red", fact_kind="DEFINITIONAL", exclusive=False)
        store.add_concept_relation("CONCEPT:box", "IS_A", "CONCEPT:container")

        out_all = store.query_hop("CONCEPT:box", direction="out")
        assert {(r["rel_type"], r["dst_id"]) for r in out_all} == {
            ("AT_IN", "CONCEPT:kitchen"),
            ("HAS_PROP", "CONCEPT:red"),
        }
        out_at = store.query_hop("CONCEPT:box", "AT_IN", direction="out")
        assert [r["dst_id"] for r in out_at] == ["CONCEPT:kitchen"]

        in_box = store.query_hop("CONCEPT:box", "AT_IN", direction="in")
        assert [r["src_id"] for r in in_box] == ["CONCEPT:key"]

        both_box = store.query_hop("CONCEPT:box", "AT_IN", direction="both")
        assert {(r["src_id"], r["dst_id"]) for r in both_box} == {
            ("CONCEPT:key", "CONCEPT:box"),
            ("CONCEPT:box", "CONCEPT:kitchen"),
        }
        assert len(store.query_hop("CONCEPT:box", "AT_IN", direction="both", limit=1)) == 1

        # Historical vs active-only on key -> bag (superseded) vs box (active).
        assert [r["dst_id"] for r in store.query_hop("CONCEPT:key", "AT_IN", active_only=True)] == ["CONCEPT:box"]
        assert {
            r["dst_id"] for r in store.query_hop("CONCEPT:key", "AT_IN", active_only=False)
        } == {"CONCEPT:bag", "CONCEPT:box"}

        # Ontology inclusion toggle.
        with_ont = store.query_hop("CONCEPT:box", "IS_A", direction="out", include_ontology=True)
        assert len(with_ont) == 1 and with_ont[0]["dst_id"] == "CONCEPT:container"
        assert store.query_hop("CONCEPT:box", "IS_A", direction="out", include_ontology=False) == []

        with pytest.raises(ValueError):
            store.query_hop("CONCEPT:box", direction="sideways")


# ---------------------------------------------------------------------------
# 8. hybrid_retrieve: config weights, 2/3/4-hop in 1,000+ facts, vector & <5ms
# ---------------------------------------------------------------------------


def test_hybrid_retrieve_respects_config_weights_and_ppr_params(tmp_path: pathlib.Path) -> None:
    cfg = _base_model_config()
    d_c = cfg.presets["bin-base"].concept_vec_dim
    q = _unit_vec(d_c, 0)
    ortho = _unit_vec(d_c, 1)

    vec_heavy_cfg = dataclasses.replace(
        cfg,
        memory=dataclasses.replace(
            cfg.memory,
            retrieval=dataclasses.replace(
                cfg.memory.retrieval, vector_weight=0.9, ppr_weight=0.1, initial_topk=3
            ),
        ),
    )
    ppr_heavy_cfg = dataclasses.replace(
        cfg,
        memory=dataclasses.replace(
            cfg.memory,
            retrieval=dataclasses.replace(
                cfg.memory.retrieval, vector_weight=0.1, ppr_weight=0.9, initial_topk=2
            ),
        ),
    )

    for label, custom_cfg, expected_top_src, expected_top_score in (
        ("vec_heavy", vec_heavy_cfg, "CONCEPT:sem_match", 0.9),
        ("ppr_heavy", ppr_heavy_cfg, "CONCEPT:seed_ent", 0.9),
    ):
        with _make_store(tmp_path, label, model_config=custom_cfg, preset_name="bin-base") as store:
            store.add_semantic_fact("CONCEPT:sem_match", "REL", "CONCEPT:target_v", embed=q, exclusive=False)
            store.add_semantic_fact("CONCEPT:seed_ent", "REL", "CONCEPT:target_p", embed=ortho, exclusive=False)
            store.add_semantic_fact("CONCEPT:noise_1", "REL", "CONCEPT:noise_2", embed=ortho, exclusive=False)
            store.add_semantic_fact("CONCEPT:noise_3", "REL", "CONCEPT:noise_4", embed=ortho, exclusive=False)

            # Default top_k reads initial_topk from config.
            hits = store.hybrid_retrieve(seed_entities=("CONCEPT:seed_ent",), query_embed=q)
            assert len(hits) == custom_cfg.memory.retrieval.initial_topk
            assert hits[0].src_id == expected_top_src
            assert hits[0].score == pytest.approx(expected_top_score, abs=1e-3)
            for h in hits:
                expected = (
                    custom_cfg.memory.retrieval.vector_weight * h.vector_score
                    + custom_cfg.memory.retrieval.ppr_weight * h.ppr_score
                )
                assert h.score == pytest.approx(expected, abs=1e-5)

            # Pure vector recall with no seed entities lifts semantic match cleanly.
            vec_only = store.hybrid_retrieve(seed_entities=(), query_embed=q, top_k=2)
            assert vec_only[0].src_id == "CONCEPT:sem_match"
            assert vec_only[0].vector_score == pytest.approx(1.0, abs=1e-3)
            assert vec_only[0].ppr_score == 0.0

    # Verify ppr_damping and ppr_iters come from config (affect 3-hop tail score).
    low_damp_cfg = dataclasses.replace(
        cfg,
        memory=dataclasses.replace(
            cfg.memory,
            retrieval=dataclasses.replace(cfg.memory.retrieval, ppr_damping=0.2, ppr_iters=15),
        ),
    )
    high_damp_cfg = dataclasses.replace(
        cfg,
        memory=dataclasses.replace(
            cfg.memory,
            retrieval=dataclasses.replace(cfg.memory.retrieval, ppr_damping=0.85, ppr_iters=15),
        ),
    )
    tail_scores: list[float] = []
    for label, custom_cfg in (("low_damp", low_damp_cfg), ("high_damp", high_damp_cfg)):
        with _make_store(tmp_path, label, model_config=custom_cfg, preset_name="bin-base") as store:
            store.add_semantic_fact("N0", "LINK", "N1", exclusive=False)
            store.add_semantic_fact("N1", "LINK", "N2", exclusive=False)
            store.add_semantic_fact("N2", "LINK", "N3", exclusive=False)
            hits = store.hybrid_retrieve(seed_entities=("N0",), top_k=10)
            by_pair = {(h.src_id, h.dst_id): h.ppr_score for h in hits}
            tail_scores.append(by_pair[("N2", "N3")])
    assert tail_scores[1] > tail_scores[0] * 2.0

    one_iter_cfg = dataclasses.replace(
        cfg,
        memory=dataclasses.replace(
            cfg.memory,
            retrieval=dataclasses.replace(cfg.memory.retrieval, ppr_damping=0.6, ppr_iters=1),
        ),
    )
    with _make_store(tmp_path, "one_iter", model_config=one_iter_cfg, preset_name="bin-base") as store:
        store.add_semantic_fact("N0", "LINK", "N1", exclusive=False)
        store.add_semantic_fact("N1", "LINK", "N2", exclusive=False)
        store.add_semantic_fact("N2", "LINK", "N3", exclusive=False)
        hits = store.hybrid_retrieve(seed_entities=("N0",), top_k=10)
        by_pair = {(h.src_id, h.dst_id): h.ppr_score for h in hits}
        assert by_pair[("N2", "N3")] == 0.0


def test_hybrid_retrieve_multihop_1200_distractors_and_latency_benchmark(
    tmp_path: pathlib.Path,
) -> None:
    cfg = _base_model_config()
    d_c = cfg.presets["bin-base"].concept_vec_dim
    rng = np.random.default_rng(2026)

    with _make_store(tmp_path, "bench_1200", model_config=cfg, preset_name="bin-base") as store:
        # Bulk-insert 1,200 distractor facts with fp16 128-byte embed BLOBs (plus 1 superseded fact).
        distractor_rows: list[tuple[Any, ...]] = []
        n_distractors = 1200
        n_nodes = 400
        raw_embeds = rng.normal(0.0, 1.0, size=(n_distractors, d_c)).astype(np.float32)
        # Keep index 0 strictly near zero so we can test pure semantic lift deterministically.
        raw_embeds[:, 0] = 0.0
        for i in range(n_distractors):
            u = f"DIST:{i % n_nodes}"
            v = f"DIST:{(i * 7 + 13) % n_nodes}"
            if u == v:
                v = f"DIST:{(i + 1) % n_nodes}"
            blob = pack_embed(raw_embeds[i], dim=d_c, dtype="float16")
            distractor_rows.append(
                (u, "NEAR", v, "DEFINITIONAL", 1, 1.0, 0, None, 0, None, "bench", "VERIFIED", blob, "{}")
            )
        with store.conn:
            store.conn.executemany(
                """
                INSERT INTO main.semantic_facts (
                    src_id, rel_type, dst_id, fact_kind, polarity, confidence,
                    valid_from_tick, valid_to_tick, conflict_flag, conflict_group,
                    source, status, embed, metadata_json
                )
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                """,
                distractor_rows,
            )

        # Insert 2-hop, 3-hop, and 4-hop chains (plus connect 4-hop start lightly to distractor graph).
        chain_2 = [("C2_0", "AT_IN", "C2_1"), ("C2_1", "AT_IN", "C2_2")]
        chain_3 = [
            ("C3_0", "AT_IN", "C3_1"),
            ("C3_1", "AT_IN", "C3_2"),
            ("C3_2", "LOCKED_BY", "C3_3"),
        ]
        chain_4 = [
            ("C4_0", "AT_IN", "C4_1"),
            ("C4_1", "AT_IN", "C4_2"),
            ("C4_2", "PART_OF", "C4_3"),
            ("C4_3", "OWNED_BY", "C4_4"),
        ]
        neutral_emb = _unit_vec(d_c, 2)
        for src, rel, dst in (*chain_2, *chain_3, *chain_4):
            store.add_semantic_fact(src, rel, dst, fact_kind="DEFINITIONAL", embed=neutral_emb, exclusive=False)

        # Also add a disconnected semantically-aligned fact (index 0) and a superseded transient fact.
        semantic_query = _unit_vec(d_c, 0)
        store.add_semantic_fact(
            "SEM_SRC", "HAS_PROP", "SEM_DST", fact_kind="DEFINITIONAL", embed=semantic_query, exclusive=False
        )
        store.add_semantic_fact("HIST_CAT", "AT_IN", "HIST_OLD_BOX", fact_kind="TRANSIENT", valid_from_tick=1)
        store.add_semantic_fact("HIST_CAT", "AT_IN", "HIST_NEW_ROOM", fact_kind="TRANSIENT", valid_from_tick=5)

        total_active = store.conn.execute(
            "SELECT COUNT(*) FROM main.semantic_facts WHERE valid_to_tick IS NULL"
        ).fetchone()[0]
        assert total_active >= 1210

        # 2-hop chain completely retrieved.
        h2 = store.hybrid_retrieve(seed_entities=("C2_0",), top_k=cfg.memory.retrieval.initial_topk)
        pairs_2 = {(f.src_id, f.rel_type, f.dst_id) for f in h2}
        assert set(chain_2).issubset(pairs_2)

        # 3-hop chain bridge & target retrieved.
        h3 = store.hybrid_retrieve(seed_entities=("C3_0",), top_k=cfg.memory.retrieval.initial_topk)
        pairs_3 = {(f.src_id, f.rel_type, f.dst_id) for f in h3}
        assert set(chain_3).issubset(pairs_3)

        # 4-hop chain bridge & target retrieved (both single-seed and endpoint-seeded).
        h4_single = store.hybrid_retrieve(seed_entities=("C4_0",), top_k=cfg.memory.retrieval.initial_topk)
        assert set(chain_4).issubset({(f.src_id, f.rel_type, f.dst_id) for f in h4_single})
        h4_dual = store.hybrid_retrieve(seed_entities=("C4_0", "C4_4"), top_k=cfg.memory.retrieval.initial_topk)
        assert set(chain_4).issubset({(f.src_id, f.rel_type, f.dst_id) for f in h4_dual})

        # Vector cosine lifts semantic fact without exact seed match, and hybrid combines both.
        h_hybrid = store.hybrid_retrieve(
            seed_entities=("C3_0",), query_embed=semantic_query, top_k=cfg.memory.retrieval.initial_topk
        )
        hybrid_pairs = {(f.src_id, f.rel_type, f.dst_id) for f in h_hybrid}
        assert ("SEM_SRC", "HAS_PROP", "SEM_DST") in hybrid_pairs
        assert set(chain_3).issubset(hybrid_pairs)

        # Superseded TRANSIENT fact filtered out when active_only=True, visible when False.
        h_act = store.hybrid_retrieve(seed_entities=("HIST_CAT",), top_k=5, active_only=True)
        assert ("HIST_CAT", "HIST_OLD_BOX") not in {(f.src_id, f.dst_id) for f in h_act}
        assert ("HIST_CAT", "HIST_NEW_ROOM") in {(f.src_id, f.dst_id) for f in h_act}
        h_hist = store.hybrid_retrieve(seed_entities=("HIST_CAT",), top_k=5, active_only=False)
        assert {("HIST_CAT", "HIST_OLD_BOX"), ("HIST_CAT", "HIST_NEW_ROOM")}.issubset(
            {(f.src_id, f.dst_id) for f in h_hist}
        )

        # Warm latency benchmark over >= 1,200 fp16-embedded facts: MUST be < 5.0 ms median.
        bench_query = rng.normal(0.0, 1.0, size=(d_c,)).astype(np.float32)
        for _ in range(3):
            store.hybrid_retrieve(seed_entities=("C4_0", "DIST:5"), query_embed=bench_query)

        timings_ms: list[float] = []
        for _ in range(25):
            t0 = time.perf_counter()
            store.hybrid_retrieve(seed_entities=("C4_0", "DIST:5"), query_embed=bench_query)
            timings_ms.append((time.perf_counter() - t0) * 1000.0)
        median_ms = statistics.median(timings_ms)
        assert median_ms < 5.0, f"hybrid_retrieve median {median_ms:.3f} ms exceeded 5.0 ms budget"

        # should_use_ann() compares strictly against ann_switch_threshold from config.
        thresh = cfg.memory.retrieval.ann_switch_threshold
        assert store.should_use_ann() is False
        assert store.should_use_ann(0) is False
        assert store.should_use_ann(thresh) is False
        assert store.should_use_ann(thresh + 1) is True

    low_ann_cfg = dataclasses.replace(
        cfg,
        memory=dataclasses.replace(
            cfg.memory,
            retrieval=dataclasses.replace(cfg.memory.retrieval, ann_switch_threshold=1000),
        ),
    )
    with _make_store(tmp_path, "ann_custom", model_config=low_ann_cfg) as ann_store:
        assert ann_store.should_use_ann(1000) is False
        assert ann_store.should_use_ann(1001) is True


# ---------------------------------------------------------------------------
# 9. safe_snapshot(): WAL checkpoint + zero sidecars + isolated verification
# ---------------------------------------------------------------------------


def test_safe_snapshot_base_and_user_no_sidecars(tmp_path: pathlib.Path) -> None:
    cfg = _base_model_config()
    d_c = cfg.presets["bin-base"].concept_vec_dim
    vec = _unit_vec(d_c, 11)
    logits = np.arange(16, dtype=np.float32).reshape(4, 4)

    with _make_store(tmp_path, "snap_src", model_config=cfg, preset_name="bin-base") as store:
        # Write in WAL mode WITHOUT manually calling wal_checkpoint.
        for i in range(15):
            store.upsert_concept(
                f"CONCEPT:item_{i}",
                "OBJECT",
                gloss_en=f"item {i}",
                gloss_vi=f"vật số {i}",
                embed=vec if i == 0 else None,
            )
            store.add_semantic_fact(
                f"CONCEPT:item_{i}", "AT_IN", "CONCEPT:box", fact_kind="DEFINITIONAL", embed=vec, exclusive=False
            )
        store.upsert_pragmatic_wrapper("W_SNAP", "VI", "SUFFIX", "polite", suffix_text="ạ")

        store.upsert_session("snap-sess", current_tick=9, active_lang="VI", state_blob=b"\xde\xad\xbe\xef")
        for t in range(5):
            store.append_working_turn("snap-sess", "user", "VI", f"câu tiếng Việt {t}", tick=t)
        store.add_episode("VI", "Xin chào ạ", output_text="Chào bạn!", session_id="snap-sess", embed=vec)
        store.add_replay_item({"k": "v"}, bucket="new", surprise_score=1.7, teacher_logits=logits)

        snap_dir = tmp_path / "snapshots"
        base_snap = store.safe_snapshot(snap_dir / "base_snap.db", which="base")
        user_snap = store.safe_snapshot(snap_dir / "user_snap.db", which="user", vacuum=True)

        # Overwrite existing snapshot atomically (still leaves no sidecars or tmp files).
        base_snap = store.safe_snapshot(base_snap, which="base", vacuum=True)

        with pytest.raises(ValueError):
            store.safe_snapshot(snap_dir / "bad.db", which="invalid")

        # Zero -wal, -shm, or .tmp.* files lingering in snapshot directory.
        files_in_snap = sorted(p.name for p in snap_dir.iterdir())
        assert files_in_snap == ["base_snap.db", "user_snap.db"]
        assert not pathlib.Path(f"{base_snap}-wal").exists()
        assert not pathlib.Path(f"{base_snap}-shm").exists()
        assert not pathlib.Path(f"{user_snap}-wal").exists()
        assert not pathlib.Path(f"{user_snap}-shm").exists()

    # Copy snapshots to a completely isolated directory and open with raw sqlite3.connect().
    isolated = tmp_path / "isolated"
    isolated.mkdir()
    iso_base = shutil.copy2(base_snap, isolated / "base.db")
    iso_user = shutil.copy2(user_snap, isolated / "user.db")

    cb = sqlite3.connect(str(iso_base))
    try:
        assert cb.execute("PRAGMA journal_mode").fetchone()[0].lower() == "delete"
        assert cb.execute("PRAGMA integrity_check").fetchone()[0].lower() == "ok"
        meta = cb.execute("SELECT version, db_role FROM schema_meta").fetchone()
        assert (int(meta[0]), str(meta[1])) == (SCHEMA_VERSION, "base_knowledge")
        assert cb.execute("SELECT COUNT(*) FROM concepts").fetchone()[0] == 15
        assert cb.execute("SELECT COUNT(*) FROM semantic_facts").fetchone()[0] == 15
        assert cb.execute("SELECT COUNT(*) FROM pragmatic_wrappers").fetchone()[0] == 1
        blob = cb.execute("SELECT embed FROM concepts WHERE concept_id='CONCEPT:item_0'").fetchone()[0]
        assert len(blob) == 128
        np.testing.assert_allclose(unpack_embed(blob, dim=d_c, dtype="float16"), vec, atol=1e-3)
    finally:
        cb.close()

    cu = sqlite3.connect(str(iso_user))
    try:
        assert cu.execute("PRAGMA journal_mode").fetchone()[0].lower() == "delete"
        assert cu.execute("PRAGMA integrity_check").fetchone()[0].lower() == "ok"
        meta = cu.execute("SELECT version, db_role FROM schema_meta").fetchone()
        assert (int(meta[0]), str(meta[1])) == (SCHEMA_VERSION, "user_memory")
        assert cu.execute("SELECT state_blob FROM sessions WHERE session_id='snap-sess'").fetchone()[0] == b"\xde\xad\xbe\xef"
        assert cu.execute("SELECT COUNT(*) FROM working_turns").fetchone()[0] == 5
        assert cu.execute("SELECT COUNT(*) FROM episodes").fetchone()[0] == 1
        rb_row = cu.execute(
            "SELECT surprise_score, teacher_logits, teacher_logits_shape, teacher_logits_dtype FROM replay_buffer"
        ).fetchone()
        assert math.isclose(float(rb_row[0]), 1.7)
        np.testing.assert_allclose(unpack_logits(rb_row[1], rb_row[2], rb_row[3]), logits, atol=1e-2)
    finally:
        cu.close()


# ---------------------------------------------------------------------------
# 10. Seed idempotency (3x load) & full referential / ontology integrity
# ---------------------------------------------------------------------------


def test_seed_idempotency_and_referential_integrity(tmp_path: pathlib.Path) -> None:
    expected_files = (
        "concepts.json",
        "lexicon_en.json",
        "lexicon_vi.json",
        "morphology_en.json",
        "constructions_en.json",
        "constructions_vi.json",
        "pragmatic_wrappers.json",
        "collocations.json",
    )
    loaded_json: dict[str, list[dict[str, Any]]] = {}
    for fname in expected_files:
        fp = SEED_DIR / fname
        assert fp.is_file(), f"Missing seed file: {fp}"
        raw_text = fp.read_text(encoding="utf-8")
        assert unicodedata.is_normalized("NFC", raw_text), f"Seed file not NFC normalized: {fname}"
        data = json.loads(raw_text)
        assert isinstance(data, list) and len(data) > 0, f"{fname} must be a non-empty JSON array"
        loaded_json[fname] = data

    concepts = loaded_json["concepts.json"]
    lex_en = loaded_json["lexicon_en.json"]
    lex_vi = loaded_json["lexicon_vi.json"]
    cx_en = loaded_json["constructions_en.json"]
    cx_vi = loaded_json["constructions_vi.json"]
    wrappers = loaded_json["pragmatic_wrappers.json"]
    collocs = loaded_json["collocations.json"]

    # Target counts from M1 specification.
    assert 180 <= len(concepts) <= 220, f"Concept count {len(concepts)} outside 180..220"
    assert len(cx_en) >= 18, f"constructions_en count {len(cx_en)} < 18"
    assert len(cx_vi) >= 18, f"constructions_vi count {len(cx_vi)} < 18"
    assert len(collocs) >= 30, f"collocations count {len(collocs)} < 30"
    assert len(wrappers) >= 12, f"pragmatic_wrappers count {len(wrappers)} < 12"

    # Unique concept IDs, no ReCOGS arbitrary var names, zero dangling parent_id / default_props.
    concept_ids: list[str] = [str(c["concept_id"]) for c in concepts]
    concept_set = set(concept_ids)
    assert len(concept_ids) == len(concept_set), "Duplicate concept_id in concepts.json"

    parent_map: dict[str, str | None] = {}
    for c in concepts:
        cid = str(c["concept_id"])
        assert cid.startswith("CONCEPT:"), f"Unexpected concept_id prefix: {cid!r}"
        assert not is_arbitrary_var_name(cid), f"ReCOGS violation in concept_id: {cid!r}"
        pid = c.get("parent_id")
        if pid is not None:
            assert pid in concept_set, f"Dangling parent_id {pid!r} on {cid!r}"
        parent_map[cid] = pid
        for prop in c.get("default_props", ()):
            assert prop in concept_set, f"Dangling default_prop {prop!r} on {cid!r}"

    # Zero IS_A cycles across concepts.
    for cid in concept_set:
        seen: set[str] = set()
        cur: str | None = cid
        while cur is not None:
            assert cur not in seen, f"IS_A cycle detected involving {cur!r}"
            seen.add(cur)
            cur = parent_map[cur]

    # Zero dangling CONCEPT: references in all other seed files.
    for fname in ("lexicon_en.json", "lexicon_vi.json", "collocations.json", "constructions_en.json", "constructions_vi.json"):
        for s in _iter_strings(loaded_json[fname]):
            if s.startswith("CONCEPT:"):
                assert s in concept_set, f"Dangling ref {s!r} in {fname}"

    # Validate construction intents, valid DSL kinds, and unique IDs.
    valid_intents = {i.name for i in Intent}
    valid_edges = {e.name for e in EdgeType if e != EdgeType.NO_EDGE}
    valid_kinds = {"literal", "slot", "pred", "aux", "neg", "wh", "clause"}
    seen_cx_ids: set[str] = set()
    for cx in (*cx_en, *cx_vi):
        cx_id = str(cx["construction_id"])
        assert cx_id not in seen_cx_ids, f"Duplicate construction_id: {cx_id}"
        seen_cx_ids.add(cx_id)
        assert cx["intent"] in valid_intents, f"Invalid intent {cx['intent']!r} in {cx_id}"
        assert isinstance(cx["pattern"], list) and cx["pattern"], f"Empty pattern in {cx_id}"
        for elem in cx["pattern"]:
            assert elem["kind"] in valid_kinds, f"Invalid pattern kind {elem['kind']!r} in {cx_id}"
            if elem["kind"] in {"slot", "wh"}:
                assert elem["role"] in valid_edges, f"Invalid role {elem['role']!r} in {cx_id}"
            if elem["kind"] == "clause":
                assert elem["connector"] in valid_edges, f"Invalid connector {elem['connector']!r} in {cx_id}"

    # Every concept has >=1 EN entry and >=1 VI entry.
    en_concepts = {str(r["concept_id"]) for r in lex_en}
    vi_concepts = {str(r["concept_id"]) for r in lex_vi}
    missing_en = sorted(concept_set - en_concepts)
    missing_vi = sorted(concept_set - vi_concepts)
    assert not missing_en, f"Concepts missing lexicon_en entries: {missing_en[:10]}"
    assert not missing_vi, f"Concepts missing lexicon_vi entries: {missing_vi[:10]}"

    # Idempotency across 3 consecutive loads into a fresh store.
    with _make_store(tmp_path, "seed_idem") as store:
        summary_1 = store.load_seed_dir(SEED_DIR)
        counts_1 = store.table_counts()
        summary_2 = store.load_seed_dir(SEED_DIR)
        counts_2 = store.table_counts()
        summary_3 = store.load_seed_dir(SEED_DIR)
        counts_3 = store.table_counts()

        assert summary_1 == summary_2 == summary_3
        assert counts_1 == counts_2 == counts_3
        assert counts_1["concepts"] == len(concepts)
        assert counts_1["lexicon_en"] == len(lex_en)
        assert counts_1["lexicon_vi"] == len(lex_vi)
        assert counts_1["constructions"] == len(cx_en) + len(cx_vi)
        assert counts_1["pragmatic_wrappers"] == len(wrappers)
        assert counts_1["collocations"] == len(collocs)
        assert counts_1["concept_relations"] > 0
        # Ensure user_memory.db remains completely untouched by seed loading.
        for user_tbl in ("sessions", "working_turns", "episodes", "corrections", "replay_buffer"):
            assert counts_1[user_tbl] == 0

    # Gói A seed ontology, classifier, prior_prob & collocation audit checks (C16, C17, M1, M4, M6).
    concept_by_id = {str(c["concept_id"]): c for c in concepts}
    assert {"CONCEPT:substance", "CONCEPT:beverage"}.issubset(concept_set)
    assert concept_by_id["CONCEPT:coffee"]["parent_id"] == "CONCEPT:beverage"

    # CONCEPT:ice must NOT inherit CONCEPT:wet via parent_id chain.
    ice_props: set[str] = set()
    cur_c: str | None = "CONCEPT:ice"
    while cur_c is not None:
        ice_props.update(concept_by_id[cur_c].get("default_props", ()))
        cur_c = concept_by_id[cur_c].get("parent_id")
    assert "CONCEPT:wet" not in ice_props

    # Zero VI NOUN classifier mismatches against concepts.json.
    for row in lex_vi:
        cid = str(row["concept_id"])
        if row["pos"] == "NOUN" and cid in concept_by_id:
            assert row.get("classifier") == concept_by_id[cid].get("vi_classifier"), (
                f"VI classifier mismatch for {row['surface']!r} ({cid}): "
                f"lex={row.get('classifier')!r} vs concept={concept_by_id[cid].get('vi_classifier')!r}"
            )

    # All multi-entry surfaces in lexicon_en / lexicon_vi sum prior_prob to 1.0 and have <= 3 senses.
    for fname, rows in (("lexicon_en.json", lex_en), ("lexicon_vi.json", lex_vi)):
        by_surf: dict[str, list[float]] = {}
        for r in rows:
            by_surf.setdefault(str(r["surface"]).lower(), []).append(float(r["prior_prob"]))
        for surf, probs in by_surf.items():
            assert len(probs) <= 3, f"{fname}: surface {surf!r} has {len(probs)} > 3 senses"
            if len(probs) > 1:
                assert math.isclose(sum(probs), 1.0, abs_tol=1e-6), (
                    f"{fname}: surface {surf!r} prior_prob sum={sum(probs)} != 1.0"
                )

    # All AGENT collocations are verb-headed (head_id is EVENT, dep_id is animate/animal/agent).
    agent_collocs = [c for c in collocs if c.get("rel_type") == "AGENT"]
    assert len(agent_collocs) >= 4
    for col in agent_collocs:
        assert concept_by_id[col["head_id"]]["onto_type"] == "EVENT", f"Reversed AGENT collocation: {col}"


# ---------------------------------------------------------------------------
# 11. Gói A audit regressions (C1–C4, M1–M9)
# ---------------------------------------------------------------------------


def test_c1_fact_isolation_candidate_promote_out_of_order_polarity_and_multivalue(
    tmp_path: pathlib.Path,
) -> None:
    assert {"SEED", "VERIFIED"} == ACTIVE_FACT_STATUSES
    assert {"HAS_PROP", "PART_OF", "CAN_PROP", "AND", "OR", "COMPARE"}.issubset(
        MULTI_VALUED_REL_TYPES
    )

    with _make_store(tmp_path, "c1_store") as store:
        # Cross-kind isolation: TRANSIENT never expires DEFINITIONAL, and vice versa.
        d = store.add_semantic_fact(
            "CONCEPT:cat", "AT_IN", "CONCEPT:house", fact_kind="DEFINITIONAL", valid_from_tick=1
        )
        t = store.add_semantic_fact(
            "CONCEPT:cat", "AT_IN", "CONCEPT:kitchen", fact_kind="TRANSIENT", valid_from_tick=5
        )
        assert d.action == "inserted" and t.action == "inserted"
        assert store.get_fact(d.fact_id)["valid_to_tick"] is None  # type: ignore[index]
        assert store.get_fact(d.fact_id)["conflict_flag"] == 0  # type: ignore[index]
        assert store.get_fact(t.fact_id)["valid_to_tick"] is None  # type: ignore[index]
        assert store.get_fact(t.fact_id)["conflict_flag"] == 0  # type: ignore[index]

        d_other = store.add_semantic_fact(
            "CONCEPT:cat", "AT_IN", "CONCEPT:garden", fact_kind="DEFINITIONAL", valid_from_tick=6
        )
        assert d_other.action == "conflict"
        assert d_other.conflict_ids == (d.fact_id,)
        assert store.get_fact(t.fact_id)["conflict_flag"] == 0  # type: ignore[index]

        # CANDIDATE / REJECTED never supersede or taint active SEED/VERIFIED rows.
        cand_t = store.add_semantic_fact(
            "CONCEPT:cat",
            "AT_IN",
            "CONCEPT:box",
            fact_kind="TRANSIENT",
            valid_from_tick=7,
            status="CANDIDATE",
        )
        rej_t = store.add_semantic_fact(
            "CONCEPT:cat",
            "AT_IN",
            "CONCEPT:bag",
            fact_kind="TRANSIENT",
            valid_from_tick=8,
            status="REJECTED",
        )
        assert cand_t.action == "inserted" and rej_t.action == "inserted"
        assert store.get_fact(t.fact_id)["valid_to_tick"] is None  # type: ignore[index]

        # Re-inserting identical active CANDIDATE as VERIFIED promotes it and supersedes prior active!
        promo = store.add_semantic_fact(
            "CONCEPT:cat",
            "AT_IN",
            "CONCEPT:box",
            fact_kind="TRANSIENT",
            valid_from_tick=10,
            status="VERIFIED",
        )
        assert promo.action == "promoted"
        assert promo.fact_id == cand_t.fact_id
        assert promo.superseded_ids == (t.fact_id,)
        assert store.get_fact(cand_t.fact_id)["status"] == "VERIFIED"  # type: ignore[index]
        assert store.get_fact(t.fact_id)["valid_to_tick"] == 10  # type: ignore[index]

        # Updating confidence/metadata on identical active row returns action='updated'.
        upd = store.add_semantic_fact(
            "CONCEPT:cat",
            "AT_IN",
            "CONCEPT:box",
            fact_kind="TRANSIENT",
            valid_from_tick=11,
            confidence=0.8,
            metadata={"note": "revised"},
        )
        assert upd.action == "updated" and upd.fact_id == cand_t.fact_id

        # Out-of-order TRANSIENT fact older than active row inserts as already-expired historical!
        old_ins = store.add_semantic_fact(
            "CONCEPT:cat", "AT_IN", "CONCEPT:bedroom", fact_kind="TRANSIENT", valid_from_tick=3
        )
        assert old_ins.action == "inserted_historical"
        old_row = store.get_fact(old_ins.fact_id)
        assert old_row is not None
        assert old_row["valid_from_tick"] == 3
        assert old_row["valid_to_tick"] >= 3
        assert store.get_fact(cand_t.fact_id)["valid_to_tick"] is None  # type: ignore[index]

        # schema.sql CHECK constraint forbids valid_to_tick < valid_from_tick.
        with pytest.raises(sqlite3.IntegrityError):
            store.conn.execute(
                """
                INSERT INTO main.semantic_facts (
                    src_id, rel_type, dst_id, fact_kind, valid_from_tick, valid_to_tick
                )
                VALUES ('A', 'AT_IN', 'B', 'TRANSIENT', 10, 3)
                """
            )
        store.conn.rollback()

        # Negated polarity=-1 facts on different dst_ids do NOT conflict / supersede each other.
        n1 = store.add_semantic_fact(
            "CONCEPT:penguin", "IS_A", "CONCEPT:fish", fact_kind="DEFINITIONAL", polarity=-1
        )
        n2 = store.add_semantic_fact(
            "CONCEPT:penguin", "IS_A", "CONCEPT:mammal", fact_kind="DEFINITIONAL", polarity=-1
        )
        p_ok = store.add_semantic_fact(
            "CONCEPT:penguin", "IS_A", "CONCEPT:bird", fact_kind="DEFINITIONAL", polarity=1
        )
        assert (n1.action, n2.action, p_ok.action) == ("inserted", "inserted", "inserted")
        assert store.get_conflicting_facts(conflict_group="CONCEPT:penguin|IS_A") == []

        # Default exclusive=None: HAS_PROP is multi-valued (False) without explicit flag.
        h1 = store.add_semantic_fact("CONCEPT:dog", "HAS_PROP", "CONCEPT:big", fact_kind="DEFINITIONAL")
        h2 = store.add_semantic_fact("CONCEPT:dog", "HAS_PROP", "CONCEPT:fast", fact_kind="DEFINITIONAL")
        assert (h1.action, h2.action) == ("inserted", "inserted")
        # Polarity conflict on one property uses 3-part conflict_group and leaves the other clean.
        h3 = store.add_semantic_fact(
            "CONCEPT:dog", "HAS_PROP", "CONCEPT:big", fact_kind="DEFINITIONAL", polarity=-1
        )
        assert h3.action == "conflict"
        assert h3.conflict_group == "CONCEPT:dog|HAS_PROP|CONCEPT:big"
        assert store.get_fact(h2.fact_id)["conflict_flag"] == 0  # type: ignore[index]


def test_c2_c3_c4_session_partial_update_rollback_and_schema_meta_validation(
    tmp_path: pathlib.Path,
) -> None:
    sub = tmp_path / "lifecycle"
    base_p = sub / "base.db"
    user_p = sub / "user.db"
    cfg = _base_model_config()

    # C2: partial upsert_session preserves omitted fields & state_dtype.
    with MemoryStore(base_p, user_p, model_config=cfg) as store:
        store.upsert_session(
            "s1",
            current_tick=5,
            active_lang="VI",
            state_blob=b"\xaa\xbb",
            state_dtype="float16",
            coref_table={"nó": "CONCEPT:cat"},
            metadata={"env": "mini"},
        )
        updated = store.upsert_session("s1", current_tick=9)
        assert updated["current_tick"] == 9
        assert updated["active_lang"] == "VI"
        assert updated["state_blob"] == b"\xaa\xbb"
        assert updated["state_dtype"] == "float16"
        assert updated["coref_table"] == {"nó": "CONCEPT:cat"}
        assert updated["metadata"] == {"env": "mini"}

        # Explicit state_dtype update takes effect.
        updated2 = store.upsert_session("s1", state_dtype="float32")
        assert updated2["state_dtype"] == "float32"
        assert updated2["active_lang"] == "VI"

    # C3: __exit__ on exception & close() roll back uncommitted raw transactions.
    with pytest.raises(RuntimeError, match="boom"):
        with MemoryStore(base_p, user_p, model_config=cfg) as store:
            store.conn.execute("BEGIN")
            store.conn.execute(
                "INSERT INTO main.concepts (concept_id, onto_type) VALUES ('CONCEPT:uncommitted_exc', 'ENTITY')"
            )
            raise RuntimeError("boom")

    store_manual = MemoryStore(base_p, user_p, model_config=cfg)
    store_manual.conn.execute("BEGIN")
    store_manual.conn.execute(
        "INSERT INTO main.concepts (concept_id, onto_type) VALUES ('CONCEPT:uncommitted_close', 'ENTITY')"
    )
    store_manual.close()

    with MemoryStore(base_p, user_p, model_config=cfg) as check_store:
        assert check_store.get_concept("CONCEPT:uncommitted_exc") is None
        assert check_store.get_concept("CONCEPT:uncommitted_close") is None

    # C4: swapped DB roles rejected BEFORE executing DDL.
    with pytest.raises(ValueError, match="db_role|role"):
        MemoryStore(base_db_path=user_p, user_db_path=base_p, model_config=cfg)
    # Confirm user.db wasn't polluted with base tables.
    assert _raw_tables(user_p) == USER_TABLES

    # Wrong schema_meta version rejected.
    bad_ver_base = tmp_path / "future_base.db"
    shutil.copy2(base_p, bad_ver_base)
    c_raw = sqlite3.connect(str(bad_ver_base))
    try:
        c_raw.execute(
            "INSERT INTO schema_meta (version, db_role, applied_at) VALUES (999, 'base_knowledge', '2026-01-01T00:00:00Z')"
        )
        c_raw.commit()
    finally:
        c_raw.close()
    with pytest.raises(ValueError, match="version"):
        MemoryStore(base_db_path=bad_ver_base, user_db_path=tmp_path / "fresh_user.db", model_config=cfg)


def test_m1_m2_m7_pack_dedup_conflict_guards_and_snapshot_safety(tmp_path: pathlib.Path) -> None:
    cfg = _base_model_config()
    pdir = tmp_path / "pack_src"
    with MemoryStore(pdir / "b.db", pdir / "u.db", model_config=cfg, preset_name="bin-base") as ps:
        ps.upsert_concept("CONCEPT:shared", "ENTITY", gloss_en="pack gloss", gloss_vi="pack")
        ps.upsert_concept("CONCEPT:alpha_pack", "ENTITY", gloss_en="alpha pack")
        ps.upsert_lexicon_en("shared", "shared", "NOUN", "CONCEPT:shared", prior_prob=0.2)
        ps.upsert_lexicon_vi("chung", "NOUN", "CONCEPT:shared", prior_prob=0.2)
        ps.add_semantic_fact(
            "CONCEPT:cat", "IS_A", "CONCEPT:mammal", fact_kind="DEFINITIONAL", source="pack"
        )
        ps.add_semantic_fact(
            "CONCEPT:shared", "AT_IN", "CONCEPT:box", fact_kind="DEFINITIONAL", source="pack"
        )
        pack_snap = ps.safe_snapshot(tmp_path / "pack_ro.db", which="base")
        user_snap = ps.safe_snapshot(tmp_path / "wrong_role_user.db", which="user")

    with _make_store(tmp_path, "main_m1", model_config=cfg, preset_name="bin-base") as store:
        store.upsert_concept("CONCEPT:shared", "ENTITY", gloss_en="main gloss", gloss_vi="main")
        store.upsert_concept("CONCEPT:zeta_main", "ENTITY", gloss_en="zeta main")
        store.upsert_lexicon_en("shared", "shared", "NOUN", "CONCEPT:shared", prior_prob=0.9)
        store.upsert_lexicon_vi("chung", "NOUN", "CONCEPT:shared", prior_prob=0.9)
        store.add_semantic_fact(
            "CONCEPT:shared", "AT_IN", "CONCEPT:box", fact_kind="DEFINITIONAL", source="main"
        )

        # M7: reject self-attach, user_db attach, and wrong-role schema_meta.
        with pytest.raises(ValueError):
            store.attach_pack(store.base_db_path, alias="self_base")
        with pytest.raises(ValueError):
            store.attach_pack(store.user_db_path, alias="self_user")
        with pytest.raises(ValueError, match="db_role|role"):
            store.attach_pack(user_snap, alias="bad_role")

        store.attach_pack(pack_snap, alias="Pack_One")
        # Duplicate path and case-insensitive duplicate alias rejected.
        with pytest.raises(ValueError):
            store.attach_pack(pack_snap, alias="another_alias")
        pack_copy = shutil.copy2(pack_snap, tmp_path / "pack_ro_copy.db")
        with pytest.raises(ValueError):
            store.attach_pack(pack_copy, alias="pack_one")

        # M1: main-first deduplication + global sort across multi-DB reads.
        concepts = store.list_concepts()
        assert [c["concept_id"] for c in concepts] == [
            "CONCEPT:alpha_pack",
            "CONCEPT:shared",
            "CONCEPT:zeta_main",
        ]
        shared_c = next(c for c in concepts if c["concept_id"] == "CONCEPT:shared")
        assert shared_c["source_db"] == "main" and shared_c["gloss_en"] == "main gloss"

        en_rows = store.lookup_lexicon_en("shared")
        assert len(en_rows) == 1 and en_rows[0]["source_db"] == "main"
        vi_rows = store.lookup_lexicon_vi("chung")
        assert len(vi_rows) == 1 and vi_rows[0]["source_db"] == "main"
        shared_facts = store.get_active_facts(src_id="CONCEPT:shared", rel_type="AT_IN")
        assert len(shared_facts) == 1 and shared_facts[0]["source_db"] == "main"
        hop_shared = store.query_hop("CONCEPT:shared", "AT_IN", direction="out")
        assert len(hop_shared) == 1 and hop_shared[0]["source_db"] == "main"

        # M1: DEFINITIONAL conflict check against active row in RO pack flags ONLY main row.
        conf_res = store.add_semantic_fact(
            "CONCEPT:cat", "IS_A", "CONCEPT:fish", fact_kind="DEFINITIONAL"
        )
        assert conf_res.action == "conflict"
        assert conf_res.conflict_group == "CONCEPT:cat|IS_A"
        assert conf_res.conflict_ids == ()
        assert store.get_fact(conf_res.fact_id)["conflict_flag"] == 1  # type: ignore[index]

        # M2: safe_snapshot rejects destination aliasing base, user, or attached pack.
        for forbidden_dest in (store.base_db_path, store.user_db_path, pack_snap):
            with pytest.raises(ValueError):
                store.safe_snapshot(forbidden_dest, which="base")
        # Also verify case-insensitive Windows alias rejection on base_db_path.
        with pytest.raises(ValueError):
            store.safe_snapshot(str(store.base_db_path).upper(), which="base")

        # strict_checkpoint=True succeeds when idle, and raises RuntimeError if a reader locks WAL.
        ok_snap = store.safe_snapshot(tmp_path / "strict_ok.db", which="user", strict_checkpoint=True)
        assert ok_snap.is_file()

        blocker = sqlite3.connect(str(store.base_db_path))
        try:
            blocker.execute("BEGIN IMMEDIATE")
            blocker.rollback()
            blocker.execute("BEGIN")
            blocker.execute("SELECT COUNT(*) FROM concepts").fetchall()
            store.upsert_concept("CONCEPT:wal_dirty", "ENTITY")
            with pytest.raises(RuntimeError, match="checkpoint|busy"):
                store.safe_snapshot(tmp_path / "strict_busy.db", which="base", strict_checkpoint=True)
        finally:
            blocker.rollback()
            blocker.close()


def test_m3_m4_m5_m6_replay_monotonic_ppr_math_query_plans_and_cache_freshness(
    tmp_path: pathlib.Path,
) -> None:
    cfg = _base_model_config()
    d_c = cfg.presets["bin-base"].concept_vec_dim

    with _make_store(tmp_path, "math_idx", model_config=cfg, preset_name="bin-base") as store:
        # M3: add_replay_item monotonic priority (0.0 < 0.5; None -> 1.0).
        id_zero = store.add_replay_item({"x": 0}, bucket="new", surprise_score=0.0)
        id_half = store.add_replay_item({"x": 1}, bucket="new", surprise_score=0.5)
        id_none = store.add_replay_item({"x": 2}, bucket="new", surprise_score=None)
        id_none_corr = store.add_replay_item({"x": 3}, bucket="correction", surprise_score=None)
        by_id = {it["item_id"]: it for it in store.get_replay_items()}
        assert 0.0 < by_id[id_zero]["priority"] < by_id[id_half]["priority"]
        assert math.isclose(by_id[id_none]["priority"], 1.0, rel_tol=1e-6)
        assert math.isclose(by_id[id_none]["surprise_score"], 0.0)
        assert math.isclose(
            by_id[id_none_corr]["priority"], cfg.memory.correction_priority_boost, rel_tol=1e-6
        )

        # M4: PPR non-negative ppr_score, self-loop dedup, outlier confidence clipping, raw cosine [-1, 1].
        pos_q = _unit_vec(d_c, 0, 1.0)
        neg_emb = _unit_vec(d_c, 0, -1.0)
        store.add_semantic_fact("A", "SELF", "A", confidence=1.0, embed=pos_q, exclusive=False)
        store.add_semantic_fact("A", "LINK", "B", confidence=1.0, embed=neg_emb, exclusive=False)
        store.add_semantic_fact("A", "HUGE", "C", confidence=100.0, embed=_unit_vec(d_c, 1), exclusive=False)
        # Raw negative confidence row directly in SQLite must still yield ppr_score >= 0.
        store.conn.execute(
            """
            INSERT INTO main.semantic_facts (src_id, rel_type, dst_id, fact_kind, confidence, status)
            VALUES ('A', 'BAD_CONF', 'D', 'DEFINITIONAL', -5.0, 'VERIFIED')
            """
        )
        store.conn.commit()

        # M6: _graph_cache auto-detects raw SQL INSERT without going through add_semantic_fact!
        hits = store.hybrid_retrieve(seed_entities=("A",), query_embed=pos_q, top_k=10)
        by_rel = {h.rel_type: h for h in hits}
        assert "BAD_CONF" in by_rel
        assert all(h.ppr_score >= 0.0 for h in hits)
        assert by_rel["BAD_CONF"].ppr_score == 0.0
        # Outlier confidence=100.0 is clipped to 1.0 in raw_ppr so A->B isn't crushed by 100x.
        assert by_rel["LINK"].ppr_score > 0.25
        # Raw cosine preserves negative correlation in [-1, 1].
        assert by_rel["LINK"].vector_score == pytest.approx(-1.0, abs=1e-3)

        # External connection WAL insert also invalidates _graph_cache via PRAGMA data_version.
        ext = sqlite3.connect(str(store.base_db_path))
        try:
            ext.execute(
                """
                INSERT INTO semantic_facts (src_id, rel_type, dst_id, fact_kind, confidence, status)
                VALUES ('EXT_SRC', 'LINK', 'EXT_DST', 'DEFINITIONAL', 1.0, 'VERIFIED')
                """
            )
            ext.commit()
        finally:
            ext.close()
        ext_hits = store.hybrid_retrieve(seed_entities=("EXT_SRC",), top_k=5)
        assert any(h.src_id == "EXT_SRC" for h in ext_hits)
        store.invalidate_graph_cache()

        # M5: EXPLAIN QUERY PLAN uses indexes (no full table SCAN / no TEMP B-TREE).
        hop_plan = " | ".join(
            str(r[3])
            for r in store.conn.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT * FROM main.semantic_facts
                WHERE src_id = 'A' AND valid_to_tick IS NULL AND status != 'REJECTED'
                UNION
                SELECT * FROM main.semantic_facts
                WHERE dst_id = 'A' AND valid_to_tick IS NULL AND status != 'REJECTED'
                """
            ).fetchall()
        )
        assert "SEARCH" in hop_plan and "SCAN" not in hop_plan

        conf_plan = " | ".join(
            str(r[3])
            for r in store.conn.execute(
                """
                EXPLAIN QUERY PLAN
                SELECT * FROM main.semantic_facts
                WHERE conflict_flag = 1 AND valid_to_tick IS NULL AND conflict_group = 'A|IS_A'
                """
            ).fetchall()
        )
        assert "idx_semantic_facts_active_conflicts" in conf_plan

        # Negative limit returns [] consistently across limit-accepting methods.
        assert store.get_recent_turns("missing", limit=-1) == []
        assert store.lookup_lexicon_en("cat", limit=-2) == []
        assert store.lookup_lexicon_vi("mèo", limit=-2) == []
        assert store.get_active_facts(limit=-1) == []
        assert store.get_episodes(limit=-1) == []
        assert store.get_corrections(limit=-1) == []
        assert store.get_replay_items(limit=-1) == []
        assert store.query_hop("A", limit=-1) == []
        assert store.hybrid_retrieve(seed_entities=("A",), top_k=-3) == []


# ---------------------------------------------------------------------------
# 16. Audit P0/P1/P2 regressions: embed spec, savepoints, epochs, ties, M3 Sleep
# ---------------------------------------------------------------------------


def test_p0_schema_meta_embed_spec_and_pack_validation(tmp_path: pathlib.Path) -> None:
    cfg = _base_model_config()
    bf16_cfg = dataclasses.replace(
        cfg,
        memory=dataclasses.replace(
            cfg.memory,
            retrieval=dataclasses.replace(cfg.memory.retrieval, embed_storage_dtype="bfloat16"),
        ),
    )
    dim_128_preset = dataclasses.replace(cfg.presets["bin-base"], concept_vec_dim=128)
    dim_128_cfg = dataclasses.replace(
        cfg, presets={**cfg.presets, "bin-base": dim_128_preset}
    )

    sub = tmp_path / "p0_main"
    base_p = sub / "base.db"
    user_p = sub / "user.db"
    with MemoryStore(base_p, user_p, model_config=cfg, preset_name="bin-base") as store:
        assert store.get_embed_spec("base") == (64, "float16")
        assert store.get_embed_spec("user") == (64, "float16")
        pack_ok = store.safe_snapshot(tmp_path / "pack_ok.db", which="base")

    # Same byte-width float16 -> bfloat16 mismatch MUST be rejected immediately on reopen.
    with pytest.raises(ValueError, match="embed_storage_dtype"):
        MemoryStore(base_p, user_p, model_config=bf16_cfg, preset_name="bin-base")
    # Dimension mismatch MUST be rejected immediately on reopen (both base & user).
    with pytest.raises(ValueError, match="concept_vec_dim"):
        MemoryStore(base_p, user_p, model_config=dim_128_cfg, preset_name="bin-base")
    with pytest.raises(ValueError, match="embed_storage_dtype"):
        MemoryStore(tmp_path / "fresh_b.db", user_p, model_config=bf16_cfg, preset_name="bin-base")

    # attach_pack rejects dtype mismatch, dim mismatch, missing schema_meta, and NULL embed spec.
    with _make_store(tmp_path, "bf16_host", model_config=bf16_cfg, preset_name="bin-base") as s_bf:
        with pytest.raises(ValueError, match="embed_storage_dtype"):
            s_bf.attach_pack(pack_ok, alias="bad_dtype")

    with _make_store(tmp_path, "d128_host", model_config=dim_128_cfg, preset_name="bin-base") as s_d:
        with pytest.raises(ValueError, match="concept_vec_dim"):
            s_d.attach_pack(pack_ok, alias="bad_dim")

    no_meta_pack = tmp_path / "no_meta.db"
    c_nm = sqlite3.connect(str(no_meta_pack))
    try:
        c_nm.execute("CREATE TABLE concepts (concept_id TEXT PRIMARY KEY)")
        c_nm.commit()
    finally:
        c_nm.close()

    null_spec_pack = tmp_path / "null_spec.db"
    shutil.copy2(pack_ok, null_spec_pack)
    c_ns = sqlite3.connect(str(null_spec_pack))
    try:
        c_ns.execute("UPDATE schema_meta SET embed_storage_dtype = NULL")
        c_ns.commit()
    finally:
        c_ns.close()

    with _make_store(tmp_path, "host_ok", model_config=cfg, preset_name="bin-base") as host:
        with pytest.raises(ValueError, match="schema_meta"):
            host.attach_pack(no_meta_pack, alias="no_meta")
        with pytest.raises(ValueError, match="concept_vec_dim|embed_storage_dtype"):
            host.attach_pack(null_spec_pack, alias="null_spec")
        assert host.attached_packs == {}


def test_p1_reentrant_transaction_and_epoch_cache_isolation(tmp_path: pathlib.Path) -> None:
    cfg = _base_model_config()
    d_c = cfg.presets["bin-base"].concept_vec_dim
    qv = _unit_vec(d_c, 0)

    with _make_store(tmp_path, "tx_epoch", model_config=cfg, preset_name="bin-base") as store:
        # 1. Nested add_semantic_fact inside outer transaction MUST NOT prematurely commit.
        with pytest.raises(RuntimeError, match="abort_outer"):
            with store.transaction():
                store.upsert_concept("CONCEPT:tx_outer", "ENTITY")
                store.add_semantic_fact("CONCEPT:tx_outer", "AT_IN", "CONCEPT:room_a")
                assert store.conn.in_transaction
                raise RuntimeError("abort_outer")
        assert store.get_concept("CONCEPT:tx_outer") is None
        assert store.get_active_facts(src_id="CONCEPT:tx_outer") == []

        # 2. Inner SAVEPOINT rollback preserves outer transaction work.
        with store.transaction():
            store.upsert_concept("CONCEPT:tx_keep", "ENTITY")
            with pytest.raises(ValueError, match="abort_inner"):
                with store.transaction():
                    store.upsert_concept("CONCEPT:tx_drop", "ENTITY")
                    raise ValueError("abort_inner")
            assert store.conn.in_transaction
        assert store.get_concept("CONCEPT:tx_keep") is not None
        assert store.get_concept("CONCEPT:tx_drop") is None

        # 3. _GraphCache stays intact across user_mem, lexicon, concept, and usage_count writes.
        store.add_semantic_fact("ENTITY:a", "AT_IN", "ENTITY:b", embed=qv)
        store.upsert_construction(
            "CX_TEST_1", "EN", "ASSERT", "test", [{"kind": "literal", "text": "ok"}], {}
        )
        _ = store.hybrid_retrieve(seed_entities=("ENTITY:a",), query_embed=qv, top_k=5)
        cache_before = store._get_graph_cache(
            active_only=True, include_packs=True, include_ontology=False
        )
        ke_before = store.knowledge_epoch

        store.upsert_session("sess_iso", active_lang="EN")
        store.append_working_turn("sess_iso", "user", "EN", "hello", tick=1)
        ep_id = store.add_episode("EN", "hello", output_text="hi", session_id="sess_iso", tick=1)
        store.add_correction("EN", "bad", "good", session_id="sess_iso", episode_id=ep_id, tick=2)
        store.add_replay_item({"x": 1}, episode_id=ep_id, bucket="new", surprise_score=0.4)
        assert store.increment_construction_usage("CX_TEST_1", delta=3) == 3

        # Neither _GraphCache nor knowledge_epoch changed for user_mem / usage_count writes!
        assert store.knowledge_epoch == ke_before
        cache_after_user = store._get_graph_cache(
            active_only=True, include_packs=True, include_ontology=False
        )
        assert cache_after_user is cache_before

        # Concept & lexicon writes bump knowledge_epoch, NOT _GraphCache!
        store.upsert_concept("CONCEPT:iso_c", "ENTITY")
        ke_after_c = store.knowledge_epoch
        assert ke_after_c != ke_before
        store.upsert_lexicon_en("isoword", "isoword", "NOUN", "CONCEPT:iso_c")
        assert store.knowledge_epoch != ke_after_c
        assert (
            store._get_graph_cache(active_only=True, include_packs=True, include_ontology=False)
            is cache_before
        )

        # Semantic fact write invalidates _GraphCache, NOT knowledge_epoch!
        ke_before_fact = store.knowledge_epoch
        store.add_semantic_fact("ENTITY:c", "AT_IN", "ENTITY:d", embed=qv)
        assert store.knowledge_epoch == ke_before_fact
        assert (
            store._get_graph_cache(active_only=True, include_packs=True, include_ontology=False)
            is not cache_before
        )

        # Raw SQL write to lexicon_vi still bumps knowledge_epoch via TEMP trigger.
        ke_raw = store.knowledge_epoch
        store.conn.execute(
            "INSERT INTO main.lexicon_vi (surface, surface_no_accent, pos, concept_id) "
            "VALUES ('thử', 'thu', 'VERB', 'CONCEPT:iso_c')"
        )
        store.conn.commit()
        assert store.knowledge_epoch != ke_raw


def test_p1_deterministic_tie_break_over_20k_and_ppr_parity(tmp_path: pathlib.Path) -> None:
    cfg = _base_model_config()
    d_c = cfg.presets["bin-base"].concept_vec_dim
    with _make_store(tmp_path, "ties_20k", model_config=cfg, preset_name="bin-base") as store:
        with store.transaction():
            store.conn.executemany(
                "INSERT INTO main.semantic_facts "
                "(src_id, rel_type, dst_id, fact_kind, polarity, confidence, "
                "valid_from_tick, valid_to_tick, conflict_flag, status, source) "
                "VALUES (?, 'AT_IN', ?, 'TRANSIENT', 1, 1.0, 0, NULL, 0, 'VERIFIED', 'tie')",
                [(f"ENTITY:src_{i:05d}", f"ENTITY:dst_{i:05d}") for i in range(20_005)],
            )
        # All 20,005 tied at score=0.0 -> deterministic fact_id 1..12.
        zero_hits = store.hybrid_retrieve(seed_entities=("ENTITY:missing",), top_k=12)
        assert [h.fact_id for h in zero_hits] == list(range(1, 13))

        # 50-way identical non-zero vector tie (fact_ids 100..149) -> exact 100..111.
        v_same = np.ones(d_c, dtype=np.float32) / math.sqrt(d_c)
        b_same = pack_embed(v_same, dim=d_c, dtype="float16")
        with store.transaction():
            store.conn.executemany(
                "UPDATE main.semantic_facts SET embed = ? WHERE fact_id = ?",
                [(b_same, fid) for fid in range(100, 150)],
            )
        vec_hits = store.hybrid_retrieve(seed_entities=(), query_embed=v_same, top_k=12)
        assert [h.fact_id for h in vec_hits] == list(range(100, 112))

    # TS-07: Independent pure-NumPy dense power-iteration PPR built strictly from raw edges
    # (zero access to store._get_graph_cache()), covering a 4-hop chain & zero-weight dangling node.
    with _make_store(tmp_path, "ppr_ref", model_config=cfg, preset_name="bin-base") as store:
        chain_edges = [
            ("S", "A", 1.0),
            ("A", "B", 0.8),
            ("B", "C", 0.5),
            ("C", "E", 0.9),
            ("A", "D", 0.0),
        ]
        for s_id, d_id, conf in chain_edges:
            store.add_semantic_fact(s_id, "LINK", d_id, confidence=conf, exclusive=False)
        noise_edges = [(f"N_{i}", f"M_{i}", 1.0) for i in range(300)]
        # Add disconnected noise components so active frontier stays sparse.
        with store.transaction():
            store.conn.executemany(
                "INSERT INTO main.semantic_facts "
                "(src_id, rel_type, dst_id, fact_kind, confidence, status, source) "
                "VALUES (?, 'LINK', ?, 'DEFINITIONAL', ?, 'VERIFIED', 'noise')",
                noise_edges,
            )
        all_edges = [*chain_edges, *noise_edges]
        nodes: list[str] = []
        node_idx: dict[str, int] = {}
        for u, v, _ in all_edges:
            for nid in (u, v):
                if nid not in node_idx:
                    node_idx[nid] = len(nodes)
                    nodes.append(nid)
        n_nodes = len(nodes)
        adj = np.zeros((n_nodes, n_nodes), dtype=np.float64)
        for u, v, conf in all_edges:
            w = max(float(conf), 0.0)
            ui, vi = node_idx[u], node_idx[v]
            adj[ui, vi] += w
            if ui != vi:
                adj[vi, ui] += w
        out_deg = adj.sum(axis=1)
        dangling = out_deg == 0.0
        assert bool(dangling[node_idx["D"]]) is True
        trans = np.divide(adj, out_deg[:, None], out=np.zeros_like(adj), where=out_deg[:, None] > 0.0)

        damping = float(store.retrieval_config.ppr_damping)
        iters = int(store.retrieval_config.ppr_iters)
        seed_vec = np.zeros(n_nodes, dtype=np.float64)
        seed_vec[node_idx["S"]] = 1.0
        p = seed_vec.copy()
        for _ in range(iters):
            dm = float(p[dangling].sum())
            p_next = (1.0 - damping) * seed_vec + damping * (trans.T @ p + dm * seed_vec)
            diff = float(np.abs(p_next - p).sum())
            p = p_next
            if diff < 1e-6:
                break

        raw_scores = np.array(
            [0.5 * (p[node_idx[u]] + p[node_idx[v]]) * min(max(float(c), 0.0), 1.0) for u, v, c in all_edges],
            dtype=np.float64,
        )
        norm_scores = (raw_scores / float(raw_scores.max())).astype(np.float32)
        ref_by_pair = {(u, v): float(sc) for (u, v, _), sc in zip(all_edges, norm_scores.tolist(), strict=True)}
        expected_ranked = sorted(
            range(len(all_edges)),
            key=lambda i: (-float(norm_scores[i]), i + 1),
        )[:10]
        expected_pairs = [(all_edges[i][0], all_edges[i][1]) for i in expected_ranked]
        expected_vals = np.array([float(norm_scores[i]) for i in expected_ranked], dtype=np.float32)

        hits = store.hybrid_retrieve(seed_entities=("S",), top_k=10)
        got_pairs = [(h.src_id, h.dst_id) for h in hits]
        got_vals = np.array([h.ppr_score for h in hits], dtype=np.float32)
        assert got_pairs == expected_pairs
        assert np.allclose(got_vals, expected_vals, atol=1e-5, rtol=1e-5)
        assert ref_by_pair[("A", "D")] == 0.0
        assert all(ref_by_pair[(u, v)] > 0.0 for u, v, _ in chain_edges[:4])


def test_p1_m3_sleep_apis_indexes_lang_guards_and_seed_polish(tmp_path: pathlib.Path) -> None:
    import src.memory as mem_pkg
    import src.memory.store as store_mod

    # Gói 3 backward-compatible re-export parity.
    assert set(mem_pkg.__all__).issubset(set(store_mod.__all__))
    for sym in store_mod.__all__:
        assert hasattr(store_mod, sym)

    # pack_logits / unpack_logits default dtype from config when dtype=None.
    arr = np.linspace(-2.0, 2.0, 8, dtype=np.float32).reshape(2, 4)
    blob, shp, dt_used = pack_logits(arr)
    assert dt_used == "float16"
    assert np.allclose(unpack_logits(blob, shp), arr, atol=1e-2)

    cfg = _base_model_config()
    with _make_store(tmp_path, "m3_sleep", model_config=cfg, preset_name="bin-base") as store:
        # Titans surprise_momentum EMA smoothing.
        assert store.smooth_surprise(1.0, 0.2) == pytest.approx(
            cfg.memory.surprise_momentum * 0.2 + (1.0 - cfg.memory.surprise_momentum) * 1.0
        )

        # Populate buckets for 40/40/20 sample_replay_mix (batch_size=10 -> 4, 4, 2).
        new_ids = [
            store.add_replay_item(
                {"b": "new", "i": i}, bucket="new", level=2, surprise_score=0.5 + 0.1 * i, created_tick=i
            )
            for i in range(4)
        ]
        corr_id = store.add_replay_item(
            {"b": "corr"}, bucket="correction", level=2, surprise_score=1.0, prev_surprise=0.2, created_tick=5
        )
        for i in range(6):
            store.add_replay_item(
                {"b": "mw2", "i": i}, bucket="mini_world", level=2, surprise_score=0.3 + 0.05 * i, created_tick=i
            )
        for i in range(4):
            store.add_replay_item(
                {"b": "rev", "i": i}, bucket="review", level=0, surprise_score=0.4, created_tick=i
            )
        batch_a = store.sample_replay_mix(10, current_level=2, seed=42)
        batch_b = store.sample_replay_mix(10, current_level=2, seed=42)
        assert [x["item_id"] for x in batch_a] == [x["item_id"] for x in batch_b]
        assert len({x["item_id"] for x in batch_a}) == 10
        assert sum(1 for x in batch_a if x["bucket"] in {"new", "correction"}) == 4
        assert sum(1 for x in batch_a if x["bucket"] == "mini_world" and x["level"] == 2) == 4
        assert sum(1 for x in batch_a if x["bucket"] == "review") == 2

        # update_replay_priority & archive_replay_items.
        new_prio = store.update_replay_priority(corr_id, surprise_score=2.0, use_momentum=True)
        assert new_prio > 0.0
        assert store.archive_replay_items(new_ids[:2]) == 2
        assert len(store.get_replay_items(bucket="new")) == 2
        assert len(store.get_replay_items(bucket="new", include_archived=True)) == 4

        # mark_correction_applied & archive_episodes.
        ep1 = store.add_episode("EN", "a", session_id="s_m3", tick=1)
        ep2 = store.add_episode("VI", "b", session_id="s_m3", tick=5)
        cid1 = store.add_correction("EN", "x", "y", session_id="s_m3", episode_id=ep1, tick=2)
        assert store.mark_correction_applied(cid1) == 1
        assert store.get_corrections(applied=True)[0]["correction_id"] == cid1
        assert store.archive_episodes(session_id="s_m3", max_tick=2) == 1
        assert [e["episode_id"] for e in store.get_episodes(session_id="s_m3")] == [ep2]

        # P2 lang validation on Tier 1/3 methods.
        with pytest.raises(ValueError, match="lang"):
            store.upsert_session("bad_s", active_lang="FR")
        with pytest.raises(ValueError, match="lang"):
            store.append_working_turn("s_m3", "user", "DE", "hallo")
        with pytest.raises(ValueError, match="lang"):
            store.add_episode("JP", "hi")
        with pytest.raises(ValueError, match="lang"):
            store.get_episodes(lang="ES")

        # P1 tuned indexes visible in EXPLAIN QUERY PLAN.
        src_plan = " | ".join(
            str(r[3])
            for r in store.conn.execute(
                "EXPLAIN QUERY PLAN SELECT * FROM main.semantic_facts WHERE source = 'mini_world'"
            ).fetchall()
        )
        assert "idx_semantic_facts_source" in src_plan
        dep_plan = " | ".join(
            str(r[3])
            for r in store.conn.execute(
                "EXPLAIN QUERY PLAN SELECT * FROM main.collocations WHERE dep_id = 'CONCEPT:apple'"
            ).fetchall()
        )
        assert "idx_collocations_dep" in dep_plan
        ep_plan = " | ".join(
            str(r[3])
            for r in store.conn.execute(
                "EXPLAIN QUERY PLAN SELECT * FROM user_mem.episodes "
                "WHERE archived = 0 AND session_id = 's_m3' ORDER BY tick DESC, episode_id DESC"
            ).fetchall()
        )
        assert "idx_episodes_archived_session_tick" in ep_plan
        assert "TEMP B-TREE" not in ep_plan

    # P2 lexicon_vi.json: zero duplicate sense_rank per surface & all multi-syllable marked compound.
    lex_vi = json.loads((SEED_DIR / "lexicon_vi.json").read_text(encoding="utf-8"))
    ranks_by_surf: dict[str, list[int]] = {}
    for row in lex_vi:
        surf = str(row["surface"]).lower()
        ranks_by_surf.setdefault(surf, []).append(int(row["sense_rank"]))
        if " " in surf:
            assert (row.get("features") or {}).get("compound") is True, f"Missing compound flag: {surf!r}"
    for surf, ranks in ranks_by_surf.items():
        assert len(ranks) == len(set(ranks)), f"Duplicate sense_rank on VI surface {surf!r}: {ranks}"


def test_v_p0_03_candidate_filtering_cache_isolation_and_pack_shadowing(
    tmp_path: pathlib.Path,
) -> None:
    cfg = _base_model_config()
    d_c = cfg.presets["bin-base"].concept_vec_dim
    v_main = _unit_vec(d_c, 3)
    v_pack = _unit_vec(d_c, 4)
    v_cand = _unit_vec(d_c, 5)

    default_rf = RetrievedFact(1, "A", "REL", "B", "TRANSIENT", 1, 1.0, 0.5, 0.5, 0.0, "main", 0, None, 0)
    assert default_rf.status == "VERIFIED"

    pdir = tmp_path / "cand_pack_src"
    with MemoryStore(pdir / "b.db", pdir / "u.db", model_config=cfg, preset_name="bin-base") as ps:
        ps.upsert_concept("CONCEPT:shadow", "ENTITY", gloss_en="pack verified", status="VERIFIED")
        ps.add_concept_relation("CONCEPT:shadow", "IS_A", "CONCEPT:entity", weight=0.9, status="VERIFIED")
        ps.upsert_lexicon_en("shadowword", "shadowword", "NOUN", "CONCEPT:shadow", prior_prob=0.8, status="VERIFIED")
        ps.upsert_lexicon_vi("bóng", "NOUN", "CONCEPT:shadow", prior_prob=0.8, status="VERIFIED")
        ps.upsert_construction(
            "CX_SHADOW",
            "EN",
            "ASSERT",
            "pack_cx",
            [{"kind": "literal", "text": "pack"}],
            {},
            priority=1.0,
            status="VERIFIED",
        )
        ps.add_semantic_fact(
            "CONCEPT:shadow",
            "AT_IN",
            "CONCEPT:vault",
            fact_kind="DEFINITIONAL",
            confidence=0.9,
            source="pack",
            status="VERIFIED",
            embed=v_pack,
        )
        pack_snap = ps.safe_snapshot(tmp_path / "cand_pack_ro.db", which="base")

    with _make_store(tmp_path, "cand_main", model_config=cfg, preset_name="bin-base") as store:
        store.upsert_concept("CONCEPT:ok", "ENTITY", gloss_en="ok", status="SEED")
        store.upsert_concept("CONCEPT:cand_only", "ENTITY", gloss_en="cand", status="CANDIDATE")
        store.upsert_concept("CONCEPT:rej_only", "ENTITY", gloss_en="rej", status="REJECTED")
        store.add_concept_relation("CONCEPT:ok", "IS_A", "CONCEPT:root", status="SEED")
        store.add_concept_relation("CONCEPT:ok", "HAS_PROP", "CONCEPT:tentative", status="CANDIDATE")
        store.upsert_lexicon_en("okword", "okword", "NOUN", "CONCEPT:ok", status="SEED")
        store.upsert_lexicon_en("candword", "candword", "NOUN", "CONCEPT:cand_only", status="CANDIDATE")
        store.upsert_lexicon_vi("tốt", "NOUN", "CONCEPT:ok", status="SEED")
        store.upsert_lexicon_vi("nháp", "NOUN", "CONCEPT:cand_only", status="CANDIDATE")
        store.upsert_construction(
            "CX_OK", "EN", "ASSERT", "ok_cx", [{"kind": "literal", "text": "ok"}], {}, status="SEED"
        )
        store.upsert_construction(
            "CX_CAND",
            "EN",
            "ASSERT",
            "cand_cx",
            [{"kind": "literal", "text": "cand"}],
            {},
            status="CANDIDATE",
        )
        store.upsert_pragmatic_wrapper(
            "WRP_OK", "VI", "SUFFIX", "polite", suffix_text="ạ", status="SEED"
        )
        store.upsert_pragmatic_wrapper(
            "WRP_CAND", "VI", "SUFFIX", "draft", suffix_text="nhé", status="CANDIDATE"
        )
        store.upsert_collocation("EN", "CONCEPT:ok", "CONCEPT:good", status="SEED")
        store.upsert_collocation("EN", "CONCEPT:ok", "CONCEPT:draft", status="CANDIDATE")
        store.add_semantic_fact(
            "CONCEPT:ok",
            "AT_IN",
            "CONCEPT:room",
            fact_kind="TRANSIENT",
            status="VERIFIED",
            embed=v_main,
        )
        store.add_semantic_fact(
            "CONCEPT:ok",
            "AT_IN",
            "CONCEPT:attic",
            fact_kind="TRANSIENT",
            status="CANDIDATE",
            embed=v_cand,
        )
        store.conn.execute(
            "INSERT INTO main.semantic_facts "
            "(src_id, rel_type, dst_id, fact_kind, polarity, confidence, valid_from_tick, "
            "valid_to_tick, conflict_flag, conflict_group, source, status) "
            "VALUES ('CONCEPT:ok', 'IS_A', 'CONCEPT:draft_type', 'DEFINITIONAL', 1, 1.0, 0, "
            "NULL, 1, 'CONCEPT:ok|IS_A', 'user', 'CANDIDATE')"
        )
        store.conn.commit()
        cand_q_id = store.add_induction_candidate(
            "EN", "ASSERT", [{"kind": "literal", "text": "draft"}], mdl_gain=2.0, status="CANDIDATE"
        )
        rej_q_id = store.add_induction_candidate(
            "EN", "ASSERT", [{"kind": "literal", "text": "bad"}], mdl_gain=1.0, status="REJECTED"
        )

        # (a) CANDIDATE excluded by default across all knowledge read paths.
        assert [f["dst_id"] for f in store.get_active_facts(src_id="CONCEPT:ok", rel_type="AT_IN")] == ["CONCEPT:room"]
        assert store.get_conflicting_facts(conflict_group="CONCEPT:ok|IS_A") == []
        assert [r["dst_id"] for r in store.query_hop("CONCEPT:ok", "AT_IN", direction="out")] == ["CONCEPT:room"]
        assert store.query_hop("CONCEPT:ok", "HAS_PROP", direction="out", include_ontology=True) == []
        ret_default = store.hybrid_retrieve(
            seed_entities=("CONCEPT:ok",), query_embed=v_cand, top_k=10, include_ontology=True
        )
        assert {(h.rel_type, h.dst_id): h.status for h in ret_default} == {
            ("AT_IN", "CONCEPT:room"): "VERIFIED",
            ("IS_A", "CONCEPT:root"): "SEED",
        }
        assert store.lookup_lexicon_en("candword") == []
        assert len(store.lookup_lexicon_en("okword")) == 1
        assert store.lookup_lexicon_vi("nháp") == []
        assert store.lookup_lexicon_vi("nhap", allow_no_accent=True) == []
        assert len(store.lookup_lexicon_vi("tốt")) == 1
        assert store.lookup_surface_for_concept("CONCEPT:cand_only", "EN") == []
        assert store.lookup_surface_for_concept("CONCEPT:cand_only", "VI") == []
        assert [c["concept_id"] for c in store.list_concepts()] == ["CONCEPT:ok"]
        assert [r["dst_id"] for r in store.get_concept_relations(src_id="CONCEPT:ok")] == ["CONCEPT:root"]
        assert [c["construction_id"] for c in store.get_constructions(lang="EN")] == ["CX_OK"]
        assert [w["wrapper_id"] for w in store.get_pragmatic_wrappers(lang="VI")] == ["WRP_OK"]
        assert [c["dep_id"] for c in store.get_collocations(lang="EN")] == ["CONCEPT:good"]

        # list_induction_candidates keeps showing CANDIDATE by default (excluding REJECTED).
        assert [r["candidate_id"] for r in store.list_induction_candidates()] == [cand_q_id]
        assert [r["candidate_id"] for r in store.list_induction_candidates(status="REJECTED")] == [rej_q_id]

        # (b) Explicit include_candidates=True & status=... surface CANDIDATE with status preserved.
        assert {
            f["dst_id"]
            for f in store.get_active_facts(
                src_id="CONCEPT:ok", rel_type="AT_IN", include_candidates=True
            )
        } == {"CONCEPT:room", "CONCEPT:attic"}
        cf_c = store.get_conflicting_facts(conflict_group="CONCEPT:ok|IS_A", include_candidates=True)
        assert len(cf_c) == 1 and cf_c[0]["status"] == "CANDIDATE"
        assert {
            r["dst_id"]
            for r in store.query_hop("CONCEPT:ok", "AT_IN", direction="out", include_candidates=True)
        } == {"CONCEPT:room", "CONCEPT:attic"}
        hop_ont_c = store.query_hop(
            "CONCEPT:ok", "HAS_PROP", direction="out", include_ontology=True, include_candidates=True
        )
        assert len(hop_ont_c) == 1 and hop_ont_c[0]["status"] == "CANDIDATE"
        ret_with_cand = store.hybrid_retrieve(
            seed_entities=("CONCEPT:ok",),
            query_embed=v_cand,
            top_k=10,
            include_ontology=True,
            include_candidates=True,
        )
        by_edge = {(h.rel_type, h.dst_id): h.status for h in ret_with_cand}
        assert by_edge == {
            ("AT_IN", "CONCEPT:room"): "VERIFIED",
            ("AT_IN", "CONCEPT:attic"): "CANDIDATE",
            ("IS_A", "CONCEPT:draft_type"): "CANDIDATE",
            ("IS_A", "CONCEPT:root"): "SEED",
            ("HAS_PROP", "CONCEPT:tentative"): "CANDIDATE",
        }

        # _GraphCache isolates include_candidates=False vs True (no cross-poisoning).
        c_no = store._get_graph_cache(
            active_only=True, include_packs=True, include_ontology=True, include_candidates=False
        )
        c_yes = store._get_graph_cache(
            active_only=True, include_packs=True, include_ontology=True, include_candidates=True
        )
        assert c_no is not c_yes and c_no.stamp != c_yes.stamp
        assert c_no.n_facts == 2 and c_yes.n_facts == 5
        ret_again = store.hybrid_retrieve(
            seed_entities=("CONCEPT:ok",), query_embed=v_cand, top_k=10, include_ontology=True
        )
        assert all(h.status in ACTIVE_FACT_STATUSES for h in ret_again)

        assert len(store.lookup_lexicon_en("candword", include_candidates=True)) == 1
        assert len(store.lookup_lexicon_vi("nháp", include_candidates=True)) == 1
        assert len(store.lookup_lexicon_vi("nhap", allow_no_accent=True, include_candidates=True)) == 1
        assert len(store.lookup_surface_for_concept("CONCEPT:cand_only", "EN", include_candidates=True)) == 1
        assert len(store.lookup_surface_for_concept("CONCEPT:cand_only", "VI", include_candidates=True)) == 1
        assert [c["concept_id"] for c in store.list_concepts(include_candidates=True)] == [
            "CONCEPT:cand_only",
            "CONCEPT:ok",
        ]
        assert [c["concept_id"] for c in store.list_concepts(status="CANDIDATE")] == ["CONCEPT:cand_only"]
        assert [c["concept_id"] for c in store.list_concepts(status=("SEED",), include_candidates=True)] == ["CONCEPT:ok"]
        assert {
            r["dst_id"] for r in store.get_concept_relations(src_id="CONCEPT:ok", include_candidates=True)
        } == {"CONCEPT:root", "CONCEPT:tentative"}
        assert {
            c["construction_id"] for c in store.get_constructions(lang="EN", include_candidates=True)
        } == {"CX_OK", "CX_CAND"}
        assert [c["construction_id"] for c in store.get_constructions(lang="EN", status="CANDIDATE")] == ["CX_CAND"]
        assert {
            w["wrapper_id"] for w in store.get_pragmatic_wrappers(lang="VI", include_candidates=True)
        } == {"WRP_OK", "WRP_CAND"}
        assert {
            c["dep_id"] for c in store.get_collocations(lang="EN", include_candidates=True)
        } == {"CONCEPT:good", "CONCEPT:draft"}

        # (c) main CANDIDATE must NOT shadow an attached RO-pack VERIFIED row when include_candidates=False.
        store.upsert_concept("CONCEPT:shadow", "ENTITY", gloss_en="main candidate", status="CANDIDATE")
        store.add_concept_relation("CONCEPT:shadow", "IS_A", "CONCEPT:entity", weight=0.1, status="CANDIDATE")
        store.upsert_lexicon_en("shadowword", "shadowword", "NOUN", "CONCEPT:shadow", prior_prob=0.1, status="CANDIDATE")
        store.upsert_lexicon_vi("bóng", "NOUN", "CONCEPT:shadow", prior_prob=0.1, status="CANDIDATE")
        store.upsert_construction(
            "CX_SHADOW",
            "EN",
            "ASSERT",
            "main_cand_cx",
            [{"kind": "literal", "text": "main"}],
            {},
            priority=9.0,
            status="CANDIDATE",
        )
        store.add_semantic_fact(
            "CONCEPT:shadow",
            "AT_IN",
            "CONCEPT:vault",
            fact_kind="DEFINITIONAL",
            confidence=0.1,
            source="user",
            status="CANDIDATE",
            embed=v_cand,
        )
        store.attach_pack(pack_snap, alias="pack_ro")

        af = store.get_active_facts(src_id="CONCEPT:shadow", rel_type="AT_IN")
        assert len(af) == 1 and af[0]["source_db"] == "pack_ro" and af[0]["status"] == "VERIFIED"
        hp = store.query_hop("CONCEPT:shadow", "AT_IN", direction="out")
        assert len(hp) == 1 and hp[0]["source_db"] == "pack_ro" and hp[0]["status"] == "VERIFIED"
        hp_ont = store.query_hop("CONCEPT:shadow", "IS_A", direction="out", include_ontology=True)
        assert len(hp_ont) == 1 and hp_ont[0]["source_db"] == "pack_ro" and hp_ont[0]["status"] == "VERIFIED"
        hr = store.hybrid_retrieve(
            seed_entities=("CONCEPT:shadow",), query_embed=v_pack, top_k=10, include_ontology=True
        )
        sh_fact = next(h for h in hr if h.src_id == "CONCEPT:shadow" and h.rel_type == "AT_IN")
        assert sh_fact.source_db == "pack_ro" and sh_fact.status == "VERIFIED"
        sh_ont = next(h for h in hr if h.src_id == "CONCEPT:shadow" and h.rel_type == "IS_A")
        assert sh_ont.source_db == "pack_ro" and sh_ont.status == "VERIFIED"
        sh_c = next(c for c in store.list_concepts() if c["concept_id"] == "CONCEPT:shadow")
        assert sh_c["source_db"] == "pack_ro" and sh_c["status"] == "VERIFIED"
        sh_rel = store.get_concept_relations(src_id="CONCEPT:shadow", rel_type="IS_A")
        assert len(sh_rel) == 1 and sh_rel[0]["source_db"] == "pack_ro" and sh_rel[0]["status"] == "VERIFIED"
        sh_en = store.lookup_lexicon_en("shadowword")
        assert len(sh_en) == 1 and sh_en[0]["source_db"] == "pack_ro" and sh_en[0]["status"] == "VERIFIED"
        sh_vi = store.lookup_lexicon_vi("bóng")
        assert len(sh_vi) == 1 and sh_vi[0]["source_db"] == "pack_ro" and sh_vi[0]["status"] == "VERIFIED"
        sh_s_en = store.lookup_surface_for_concept("CONCEPT:shadow", "EN")
        assert len(sh_s_en) == 1 and sh_s_en[0]["source_db"] == "pack_ro" and sh_s_en[0]["status"] == "VERIFIED"
        sh_s_vi = store.lookup_surface_for_concept("CONCEPT:shadow", "VI")
        assert len(sh_s_vi) == 1 and sh_s_vi[0]["source_db"] == "pack_ro" and sh_s_vi[0]["status"] == "VERIFIED"
        sh_cx = next(c for c in store.get_constructions(lang="EN") if c["construction_id"] == "CX_SHADOW")
        assert sh_cx["source_db"] == "pack_ro" and sh_cx["status"] == "VERIFIED"

        # With include_candidates=True, main CANDIDATE takes main-first precedence with status == "CANDIDATE".
        hr_cand = store.hybrid_retrieve(
            seed_entities=("CONCEPT:shadow",),
            query_embed=v_cand,
            top_k=10,
            include_ontology=True,
            include_candidates=True,
        )
        sh_fact_c = next(h for h in hr_cand if h.src_id == "CONCEPT:shadow" and h.rel_type == "AT_IN")
        assert sh_fact_c.source_db == "main" and sh_fact_c.status == "CANDIDATE"
        sh_ont_c = next(h for h in hr_cand if h.src_id == "CONCEPT:shadow" and h.rel_type == "IS_A")
        assert sh_ont_c.source_db == "main" and sh_ont_c.status == "CANDIDATE"

        # Active status filter preserves indexed SEARCH plan (no full table SCAN).
        plan = " | ".join(
            str(r[3])
            for r in store.conn.execute(
                "EXPLAIN QUERY PLAN "
                "SELECT * FROM main.semantic_facts "
                "WHERE src_id = 'CONCEPT:ok' AND valid_to_tick IS NULL "
                "AND status IN ('SEED', 'VERIFIED') "
                "UNION "
                "SELECT * FROM main.semantic_facts "
                "WHERE dst_id = 'CONCEPT:ok' AND valid_to_tick IS NULL "
                "AND status IN ('SEED', 'VERIFIED')"
            ).fetchall()
        )
        assert "SEARCH" in plan and "SCAN" not in plan

    # should_use_ann() excludes CANDIDATE rows by default.
    tiny_ann_cfg = dataclasses.replace(
        cfg,
        memory=dataclasses.replace(
            cfg.memory,
            retrieval=dataclasses.replace(cfg.memory.retrieval, ann_switch_threshold=1),
        ),
    )
    with _make_store(tmp_path, "ann_cand", model_config=tiny_ann_cfg, preset_name="bin-base") as ann_s:
        ann_s.add_semantic_fact("A", "LINK", "B", status="VERIFIED", exclusive=False)
        ann_s.add_semantic_fact("A", "LINK", "C", status="CANDIDATE", exclusive=False)
        assert ann_s.should_use_ann() is False
        assert ann_s.should_use_ann(include_candidates=True) is True


def test_ts10_concurrent_wal_rw_and_safe_snapshot_integrity(tmp_path: pathlib.Path) -> None:
    """TS-10 & CM-06: multi-threaded WAL read-modify-write + online safe_snapshot integrity & open-tx guard."""
    cfg = _base_model_config()
    db_dir = tmp_path / "wal_conc"
    base_db = db_dir / "base_knowledge.db"
    user_db = db_dir / "user_memory.db"
    snap_dir = tmp_path / "snaps"
    snap_dir.mkdir(parents=True, exist_ok=True)
    d_c = cfg.presets["bin-nano"].concept_vec_dim
    seed_vec = _unit_vec(d_c, 0)

    with MemoryStore(base_db, user_db, model_config=cfg, preset_name="bin-nano") as init_store:
        init_store.upsert_concept("CONCEPT:hub", "CONTAINER", gloss_en="hub", embed=seed_vec)
        init_store.upsert_concept("CONCEPT:item_init", "ENTITY", gloss_en="init", embed=seed_vec)
        init_store.add_semantic_fact("CONCEPT:item_init", "AT_IN", "CONCEPT:hub", embed=seed_vec, exclusive=False)
        # CM-06: calling safe_snapshot inside an open write transaction must raise RuntimeError.
        with init_store.transaction():
            init_store.upsert_concept("CONCEPT:open_tx_guard", "ENTITY", gloss_en="guard")
            with pytest.raises(RuntimeError):
                init_store.safe_snapshot(snap_dir / "forbidden_in_tx.db", which="base")
        assert not (snap_dir / "forbidden_in_tx.db").exists()

    init_lock = threading.Lock()
    barrier = threading.Barrier(4)
    snap_paths: list[pathlib.Path] = []
    snap_lock = threading.Lock()

    def _open_worker_store() -> MemoryStore:
        with init_lock:
            return MemoryStore(base_db, user_db, model_config=cfg, preset_name="bin-nano")

    def _writer() -> int:
        with _open_worker_store() as st:
            barrier.wait(timeout=15.0)
            for i in range(16):
                cid = f"CONCEPT:w_{i}"
                vec = _unit_vec(d_c, i % d_c)
                with st.transaction():
                    st.upsert_concept(cid, "ENTITY", gloss_en=f"w{i}", embed=vec)
                    st.add_semantic_fact(cid, "AT_IN", "CONCEPT:hub", embed=vec, valid_from_tick=i, exclusive=False)
                active = st.get_active_facts(src_id=cid)
                assert len(active) == 1
                st.add_episode("EN", f"turn {i}", output_text=f"ok {i}", session_id="conc_s", tick=i, embed=vec)
        return 16

    def _reader(worker_id: int) -> int:
        seen_total = 0
        with _open_worker_store() as st:
            barrier.wait(timeout=15.0)
            for i in range(20):
                hits = st.hybrid_retrieve(
                    seed_entities=("CONCEPT:hub",),
                    query_embed=_unit_vec(d_c, (worker_id + i) % d_c),
                    top_k=8,
                )
                assert len(hits) >= 1
                seen_total += len(hits)
                counts = st.table_counts()
                assert counts["semantic_facts"] >= 1
        return seen_total

    def _snapshotter() -> int:
        with _open_worker_store() as st:
            barrier.wait(timeout=15.0)
            for i in range(4):
                b_snap = st.safe_snapshot(snap_dir / f"base_{i}.db", which="base", strict_checkpoint=False)
                u_snap = st.safe_snapshot(snap_dir / f"user_{i}.db", which="user", strict_checkpoint=False)
                with snap_lock:
                    snap_paths.extend((b_snap, u_snap))
        return 8

    with ThreadPoolExecutor(max_workers=4) as pool:
        futs = [pool.submit(_writer), pool.submit(_reader, 1), pool.submit(_reader, 2), pool.submit(_snapshotter)]
        results = [f.result(timeout=30.0) for f in futs]
    assert results[0] == 16 and results[1] >= 20 and results[2] >= 20 and results[3] == 8
    assert len(snap_paths) == 8

    for sp in snap_paths:
        assert sp.is_file()
        for sfx in ("-wal", "-shm", "-journal"):
            assert not pathlib.Path(f"{sp}{sfx}").exists(), f"Unexpected sidecar {sp}{sfx}"
        conn = sqlite3.connect(f"{sp.resolve().as_uri()}?mode=ro", uri=True, timeout=5.0)
        try:
            chk = conn.execute("PRAGMA integrity_check").fetchone()
            assert chk is not None and str(chk[0]).lower() == "ok", (sp.name, chk)
        finally:
            conn.close()

    with MemoryStore(base_db, user_db, model_config=cfg, preset_name="bin-nano") as verify_store:
        assert verify_store.table_counts()["semantic_facts"] == 17
        assert verify_store.table_counts()["episodes"] == 16
        for schema in ("main", "user_mem"):
            chk = verify_store.conn.execute(f"PRAGMA {schema}.integrity_check").fetchone()
            assert chk is not None and str(chk[0]).lower() == "ok"

