"""Tests for portable ``.binpkg`` bundle export, verification, security, and import (§3.9, §6.1)."""

from __future__ import annotations

import hashlib
import json
import ntpath
import os
import pathlib
import sqlite3
import stat
import struct
import subprocess
import sys
import types
import warnings
import zipfile
from typing import Any

import numpy as np
import pytest
import torch

from scripts import _bundle_io as _bio
from scripts import export_bundle as eb
from scripts._common import load_unified_checkpoint
from src.config import load_model_config, resolve_effective_config
from src.core import BinBrain, build_variant_model
from src.env.interface import Observation
from src.learning.plasticity import EMAModel
from src.memory.store import SCHEMA_VERSION, MemoryStore
from src.representation.graph import Lang

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
SCRIPT_PATH = REPO_ROOT / "scripts" / "export_bundle.py"


def _nano_cfg():
    return resolve_effective_config(
        load_model_config(REPO_ROOT), cuda_available=False,
        profile_override="cpu-debug", preset_override="bin-nano", variant_override="M1",
    )


def _unit_vec(dim: int, seed: int) -> np.ndarray:
    v = np.random.default_rng(seed).standard_normal(dim).astype(np.float32)
    return v / float(np.linalg.norm(v) + 1e-12)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest().lower()


def _make_populated_db(
    db_dir: pathlib.Path, *, load_seed: bool = False, include_private: bool = True
) -> tuple[pathlib.Path, pathlib.Path, np.ndarray]:
    cfg = load_model_config(REPO_ROOT)
    dim = cfg.presets["bin-nano"].concept_vec_dim
    vec = _unit_vec(dim, 7)
    db_dir.mkdir(parents=True, exist_ok=True)
    base_db, user_db = db_dir / "base_knowledge.db", db_dir / "user_memory.db"
    with MemoryStore(base_db, user_db, model_config=cfg, preset_name="bin-nano") as store:
        if load_seed:
            store.load_seed_dir()
        store.upsert_concept("CONCEPT:cat", "ENTITY", gloss_en="cat", gloss_vi="con mèo", embed=vec)
        store.upsert_concept("CONCEPT:box", "CONTAINER", gloss_en="box", gloss_vi="cái hộp", embed=_unit_vec(dim, 8))
        store.add_semantic_fact("CONCEPT:cat", "AT_IN", "CONCEPT:box", fact_kind="TRANSIENT", source="seed", embed=vec, valid_from_tick=1)
        if include_private:
            store.upsert_session("priv-sess", current_tick=3, active_lang="VI", state_blob=b"\xca\xfe\xba\xbe")
            store.add_episode("VI", "Bí mật riêng tư của người dùng ạ", output_text="Đã ghi nhớ.", session_id="priv-sess", embed=vec)
            store.add_replay_item({"secret": "private-token-123"}, bucket="correction", surprise_score=2.5)
    return base_db, user_db, vec


def _make_tiny_ckpt(path: pathlib.Path) -> pathlib.Path:
    torch.save({
        "model_state_dict": {"w": torch.tensor([1.0, 2.0, 3.0]), "idx": torch.tensor([0, 1], dtype=torch.int64)},
        "ema_state_dict": {"w": torch.tensor([10.0, 20.0, 30.0])},
        "config_resolved": _nano_cfg().to_dict(),
    }, path)
    return path


def _export_good(tmp_path: pathlib.Path) -> pathlib.Path:
    src_dir = tmp_path / "src"
    _make_populated_db(src_dir)
    ckpt = _make_tiny_ckpt(tmp_path / "ckpt.pt")
    pkg = tmp_path / "good.binpkg"
    eb.export_bundle(output=pkg, db_dir=src_dir, checkpoint=ckpt, preset="bin-nano", variant="M1")
    return pkg


def _rewrite_zip(
    src_zip: pathlib.Path, dst_zip: pathlib.Path, *,
    mutate: dict[str, bytes] | None = None, drop: set[str] | None = None,
    extra: list[tuple[zipfile.ZipInfo | str, bytes]] | None = None,
    rehash_manifest: bool = False, manifest_patch: dict[str, Any] | None = None,
) -> pathlib.Path:
    mutate, drop, extra = mutate or {}, drop or set(), extra or []
    items: list[tuple[zipfile.ZipInfo, bytes]] = []
    manifest_obj: dict[str, Any] | None = None
    with zipfile.ZipFile(src_zip, "r") as zin:
        for info in zin.infolist():
            if info.filename in drop:
                continue
            data = mutate.get(info.filename, zin.read(info.filename))
            if info.filename == eb.MANIFEST_FILENAME:
                manifest_obj = json.loads(data.decode("utf-8"))
            items.append((info, data))
    if manifest_obj is not None and (rehash_manifest or manifest_patch):
        if rehash_manifest:
            for info, data in items:
                if info.filename in manifest_obj["sha256"]:
                    manifest_obj["sha256"][info.filename] = _sha256_bytes(data)
                    manifest_obj["sizes"][info.filename] = len(data)
        if manifest_patch:
            manifest_obj.update(manifest_patch)
        mb = (json.dumps(manifest_obj, indent=2) + "\n").encode("utf-8")
        items = [(i, mb if i.filename == eb.MANIFEST_FILENAME else d) for i, d in items]
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", UserWarning)
        with zipfile.ZipFile(dst_zip, "w", compression=zipfile.ZIP_STORED) as zout:
            for info, data in items:
                zi = zipfile.ZipInfo(info.filename)
                zi.compress_type, zi.external_attr = zipfile.ZIP_STORED, info.external_attr
                zout.writestr(zi, data, compress_type=zipfile.ZIP_STORED)
            for spec, data in extra:
                zi = zipfile.ZipInfo(spec) if isinstance(spec, str) else spec
                zi.compress_type = zipfile.ZIP_STORED
                zout.writestr(zi, data, compress_type=zipfile.ZIP_STORED)
    return dst_zip


def test_export_zip_stored_manifest_and_sha256(tmp_path: pathlib.Path) -> None:
    src_dir = tmp_path / "src"
    _make_populated_db(src_dir)
    out_pkg = tmp_path / "out" / "bin-nano-test.binpkg"
    res = eb.export_bundle(
        name="bin-nano-test", output=out_pkg, db_dir=src_dir,
        checkpoint=_make_tiny_ckpt(tmp_path / "ckpt.pt"), preset="bin-nano", variant="M1", version="0.1.0",
    )
    assert res.output_path == out_pkg.resolve() and out_pkg.is_file()
    assert [p.name for p in out_pkg.parent.iterdir()] == ["bin-nano-test.binpkg"]

    req = {
        "bundle_format_version", "model_name", "version", "schema_version", "git_rev", "created_at_utc",
        "preset", "variant", "weights_file", "weights_format", "weights_source", "config_resolved",
        "include_user_memory", "packs", "sha256", "sizes",
    }
    with zipfile.ZipFile(out_pkg, "r") as zf:
        infos = zf.infolist()
        assert infos and all(i.compress_type == zipfile.ZIP_STORED for i in infos)
        assert {i.filename for i in infos} == {"manifest.json", "weights.pt", "base_knowledge.db"}
        m = json.loads(zf.read("manifest.json").decode("utf-8"))
        assert req <= set(m)
        assert (m["bundle_format_version"], m["model_name"], m["version"], m["schema_version"]) == (eb.BUNDLE_FORMAT_VERSION, "bin-nano-test", "0.1.0", SCHEMA_VERSION)
        assert (m["preset"], m["variant"], m["weights_file"], m["weights_format"], m["weights_source"]) == ("bin-nano", "M1", "weights.pt", "pt", "ema")
        assert m["include_user_memory"] is False and m["packs"] == []
        assert "manifest.json" not in m["sha256"] and set(m["sha256"]) == set(m["sizes"]) == {"weights.pt", "base_knowledge.db"}
        for member, exp_hex in m["sha256"].items():
            raw = zf.read(member)
            assert _sha256_bytes(raw) == exp_hex and m["sizes"][member] == len(raw)
    insp = eb.inspect_bundle(out_pkg, verify=True)
    assert insp.verified and insp.all_stored


def test_tamper_extra_and_missing_member_rejected_without_corrupting_target(tmp_path: pathlib.Path) -> None:
    good_pkg = _export_good(tmp_path)
    target = tmp_path / "existing_install"
    target.mkdir()
    sentinel, user_sentinel = target / "base_knowledge.db", target / "user_memory.db"
    sentinel.write_bytes(b"UNTOUCHED_BASE")
    user_sentinel.write_bytes(b"PRIVATE_USER")

    with zipfile.ZipFile(good_pkg, "r") as zf:
        raw_w, raw_db = bytearray(zf.read("weights.pt")), bytearray(zf.read("base_knowledge.db"))
    raw_w[len(raw_w) // 2] ^= 0x01
    raw_db[len(raw_db) // 2] ^= 0x01

    cases = (
        (_rewrite_zip(good_pkg, tmp_path / "bad_w.binpkg", mutate={"weights.pt": bytes(raw_w)}), "SHA-256 mismatch"),
        (_rewrite_zip(good_pkg, tmp_path / "bad_db.binpkg", mutate={"base_knowledge.db": bytes(raw_db)}), "SHA-256 mismatch"),
        (_rewrite_zip(good_pkg, tmp_path / "extra.binpkg", extra=[("sneaky.txt", b"boom")]), "Archive members mismatch"),
        (_rewrite_zip(good_pkg, tmp_path / "missing.binpkg", drop={"weights.pt"}), "Archive members mismatch"),
        (_rewrite_zip(good_pkg, tmp_path / "bad_sz.binpkg", manifest_patch={"sizes": {"weights.pt": 1, "base_knowledge.db": len(raw_db)}}), "Size mismatch"),
    )
    for pkg, pat in cases:
        with pytest.raises(ValueError, match=pat):
            eb.import_bundle(pkg, target, keep_user_memory=True)
        assert sentinel.read_bytes() == b"UNTOUCHED_BASE" and user_sentinel.read_bytes() == b"PRIVATE_USER"
        assert not (target / "weights.pt").exists()

    fresh = tmp_path / "never_created"
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        eb.import_bundle(cases[0][0], fresh)
    assert not fresh.exists()


def _manifest_with_pack(src_zip: pathlib.Path, pack_name: str, payload: bytes) -> dict[str, Any]:
    """Return a manifest patch that registers *pack_name* with valid SHA-256 and byte size."""
    with zipfile.ZipFile(src_zip, "r") as zin:
        manifest = json.loads(zin.read(eb.MANIFEST_FILENAME).decode("utf-8"))
    packs = [*manifest["packs"], pack_name]
    sha_map = {**manifest["sha256"], pack_name: _sha256_bytes(payload)}
    sizes = {**manifest["sizes"], pack_name: len(payload)}
    return {"packs": packs, "sha256": sha_map, "sizes": sizes}


@pytest.mark.parametrize(("evil_name", "match_pat"), [
    ("../evil.txt", r"Unsafe archive component"),
    ("packs/../../evil.txt", r"Unsafe archive component"),
    ("/abs/evil.txt", r"Absolute/backslash path forbidden"),
    ("C:/evil.txt", r"Windows drive/UNC path forbidden|Absolute/backslash path forbidden"),
    ("C:evil.txt", r"Windows drive/UNC path forbidden"),
    (r"\\server\share\evil.txt", r"Absolute/backslash path forbidden"),
    (r"packs\backslash.db", r"Absolute/backslash path forbidden"),
    ("base_knowledge.db-wal", r"SQLite journal/WAL/SHM sidecar forbidden"),
    ("base_knowledge.db-shm", r"SQLite journal/WAL/SHM sidecar forbidden"),
    ("base_knowledge.db-journal", r"SQLite journal/WAL/SHM sidecar forbidden"),
])
def test_zip_slip_and_forbidden_entries_rejected(tmp_path: pathlib.Path, evil_name: str, match_pat: str) -> None:
    good_pkg = _export_good(tmp_path)
    target = tmp_path / "target"
    # Verify _validate_entry directly with verbatim filename (bypassing _validate_manifest & Windows ZipInfo '\\'->'/').
    zi_raw = zipfile.ZipInfo("placeholder")
    zi_raw.filename = evil_name
    with pytest.raises(ValueError, match=match_pat):
        _bio._validate_entry(zi_raw, target.resolve())
    evil_pkg = _rewrite_zip(good_pkg, tmp_path / "evil.binpkg", extra=[(evil_name, b"pwned")])
    import_pat = (
        rf"{match_pat}|Archive members mismatch"
        if evil_name == r"packs\backslash.db" and os.sep == "\\"
        else match_pat
    )
    if "\\" in evil_name:
        norm_b = evil_name.replace("\\", "/").encode("utf-8")
        raw_b = evil_name.encode("utf-8")
        patched = evil_pkg.read_bytes().replace(norm_b, raw_b)
        assert raw_b in patched
        evil_pkg.write_bytes(patched)
    with pytest.raises(ValueError, match=import_pat):
        eb.import_bundle(evil_pkg, target)
    assert not target.exists() and not (tmp_path / "evil.txt").exists()


def test_duplicate_and_symlink_members_rejected(tmp_path: pathlib.Path) -> None:
    good_pkg = _export_good(tmp_path)
    with zipfile.ZipFile(good_pkg, "r") as zf:
        raw_w = zf.read("weights.pt")
    with pytest.raises(ValueError, match="Duplicate"):
        eb.import_bundle(_rewrite_zip(good_pkg, tmp_path / "dup.binpkg", extra=[("weights.pt", raw_w)]), tmp_path / "t1")
    with pytest.raises(ValueError, match="Duplicate"):
        eb.import_bundle(_rewrite_zip(good_pkg, tmp_path / "dup_c.binpkg", extra=[("WEIGHTS.PT", raw_w)]), tmp_path / "t2")
    sym = zipfile.ZipInfo("packs/link.db")
    sym.external_attr = (stat.S_IFLNK | 0o777) << 16
    sym_data = b"/etc/passwd"
    with pytest.raises(ValueError, match="Symlink/directory/special file forbidden"):
        eb.import_bundle(
            _rewrite_zip(
                good_pkg,
                tmp_path / "sym.binpkg",
                extra=[(sym, sym_data)],
                manifest_patch=_manifest_with_pack(good_pkg, "packs/link.db", sym_data),
            ),
            tmp_path / "t3",
        )


def test_privacy_default_excludes_user_memory_and_leaves_solo_dir_clean(tmp_path: pathlib.Path) -> None:
    src_dir = tmp_path / "src"
    base_db, user_db, vec = _make_populated_db(src_dir, include_private=True)
    ckpt = _make_tiny_ckpt(tmp_path / "ckpt.pt")
    pkg = tmp_path / "default.binpkg"
    with MemoryStore(base_db, user_db, preset_name="bin-nano") as store:
        store.conn.execute("PRAGMA user_mem.wal_autocheckpoint = 0")
        store.add_episode("EN", "LIVE WAL SECRET", output_text="top secret", embed=vec)
        res = eb.export_bundle(output=pkg, db_dir=src_dir, checkpoint=ckpt, preset="bin-nano", variant="M1")
    assert res.manifest["include_user_memory"] is False
    with zipfile.ZipFile(pkg, "r") as zf:
        names = set(zf.namelist())
        assert "user_memory.db" not in names and not any(n.endswith(("-wal", "-shm", "-journal")) for n in names)

    solo_dir = tmp_path / "solo"
    solo_base = solo_dir / "base_knowledge.db"
    with MemoryStore(base_db, user_db, preset_name="bin-nano") as store:
        store.safe_snapshot(solo_base, which="base", vacuum=True)
    eb.export_bundle(output=tmp_path / "solo.binpkg", base_db=solo_base, checkpoint=ckpt, preset="bin-nano", variant="M1")
    assert not (solo_dir / "user_memory.db").exists()


def test_explicit_include_user_memory_roundtrip(tmp_path: pathlib.Path) -> None:
    src_dir = tmp_path / "src"
    _make_populated_db(src_dir, include_private=True)
    pkg = tmp_path / "with_user.binpkg"
    res = eb.export_bundle(
        output=pkg, db_dir=src_dir, checkpoint=_make_tiny_ckpt(tmp_path / "ckpt.pt"),
        preset="bin-nano", variant="M1", include_user_memory=True,
    )
    assert res.manifest["include_user_memory"] is True
    with zipfile.ZipFile(pkg, "r") as zf:
        assert "user_memory.db" in zf.namelist() and not any(n.endswith(("-wal", "-shm", "-journal")) for n in zf.namelist())
    imp = eb.import_bundle(pkg, tmp_path / "restored")
    assert imp.user_memory_action == "restored_from_bundle"
    with MemoryStore(imp.base_db_path, imp.user_db_path, preset_name="bin-nano") as st:
        eps = st.get_episodes()
        assert len(eps) == 1 and "Bí mật riêng tư" in eps[0]["input_text"]
        sess = st.get_session("priv-sess")
        assert sess is not None and bytes(sess["state_blob"]) == b"\xca\xfe\xba\xbe"


def test_live_wal_writes_captured_with_zero_sidecars(tmp_path: pathlib.Path) -> None:
    src_dir = tmp_path / "wal_src"
    base_db, user_db, vec = _make_populated_db(src_dir, include_private=False)
    ckpt = _make_tiny_ckpt(tmp_path / "ckpt.pt")
    pkg = tmp_path / "wal_clean.binpkg"
    with MemoryStore(base_db, user_db, preset_name="bin-nano") as live:
        live.conn.execute("PRAGMA main.wal_autocheckpoint = 0")
        for i in range(12):
            live.upsert_concept(f"CONCEPT:wal_item_{i}", "ENTITY", gloss_en=f"wal {i}", gloss_vi=f"mục {i}")
            live.add_semantic_fact(f"CONCEPT:wal_item_{i}", "AT_IN", "CONCEPT:box", fact_kind="DEFINITIONAL", embed=vec, exclusive=False)
        wal_file = pathlib.Path(f"{base_db}-wal")
        assert wal_file.is_file() and wal_file.stat().st_size > 0
        eb.export_bundle(output=pkg, db_dir=src_dir, checkpoint=ckpt, preset="bin-nano", variant="M1")

    with zipfile.ZipFile(pkg, "r") as zf:
        assert not any(n.lower().endswith(("-wal", "-shm", "-journal")) for n in zf.namelist())
    imp = eb.import_bundle(pkg, tmp_path / "wal_dst")
    raw = sqlite3.connect(f"{imp.base_db_path.as_uri()}?mode=ro", uri=True)
    try:
        assert raw.execute("PRAGMA journal_mode").fetchone()[0].lower() == "delete"
        assert raw.execute("PRAGMA integrity_check").fetchone()[0].lower() == "ok"
    finally:
        raw.close()
    with MemoryStore(imp.base_db_path, imp.user_db_path, preset_name="bin-nano") as st:
        assert all(st.get_concept(f"CONCEPT:wal_item_{i}") is not None for i in range(12))
        assert st.table_counts()["episodes"] == 0


def test_schema_version_mismatch_in_manifest_and_sqlite_rejected(tmp_path: pathlib.Path) -> None:
    good_pkg = _export_good(tmp_path)
    for bad_ver in (SCHEMA_VERSION + 9, True):
        pkg = _rewrite_zip(good_pkg, tmp_path / f"mver_{bad_ver}.binpkg", manifest_patch={"schema_version": bad_ver})
        with pytest.raises(ValueError, match="schema_version"):
            eb.import_bundle(pkg, tmp_path / f"t_{bad_ver}")

    forged = tmp_path / "forged.db"
    with zipfile.ZipFile(good_pkg, "r") as zf:
        forged.write_bytes(zf.read("base_knowledge.db"))
    conn = sqlite3.connect(str(forged))
    try:
        conn.execute("UPDATE schema_meta SET version = ?", (SCHEMA_VERSION + 42,))
        conn.commit()
    finally:
        conn.close()
    bad_db = _rewrite_zip(good_pkg, tmp_path / "dbver.binpkg", mutate={"base_knowledge.db": forged.read_bytes()}, rehash_manifest=True)
    target = tmp_path / "t_db"
    with pytest.raises(ValueError, match="schema_version"):
        eb.import_bundle(bad_db, target)
    assert not target.exists()


def test_packs_and_vectors_export_import_and_attach_pack(tmp_path: pathlib.Path) -> None:
    src_dir = tmp_path / "src"
    _make_populated_db(src_dir, include_private=False)
    pack_db = tmp_path / "pack_src" / "pack_science.db"
    pvec = _unit_vec(load_model_config(REPO_ROOT).presets["bin-nano"].concept_vec_dim, 99)
    vec_file = tmp_path / "vectors.usearch"
    vec_file.write_bytes(b"USEARCH-MOCK-INDEX-V1")
    pkg = tmp_path / "with_pack.binpkg"
    with MemoryStore(pack_db, tmp_path / "pack_src" / "u.db", preset_name="bin-nano") as ps:
        ps.conn.execute("PRAGMA main.wal_autocheckpoint = 0")
        ps.upsert_concept("CONCEPT:photon", "ENTITY", gloss_en="photon", gloss_vi="quang tử", embed=pvec)
        ps.add_semantic_fact("CONCEPT:photon", "IS_A", "CONCEPT:particle", fact_kind="DEFINITIONAL", embed=pvec)
        res = eb.export_bundle(
            output=pkg, db_dir=src_dir, checkpoint=_make_tiny_ckpt(tmp_path / "ckpt.pt"),
            preset="bin-nano", variant="M1", packs=[pack_db], vectors=vec_file,
        )
    assert res.manifest["packs"] == ["packs/pack_science.db"]
    with zipfile.ZipFile(pkg, "r") as zf:
        assert all(i.compress_type == zipfile.ZIP_STORED for i in zf.infolist())
        assert {"packs/pack_science.db", "vectors.usearch"} <= set(zf.namelist())
        assert not any(n.endswith(("-wal", "-shm", "-journal")) for n in zf.namelist())

    imp = eb.import_bundle(pkg, tmp_path / "dst")
    assert [p.name for p in imp.pack_paths] == ["pack_science.db"]
    assert imp.vectors_path is not None and imp.vectors_path.read_bytes() == b"USEARCH-MOCK-INDEX-V1"
    assert imp.user_memory_action == "initialized_empty"
    with MemoryStore(imp.base_db_path, imp.user_db_path, preset_name="bin-nano") as st:
        assert st.table_counts()["episodes"] == 0
        assert st.attach_pack(imp.pack_paths[0]).startswith("pack_")
        photon = st.get_concept("CONCEPT:photon", include_packs=True)
        assert photon is not None and photon["gloss_vi"] == "quang tử"
        facts = st.get_active_facts(src_id="CONCEPT:photon", include_packs=True)
        assert len(facts) == 1 and facts[0]["dst_id"] == "CONCEPT:particle"


def test_keep_user_memory_preserves_existing_db_across_upgrades(tmp_path: pathlib.Path) -> None:
    ckpt = _make_tiny_ckpt(tmp_path / "ckpt.pt")
    _make_populated_db(tmp_path / "v1", include_private=True)
    pkg_no_user = tmp_path / "v1_nouser.binpkg"
    eb.export_bundle(output=pkg_no_user, db_dir=tmp_path / "v1", checkpoint=ckpt, preset="bin-nano", variant="M1")

    b2, u2, vec2 = _make_populated_db(tmp_path / "v2", include_private=False)
    with MemoryStore(b2, u2, preset_name="bin-nano") as st2:
        st2.upsert_concept("CONCEPT:upgrade_v2", "ENTITY", gloss_en="v2", gloss_vi="bản 2")
        st2.add_episode("EN", "BUNDLE OTHER USER", output_text="must not overwrite", embed=vec2)
    pkg_with_user = tmp_path / "v2_withuser.binpkg"
    eb.export_bundle(output=pkg_with_user, db_dir=tmp_path / "v2", checkpoint=ckpt, preset="bin-nano", variant="M1", include_user_memory=True)

    target = tmp_path / "install"
    imp0 = eb.import_bundle(pkg_no_user, target, keep_user_memory=True)
    assert imp0.user_memory_action == "initialized_empty"
    with MemoryStore(imp0.base_db_path, imp0.user_db_path, preset_name="bin-nano") as local_st:
        local_st.add_episode("VI", "Ký ức cục bộ của tôi", output_text="Giữ nguyên!")
        local_st.conn.execute("PRAGMA user_mem.wal_checkpoint(TRUNCATE)")
    before_bytes = imp0.user_db_path.read_bytes()

    for pkg in (pkg_no_user, pkg_with_user):
        upg = eb.import_bundle(pkg, target, keep_user_memory=True)
        assert upg.user_memory_action == "kept_existing" and upg.user_db_path.read_bytes() == before_bytes
    with MemoryStore(imp0.base_db_path, imp0.user_db_path, preset_name="bin-nano") as chk:
        assert chk.get_concept("CONCEPT:upgrade_v2") is not None
        eps = chk.get_episodes()
        assert len(eps) == 1 and eps[0]["input_text"] == "Ký ức cục bộ của tôi"


def test_identical_inference_and_ema_preference_bin_nano_m1(tmp_path: pathlib.Path) -> None:
    eff = _nano_cfg()
    torch.manual_seed(42)
    model = build_variant_model(eff).eval()
    ema = EMAModel(model, cfg=eff)
    ema_sd_ref = {k: v.clone() for k, v in model.state_dict().items()}
    with torch.no_grad():
        for p in model.parameters():
            if p.is_floating_point():
                p.add_(1.5)

    # SleepTrainer-style per-key cloned model dict (breaks data_ptr aliasing across tied weights).
    ckpt = tmp_path / "sleep_ckpt.pt"
    cloned_sd = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    torch.save({"model": cloned_sd, "ema": ema.state_dict(), "resolved_config": eff.to_dict()}, ckpt)
    # Also test storage-aliased raw model.state_dict() checkpoint extraction.
    aliased_sd, aliased_src, _ = eb.extract_weights_from_checkpoint({"model": model.state_dict(), "ema": ema.state_dict()})
    assert aliased_src == "ema" and torch.equal(aliased_sd["prelude.closed_embed.slot_embed.weight"], ema_sd_ref["closed_embed.slot_embed.weight"])

    src_dir = tmp_path / "src"
    base_db, user_db, q_vec = _make_populated_db(src_dir, load_seed=True, include_private=True)
    pkg = tmp_path / "nano_m1.binpkg"
    res = eb.export_bundle(output=pkg, db_dir=src_dir, checkpoint=ckpt)
    assert (res.manifest["preset"], res.manifest["variant"], res.manifest["weights_source"]) == ("bin-nano", "M1", "ema")

    raw_t, raw_src, _ = eb.extract_weights_from_checkpoint(ckpt, prefer_ema=False)
    first_fp = next(k for k, v in ema_sd_ref.items() if v.is_floating_point() and k in ema.shadow)
    assert raw_src == "model" and not torch.allclose(raw_t[first_fp], ema_sd_ref[first_fp])

    imp = eb.import_bundle(pkg, tmp_path / "clean_dst")
    torch.manual_seed(999)
    reloaded = build_variant_model(eff).eval()
    reloaded.load_state_dict(eb.load_bundle_weights(imp.weights_path), strict=True)
    ema_model = build_variant_model(eff).eval()
    ema_model.load_state_dict(ema_sd_ref, strict=True)

    gen = torch.Generator().manual_seed(123)
    sb = torch.randint(0, 128, (1, 6, eff.structure.max_oov_bytes), generator=gen, dtype=torch.uint8)
    sm = torch.tensor([[True, True, True, True, False, False]])
    cc = torch.zeros((1, 6, 4), dtype=torch.long)
    cv = torch.randn((1, 6, 3, eff.preset.concept_vec_dim), generator=gen, dtype=torch.float32)
    cm = torch.ones((1, 6, 3), dtype=torch.bool)
    with torch.no_grad():
        o_ema = ema_model(sb, sm, cc, cv, cand_mask=cm, fixed_steps=2, enable_halting=False)
        o_raw = model(sb, sm, cc, cv, cand_mask=cm, fixed_steps=2, enable_halting=False)
        o_imp = reloaded(sb, sm, cc, cv, cand_mask=cm, fixed_steps=2, enable_halting=False)
    for attr in ("z_final", "y_final", "logits_vocab", "intent_logits", "p_ver"):
        assert torch.equal(getattr(o_imp, attr), getattr(o_ema, attr))
    assert not torch.allclose(o_imp.logits_vocab, o_raw.logits_vocab)

    with (
        MemoryStore(base_db, user_db, preset_name="bin-nano") as src_st,
        MemoryStore(imp.base_db_path, imp.user_db_path, preset_name="bin-nano") as dst_st,
    ):
        r_src = src_st.hybrid_retrieve(seed_entities=["CONCEPT:cat"], query_embed=q_vec, top_k=5)
        r_dst = dst_st.hybrid_retrieve(seed_entities=["CONCEPT:cat"], query_embed=q_vec, top_k=5)
        assert r_src and [(f.src_id, f.rel_type, f.dst_id) for f in r_src] == [(f.src_id, f.rel_type, f.dst_id) for f in r_dst]
        assert np.allclose([f.score for f in r_src], [f.score for f in r_dst], atol=0.0, rtol=0.0)
        b_src, b_dst = BinBrain(ema_model, store=src_st, device="cpu"), BinBrain(reloaded, store=dst_st, device="cpu")
        obs = Observation(text="Where is the cat?", lang=Lang.EN)
        b_src.observe(obs)
        b_dst.observe(obs)
        act_src, act_dst = b_src.act(), b_dst.act()
        assert (act_src.text_out, act_src.abstain, act_src.clarify) == (act_dst.text_out, act_dst.abstain, act_dst.clarify)
        assert b_src._last_output is not None and b_dst._last_output is not None
        assert torch.equal(b_src._last_output.logits_vocab, b_dst._last_output.logits_vocab)

    bf_pkg = tmp_path / "bf16.binpkg"
    eb.export_bundle(output=bf_pkg, db_dir=src_dir, checkpoint=_make_tiny_ckpt(tmp_path / "t.pt"), preset="bin-nano", variant="M1", weights_dtype="bfloat16")
    bf_sd = eb.load_bundle_weights(eb.import_bundle(bf_pkg, tmp_path / "bf_dst").weights_path)
    assert bf_sd["w"].dtype == torch.bfloat16 and bf_sd["idx"].dtype == torch.int64


def test_safetensors_support_or_graceful_error(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    src_dir = tmp_path / "src"
    _make_populated_db(src_dir, include_private=False)
    model = build_variant_model(_nano_cfg())
    ckpt = tmp_path / "m.pt"
    torch.save({"model_state_dict": model.state_dict()}, ckpt)

    if eb.is_safetensors_available():
        pkg = tmp_path / "real_st.binpkg"
        res = eb.export_bundle(output=pkg, db_dir=src_dir, checkpoint=ckpt, preset="bin-nano", variant="M1", weights_format="safetensors")
        assert res.manifest["weights_file"] == "weights.safetensors"
        assert set(eb.load_bundle_weights(eb.import_bundle(pkg, tmp_path / "st_dst").weights_path)) == set(model.state_dict())
        return

    with pytest.raises(RuntimeError, match="safetensors"):
        eb.export_bundle(output=tmp_path / "fail.binpkg", db_dir=src_dir, checkpoint=ckpt, preset="bin-nano", variant="M1", weights_format="safetensors")
    res_auto = eb.export_bundle(output=tmp_path / "auto.binpkg", db_dir=src_dir, checkpoint=ckpt, preset="bin-nano", variant="M1", weights_format="auto")
    assert (res_auto.manifest["weights_format"], res_auto.manifest["weights_file"]) == ("pt", "weights.pt")

    fake_pkg, fake_torch = types.ModuleType("safetensors"), types.ModuleType("safetensors.torch")

    def _fake_save(tensors: dict[str, torch.Tensor], filename: str) -> None:
        ptrs = [t.data_ptr() for t in tensors.values() if t.numel() > 0]
        assert len(ptrs) == len(set(ptrs)) and all(t.is_contiguous() and t.device.type == "cpu" for t in tensors.values())
        torch.save(tensors, filename)

    def _fake_load(filename: str, device: str = "cpu") -> dict[str, torch.Tensor]:
        with open(filename, "rb") as fh:
            return torch.load(fh, map_location=device, weights_only=True)

    fake_torch.save_file, fake_torch.load_file, fake_pkg.torch = _fake_save, _fake_load, fake_torch  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "safetensors", fake_pkg)
    monkeypatch.setitem(sys.modules, "safetensors.torch", fake_torch)
    monkeypatch.setattr(eb, "is_safetensors_available", lambda: True)

    st_pkg = tmp_path / "mock_st.binpkg"
    res_st = eb.export_bundle(output=st_pkg, db_dir=src_dir, checkpoint=ckpt, preset="bin-nano", variant="M1", weights_format="safetensors")
    assert res_st.manifest["weights_file"] == "weights.safetensors"
    assert set(eb.load_bundle_weights(eb.import_bundle(st_pkg, tmp_path / "mock_st_dst").weights_path)) == set(model.state_dict())


def test_cli_subprocess_help_export_inspect_verify_and_import(tmp_path: pathlib.Path) -> None:
    def _run(*args: str) -> subprocess.CompletedProcess[str]:
        return subprocess.run([sys.executable, str(SCRIPT_PATH), *args], cwd=str(REPO_ROOT), capture_output=True, text=True, timeout=60)

    assert _run("--help").returncode == 0
    src_dir = tmp_path / "src"
    _make_populated_db(src_dir, include_private=True)
    ckpt, pkg, target = _make_tiny_ckpt(tmp_path / "ckpt.pt"), tmp_path / "cli.binpkg", tmp_path / "cli_dst"

    assert eb.main(["--db-dir", str(src_dir), "--output", str(pkg), "--preset", "bin-nano"]) == 1
    assert _run("--name", "cli-nano", "--output", str(pkg), "--db-dir", str(src_dir), "--checkpoint", str(ckpt), "--preset", "bin-nano", "--variant", "M1").returncode == 0
    assert pkg.is_file()
    assert _run("--inspect", str(pkg)).returncode == 0
    assert _run("--import", str(pkg), "--verify-only").returncode == 0
    assert _run("--import", str(pkg), "--target-dir", str(target)).returncode == 0
    assert all((target / f).is_file() for f in ("weights.pt", "base_knowledge.db", "user_memory.db"))
    assert eb.main(["--import", str(pkg), "--target-dir", str(target), "--keep-user-memory"]) == 0
    assert eb.main(["--import", str(pkg), "--inspect", str(pkg)]) == 2

    init_pkg = tmp_path / "init_only.binpkg"
    assert eb.main(["--output", str(init_pkg), "--db-dir", str(src_dir), "--init-weights", "--preset", "bin-nano", "--variant", "M1"]) == 0
    assert eb.inspect_bundle(init_pkg, verify=True).manifest["weights_source"] == "model"


# ---------------------------------------------------------------------------
# Hardening regression tests (#42: P0 #1/#2, P1 #1-#9, P2 #1-#11)
# ---------------------------------------------------------------------------


_PICKLE_TRIGGERED: list[str] = []


class _EvilPicklePayload:
    def __reduce__(self):
        return (_record_pickle_exec, ("pwned",))


def _record_pickle_exec(tag: str) -> dict[str, torch.Tensor]:
    _PICKLE_TRIGGERED.append(tag)
    return {"w": torch.tensor([1.0])}


class _TrustedLegacyMeta:
    def __init__(self, note: str) -> None:
        self.note = note


def test_p0_unsafe_pickle_and_empty_weights_in_self_hashed_binpkg_rejected(tmp_path: pathlib.Path) -> None:
    good_pkg = _export_good(tmp_path)
    _PICKLE_TRIGGERED.clear()
    evil_pt = tmp_path / "evil_weights.pt"
    torch.save(_EvilPicklePayload(), evil_pt)
    evil_pkg = _rewrite_zip(
        good_pkg, tmp_path / "evil_pickle.binpkg",
        mutate={"weights.pt": evil_pt.read_bytes()}, rehash_manifest=True,
    )
    target = tmp_path / "never_unpacked"
    for fn in (
        lambda: eb.inspect_bundle(evil_pkg, verify=True),
        lambda: eb.import_bundle(evil_pkg, target),
        lambda: eb.import_bundle(evil_pkg, target, verify_only=True),
        lambda: eb.read_verified_binpkg_weights(evil_pkg),
    ):
        with pytest.raises(ValueError, match="weights_only=True|Unsafe|invalid"):
            fn()
    assert _PICKLE_TRIGGERED == []
    assert not target.exists()

    # Empty {} state dict inside weights.pt must also be rejected.
    empty_pt = tmp_path / "empty.pt"
    torch.save({}, empty_pt)
    empty_pkg = _rewrite_zip(good_pkg, tmp_path / "empty_w.binpkg", mutate={"weights.pt": empty_pt.read_bytes()}, rehash_manifest=True)
    with pytest.raises(ValueError, match="non-empty"):
        eb.import_bundle(empty_pkg, tmp_path / "t_empty")
    with pytest.raises(ValueError, match="non-empty"):
        eb.load_bundle_weights(empty_pt)
    assert eb.is_tensor_dict({}) is False


def test_p0_extract_checkpoint_blocks_unsafe_pickle_without_opt_in(tmp_path: pathlib.Path) -> None:
    src_dir = tmp_path / "src"
    _make_populated_db(src_dir, include_private=False)
    _PICKLE_TRIGGERED.clear()
    evil_ckpt = tmp_path / "evil_ckpt.pt"
    torch.save({"model_state_dict": {"w": torch.tensor([1.0])}, "hook": _EvilPicklePayload()}, evil_ckpt)

    with pytest.raises(ValueError, match="weights_only=True"):
        eb.extract_weights_from_checkpoint(evil_ckpt)
    with pytest.raises(ValueError, match="weights_only=True"):
        eb.export_bundle(output=tmp_path / "bad.binpkg", db_dir=src_dir, checkpoint=evil_ckpt, preset="bin-nano", variant="M1")
    assert _PICKLE_TRIGGERED == []

    # Trusted legacy checkpoint works ONLY with explicit allow_unsafe_pickle=True / CLI flag.
    legacy_ckpt = tmp_path / "legacy.pt"
    torch.save({"model_state_dict": {"w": torch.tensor([3.0, 4.0])}, "meta": _TrustedLegacyMeta("ok")}, legacy_ckpt)
    with pytest.raises(ValueError, match="weights_only=True"):
        eb.extract_weights_from_checkpoint(legacy_ckpt)
    tensors, src, _ = eb.extract_weights_from_checkpoint(legacy_ckpt, allow_unsafe_pickle=True)
    assert src == "model" and torch.equal(tensors["w"], torch.tensor([3.0, 4.0]))
    out_pkg = tmp_path / "legacy.binpkg"
    assert eb.main(["--output", str(out_pkg), "--db-dir", str(src_dir), "--checkpoint", str(legacy_ckpt), "--preset", "bin-nano", "--variant", "M1", "--allow-unsafe-pickle"]) == 0
    assert out_pkg.is_file()


def test_p1_zip_stored_enforced_overlapping_extents_and_max_bytes(tmp_path: pathlib.Path) -> None:
    good_pkg = _export_good(tmp_path)
    # 1) Compressed member (ZIP_DEFLATED) rejected even with matching SHA-256 & sizes.
    defl_pkg = tmp_path / "deflated.binpkg"
    with zipfile.ZipFile(good_pkg, "r") as zin, zipfile.ZipFile(defl_pkg, "w", compression=zipfile.ZIP_DEFLATED) as zout:
        for info in zin.infolist():
            zout.writestr(info.filename, zin.read(info.filename), compress_type=zipfile.ZIP_DEFLATED)
    for fn in (
        lambda: eb.inspect_bundle(defl_pkg, verify=False),
        lambda: eb.inspect_bundle(defl_pkg, verify=True),
        lambda: eb.import_bundle(defl_pkg, tmp_path / "t_defl"),
        lambda: eb.read_verified_binpkg_weights(defl_pkg),
    ):
        with pytest.raises(ValueError, match="ZIP_STORED"):
            fn()

    # 2) max_bundle_bytes cap enforced.
    with pytest.raises(ValueError, match="max_bundle_bytes"):
        eb.import_bundle(good_pkg, tmp_path / "t_cap", max_bundle_bytes=64)
    with pytest.raises(ValueError, match="max_bundle_bytes"):
        eb.read_verified_binpkg_weights(good_pkg, max_bundle_bytes=64)

    # 3) Genuine overlapping ZIP-bomb: two equal-size members sharing one outer header_offset.
    p_a, p_b = tmp_path / "pa.db", tmp_path / "pb.db"
    with zipfile.ZipFile(good_pkg, "r") as zin:
        db_bytes = zin.read("base_knowledge.db")
    p_a.write_bytes(db_bytes)
    p_b.write_bytes(db_bytes)
    two_pack = tmp_path / "two_pack.binpkg"
    eb.export_bundle(output=two_pack, db_dir=tmp_path / "src", checkpoint=tmp_path / "ckpt.pt", preset="bin-nano", variant="M1", packs=[p_a, p_b])
    raw = bytearray(two_pack.read_bytes())
    eocd = raw.rfind(b"PK\x05\x06")
    cd_off = struct.unpack_from("<I", raw, eocd + 16)[0]
    cd_entries: dict[str, int] = {}
    pos = cd_off
    while pos < eocd and raw[pos : pos + 4] == b"PK\x01\x02":
        fn_len, ex_len, cm_len = struct.unpack_from("<HHH", raw, pos + 28)
        cd_entries[raw[pos + 46 : pos + 46 + fn_len].decode("utf-8")] = pos
        pos += 46 + fn_len + ex_len + cm_len
    pa_off = struct.unpack_from("<I", raw, cd_entries["packs/pa.db"] + 42)[0]
    struct.pack_into("<I", raw, cd_entries["packs/pb.db"] + 42, pa_off)
    overlap_pkg = tmp_path / "overlap.binpkg"
    overlap_pkg.write_bytes(bytes(raw))
    with pytest.raises(ValueError, match="Overlapping ZIP entries"):
        eb.import_bundle(overlap_pkg, tmp_path / "t_ov")


def test_p1_shared_helpers_storage_sig_propagate_and_read_verified(tmp_path: pathlib.Path) -> None:
    good_pkg = _export_good(tmp_path)
    weights, manifest = eb.read_verified_binpkg_weights(good_pkg)
    assert manifest["weights_source"] == "ema" and torch.equal(weights["w"], torch.tensor([10.0, 20.0, 30.0]))
    assert len(eb.TIED_EMA_PREFIXES) == 5

    # tensor_storage_sig includes dtype & device and returns None for 0-byte tensors.
    base_t = torch.arange(4, dtype=torch.float32)
    view_i32 = base_t.view(torch.int32)
    assert eb.tensor_storage_sig(base_t) != eb.tensor_storage_sig(view_i32)
    assert eb.tensor_storage_sig(torch.empty(0, dtype=torch.float32)) is None

    # propagate_tied_ema keeps distinct 0-byte tensors untouched and rejects shape mismatch.
    z1, z2 = torch.empty(0), torch.empty(0)
    shared = torch.tensor([1.0, 2.0])
    msd = {
        "z1": z1, "z2": z2, "a": shared, "a_alias": shared,
        "closed_embed.slot_embed.weight": torch.tensor([5.0, 6.0]),
        "concept_encoder.slot_embed.weight": torch.tensor([5.0, 6.0]),  # cloned equal
        "prelude.closed_embed.slot_embed.weight": torch.tensor([9.0, 9.0]),  # untied unequal
    }
    esd = {"z1": torch.empty(0), "a": torch.tensor([7.0, 8.0]), "closed_embed.slot_embed.weight": torch.tensor([50.0, 60.0])}
    merged = eb.propagate_tied_ema(msd, esd, clone_tensors=True)
    assert torch.equal(merged["a_alias"], torch.tensor([7.0, 8.0]))
    assert merged["a"].data_ptr() != merged["a_alias"].data_ptr()
    assert torch.equal(merged["concept_encoder.slot_embed.weight"], torch.tensor([50.0, 60.0]))
    assert torch.equal(merged["prelude.closed_embed.slot_embed.weight"], torch.tensor([9.0, 9.0]))
    with pytest.raises(ValueError, match="shape mismatch"):
        eb.propagate_tied_ema({"a": torch.zeros(2)}, {"a": torch.zeros(3)})


def test_p1_transactional_rollback_and_sidecar_error_propagation(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good_pkg = _export_good(tmp_path)
    target = tmp_path / "install"
    eb.import_bundle(good_pkg, target)
    orig_w = (target / "weights.pt").read_bytes()
    orig_base = (target / "base_knowledge.db").read_bytes()
    orig_user = (target / "user_memory.db").read_bytes()
    (target / "base_knowledge.db-journal").write_bytes(b"HOT-JOURNAL-V1")
    (target / "vectors.usearch").write_bytes(b"OLD-VEC")

    # Export v2 with different weights so upgrade actually changes files.
    v2_ckpt = tmp_path / "v2.pt"
    torch.save({"model_state_dict": {"w": torch.tensor([99.0, 98.0, 97.0])}}, v2_ckpt)
    v2_pkg = tmp_path / "v2.binpkg"
    eb.export_bundle(output=v2_pkg, db_dir=tmp_path / "src", checkpoint=v2_ckpt, preset="bin-nano", variant="M1")

    real_replace = os.replace

    def _fail_on_base_install(src, dst):
        if pathlib.Path(dst) == (target / "base_knowledge.db").resolve() and pathlib.Path(src).parent.name == "new":
            raise PermissionError("simulated locked base_knowledge.db")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_on_base_install)
    with pytest.raises(PermissionError, match="simulated locked"):
        eb.import_bundle(v2_pkg, target, keep_user_memory=True)
    monkeypatch.setattr(os, "replace", real_replace)

    assert (target / "weights.pt").read_bytes() == orig_w
    assert (target / "base_knowledge.db").read_bytes() == orig_base
    assert (target / "user_memory.db").read_bytes() == orig_user
    assert (target / "base_knowledge.db-journal").read_bytes() == b"HOT-JOURNAL-V1"
    assert (target / "vectors.usearch").read_bytes() == b"OLD-VEC"
    assert not any(p.name.startswith(".binpkg_commit.") for p in target.iterdir())

    # Locked sidecar during backup phase must NOT be silently swallowed and must restore prior backups.
    def _fail_on_journal_bak(src, dst):
        if pathlib.Path(src).name == "base_knowledge.db-journal" and pathlib.Path(dst).parent.name == "bak":
            raise PermissionError("simulated locked -journal sidecar")
        return real_replace(src, dst)

    monkeypatch.setattr(os, "replace", _fail_on_journal_bak)
    with pytest.raises(PermissionError, match="locked -journal"):
        eb.import_bundle(v2_pkg, target, keep_user_memory=True)
    monkeypatch.setattr(os, "replace", real_replace)
    assert (target / "base_knowledge.db").read_bytes() == orig_base
    assert (target / "base_knowledge.db-journal").read_bytes() == b"HOT-JOURNAL-V1"

    # store.safe_snapshot cleans stale -journal on dest and rolls back on failure.
    snap = tmp_path / "snap.db"
    snap.write_bytes(b"OLD-SNAP")
    pathlib.Path(f"{snap}-journal").write_bytes(b"OLD-JRN")
    with MemoryStore(target / "base_knowledge.db", target / "user_memory.db", preset_name="bin-nano") as st:
        st.safe_snapshot(snap, which="base", vacuum=True)
    assert not pathlib.Path(f"{snap}-journal").exists()


def test_p1_version_traversal_and_reserved_names_rejected(tmp_path: pathlib.Path) -> None:
    src_dir = tmp_path / "src"
    _make_populated_db(src_dir, include_private=False)
    ckpt = _make_tiny_ckpt(tmp_path / "ckpt.pt")
    for bad_ver, pat in (
        ("/../../escape", r"Forbidden path/Windows character"),
        (r"..\escape", r"Forbidden path/Windows character"),
        ("CON", r"Windows reserved device name forbidden"),
        ("1.0.", r"Unsafe bundle version"),
        ("1.0\x07", r"Control character forbidden"),
    ):
        with pytest.raises(ValueError, match=pat):
            eb.export_bundle(db_dir=src_dir, checkpoint=ckpt, preset="bin-nano", variant="M1", version=bad_ver)
    with pytest.raises(ValueError, match="reserved"):
        eb.export_bundle(name="CON", db_dir=src_dir, checkpoint=ckpt, preset="bin-nano", variant="M1")
    assert not (REPO_ROOT / "escape.binpkg").exists()


def test_p1_keep_user_memory_cross_preset_guard_and_dtype_propagation(tmp_path: pathlib.Path) -> None:
    nano_pkg = _export_good(tmp_path)
    target = tmp_path / "install"
    eb.import_bundle(nano_pkg, target)
    with MemoryStore(target / "base_knowledge.db", target / "user_memory.db", preset_name="bin-nano") as st:
        st.add_episode("EN", "stay safe", output_text="yes")
    orig_base = (target / "base_knowledge.db").read_bytes()
    orig_user = (target / "user_memory.db").read_bytes()

    # Export a bin-tiny (concept_vec_dim=48) bundle and attempt upgrade with --keep-user-memory.
    tiny_dir = tmp_path / "tiny_src"
    with MemoryStore(tiny_dir / "base_knowledge.db", tiny_dir / "user_memory.db", preset_name="bin-tiny") as st_t:
        st_t.upsert_concept("CONCEPT:x", "ENTITY", gloss_en="x", gloss_vi="x")
    tiny_pkg = tmp_path / "tiny.binpkg"
    eb.export_bundle(output=tiny_pkg, db_dir=tiny_dir, checkpoint=tmp_path / "ckpt.pt", preset="bin-tiny", variant="M1")
    with pytest.raises(ValueError, match="concept_vec_dim mismatch"):
        eb.import_bundle(tiny_pkg, target, keep_user_memory=True)
    assert (target / "base_knowledge.db").read_bytes() == orig_base
    assert (target / "user_memory.db").read_bytes() == orig_user

    # Non-default embed_storage_dtype='float32' propagates to freshly initialized user_memory.db.
    import dataclasses
    base_mc = load_model_config(REPO_ROOT)
    f32_mc = dataclasses.replace(base_mc, memory=dataclasses.replace(base_mc.memory, retrieval=dataclasses.replace(base_mc.memory.retrieval, embed_storage_dtype="float32")))
    f32_dir = tmp_path / "f32_src"
    with MemoryStore(f32_dir / "base_knowledge.db", f32_dir / "user_memory.db", model_config=f32_mc, preset_name="bin-nano") as sf:
        sf.safe_snapshot(tmp_path / "f32_base.db", which="base", vacuum=True)
    f32_cfg = resolve_effective_config(f32_mc, cuda_available=False, profile_override="cpu-debug", preset_override="bin-nano", variant_override="M1").to_dict()
    f32_pkg = _rewrite_zip(
        nano_pkg, tmp_path / "f32.binpkg",
        mutate={"base_knowledge.db": (tmp_path / "f32_base.db").read_bytes()},
        manifest_patch={"config_resolved": f32_cfg}, rehash_manifest=True,
    )
    imp_f32 = eb.import_bundle(f32_pkg, tmp_path / "f32_dst")
    c = sqlite3.connect(f"{imp_f32.user_db_path.as_uri()}?mode=ro", uri=True)
    try:
        assert c.execute("SELECT embed_storage_dtype FROM schema_meta").fetchone()[0] == "float32"
    finally:
        c.close()


def test_p1_import_rejects_wal_db_null_embed_spec_and_preset_mismatch(tmp_path: pathlib.Path) -> None:
    good_pkg = _export_good(tmp_path)
    with zipfile.ZipFile(good_pkg, "r") as zf:
        clean_db_bytes = zf.read("base_knowledge.db")

    # 1) WAL-mode base_knowledge.db inside bundle rejected.
    wal_db = tmp_path / "wal.db"
    wal_db.write_bytes(clean_db_bytes)
    c = sqlite3.connect(str(wal_db))
    try:
        c.execute("PRAGMA journal_mode = WAL")
        c.commit()
    finally:
        c.close()
    wal_pkg = _rewrite_zip(good_pkg, tmp_path / "wal_db.binpkg", mutate={"base_knowledge.db": wal_db.read_bytes()}, rehash_manifest=True)
    with pytest.raises(ValueError, match="journal_mode='delete'"):
        eb.import_bundle(wal_pkg, tmp_path / "t_wal")

    # 2) NULL concept_vec_dim inside base_knowledge.db rejected.
    null_db = tmp_path / "null.db"
    null_db.write_bytes(clean_db_bytes)
    c = sqlite3.connect(str(null_db))
    try:
        c.execute("UPDATE schema_meta SET concept_vec_dim = NULL")
        c.commit()
    finally:
        c.close()
    null_pkg = _rewrite_zip(good_pkg, tmp_path / "null_dim.binpkg", mutate={"base_knowledge.db": null_db.read_bytes()}, rehash_manifest=True)
    with pytest.raises(ValueError, match="missing embed spec"):
        eb.import_bundle(null_pkg, tmp_path / "t_null")

    # 3) Preset mismatch (manifest claims bin-base while DB has dim=32).
    bad_cfg = resolve_effective_config(load_model_config(REPO_ROOT), cuda_available=False, profile_override="cpu-debug", preset_override="bin-base", variant_override="M1").to_dict()
    pm_pkg = _rewrite_zip(good_pkg, tmp_path / "pm.binpkg", manifest_patch={"preset": "bin-base", "config_resolved": bad_cfg})
    with pytest.raises(ValueError, match="concept_vec_dim"):
        eb.import_bundle(pm_pkg, tmp_path / "t_pm")


def test_p1_readonly_delete_mode_export_zero_byte_and_pack_role_precheck(tmp_path: pathlib.Path) -> None:
    src_dir = tmp_path / "src"
    base_db, user_db, _ = _make_populated_db(src_dir, include_private=True)
    ckpt = _make_tiny_ckpt(tmp_path / "ckpt.pt")
    ro_dir = tmp_path / "ro"
    ro_base = ro_dir / "base_knowledge.db"
    with MemoryStore(base_db, user_db, preset_name="bin-nano") as st:
        st.safe_snapshot(ro_base, which="base", vacuum=True)
    before = ro_base.read_bytes()
    os.chmod(ro_base, stat.S_IREAD)
    try:
        out_pkg = tmp_path / "from_ro.binpkg"
        res = eb.export_bundle(output=out_pkg, base_db=ro_base, checkpoint=ckpt, preset="bin-nano", variant="M1")
        assert res.manifest["config_resolved"]["local_override_used"] is None
        assert ro_base.read_bytes() == before
        assert [p.name for p in ro_dir.iterdir()] == ["base_knowledge.db"]
    finally:
        os.chmod(ro_base, stat.S_IREAD | stat.S_IWRITE)

    # 0-byte DB rejected instead of initialized.
    zero_db = tmp_path / "zero.db"
    zero_db.write_bytes(b"")
    with pytest.raises(ValueError, match="0 bytes"):
        eb.export_bundle(output=tmp_path / "z.binpkg", base_db=zero_db, checkpoint=ckpt, preset="bin-nano", variant="M1")
    assert zero_db.stat().st_size == 0

    # user_memory.db passed as --pack fails read-only precheck without mutating WAL.
    user_snap = tmp_path / "ro_user.db"
    with MemoryStore(base_db, user_db, preset_name="bin-nano") as st:
        st.safe_snapshot(user_snap, which="user", vacuum=True)
    u_before = user_snap.read_bytes()
    with pytest.raises(ValueError, match="DB role mismatch"):
        eb.export_bundle(output=tmp_path / "bp.binpkg", base_db=ro_base, checkpoint=ckpt, preset="bin-nano", variant="M1", packs=[user_snap])
    assert user_snap.read_bytes() == u_before


def test_p1_refuse_silent_user_memory_overwrite_unless_explicit(tmp_path: pathlib.Path) -> None:
    good_pkg = _export_good(tmp_path)
    target = tmp_path / "install"
    eb.import_bundle(good_pkg, target)
    with MemoryStore(target / "base_knowledge.db", target / "user_memory.db", preset_name="bin-nano") as st:
        st.add_episode("VI", "Không được xóa im lặng!", output_text="OK")
        st.conn.execute("PRAGMA user_mem.wal_checkpoint(TRUNCATE)")
    before = (target / "user_memory.db").read_bytes()

    with pytest.raises(ValueError, match="overwrite-user-memory"):
        eb.import_bundle(good_pkg, target)
    assert (target / "user_memory.db").read_bytes() == before

    with pytest.raises(ValueError, match="both"):
        eb.import_bundle(good_pkg, target, keep_user_memory=True, overwrite_user_memory=True)
    assert eb.main(["--import", str(good_pkg), "--target-dir", str(target), "--keep-user-memory", "--overwrite-user-memory"]) == 2

    imp_ow = eb.import_bundle(good_pkg, target, overwrite_user_memory=True)
    assert imp_ow.user_memory_action == "initialized_empty"
    with MemoryStore(imp_ow.base_db_path, imp_ow.user_db_path, preset_name="bin-nano") as st:
        assert st.table_counts()["episodes"] == 0


def test_p2_zip_attrs_reserved_json_vectors_stale_cleanup_and_strict_schema_types(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    good_pkg = _export_good(tmp_path)

    # S_IFDIR without trailing slash, Windows reparse 0x400, DOS dir 0x10, encrypted flag_bits 0x1 (manifested).
    for tag, attr, flags, pat in (
        ("ifdir", stat.S_IFDIR << 16, 0, r"Symlink/directory/special file forbidden"),
        ("reparse", 0x400, 0, r"Windows reparse-point entry forbidden"),
        ("dosdir", 0x10, 0, r"DOS directory entry forbidden"),
        ("enc", 0, 0x1, r"Encrypted ZIP entry forbidden"),
    ):
        zi = zipfile.ZipInfo("packs/x.db")
        zi.external_attr, zi.flag_bits = attr, flags
        p = _rewrite_zip(
            good_pkg,
            tmp_path / f"{tag}.binpkg",
            extra=[(zi, b"abc")],
            manifest_patch=_manifest_with_pack(good_pkg, "packs/x.db", b"abc"),
        )
        if flags:
            # ZipFile.writestr resets zi.flag_bits to 0 for unencrypted writes; patch CD & LFH flag bits directly.
            raw_p = bytearray(p.read_bytes())
            with zipfile.ZipFile(p, "r") as zchk:
                x_lfh = zchk.getinfo("packs/x.db").header_offset
            eocd_p = raw_p.rfind(b"PK\x05\x06")
            cpos = struct.unpack_from("<I", raw_p, eocd_p + 16)[0]
            while cpos < eocd_p and raw_p[cpos : cpos + 4] == b"PK\x01\x02":
                fl, el, cl = struct.unpack_from("<HHH", raw_p, cpos + 28)
                if raw_p[cpos + 46 : cpos + 46 + fl] == b"packs/x.db":
                    struct.pack_into("<H", raw_p, cpos + 8, struct.unpack_from("<H", raw_p, cpos + 8)[0] | flags)
                    break
                cpos += 46 + fl + el + cl
            struct.pack_into("<H", raw_p, x_lfh + 6, struct.unpack_from("<H", raw_p, x_lfh + 6)[0] | flags)
            p.write_bytes(bytes(raw_p))
        with pytest.raises(ValueError, match=pat):
            eb.import_bundle(p, tmp_path / f"t_{tag}")

    # Windows reserved names, control chars & forbidden chars on manifested pack entries.
    for bad, pat in (
        ("packs/CON.db", r"Windows reserved device name forbidden"),
        ("packs/NUL.db", r"Windows reserved device name forbidden"),
        ("packs/COM1.db", r"Windows reserved device name forbidden"),
        ("packs/a\x01.db", r"Control character forbidden"),
        ("packs/a?.db", r"Forbidden path/Windows character"),
    ):
        p = _rewrite_zip(
            good_pkg,
            tmp_path / "res.binpkg",
            extra=[(bad, b"x")],
            manifest_patch=_manifest_with_pack(good_pkg, bad, b"x"),
        )
        with pytest.raises(ValueError, match=pat):
            eb.import_bundle(p, tmp_path / "t_res")

    # Duplicate JSON keys & NaN rejected; nested non-existent target parents NOT created on failure.
    with zipfile.ZipFile(good_pkg, "r") as zf:
        m_txt = zf.read("manifest.json").decode("utf-8")
    dup_json = m_txt.replace('"variant": "M1",', '"variant": "M1", "variant": "M1",')
    nan_json = m_txt.replace('"schema_version": 1,', '"schema_version": NaN,')
    deep = tmp_path / "no_parent" / "sub" / "dst"
    for jtxt, jpat in ((dup_json, r"Duplicate JSON key"), (nan_json, r"Non-standard JSON constant")):
        jp = _rewrite_zip(good_pkg, tmp_path / "j.binpkg", mutate={"manifest.json": jtxt.encode("utf-8")})
        with pytest.raises(ValueError, match=jpat):
            eb.import_bundle(jp, deep)
        assert not (tmp_path / "no_parent").exists()

    # --vectors rejects user_memory.db alias & SQLite magic header; non-bool include_user_memory rejected.
    src_dir, ckpt = tmp_path / "src", tmp_path / "ckpt.pt"
    with pytest.raises(ValueError, match="SQLite|alias"):
        eb.export_bundle(output=tmp_path / "v1.binpkg", db_dir=src_dir, checkpoint=ckpt, preset="bin-nano", variant="M1", vectors=src_dir / "user_memory.db")
    disguised = tmp_path / "fake.usearch"
    disguised.write_bytes(b"SQLite format 3\x00" + b"\x00" * 16)
    with pytest.raises(ValueError, match="SQLite"):
        eb.export_bundle(output=tmp_path / "v2.binpkg", db_dir=src_dir, checkpoint=ckpt, preset="bin-nano", variant="M1", vectors=disguised)
    with pytest.raises(ValueError, match="bool"):
        eb.export_bundle(output=tmp_path / "nb.binpkg", db_dir=src_dir, checkpoint=ckpt, preset="bin-nano", variant="M1", include_user_memory="yes")  # type: ignore[arg-type]

    # Strict is_strict_int on schema_meta.version (REAL 1.9 rejected by MemoryStore & import).
    real_db = tmp_path / "real_ver.db"
    c = sqlite3.connect(str(real_db))
    try:
        c.execute("CREATE TABLE schema_meta (version ANY, db_role TEXT, applied_at TEXT, concept_vec_dim INTEGER, embed_storage_dtype TEXT)")
        c.execute("INSERT INTO schema_meta VALUES (1.9, 'base_knowledge', 'now', 32, 'float16')")
        c.commit()
    finally:
        c.close()
    with pytest.raises(ValueError, match="non-integer"):
        MemoryStore(real_db, tmp_path / "ru.db", preset_name="bin-nano").close()

    # Stale packs/*.db & vectors.usearch removed on upgrade; symlink packs/ rejected.
    target = tmp_path / "upg_stale"
    eb.import_bundle(good_pkg, target)
    (target / "packs").mkdir()
    (target / "packs" / "old_pack.db").write_bytes(b"stale")
    (target / "vectors.usearch").write_bytes(b"stale")
    eb.import_bundle(good_pkg, target, keep_user_memory=True)
    assert not (target / "packs" / "old_pack.db").exists()
    assert not (target / "vectors.usearch").exists()

    orig_is_symlink = pathlib.Path.is_symlink
    monkeypatch.setattr(pathlib.Path, "is_symlink", lambda self: self.name == "packs" or orig_is_symlink(self))
    with pytest.raises(ValueError, match="symlink"):
        eb.import_bundle(good_pkg, target, keep_user_memory=True)
    monkeypatch.setattr(pathlib.Path, "is_symlink", orig_is_symlink)

    # Pure-Python safetensors header validation when safetensors package is absent.
    if not eb.is_safetensors_available():
        hdr_ok = json.dumps({"w": {"dtype": "F32", "shape": [1], "data_offsets": [0, 4]}}).encode("utf-8")
        st_ok = struct.pack("<Q", len(hdr_ok)) + hdr_ok + b"\x00\x00\x80\x3f"
        gm = eb.inspect_bundle(good_pkg, verify=False).manifest
        st_pkg = _rewrite_zip(good_pkg, tmp_path / "st_ok.binpkg", drop={"weights.pt"}, extra=[("weights.safetensors", st_ok)], manifest_patch={"weights_file": "weights.safetensors", "weights_format": "safetensors", "sha256": {"weights.safetensors": _sha256_bytes(st_ok), "base_knowledge.db": gm["sha256"]["base_knowledge.db"]}, "sizes": {"weights.safetensors": len(st_ok), "base_knowledge.db": gm["sizes"]["base_knowledge.db"]}})
        assert eb.inspect_bundle(st_pkg, verify=True).verified is True
        with pytest.raises(RuntimeError, match="safetensors"):
            eb.read_verified_binpkg_weights(st_pkg)
        st_empty = struct.pack("<Q", 2) + b"{}"
        with pytest.raises(ValueError, match="zero tensors"):
            eb.inspect_bundle(_rewrite_zip(st_pkg, tmp_path / "st_bad.binpkg", mutate={"weights.safetensors": st_empty}, rehash_manifest=True), verify=True)

    # Rich markup in bundle name & error messages does not trigger MarkupError on CLI render.
    markup_pkg = tmp_path / "markup.binpkg"
    assert eb.main(["--name", "bad[bold red]name[cyan]", "--output", str(markup_pkg), "--db-dir", str(src_dir), "--checkpoint", str(ckpt), "--preset", "bin-nano", "--variant", "M1"]) == 0
    assert eb.main(["--inspect", str(markup_pkg)]) == 0 and eb.main(["--name", "bad[/red]", "--output", str(markup_pkg), "--db-dir", str(src_dir), "--checkpoint", str(ckpt), "--preset", "bin-nano", "--variant", "M1"]) == 1

    # Propagate optional use_mup, d_base, conformal_q_hat, intent_q_hat, verifier_temperature.
    mup_ckpt = tmp_path / "mup.pt"
    torch.save({"model_state_dict": {"w": torch.tensor([1.0])}, "metadata": {"use_mup": True, "d_base": 64, "verifier_temperature": (1.5, 2, 0.75)}, "conformal_q_hat": 0.25, "intent_q_hat": 0.4}, mup_ckpt)
    mup_pkg = tmp_path / "mup.binpkg"
    m_res = eb.export_bundle(output=mup_pkg, db_dir=src_dir, checkpoint=mup_ckpt, preset="bin-nano", variant="M1")
    _, m_read = eb.read_verified_binpkg_weights(mup_pkg)
    assert (m_read["use_mup"], m_read["d_base"], m_read["conformal_q_hat"], m_read["intent_q_hat"]) == (True, 64, 0.25, 0.4)
    assert m_res.manifest["verifier_temperature"] == [1.5, 2.0, 0.75] and type(m_read["verifier_temperature"]) is list
    assert m_read["verifier_temperature"] == [1.5, 2.0, 0.75] and all(type(x) is float for x in m_read["verifier_temperature"])
    for bad_patch in (
        {"use_mup": "yes"}, {"d_base": 0}, {"d_base": True}, {"conformal_q_hat": True},
        {"verifier_temperature": [1.0, -0.5, 1.0]}, {"verifier_temperature": [1.0, 0.0, 1.0]},
        {"verifier_temperature": [1.0, 100.1, 1.0]}, {"verifier_temperature": [1.0, 1.0]},
        {"verifier_temperature": [True, 1.0, 1.0]}, {"verifier_temperature": "123"},
    ):
        with pytest.raises(ValueError):
            eb.inspect_bundle(_rewrite_zip(mup_pkg, tmp_path / "bad_mup.binpkg", manifest_patch=bad_patch), verify=False)
    for bad_vt in ([1.0, float("nan"), 1.0], [1.0, float("inf"), 1.0]):
        bckpt = tmp_path / "bad_vt.pt"
        torch.save({"model_state_dict": {"w": torch.tensor([1.0])}, "resolved_config": {"verifier_temperature": bad_vt}}, bckpt)
        with pytest.raises(ValueError, match="verifier_temperature"):
            eb.export_bundle(output=tmp_path / "bvt.binpkg", db_dir=src_dir, checkpoint=bckpt, preset="bin-nano", variant="M1")


def test_v_p0_02_privacy_scrub_four_vectors_chat_close_and_opt_in_facts(tmp_path: pathlib.Path) -> None:
    """Default ``.binpkg`` export scrubs all 4 privacy vectors & wipes free pages via ``VACUUM``."""
    import io

    from rich.console import Console

    from scripts.chat import ChatSession

    # 1) ChatSession: /teach omits session_id metadata, and close() deletes orphaned pending_conflict CANDIDATE.
    chat_dir = tmp_path / "chat_priv"
    con = Console(file=io.StringIO(), force_terminal=False, no_color=True, highlight=False, width=120)
    with ChatSession(
        db_dir=chat_dir, preset="bin-nano", variant="M1", device="cpu",
        session_id="s63_v2_chat_sess", auto_seed=False, console=con,
    ) as sess:
        assert sess.handle_line("/teach fact cat AT_IN box transient") is True
        assert sess.handle_line("/teach fact cat IS_A animal definitional") is True
        assert sess.handle_line("/teach fact cat IS_A animal definitional --neg") is True
        assert sess.pending_conflict is not None
        orphan_id = int(sess.pending_conflict["fact_id"])
        assert sess.store.conn.execute(
            "SELECT status FROM main.semantic_facts WHERE fact_id = ?", (orphan_id,)
        ).fetchone()[0] == "CANDIDATE"
        assert sess.handle_line("/quit") is False
    assert sess.pending_conflict is None

    c_chat = sqlite3.connect(str(chat_dir / "base_knowledge.db"))
    try:
        assert c_chat.execute(
            "SELECT COUNT(*) FROM semantic_facts WHERE status = 'CANDIDATE'"
        ).fetchone()[0] == 0
        metas = [str(r[0]) for r in c_chat.execute("SELECT metadata_json FROM semantic_facts").fetchall()]
        assert metas and all("session_id" not in m and "s63_v2_chat_sess" not in m for m in metas)
    finally:
        c_chat.close()

    # 2) Build a base_knowledge.db containing all 4 leak vectors + legitimate SEED rows.
    src_dir = tmp_path / "scrub_src"
    base_db, user_db = src_dir / "base_knowledge.db", src_dir / "user_memory.db"
    cfg = load_model_config(REPO_ROOT)
    dim = cfg.presets["bin-nano"].concept_vec_dim
    vec = _unit_vec(dim, 17)
    pat = [{"kind": "literal", "text": "near", "optional": False}]

    with MemoryStore(base_db, user_db, model_config=cfg, preset_name="bin-nano") as st:
        st.upsert_concept("CONCEPT:cat", "ENTITY", gloss_en="cat", gloss_vi="con mèo", embed=vec)
        st.upsert_concept("CONCEPT:box", "CONTAINER", gloss_en="box", gloss_vi="cái hộp", embed=vec)
        st.upsert_construction(
            "CX_SEED_KEEP", "EN", "ASSERT", "seed_keep", pat,
            {"punctuation": ".", "example_en": "SEED_EXAMPLE_KEEP_001"},
            status="SEED",
        )
        st.add_concept_relation("CONCEPT:cat", "IS_A", "CONCEPT:animal", status="SEED")
        st.add_concept_relation("ENTITY:CAND_REL_555", "IS_A", "CONCEPT:animal", status="CANDIDATE")
        st.add_concept_relation("ENTITY:REJ_REL_666", "IS_A", "CONCEPT:animal", status="REJECTED")

        # Seed fact carrying legacy session_id plus a harmless key to preserve.
        st.add_semantic_fact(
            "CONCEPT:cat", "AT_IN", "CONCEPT:box", fact_kind="DEFINITIONAL",
            source="seed", status="VERIFIED", embed=vec,
            metadata={"session_id": "s63_v2_legacy_sess", "note": "SEED_META_KEEP_002"},
        )
        # Vector (a): user / teach VERIFIED facts (with legacy session_id on teach fact).
        st.add_semantic_fact(
            "ENTITY:USER_FACT_SENTINEL_111", "AT_IN", "CONCEPT:box",
            fact_kind="TRANSIENT", source="user", status="VERIFIED", embed=vec,
        )
        st.add_semantic_fact(
            "ENTITY:TEACH_FACT_SENTINEL_222", "IS_A", "CONCEPT:animal",
            fact_kind="DEFINITIONAL", source="teach", status="VERIFIED", embed=vec,
            metadata={"session_id": "s63_v2_teach_sess"},
        )
        # Vector (c): CANDIDATE and REJECTED conflict rows.
        st.add_semantic_fact(
            "ENTITY:CAND_FACT_SENTINEL_333", "IS_A", "CONCEPT:animal",
            fact_kind="DEFINITIONAL", source="seed", status="CANDIDATE", embed=vec,
        )
        st.add_semantic_fact(
            "ENTITY:REJ_FACT_SENTINEL_444", "IS_A", "CONCEPT:animal",
            fact_kind="DEFINITIONAL", source="seed", status="REJECTED", embed=vec,
        )
        # Vector (d): induction_candidates (CANDIDATE, REJECTED, VERIFIED) + promoted non-SEED construction.
        st.add_induction_candidate(
            "EN", "ASSERT", pat,
            frame_template={"punctuation": ".", "example_en": "PRIVATE_CAND_UTT_777"},
            sample_sentences=["PRIVATE_CAND_UTT_777"], status="CANDIDATE",
        )
        st.add_induction_candidate(
            "VI", "ASSERT", pat,
            frame_template={"punctuation": ".", "example_vi": "PRIVATE_REJ_UTT_778"},
            sample_sentences=["PRIVATE_REJ_UTT_778"], status="REJECTED",
        )
        prom_id = st.add_induction_candidate(
            "EN", "ASSERT", pat,
            frame_template={
                "punctuation": ".",
                "example_en": "PRIVATE_PROMOTED_EX_999",
                "example_vi": "PRIVATE_VI_EX_998",
            },
            sample_sentences=["PRIVATE_USER_UTTERANCE_888"], status="CANDIDATE",
        )
        prom_cx = st.verify_induction_candidate(prom_id, force=True)
        st.add_episode("EN", "PRIVATE_EPISODE_000", output_text="hidden", session_id="s63_v2_legacy_sess")

    ckpt = _make_tiny_ckpt(tmp_path / "ckpt.pt")
    always_scrubbed = (
        b"s63_v2_legacy_sess",
        b"s63_v2_teach_sess",
        b"CAND_FACT_SENTINEL_333",
        b"REJ_FACT_SENTINEL_444",
        b"CAND_REL_555",
        b"REJ_REL_666",
        b"PRIVATE_CAND_UTT_777",
        b"PRIVATE_REJ_UTT_778",
        b"PRIVATE_USER_UTTERANCE_888",
        b"PRIVATE_PROMOTED_EX_999",
        b"PRIVATE_VI_EX_998",
        b"PRIVATE_EPISODE_000",
    )
    user_fact_sentinels = (b"USER_FACT_SENTINEL_111", b"TEACH_FACT_SENTINEL_222")

    # 3) Default export (via db_dir= AND via live store=) scrubs all 4 vectors from tables & raw bytes.
    pkg_default = tmp_path / "scrubbed_default.binpkg"
    eb.export_bundle(output=pkg_default, db_dir=src_dir, checkpoint=ckpt, preset="bin-nano", variant="M1")
    assert eb.inspect_bundle(pkg_default, verify=True).verified is True

    pkg_store = tmp_path / "scrubbed_store.binpkg"
    with MemoryStore(base_db, user_db, model_config=cfg, preset_name="bin-nano") as live_st:
        eb.export_bundle(output=pkg_store, store=live_st, checkpoint=ckpt, preset="bin-nano", variant="M1")
        # Live source DB must remain completely unmutated.
        assert live_st.conn.execute("SELECT COUNT(*) FROM main.semantic_facts").fetchone()[0] == 5
        assert live_st.conn.execute("SELECT COUNT(*) FROM main.induction_candidates").fetchone()[0] == 3
    assert eb.inspect_bundle(pkg_store, verify=True).verified is True

    for pkg in (pkg_default, pkg_store):
        raw_pkg = pkg.read_bytes()
        for tok in (*always_scrubbed, *user_fact_sentinels):
            assert tok not in raw_pkg, f"Leaked {tok!r} in raw bytes of {pkg.name}"
        assert b"SEED_EXAMPLE_KEEP_001" in raw_pkg and b"SEED_META_KEEP_002" in raw_pkg

        ext_db = tmp_path / f"chk_{pkg.stem}.db"
        with zipfile.ZipFile(pkg, "r") as zf:
            ext_db.write_bytes(zf.read("base_knowledge.db"))
        conn = sqlite3.connect(str(ext_db))
        try:
            sf_rows = conn.execute("SELECT src_id, source, status, metadata_json FROM semantic_facts").fetchall()
            assert len(sf_rows) == 1 and sf_rows[0][0] == "CONCEPT:cat" and sf_rows[0][1] == "seed"
            assert json.loads(sf_rows[0][3]) == {"note": "SEED_META_KEEP_002"}
            cr_rows = conn.execute("SELECT src_id, status FROM concept_relations").fetchall()
            assert cr_rows == [("CONCEPT:cat", "SEED")]
            ic_rows = conn.execute(
                "SELECT status, sample_sentences_json, frame_template_json FROM induction_candidates"
            ).fetchall()
            assert len(ic_rows) == 1 and ic_rows[0][0] == "VERIFIED" and ic_rows[0][1] == "[]"
            ic_tmpl = json.loads(ic_rows[0][2])
            assert ic_tmpl["example_en"] == "" and ic_tmpl["example_vi"] == ""
            seed_t = json.loads(conn.execute(
                "SELECT frame_template_json FROM constructions WHERE construction_id = 'CX_SEED_KEEP'"
            ).fetchone()[0])
            assert seed_t["example_en"] == "SEED_EXAMPLE_KEEP_001"
            prom_t = json.loads(conn.execute(
                "SELECT frame_template_json FROM constructions WHERE construction_id = ?", (prom_cx,)
            ).fetchone()[0])
            assert prom_t["example_en"] == "" and prom_t["example_vi"] == ""
        finally:
            conn.close()

    # 4) Explicit include_user_facts=True (API & CLI) keeps VERIFIED user/teach facts, still scrubs other vectors.
    pkg_facts = tmp_path / "opt_in_facts.binpkg"
    eb.export_bundle(
        output=pkg_facts, db_dir=src_dir, checkpoint=ckpt, preset="bin-nano", variant="M1",
        include_user_facts=True,
    )
    raw_facts = pkg_facts.read_bytes()
    assert all(tok in raw_facts for tok in user_fact_sentinels)
    for tok in always_scrubbed:
        assert tok not in raw_facts, f"Leaked {tok!r} when include_user_facts=True"

    pkg_cli_facts = tmp_path / "cli_opt_in_facts.binpkg"
    assert eb.main([
        "--output", str(pkg_cli_facts), "--db-dir", str(src_dir), "--checkpoint", str(ckpt),
        "--preset", "bin-nano", "--variant", "M1", "--include-user-facts",
    ]) == 0
    assert b"TEACH_FACT_SENTINEL_222" in pkg_cli_facts.read_bytes()
    assert b"s63_v2_teach_sess" not in pkg_cli_facts.read_bytes()

    with pytest.raises(ValueError, match="bool"):
        eb.export_bundle(
            output=tmp_path / "bad_iuf.binpkg", db_dir=src_dir, checkpoint=ckpt,
            preset="bin-nano", variant="M1", include_user_facts="yes",  # type: ignore[arg-type]
        )

    # 5) Explicit include_user_memory=True exports un-scrubbed private backup including user_memory.db.
    pkg_full = tmp_path / "full_private.binpkg"
    eb.export_bundle(
        output=pkg_full, db_dir=src_dir, checkpoint=ckpt, preset="bin-nano", variant="M1",
        include_user_memory=True,
    )
    raw_full = pkg_full.read_bytes()
    assert b"PRIVATE_EPISODE_000" in raw_full and b"USER_FACT_SENTINEL_111" in raw_full


def test_ts02_zip_lfh_cd_mismatch_and_windows_reserved_fallback(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch,
) -> None:
    """TS-02: raw byte-level ZIP LFH <-> CD mismatches, non-DEFLATE methods, manifest cap & 3.12 reserved helper."""
    good_pkg = _export_good(tmp_path)
    raw0 = good_pkg.read_bytes()
    with zipfile.ZipFile(good_pkg, "r") as zf:
        wi = zf.getinfo("weights.pt")
        lfh_off = wi.header_offset
        orig_members = [(info.filename, zf.read(info.filename)) for info in zf.infolist()]

    eocd = raw0.rfind(b"PK\x05\x06")
    assert eocd >= 0
    pos = struct.unpack_from("<I", raw0, eocd + 16)[0]
    cd_off = -1
    while pos < eocd and raw0[pos : pos + 4] == b"PK\x01\x02":
        fn_len, ex_len, cm_len = struct.unpack_from("<HHH", raw0, pos + 28)
        if raw0[pos + 46 : pos + 46 + fn_len] == b"weights.pt":
            cd_off = pos
            break
        pos += 46 + fn_len + ex_len + cm_len
    assert cd_off >= 0

    def _patch(tag: str, mutator: Any) -> pathlib.Path:
        buf = bytearray(raw0)
        mutator(buf)
        out = tmp_path / f"{tag}.binpkg"
        out.write_bytes(bytes(buf))
        return out

    lfh_cd_cases = (
        ("lfh_method", lambda b: struct.pack_into("<H", b, lfh_off + 8, zipfile.ZIP_DEFLATED), r"Local ZIP header is not ZIP_STORED"),
        ("lfh_csize", lambda b: struct.pack_into("<I", b, lfh_off + 18, wi.compress_size + 1), r"Local/central ZIP size mismatch"),
        ("lfh_usize", lambda b: struct.pack_into("<I", b, lfh_off + 22, wi.file_size + 1), r"Local/central ZIP size mismatch"),
        ("lfh_enc", lambda b: struct.pack_into("<H", b, lfh_off + 6, 0x1), r"Encrypted local ZIP header forbidden"),
        ("lfh_sig", lambda b: b.__setitem__(slice(lfh_off, lfh_off + 4), b"PK\x99\x99"), r"Bad local ZIP header signature"),
        ("lfh_fname", lambda b: b.__setitem__(lfh_off + 30, ord("W")), r"Invalid ZIP|differ"),
        ("cd_crc", lambda b: struct.pack_into("<I", b, cd_off + 16, wi.CRC ^ 0xFFFFFFFF), r"Invalid ZIP|CRC-32"),
        ("cd_csize", lambda b: struct.pack_into("<I", b, cd_off + 20, wi.compress_size + 1), r"ZIP size mismatch"),
    )
    for tag, mutator, pat in lfh_cd_cases:
        tampered = _patch(tag, mutator)
        target = tmp_path / f"dst_{tag}"
        with pytest.raises(ValueError, match=pat):
            eb.import_bundle(tampered, target)
        assert not target.exists()

    # Non-DEFLATE compressed archives (ZIP_BZIP2 / ZIP_LZMA) must also be rejected.
    for comp_name, comp_type in (("bzip2", zipfile.ZIP_BZIP2), ("lzma", zipfile.ZIP_LZMA)):
        comp_pkg = tmp_path / f"{comp_name}.binpkg"
        with zipfile.ZipFile(comp_pkg, "w", compression=comp_type) as zout:
            for fname, payload in orig_members:
                zout.writestr(fname, payload, compress_type=comp_type)
        with pytest.raises(ValueError, match="ZIP_STORED"):
            eb.import_bundle(comp_pkg, tmp_path / f"dst_{comp_name}")

    # Oversized manifest.json rejected by MAX_MANIFEST_BYTES.
    monkeypatch.setattr(_bio, "MAX_MANIFEST_BYTES", 32)
    with pytest.raises(ValueError, match=r"exceeds 32 bytes limit"):
        eb.import_bundle(good_pkg, tmp_path / "dst_big_manifest")

    # Python 3.12 _is_windows_reserved_name fallback helper (both PureWindowsPath and regex branch).
    reserved_samples = ("CON", "con", "NUL.txt", "COM1:stream", "LPT\u00b9", "AUX .txt", "packs/PRN.db", "CONIN$", "CONOUT$")
    safe_samples = ("", "weights.pt", "base_knowledge.db", "console.db", "nullify.txt", "COM10.db")
    for sample in reserved_samples:
        assert _bio._is_windows_reserved_name(sample) is True, sample
    for sample in safe_samples:
        assert _bio._is_windows_reserved_name(sample) is False, sample

    # Isolate _bio.ntpath without mutating stdlib ntpath (which PureWindowsPath delegates to on 3.13+).
    monkeypatch.setattr(_bio, "ntpath", types.SimpleNamespace(splitdrive=ntpath.splitdrive))
    with warnings.catch_warnings():
        warnings.simplefilter("ignore", DeprecationWarning)
        for sample in reserved_samples:
            assert _bio._is_windows_reserved_name(sample) is True, sample
        for sample in safe_samples:
            assert _bio._is_windows_reserved_name(sample) is False, sample

    monkeypatch.setattr(pathlib.PureWindowsPath, "is_reserved", lambda _self: False)
    for sample in reserved_samples:
        assert _bio._is_windows_reserved_name(sample) is True, sample
    for sample in safe_samples:
        assert _bio._is_windows_reserved_name(sample) is False, sample


def test_ts03_load_unified_checkpoint_pickle_sentinel_and_strict_bool(tmp_path: pathlib.Path) -> None:
    """TS-03: load_unified_checkpoint blocks pickle __reduce__ execution and requires strict bool allow_unsafe_pickle."""
    evil_ckpt = tmp_path / "evil_unified.pt"
    torch.save({"model_state_dict": {"w": torch.tensor([1.0, 2.0])}, "evil": _EvilPicklePayload()}, evil_ckpt)
    _PICKLE_TRIGGERED.clear()
    try:
        with pytest.raises(ValueError, match="weights_only=True"):
            load_unified_checkpoint(evil_ckpt)
        with pytest.raises(ValueError, match="weights_only=True"):
            load_unified_checkpoint(evil_ckpt, allow_unsafe_pickle=False)
        for bad_flag in (1, 0, "true", None, [True]):
            with pytest.raises(TypeError, match="allow_unsafe_pickle must be a bool"):
                load_unified_checkpoint(evil_ckpt, allow_unsafe_pickle=bad_flag)  # type: ignore[arg-type]
        assert _PICKLE_TRIGGERED == []
    finally:
        _PICKLE_TRIGGERED.clear()
