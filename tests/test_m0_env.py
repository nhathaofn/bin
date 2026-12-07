"""M0 portable configuration, hardware profile & environment sanity tests."""

from __future__ import annotations

import math
import pathlib
import sqlite3

from src.config import (
    CACHE_SUBDIRS,
    auto_select_hardware_profile,
    load_model_config,
    load_paths_config,
    resolve_runtime_dtype,
)

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_docs_moved_into_docs_dir() -> None:
    assert (ROOT / "docs" / "PLAN.md").is_file()
    assert (ROOT / "docs" / "PROJECT_SPEC.md").is_file()
    assert not (ROOT / "PLAN.md").exists()
    assert not (ROOT / "PROJECT_SPEC.md").exists()


def test_portable_paths_default_resolves_under_repo() -> None:
    cfg = load_paths_config(ROOT, use_local_override=False)
    assert cfg["guards"]["require_drive"] is None
    assert pathlib.Path(cfg["cache"]["root"]) == (ROOT / ".cache").resolve()
    for sub in CACHE_SUBDIRS:
        assert pathlib.Path(cfg["cache"][sub]).parent == pathlib.Path(cfg["cache"]["root"])
    for val in cfg["storage"].values():
        assert pathlib.Path(val).is_absolute()
        assert str(pathlib.Path(val)).startswith(str(ROOT.resolve()))


def test_local_paths_override_merge(tmp_path: pathlib.Path) -> None:
    custom_cache = tmp_path / "custom_ai_cache"
    override = tmp_path / "paths.local.yaml"
    override.write_text(
        f'cache:\n  root: "{custom_cache.as_posix()}"\nguards:\n  require_drive: "{custom_cache.drive.rstrip(":")}"\n',
        encoding="utf-8",
    )
    cfg = load_paths_config(ROOT, local_override=override, use_local_override=True)
    assert pathlib.Path(cfg["cache"]["root"]) == custom_cache.resolve()
    assert pathlib.Path(cfg["cache"]["uv"]) == (custom_cache / "uv").resolve()
    assert cfg["guards"]["require_drive"] == custom_cache.drive.rstrip(":")


def test_model_presets_and_variants_invariants() -> None:
    cfg = load_model_config(ROOT, use_local_override=False)
    assert cfg["active_preset"] in cfg["presets"]
    assert cfg["active_variant"] in cfg["variants"]
    assert cfg["active_sleep_schedule"] in cfg["sleep_schedules"]

    for name, preset in cfg["presets"].items():
        assert preset["n_heads"] * preset["d_head"] == preset["d_model"], name
        assert preset["d_model"] % 16 == 0, f"{name}: d_model should align to 16"
        assert preset["d_ff"] % 16 == 0, f"{name}: d_ff should align to 16"
        assert preset["d_ff"] > preset["d_model"], name
        assert preset["concept_vec_dim"] > 0, name
        assert 0.0 <= preset["dropout"] < 0.5, name

    mix = cfg["memory"]["replay_mix"]
    assert math.isclose(sum(mix.values()), 1.0, rel_tol=1e-6)
    assert cfg["reasoning"]["r_max_eval"] >= cfg["reasoning"]["r_max_train"] >= 1
    assert {"B0", "B1", "B2", "M1"}.issubset(cfg["variants"].keys())


def test_hardware_profiles_and_auto_select() -> None:
    cfg = load_model_config(ROOT, use_local_override=False)
    profiles = cfg["hardware_profiles"]
    expected = {"cpu-debug", "low-vram-4gb", "rtx3050-6gb", "rtx3060-12gb", "cloud-24gb"}
    assert expected.issubset(profiles.keys())

    for name, prof in profiles.items():
        assert prof["batch_size"] >= 1, name
        assert prof["grad_accum"] >= 1, name
        assert prof["r_max_eval"] >= prof["r_max_train"] >= 1, name
        assert prof["recommended_preset"] in cfg["presets"], name

    assert auto_select_hardware_profile(False, None) == "cpu-debug"
    assert auto_select_hardware_profile(True, 4.0) == "low-vram-4gb"
    assert auto_select_hardware_profile(True, 6.0) == "rtx3050-6gb"
    assert auto_select_hardware_profile(True, 12.0) == "rtx3060-12gb"
    assert auto_select_hardware_profile(True, 24.0) == "cloud-24gb"

    assert resolve_runtime_dtype("auto", False, False) == "float32"
    assert resolve_runtime_dtype("auto", True, True) == "bfloat16"
    assert resolve_runtime_dtype("auto", True, False) == "float16"
    assert resolve_runtime_dtype("bfloat16", True, False) == "float16"


def test_sqlite_wal_vietnamese_utf8(tmp_path: pathlib.Path) -> None:
    db = tmp_path / "m0_check.db"
    conn = sqlite3.connect(db)
    try:
        mode = conn.execute("PRAGMA journal_mode=WAL;").fetchone()[0]
        assert mode.lower() == "wal"
        conn.execute("CREATE TABLE s (id INTEGER PRIMARY KEY, en TEXT, vi TEXT);")
        conn.execute("INSERT INTO s (en, vi) VALUES (?, ?);", ("penguin", "chim cánh cụt"))
        row = conn.execute("SELECT en, vi FROM s;").fetchone()
        assert row == ("penguin", "chim cánh cụt")
    finally:
        conn.close()
