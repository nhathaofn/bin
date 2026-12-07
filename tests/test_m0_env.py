"""M0 typed configuration, strict validation, experiment snapshot & SQLite WAL tests for bin."""

from __future__ import annotations

import math
import pathlib
import sqlite3

import pytest
import yaml

from src.config import (
    VALID_SDPA_HEAD_DIMS,
    auto_select_hardware_profile,
    load_model_config,
    load_paths_config,
    resolve_effective_config,
    resolve_runtime_dtype,
)
from src.experiment import append_jsonl, atomic_write_text, create_run_dir

ROOT = pathlib.Path(__file__).resolve().parent.parent


def test_docs_and_canonical_config_files() -> None:
    assert (ROOT / "docs" / "PLAN.md").is_file()
    assert (ROOT / "docs" / "PROJECT_SPEC.md").is_file()
    assert (ROOT / "configs" / "paths.yaml").is_file()
    assert (ROOT / "configs" / "model.yaml").is_file()
    assert not (ROOT / "configs" / "model_v1.yaml").exists()
    assert not (ROOT / "PLAN.md").exists()
    assert not (ROOT / "PROJECT_SPEC.md").exists()


def test_portable_paths_default_and_no_huggingface() -> None:
    cfg = load_paths_config(ROOT, use_local_override=False)
    assert cfg.guards.require_drive is None
    assert pathlib.Path(cfg.cache_root) == (ROOT / ".cache").resolve()
    assert "huggingface" not in cfg.cache_subdirs
    for sub in cfg.cache_subdirs:
        assert pathlib.Path(cfg.cache[sub]).parent == pathlib.Path(cfg.cache_root)
    assert {"base_knowledge_db", "user_memory_db", "runs_dir", "exports_dir"}.issubset(cfg.storage.keys())
    for val in cfg.storage.values():
        p = pathlib.Path(val)
        assert p.is_absolute()
        assert str(p).startswith(str(ROOT.resolve()))


def test_local_paths_override_merge(tmp_path: pathlib.Path) -> None:
    custom_cache = tmp_path / "custom_cache"
    override = tmp_path / "paths.local.yaml"
    override.write_text(
        f'cache:\n  root: "{custom_cache.as_posix()}"\nguards:\n  require_drive: "{custom_cache.drive.rstrip(":")}"\n',
        encoding="utf-8",
    )
    cfg = load_paths_config(ROOT, local_override=override, use_local_override=True)
    assert pathlib.Path(cfg.cache_root) == custom_cache.resolve()
    assert pathlib.Path(cfg.cache["uv"]) == (custom_cache / "uv").resolve()
    assert cfg.guards.require_drive == custom_cache.drive.rstrip(":")
    assert cfg.local_override_used == str(override.resolve())


def test_strict_schema_rejects_unknown_keys(tmp_path: pathlib.Path) -> None:
    bad_model = tmp_path / "model.bad.yaml"
    bad_model.write_text("training:\n  lr_typo: 0.001\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown key"):
        load_model_config(ROOT, local_override=bad_model, use_local_override=True)

    bad_paths = tmp_path / "paths.bad.yaml"
    bad_paths.write_text("guards:\n  min_free_typo: 10.0\n", encoding="utf-8")
    with pytest.raises(ValueError, match="Unknown key"):
        load_paths_config(ROOT, local_override=bad_paths, use_local_override=True)

    bad_beta = tmp_path / "model.bad_beta.yaml"
    bad_beta.write_text("memory:\n  delta_beta_scale: 2.5\n", encoding="utf-8")
    with pytest.raises(ValueError, match="delta_beta_scale"):
        load_model_config(ROOT, local_override=bad_beta, use_local_override=True)

    bad_ret = tmp_path / "model.bad_ret.yaml"
    bad_ret.write_text("memory:\n  retrieval:\n    vector_weight: 0.7\n    ppr_weight: 0.7\n", encoding="utf-8")
    with pytest.raises(ValueError, match="sum to 1.0"):
        load_model_config(ROOT, local_override=bad_ret, use_local_override=True)


def test_model_presets_geometry_and_staged_losses() -> None:
    cfg = load_model_config(ROOT, use_local_override=False)
    assert cfg.model_name == "bin"
    assert cfg.active.preset == "bin-base"
    assert cfg.active.variant == "M1"
    assert {"B0", "B1", "B2", "M1"}.issubset(cfg.variants.keys())

    # Precision separation (FP32 master weights, auto/BF16 compute, FP32 Delta state)
    assert cfg.runtime.param_dtype == "float32"
    assert cfg.runtime.state_dtype == "float32"

    # Positional separation: RoPE on 1D text, permutation-equivariant reasoning core
    assert cfg.positional.surface_encoder == "rope"
    assert cfg.positional.reasoning_core == "none"

    for name, preset in cfg.presets.items():
        assert name.startswith("bin-"), name
        assert preset.n_heads * preset.d_head == preset.d_model, name
        assert preset.d_model % 16 == 0 and preset.d_ff % 16 == 0, name
        assert preset.d_head in VALID_SDPA_HEAD_DIMS, name
        assert preset.reasoning_dropout == 0.0, f"{name}: avoid random dropout in recurrent loop"

    mix = cfg.memory.replay_mix
    total_mix = mix.new_and_corrections + mix.mini_world_current + mix.older_levels_review
    assert math.isclose(total_mix, 1.0, rel_tol=1e-6)

    # Staged loss activation starts clean on stage_0_grounding and turns on interactive signals at stage_3
    s0 = cfg.loss_stages["stage_0_grounding"]
    s1 = cfg.loss_stages["stage_1_reasoning"]
    s3 = cfg.loss_stages["stage_3_interactive"]
    assert s0.parse > 0 and s0.reason > 0
    assert s0.rlvr == 0.0 and s0.collocation == 0.0 and s0.halting == 0.0 and s0.active_ret == 0.0
    assert s1.depth_sup > 0 and s1.active_ret > 0
    assert s3.rlvr > 0 and s3.collocation > 0 and s3.verifier > 0 and s3.world_model > 0

    # P0 research upgrades synced in configs/model.yaml
    assert cfg.memory.delta_beta_scale == 2.0
    beta_0 = cfg.memory.delta_beta_scale / (1.0 + math.exp(-cfg.memory.delta_beta_init_bias))
    assert math.isclose(beta_0, 0.25, abs_tol=1e-4)
    assert cfg.memory.retrieval.use_vector_search is True
    assert cfg.memory.retrieval.use_ppr is True
    assert math.isclose(
        cfg.memory.retrieval.vector_weight + cfg.memory.retrieval.ppr_weight, 1.0, rel_tol=1e-6
    )
    assert cfg.memory.retrieval.embed_storage_dtype == "float16"
    assert cfg.memory.retrieval.initial_topk <= cfg.memory.retrieval.max_total_facts
    assert cfg.memory.der_pp.logit_mse_weight > 0
    assert cfg.reasoning.dual_state_zy is True
    assert cfg.reasoning.slot_attention_iters >= 2
    assert cfg.reasoning.tbptt_steps >= 1
    assert cfg.reasoning.depth_sampling.enabled is True
    assert cfg.training.ema.enabled is True and cfg.training.ema.decay == 0.999
    assert cfg.training.plasticity.continual_backprop_rate > 0
    assert cfg.training.rlvr_algorithm == "dr_grpo"
    assert cfg.training.preference_algorithm == "simpo"
    assert cfg.training.conformal_alpha == 0.05
    assert cfg.sleep_schedules["deep"].apply_shrink_perturb is True
    assert cfg.sleep_schedules["quick"].apply_shrink_perturb is False


def test_data_driven_hardware_profile_and_effective_resolution() -> None:
    cfg = load_model_config(ROOT, use_local_override=False)
    profs = cfg.hardware_profiles

    assert auto_select_hardware_profile(profs, False, None) == "cpu-debug"
    assert auto_select_hardware_profile(profs, True, 6.0) == "rtx3050-6gb"
    assert auto_select_hardware_profile(profs, True, 12.0) == "gpu-12gb"
    assert auto_select_hardware_profile(profs, True, 24.0) == "gpu-24gb"
    # GPU slightly below smallest CUDA min_vram_gb falls back to smallest CUDA tier
    assert auto_select_hardware_profile(profs, True, 4.0) == "rtx3050-6gb"

    assert resolve_runtime_dtype("auto", False, False) == "float32"
    assert resolve_runtime_dtype("auto", True, True) == "bfloat16"
    assert resolve_runtime_dtype("auto", True, False) == "float16"
    assert resolve_runtime_dtype("bfloat16", True, False) == "float16"

    eff_gpu = resolve_effective_config(
        cfg,
        cuda_available=True,
        total_vram_gb=6.0,
        bf16_supported=True,
        compute_dtype_override="float16",
        loss_stage_override="stage_2_calibration",
    )
    assert eff_gpu.profile_name == "rtx3050-6gb"
    assert eff_gpu.device == "cuda:0"
    assert eff_gpu.param_dtype == "float32"
    assert eff_gpu.compute_dtype == "float16"
    assert eff_gpu.use_autocast is True
    assert eff_gpu.use_fused_optimizer is True
    assert eff_gpu.effective_batch_size == eff_gpu.hardware.batch_size * eff_gpu.hardware.grad_accum
    assert eff_gpu.loss_stage_name == "stage_2_calibration"

    eff_cpu = resolve_effective_config(cfg, cuda_available=False)
    assert eff_cpu.profile_name == "cpu-debug"
    assert eff_cpu.device == "cpu"
    assert eff_cpu.compute_dtype == "float32"
    assert eff_cpu.use_autocast is False
    assert eff_cpu.use_fused_optimizer is False


def test_experiment_run_dir_snapshot_and_atomic_write(tmp_path: pathlib.Path) -> None:
    cfg = load_model_config(ROOT, use_local_override=False)
    eff = resolve_effective_config(cfg, cuda_available=False)

    run = create_run_dir(tmp_path / "runs", eff, tag="smoke test", repo_root=ROOT)
    assert run.run_dir.is_dir()
    assert run.config_file.is_file()
    assert run.git_rev_file.is_file()

    snapshot = yaml.safe_load(run.config_file.read_text(encoding="utf-8"))
    assert snapshot["model_name"] == "bin"
    assert snapshot["preset_name"] == "bin-base"
    assert snapshot["training"]["betas"] == [0.9, 0.98]

    atomic_write_text(run.run_dir / "note.txt", "tiếng Việt NFC")
    assert (run.run_dir / "note.txt").read_text(encoding="utf-8") == "tiếng Việt NFC"

    append_jsonl(run.metrics_file, {"step": 1, "loss": 1.23, "note": "mèo"})
    lines = run.metrics_file.read_text(encoding="utf-8").strip().splitlines()
    assert len(lines) == 1 and "mèo" in lines[0]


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
