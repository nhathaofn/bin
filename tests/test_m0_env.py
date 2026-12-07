"""M0 typed configuration, strict validation, experiment snapshot & SQLite WAL tests for bin."""

from __future__ import annotations

import concurrent.futures
import math
import pathlib
import random
import sqlite3
from types import MappingProxyType

import numpy as np
import pytest
import yaml

from src.config import (
    VALID_SDPA_HEAD_DIMS,
    auto_select_hardware_profile,
    clear_default_model_config_cache,
    get_default_model_config,
    load_model_config,
    load_paths_config,
    resolve_effective_config,
    resolve_runtime_dtype,
)
from src.experiment import (
    append_jsonl,
    atomic_write_text,
    configure_torch_runtime,
    create_run_dir,
    save_checkpoint_atomic,
)
from src.utils import (
    freeze_value,
    is_strict_int,
    is_strict_number,
    json_dumps,
    json_loads,
    normalize_nfc,
    parse_bool,
    parse_metadata,
    strip_vi_accents,
    unfreeze_value,
)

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


@pytest.mark.parametrize(
    ("yaml_text", "match"),
    [
        ("structure:\n  max_entity_slots: -5\n", "max_entity_slots"),
        ("structure:\n  max_entity_slots: 'thirty-two'\n", "max_entity_slots"),
        ("structure:\n  max_entity_slots: true\n", "max_entity_slots"),
        ("structure:\n  max_oov_bytes: 0\n", "max_oov_bytes"),
        ("structure:\n  max_frame_depth: 0\n", "max_frame_depth"),
        ("presets:\n  bin-base:\n    encoder_layers: 0\n", "encoder_layers"),
        ("presets:\n  bin-base:\n    reason_sublayers: -1\n", "reason_sublayers"),
        ("memory:\n  local_window_turns: 0\n", "local_window_turns"),
        ("memory:\n  delta_rule_eps: 0.0\n", "delta_rule_eps"),
        ("memory:\n  correction_priority_boost: 0.0\n", "correction_priority_boost"),
        ("memory:\n  regression_max_drop: 1.5\n", "regression_max_drop"),
        ("memory:\n  formula_auto_verify_accuracy: 0.0\n", "formula_auto_verify_accuracy"),
        ("positional:\n  surface_rope_base: -10.0\n", "surface_rope_base"),
        ("reasoning:\n  norm_type: 'batchnorm'\n", "norm_type"),
        ("reasoning:\n  norm_eps: 0.0\n", "norm_eps"),
        ("reasoning:\n  halting:\n    state_delta_tol: -0.1\n", "state_delta_tol"),
        ("reasoning:\n  halting:\n    stability_steps: 0\n", "stability_steps"),
        ("reasoning:\n  verifier_thresholds:\n    p_known_min: 1.2\n", "p_known_min"),
        ("training:\n  optimizer: 'unknown_opt'\n", "optimizer"),
        ("training:\n  lr_multipliers:\n    recurrent_core: 0.0\n", "recurrent_core"),
        ("training:\n  weight_decay: -0.01\n", "weight_decay"),
        ("training:\n  betas: [true, 0.98]\n", "betas"),
        ("training:\n  label_smoothing: 1.0\n", "label_smoothing"),
        ("loss_stages:\n  stage_0_grounding:\n    parse: -1.0\n", "parse"),
        ("rewards:\n  correct_answer: -0.5\n", "correct_answer"),
        ("rewards:\n  wrong_or_contradiction: 0.5\n", "wrong_or_contradiction"),
        ("rewards:\n  extra_step_penalty: 0.1\n", "extra_step_penalty"),
        ("curriculum_gates:\n  level_0_concept_and_oov: 1.5\n", "level_0_concept_and_oov"),
        ("diagnostics:\n  log_every_steps: 0\n", "log_every_steps"),
        ("checkpoint:\n  save_every_steps: 0\n", "save_every_steps"),
        ("checkpoint:\n  keep_last: 0\n", "keep_last"),
        ("runtime:\n  deterministic: 'yes'\n", "deterministic"),
    ],
)
def test_config_strict_type_and_range_validation(
    tmp_path: pathlib.Path, yaml_text: str, match: str
) -> None:
    bad_file = tmp_path / "override.yaml"
    bad_file.write_text(yaml_text, encoding="utf-8")
    with pytest.raises(ValueError, match=match):
        load_model_config(ROOT, local_override=bad_file, use_local_override=True)


def test_default_model_config_cache_and_clear() -> None:
    clear_default_model_config_cache()
    c1 = get_default_model_config()
    c2 = get_default_model_config()
    assert c1 is c2
    clear_default_model_config_cache()
    c3 = get_default_model_config()
    assert c3 == c1
    assert c3 is not c1


def test_atomic_checkpoint_concurrent_run_dirs_and_torch_runtime(
    tmp_path: pathlib.Path,
) -> None:
    import torch

    # Concurrent create_run_dir calls within the same second produce distinct directories
    cfg = load_model_config(ROOT, use_local_override=False)
    eff = resolve_effective_config(cfg, cuda_available=False)
    runs_root = tmp_path / "runs"
    with concurrent.futures.ThreadPoolExecutor(max_workers=4) as pool:
        results = list(
            pool.map(
                lambda _: create_run_dir(runs_root, eff, tag="race", repo_root=ROOT),
                range(4),
            )
        )
    assert len({r.run_id for r in results}) == 4
    assert all(r.run_dir.is_dir() and r.config_file.is_file() for r in results)

    # save_checkpoint_atomic writes cleanly and leaves zero stray .tmp.* files
    ckpt_path = tmp_path / "ckpt" / "model.pt"
    save_checkpoint_atomic(ckpt_path, {"step": 7, "w": torch.tensor([1.0, 2.0])})
    loaded = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    assert loaded["step"] == 7
    assert torch.equal(loaded["w"], torch.tensor([1.0, 2.0]))
    assert list(ckpt_path.parent.glob("*.tmp.*")) == []

    # Failed save cleans up its temp file
    class _Unpicklable:
        def __reduce__(self) -> tuple[object, ...]:
            raise RuntimeError("boom")

    bad_ckpt = tmp_path / "ckpt" / "bad.pt"
    with pytest.raises(RuntimeError, match="boom"):
        save_checkpoint_atomic(bad_ckpt, {"bad": _Unpicklable()})
    assert not bad_ckpt.exists()
    assert list(bad_ckpt.parent.glob("*.tmp.*")) == []

    # configure_torch_runtime (CPU) returns expected dtypes while preserving caller RNG afterward
    py_state = random.getstate()
    np_state = np.random.get_state()
    try:
        rt = configure_torch_runtime(eff)
        assert rt["device"] == torch.device("cpu")
        assert rt["param_dtype"] is torch.float32
        assert rt["compute_dtype"] is torch.float32
        assert rt["state_dtype"] is torch.float32
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)


def test_shared_utils_freeze_unfreeze_and_vietnamese_helpers() -> None:
    assert is_strict_int(3) and not is_strict_int(True) and not is_strict_int(3.0)
    assert is_strict_number(3.5) and is_strict_number(2) and not is_strict_number(False)
    assert parse_bool(True, "flag") is True
    with pytest.raises(ValueError, match="flag"):
        parse_bool(1, "flag")
    assert parse_metadata([["k", "v"]], "meta") == (("k", "v"),)
    assert normalize_nfc("tie\u0302\u0301ng") == "tiếng"
    assert strip_vi_accents("Đà Nẵng — điện thoại") == "Da Nang — dien thoai"

    src_map = {"outer": {"items": [1, 2]}, "tag": "ok"}
    frozen = freeze_value(src_map)
    assert isinstance(frozen, MappingProxyType)
    assert isinstance(frozen["outer"], MappingProxyType)
    assert frozen == src_map
    with pytest.raises(TypeError):
        frozen["tag"] = "mutated"
    src_map["tag"] = "caller_mut"
    src_map["outer"]["items"].append(99)
    assert frozen["tag"] == "ok"
    assert frozen["outer"]["items"] == [1, 2]

    deep_frozen = freeze_value({"xs": [1, 2], "ys": {3}}, freeze_lists=True)
    assert deep_frozen["xs"] == (1, 2)
    assert deep_frozen["ys"] == frozenset({3})

    plain = unfreeze_value(frozen)
    assert type(plain) is dict and type(plain["outer"]) is dict
    assert json_loads(json_dumps(frozen)) == {"outer": {"items": [1, 2]}, "tag": "ok"}


def test_requirements_lock_utf8_no_bom_and_lf() -> None:
    raw = (ROOT / "requirements.lock").read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf"), "requirements.lock must not have UTF-8 BOM"
    assert b"\r\n" not in raw, "requirements.lock must use LF line endings"
    pinned = [
        line.strip()
        for line in raw.decode("utf-8").splitlines()
        if line.strip() and not line.strip().startswith("#")
    ]
    assert len(pinned) == 22
    assert all("==" in p for p in pinned)
