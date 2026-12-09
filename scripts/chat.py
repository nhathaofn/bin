"""Interactive bilingual EN/VI Wake-Sleep REPL for ``bin`` (PLAN.md §5 M4, §6.3).

Strictly enforces the Neural-First & 0-backward Wake boundary:
- Every normal chat turn runs inside ``torch.no_grad()`` through the Soft Surface Lattice,
  ``MemoryStore.hybrid_retrieve()``, ``BinCoreModel``, ``VerifierHead``, Split Conformal
  ``conformal_predict_set()``, ``ConstructionScorer``, and ``SurfaceRealizer``.
- ``S_t`` recurrent Delta-Rule snapshots (``bfloat16``, 32 KB for ``bin-base``) persist across
  restarts in ``user_memory.db`` (``sessions`` table) via ``pack_state_snapshot`` /
  ``unpack_state_snapshot``.
"""

from __future__ import annotations

import argparse
import contextlib
import math
import pathlib
import random
import sqlite3
import sys
from collections.abc import Mapping, Sequence
from typing import Any

# Ensure repo root is importable for both `python scripts/chat.py` and `import scripts.chat`.
_REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
import torch.nn.functional as F  # noqa: E402
from rich.console import Console  # noqa: E402
from rich.markup import escape  # noqa: E402
from rich.panel import Panel  # noqa: E402
from rich.text import Text  # noqa: E402

from scripts._chat_commands import (  # noqa: E402
    detect_lang_text,
    handle_approve,
    handle_fix,
    handle_import,
    handle_reject,
    handle_sleep,
    handle_teach,
    handle_world,
    project_semantic_frame,
    render_candidates,
    render_help,
    render_stats,
    render_trace,
)
from scripts._common import (  # noqa: E402
    SUPPORTED_ABLATIONS,
    LoadedCheckpoint,
    apply_mup_logit_scale,
    check_checkpoint_config_compat,
    ensure_repo_root,
    extract_mup_settings,
    extract_verifier_temperature,
    load_unified_checkpoint,
    normalize_verifier_temperature,
    parse_pack_args,
    resolve_cli_config,
)
from src.config import EffectiveConfig, ModelConfig, PathsConfig  # noqa: E402
from src.core import (  # noqa: E402
    BinBrain,
    BinCoreModel,
    VerifierHead,
    build_variant_model,
    pack_state_snapshot,
    unpack_state_snapshot,
)
from src.core.layers import masked_mean_pool  # noqa: E402
from src.env.interface import Action, Observation  # noqa: E402
from src.env.mini_world import MiniWorld  # noqa: E402
from src.learning.formula_inducer import FormulaInducer  # noqa: E402
from src.learning.losses import (  # noqa: E402
    apply_temperature_scaling,
    conformal_predict_set,
    decide_epistemic_action,
)
from src.learning.replay import PrioritizedReplayManager  # noqa: E402
from src.memory.store import MemoryStore  # noqa: E402
from src.representation.frames import SemanticFrame  # noqa: E402
from src.representation.graph import BinGraph, Domain, Intent, Lang, ModifierFlag  # noqa: E402
from src.utils import normalize_nfc  # noqa: E402

__all__ = ["ChatSession", "build_arg_parser", "main"]

_CKPT_DIR_ORDER: tuple[str, ...] = ("best.pt", "stable.pt", "last.pt", "weights.safetensors", "weights.pt")


def _configure_stdio_utf8() -> None:
    for stream in (sys.stdout, sys.stderr, sys.stdin):
        reconf = getattr(stream, "reconfigure", None)
        if callable(reconf):
            with contextlib.suppress(OSError, ValueError, AttributeError):
                reconf(encoding="utf-8", errors="replace")


def _seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _validate_state_dict_for_model(model: torch.nn.Module, state_dict: Mapping[str, Any]) -> dict[str, torch.Tensor]:
    """Strictly validate keys, shapes, dtypes, and finiteness *before* mutating ``model``."""
    if not isinstance(state_dict, Mapping) or not state_dict:
        raise ValueError("State dict must be a non-empty mapping")
    ref_sd = model.state_dict()
    missing, unexpected = sorted(set(ref_sd) - set(state_dict)), sorted(set(state_dict) - set(ref_sd))
    if missing or unexpected:
        parts = []
        if missing:
            parts.append(f"missing={len(missing)} ({', '.join(missing[:3])}{'...' if len(missing) > 3 else ''})")
        if unexpected:
            parts.append(f"unexpected={len(unexpected)} ({', '.join(unexpected[:3])}{'...' if len(unexpected) > 3 else ''})")
        raise RuntimeError(f"Incompatible state_dict keys: {'; '.join(parts)}")
    validated: dict[str, torch.Tensor] = {}
    for k, ref in ref_sd.items():
        val = state_dict[k]
        if not isinstance(val, torch.Tensor):
            raise TypeError(f"Non-tensor entry for weight key {k!r}: {type(val).__name__}")
        if tuple(val.shape) != tuple(ref.shape):
            raise RuntimeError(f"Shape mismatch for {k!r}: checkpoint {tuple(val.shape)} vs model {tuple(ref.shape)}")
        if val.is_complex():
            raise ValueError(f"Unsupported complex tensor for {k!r}")
        raw_cpu = val.detach().to(device="cpu")
        if ref.is_floating_point():
            if not raw_cpu.is_floating_point():
                raise ValueError(f"Dtype mismatch for {k!r}: expected floating-point, got {raw_cpu.dtype}")
            if not bool(torch.isfinite(raw_cpu).all().item()):
                raise ValueError(f"Non-finite values in weight {k!r}")
            cast_t = raw_cpu.to(dtype=ref.dtype)
            if cast_t.dtype != raw_cpu.dtype and not bool(torch.isfinite(cast_t).all().item()):
                raise ValueError(f"Non-finite values after casting {k!r} to {ref.dtype}")
            validated[k] = cast_t
        else:
            if raw_cpu.is_floating_point() or raw_cpu.dtype != ref.dtype:
                raise ValueError(f"Dtype mismatch for {k!r}: expected {ref.dtype}, got {raw_cpu.dtype}")
            validated[k] = raw_cpu
    return validated


def _parse_finite_q_hat(raw: Any) -> float | None:
    if raw is None or isinstance(raw, bool):
        return None
    val = float(raw)
    return val if math.isfinite(val) else None


def _bundle_embed_spec(manifest: Mapping[str, Any], model_config: ModelConfig) -> tuple[int | None, str | None]:
    dim: int | None = None
    dtype: str | None = None
    cfg_r = manifest.get("config_resolved")
    if isinstance(cfg_r, Mapping):
        pr = cfg_r.get("preset")
        if isinstance(pr, Mapping) and pr.get("concept_vec_dim") is not None and not isinstance(pr.get("concept_vec_dim"), bool):
            with contextlib.suppress(TypeError, ValueError):
                dim = int(pr["concept_vec_dim"])
        mem = cfg_r.get("memory")
        ret = mem.get("retrieval") if isinstance(mem, Mapping) else None
        if isinstance(ret, Mapping) and isinstance(ret.get("embed_storage_dtype"), str):
            dtype = ret["embed_storage_dtype"]
    p_name = str(manifest.get("preset") or "")
    if dim is None and p_name in model_config.presets:
        dim = int(model_config.presets[p_name].concept_vec_dim)
    return dim, dtype


class ChatSession:
    """Stateful bilingual Wake-Sleep chat session backed by ``MemoryStore`` and ``BinBrain``."""

    def __init__(
        self,
        *,
        db_dir: str | pathlib.Path | None = None,
        checkpoint: str | pathlib.Path | None = None,
        preset: str | None = None,
        variant: str | None = None,
        profile: str | None = None,
        device: str = "auto",
        ablations: Sequence[str] | str | None = None,
        trace: bool = False,
        packs: Sequence[str | pathlib.Path] = (),
        session_id: str = "default",
        seed: int | None = None,
        auto_seed: bool = True,
        seed_dir: str | pathlib.Path | None = None,
        console: Console | None = None,
        repo_root: str | pathlib.Path | None = None,
    ) -> None:
        self.repo_root = ensure_repo_root(repo_root)
        self.console = console if console is not None else Console(highlight=False)
        resolved = resolve_cli_config(
            preset=preset, variant=variant, profile=profile, device=device,
            seed=seed, ablations=ablations, use_local_override=True, repo_root=self.repo_root,
        )
        self.paths_config: PathsConfig = resolved.paths
        self.model_config: ModelConfig = resolved.model_config
        self.cfg: EffectiveConfig = resolved.effective
        self.device = torch.device(self.cfg.device)
        self.seed = int(self.cfg.runtime.seed)
        _seed_everything(self.seed)

        self.session_id = str(session_id).strip() or "default"
        self.live_trace, self.auto_seed = bool(trace), bool(auto_seed)
        raw_seed = seed_dir if seed_dir is not None else self.paths_config.storage["seed_dir"]
        self.seed_dir = pathlib.Path(raw_seed).expanduser().resolve()
        if db_dir is not None:
            self.db_dir = pathlib.Path(db_dir).expanduser().resolve()
            self.base_db_path, self.user_db_path = self.db_dir / "base_knowledge.db", self.db_dir / "user_memory.db"
        else:
            self.base_db_path = pathlib.Path(self.paths_config.storage["base_knowledge_db"]).expanduser().resolve()
            self.user_db_path = pathlib.Path(self.paths_config.storage["user_memory_db"]).expanduser().resolve()
            self.db_dir = self.base_db_path.parent

        cleaned_packs = [str(p).strip().strip("\"'") if isinstance(p, str) else p for p in packs]
        self.pack_paths = [p.expanduser() for p in parse_pack_args(cleaned_packs)]
        self.store: MemoryStore = self._open_store()
        self._closed = False
        self._should_exit = False
        self._session_row_exists = False
        self._saved_on_exit = False
        self.conformal_q_hat: float | None = None
        self.intent_q_hat: float | None = None
        self.verifier_temperature: tuple[float, float, float] | None = None
        self.calibration_stale: bool = False
        self.raw_model_state: dict[str, torch.Tensor] | None = None
        self.ema_state_dict: dict[str, Any] | None = None
        self.weights_source: str = "raw/init"
        self.checkpoint_source: str | None = None
        self.world: MiniWorld | None = None

        try:
            model: BinCoreModel = build_variant_model(self.cfg).to(self.device).eval()
            if checkpoint is not None:
                self._apply_checkpoint(model, pathlib.Path(checkpoint).expanduser())
            self.brain = self._build_brain(model)
            self.replay = PrioritizedReplayManager(self.store, self.cfg)
            self.inducer = FormulaInducer(self.store, self.cfg)
            self.tick = self.turn_count = self.sleep_cycles_run = 0
            self.active_lang: Lang = Lang.EN
            self.last_user_text: str | None = None
            self.last_assistant_text: str | None = None
            self.last_episode_id: int | None = None
            self.last_trace: dict[str, Any] | None = None
            self.last_pred_graph: BinGraph | None = None
            self.last_teacher_logits: dict[str, torch.Tensor] | None = None
            self.pending_conflict: dict[str, Any] | None = None
            self.restored_snapshot = False
            self._restore_session_state()
        except BaseException:
            self.close()
            raise

    def ema_status_label(self) -> str:
        """Human-readable EMA/weights provenance label for ``/stats``."""
        if self.ema_state_dict is not None:
            return "yes"
        if self.weights_source == "ema (bundle)":
            return "ema (bundle)"
        if self.weights_source == "ema":
            return "ema (weights-only)"
        if self.weights_source in {"model", "bundle_weights"}:
            return "model"
        return "raw/init"

    def _open_store(self, *, skip_bad_packs: bool = False) -> MemoryStore:
        store = MemoryStore(
            base_db_path=self.base_db_path, user_db_path=self.user_db_path,
            model_config=self.model_config, paths_config=self.paths_config, preset_name=self.cfg.preset_name,
        )
        try:
            if self.auto_seed and store.table_counts()["concepts"] == 0 and self.seed_dir.is_dir():
                store.load_seed_dir(self.seed_dir)
            kept: list[pathlib.Path] = []
            for p_path in self.pack_paths:
                if not skip_bad_packs:
                    store.attach_pack(p_path)
                    kept.append(p_path)
                    continue
                try:
                    store.attach_pack(p_path)
                    kept.append(p_path)
                except (ValueError, FileNotFoundError, sqlite3.Error, OSError) as exc:
                    self.console.print(Text(f"Warning: skipped incompatible pack `{p_path.name}`: {exc}", style="yellow"))
            if skip_bad_packs:
                self.pack_paths = kept
        except BaseException:
            store.close()
            raise
        return store

    def _build_brain(self, model: BinCoreModel) -> BinBrain:
        return BinBrain(
            model, store=self.store, device=self.device, session_id=self.session_id,
            conformal_q_hat=self.conformal_q_hat, verifier_temperature=self.verifier_temperature,
            use_autocast=(self.device.type == "cuda" and self.cfg.use_autocast),
        )

    def _load_bundle_state_dict(self, model: BinCoreModel, raw_sd: Mapping[str, Any], label_name: str, manifest: Mapping[str, Any] | None) -> None:
        use_mup: bool | None = None
        d_base: int | None = None
        ver_temp: tuple[float, float, float] | None = None
        qf: float | None = None
        iqf: float | None = None
        train_errs: list[str] = []
        if isinstance(manifest, Mapping):
            cfg_r = dict(manifest["config_resolved"]) if isinstance(manifest.get("config_resolved"), Mapping) else None
            model_errs, train_errs = check_checkpoint_config_compat(cfg_r, self.cfg, context="Bundle")
            if model_errs:
                raise ValueError(model_errs[0])
            probe_ckpt = LoadedCheckpoint(label_name, {}, config_resolved=cfg_r, metadata={"manifest": dict(manifest)})
            use_mup, d_base = extract_mup_settings(probe_ckpt)
            ver_temp = extract_verifier_temperature(probe_ckpt)
            with contextlib.suppress(TypeError, ValueError):
                qf = _parse_finite_q_hat(manifest.get("conformal_q_hat"))
            with contextlib.suppress(TypeError, ValueError):
                iqf = _parse_finite_q_hat(manifest.get("intent_q_hat"))
        validated = _validate_state_dict_for_model(model, raw_sd)
        model.load_state_dict(validated, strict=True)
        apply_mup_logit_scale(model, use_mup=(bool(use_mup) if use_mup is not None else False), d_base=(128 if d_base is None else d_base), d_model=self.cfg.preset.d_model)
        model.to(self.device)
        for msg in train_errs:
            self.console.print(Text(f"Warning: {msg}", style="yellow"))
        w_src = str((manifest or {}).get("weights_source") or "model")
        self.checkpoint_source = f"{label_name} ({w_src})"
        self.raw_model_state = {k: v.detach().cpu().clone() for k, v in validated.items()}
        self.ema_state_dict = None
        self.weights_source = "ema (bundle)" if w_src == "ema" else "model"
        self.verifier_temperature = ver_temp
        self.conformal_q_hat = qf
        self.intent_q_hat = iqf
        self.calibration_stale = False

    def _apply_checkpoint(self, model: BinCoreModel, ckpt_path: pathlib.Path) -> None:
        if ckpt_path.is_file() and ckpt_path.suffix.lower() == ".binpkg":
            from scripts.export_bundle import read_verified_binpkg_weights
            raw_sd, manifest = read_verified_binpkg_weights(ckpt_path, map_location="cpu", repo_root=self.repo_root)
            self._load_bundle_state_dict(model, raw_sd, ckpt_path.name, manifest)
            return
        prefer_ema = bool(self.cfg.training.ema.enabled and self.cfg.training.ema.eval_use_ema)
        loaded = load_unified_checkpoint(ckpt_path, prefer_ema=prefer_ema, map_location="cpu", dir_order=_CKPT_DIR_ORDER)
        model_errs, train_errs = check_checkpoint_config_compat(loaded.config_resolved, self.cfg, context="Checkpoint")
        if model_errs:
            raise ValueError(model_errs[0])
        validated = _validate_state_dict_for_model(model, loaded.selected_state_dict)
        validated_raw = validated if loaded.model_state_dict is loaded.selected_state_dict else _validate_state_dict_for_model(model, loaded.model_state_dict)
        use_mup, d_base = extract_mup_settings(loaded)
        ver_temp = extract_verifier_temperature(loaded)
        qf: float | None = None
        iqf: float | None = None
        with contextlib.suppress(TypeError, ValueError):
            qf = _parse_finite_q_hat(loaded.conformal_q_hat)
        with contextlib.suppress(TypeError, ValueError):
            iqf = _parse_finite_q_hat(loaded.intent_q_hat)
        model.load_state_dict(validated, strict=True)
        apply_mup_logit_scale(model, use_mup=(bool(use_mup) if use_mup is not None else False), d_base=(128 if d_base is None else d_base), d_model=self.cfg.preset.d_model)
        model.to(self.device)
        for msg in train_errs:
            self.console.print(Text(f"Warning: {msg}", style="yellow"))
        is_bundle = pathlib.Path(loaded.path).suffix.lower() == ".binpkg"
        self.checkpoint_source = f"{pathlib.Path(loaded.path).name} ({loaded.weights_source})"
        self.raw_model_state = {k: v.detach().cpu().clone() for k, v in validated_raw.items()}
        self.ema_state_dict = dict(loaded.ema_meta) if loaded.ema_meta is not None else None
        self.weights_source = "ema (bundle)" if (is_bundle and loaded.weights_source == "ema") else str(loaded.weights_source)
        self.verifier_temperature = ver_temp
        self.conformal_q_hat = qf
        self.intent_q_hat = iqf
        self.calibration_stale = False

    def _apply_bundle_weights(self, model: BinCoreModel, weights_path: pathlib.Path, manifest: Mapping[str, Any] | None) -> None:
        """Strictly load pure-tensor ``.binpkg`` weights with ``weights_only=True`` and zero partial mutation."""
        from scripts.export_bundle import load_bundle_weights
        raw_sd = load_bundle_weights(weights_path, map_location="cpu")
        self._load_bundle_state_dict(model, raw_sd, weights_path.name, manifest)

    def __enter__(self) -> ChatSession:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def close(self) -> None:
        """Discard any orphaned pending conflict, persist ``S_t`` snapshot, and close idempotently."""
        if self._closed:
            return
        try:
            pc = getattr(self, "pending_conflict", None)
            if pc is not None:
                if hasattr(self, "store") and not self.store._closed:
                    with contextlib.suppress(Exception):
                        fid = pc.get("fact_id") if isinstance(pc, Mapping) else getattr(pc, "fact_id", None)
                        if fid is not None and not isinstance(fid, bool):
                            with self.store.transaction():
                                cur = self.store.conn.execute(
                                    "DELETE FROM main.semantic_facts WHERE fact_id = ? AND status = 'CANDIDATE'",
                                    (int(fid),),
                                )
                            if cur.rowcount > 0:
                                self.store.invalidate_graph_cache()
                self.pending_conflict = None
            if not self._saved_on_exit and hasattr(self, "brain") and hasattr(self, "store") and not self.store._closed:
                with contextlib.suppress(Exception):
                    self.save_session_state()
        finally:
            if self.world is not None:
                with contextlib.suppress(Exception):
                    self.world.close_env()
                self.world = None
            if hasattr(self, "store"):
                self.store.close()
            self._closed = True

    def ensure_world(self) -> MiniWorld:
        if self.world is None:
            self.world = MiniWorld(seed=self.seed, model_config=self.model_config)
        return self.world

    # -- S_t session snapshot persistence (bfloat16 in user_memory.db) ------

    def snapshot_byte_size(self) -> int:
        """Expected ``S_t`` snapshot byte size (32,768 B bf16 for ``bin-base``)."""
        if not self.brain.model.use_delta_state:
            return 0
        return int(self.cfg.preset.n_heads) * int(self.cfg.preset.d_head) ** 2 * (4 if self.cfg.state_snapshot_dtype == "float32" else 2)

    def save_session_state(self) -> bytes | None:
        """Pack and persist ``S_t`` (``bfloat16``) and metadata into ``user_memory.db``."""
        sd = str(self.cfg.state_snapshot_dtype)
        existing = self.store.get_session(self.session_id)
        meta = dict(existing["metadata"]) if (existing and isinstance(existing.get("metadata"), Mapping)) else {}
        meta.update({
            "preset": self.cfg.preset_name, "variant": self.cfg.variant_name,
            "checkpoint_source": self.checkpoint_source,
            "n_heads": int(self.cfg.preset.n_heads), "d_head": int(self.cfg.preset.d_head),
            "state_snapshot_dtype": sd, "turn_count": int(self.turn_count),
            "conformal_q_hat": self.conformal_q_hat,
            "intent_q_hat": self.intent_q_hat,
            "verifier_temperature": (list(self.verifier_temperature) if self.verifier_temperature is not None else None),
            "_replay_ema_surprise": self.replay.ema_surprise,
        })
        blob: bytes | None = None
        if self.brain.model.use_delta_state:
            ds = self.brain.working_memory.delta_state
            raw = torch.zeros((int(self.cfg.preset.n_heads), int(self.cfg.preset.d_head), int(self.cfg.preset.d_head)), dtype=torch.float32) if ds is None else (ds.squeeze(0) if ds.ndim == 4 else ds)
            blob = pack_state_snapshot(raw, dtype=sd)
        self.store.upsert_session(
            self.session_id, current_tick=int(self.tick),
            active_lang=self.active_lang.name if self.active_lang in (Lang.EN, Lang.VI) else "EN",
            state_blob=blob, state_dtype=sd, metadata=meta,
        )
        self._session_row_exists = True
        return blob

    def _restore_session_state(self) -> None:
        row = self.store.get_session(self.session_id)
        if row is None:
            self._session_row_exists = False
            return
        self._session_row_exists = True
        self.tick = int(row.get("current_tick", 0) or 0)
        if (ln := str(row.get("active_lang", "EN")).upper()) in ("EN", "VI"):
            self.active_lang = Lang[ln]
        meta = row.get("metadata") if isinstance(row.get("metadata"), Mapping) else {}
        self.turn_count = int(meta.get("turn_count", 0) or 0)
        rq, riq, rvt = meta.get("conformal_q_hat"), meta.get("intent_q_hat"), meta.get("verifier_temperature")
        same_ckpt = (
            meta.get("preset") == self.cfg.preset_name
            and meta.get("variant") == self.cfg.variant_name
            and meta.get("checkpoint_source") == self.checkpoint_source
        )
        if self.conformal_q_hat is None and self.intent_q_hat is None and self.verifier_temperature is None and any(v is not None for v in (rq, riq, rvt)):
            if not same_ckpt:
                self.console.print(Text(
                    f"Warning: ignoring stale calibration for `{self.session_id}` "
                    f"(saved {meta.get('preset')}/{meta.get('variant')}@{meta.get('checkpoint_source')!r} "
                    f"vs current {self.cfg.preset_name}/{self.cfg.variant_name}@{self.checkpoint_source!r}).",
                    style="yellow",
                ))
            else:
                try:
                    qf = _parse_finite_q_hat(rq)
                    iqf = _parse_finite_q_hat(riq)
                    if (rq is not None and qf is None) or (riq is not None and iqf is None):
                        raise ValueError("non-finite conformal threshold")
                    vt = normalize_verifier_temperature(rvt)
                except (TypeError, ValueError):
                    self.console.print(Text(f"Warning: ignoring invalid saved calibration metadata for `{self.session_id}`.", style="yellow"))
                else:
                    self.conformal_q_hat = self.brain.conformal_q_hat = qf
                    self.intent_q_hat = iqf
                    self.verifier_temperature = self.brain.verifier_temperature = vt
        self.replay.load_ema_surprise(session_id=self.session_id)

        blob = row.get("state_blob")
        if blob is None or not self.brain.model.use_delta_state:
            return
        sp, sv = meta.get("preset"), meta.get("variant")
        if (sp and str(sp) != self.cfg.preset_name) or (sv and str(sv) != self.cfg.variant_name):
            self.brain.working_memory.reset()
            self.console.print(Text(f"Warning: saved S_t for `{self.session_id}` is {sp}/{sv}, current is {self.cfg.preset_name}/{self.cfg.variant_name}. Resetting S_t.", style="yellow"))
            return
        try:
            restored = unpack_state_snapshot(
                blob, int(self.cfg.preset.n_heads), int(self.cfg.preset.d_head),
                dtype=str(row.get("state_dtype") or self.cfg.state_snapshot_dtype),
                state_dtype=self.cfg.state_dtype, device=self.device, batch_size=1,
            )
            self.brain.working_memory.set_delta_state(restored)
            self.restored_snapshot = True
        except (ValueError, TypeError) as exc:
            self.brain.working_memory.reset()
            self.console.print(Text(f"Warning: invalid S_t snapshot for `{self.session_id}` ({exc}). Resetting S_t.", style="yellow"))

    # -- Bundle import helper (.binpkg) -------------------------------------

    def import_binpkg(self, bundle_path: pathlib.Path) -> None:
        """Import a portable ``.binpkg`` while preserving ``user_memory.db`` and ``S_t``."""
        try:
            from scripts.export_bundle import import_bundle, inspect_bundle
        except ImportError as exc:
            self.console.print(Text(f"Cannot import .binpkg (scripts.export_bundle unavailable): {exc}", style="red"))
            return

        try:
            pre_manifest = inspect_bundle(bundle_path, verify=False, repo_root=self.repo_root).manifest
        except (ValueError, FileNotFoundError, OSError) as exc:
            self.console.print(Text(f"Failed to import .binpkg `{bundle_path.name}`: {exc}", style="red"))
            return
        b_dim, b_dtype = _bundle_embed_spec(pre_manifest, self.model_config)
        s_dim, s_dtype = int(self.store.concept_vec_dim), str(self.cfg.memory.retrieval.embed_storage_dtype)
        if b_dim is not None and b_dim != s_dim:
            self.console.print(Text(f"Cannot import .binpkg `{bundle_path.name}`: concept_vec_dim mismatch (bundle={b_dim} [{pre_manifest.get('preset', '?')}], session={s_dim} [{self.cfg.preset_name}]). Database unchanged.", style="red"))
            return
        if b_dtype is not None and b_dtype != s_dtype:
            self.console.print(Text(f"Cannot import .binpkg `{bundle_path.name}`: embed_storage_dtype mismatch (bundle={b_dtype!r}, session={s_dtype!r}). Database unchanged.", style="red"))
            return

        saved_packs = list(self.store.attached_packs.values())
        self.save_session_state()
        self.store.close()
        err: BaseException | None = None
        result: Any = None
        try:
            result = import_bundle(bundle_path, self.db_dir, keep_user_memory=True, repo_root=self.repo_root)
        except BaseException as exc:
            err = exc
        finally:
            self.pack_paths = [p for p in saved_packs if p.is_file()]
            seen = {str(p.resolve()).lower() for p in self.pack_paths}
            if err is None:
                imported_packs = list(getattr(result, "pack_paths", ()) or ())
                if not imported_packs and (packs_dir := self.db_dir / "packs").is_dir():
                    imported_packs = sorted(packs_dir.glob("*.db"))
                for raw_p in imported_packs:
                    pp = pathlib.Path(raw_p)
                    if pp.is_file() and str(pp.resolve()).lower() not in seen:
                        self.pack_paths.append(pp)
                        seen.add(str(pp.resolve()).lower())
            try:
                self.store = self._open_store(skip_bad_packs=True)
                self._session_row_exists = False
                self.brain = self._build_brain(self.brain.model)
                self.replay = PrioritizedReplayManager(self.store, self.cfg)
                self.inducer = FormulaInducer(self.store, self.cfg)
                self._restore_session_state()
            except Exception as reopen_exc:
                if err is None:
                    err = reopen_exc
                else:
                    self.console.print(Text(f"Warning: failed to reopen MemoryStore after import error: {reopen_exc}", style="red"))

        if err is not None:
            if not isinstance(err, Exception):
                raise err
            self.console.print(Text(f"Failed to import .binpkg `{bundle_path.name}`: {err}", style="red"))
            return
        w_note = "kept current weights"
        manifest = getattr(result, "manifest", None)
        if not isinstance(manifest, Mapping):
            manifest = pre_manifest
        wp = getattr(result, "weights_path", None)
        if wp is None and isinstance(result, Mapping):
            wp = result.get("weights_path")
        cands = [pathlib.Path(str(wp))] if wp else []
        cands.extend([self.db_dir / "weights.safetensors", self.db_dir / "weights.pt"])
        for cand in cands:
            if cand.is_file():
                try:
                    self._apply_bundle_weights(self.brain.model, cand, manifest)
                    self.brain.conformal_q_hat = self.conformal_q_hat
                    self.brain.verifier_temperature = self.verifier_temperature
                    self.save_session_state()
                    w_note = f"reloaded `{cand.name}`"
                except Exception as exc:
                    w_note = f"skipped incompatible weights `{cand.name}` ({exc})"
                break
        um_action = getattr(result, "user_memory_action", "kept_existing")
        vf = getattr(result, "verified_files", 0)
        n_files = vf if isinstance(vf, int) else len(vf or ())
        self.console.print(Text(f"Imported `.binpkg` `{bundle_path.name}` (verified={n_files}, user_memory={um_action}, {w_note}).", style="green"))

    # -- Strict 0-backward Neural-First Wake turn ---------------------------

    def handle_turn(self, text: str) -> Action:
        """Process one user utterance strictly inside ``torch.no_grad()`` (0 backward)."""
        text_nfc = normalize_nfc(text).strip()
        lang = detect_lang_text(text_nfc, default=Lang.EN)
        self._saved_on_exit = False
        self.active_lang = lang
        self.tick += 1
        self.turn_count += 1

        with torch.no_grad():
            self.brain.conformal_q_hat = self.conformal_q_hat
            self.brain.verifier_temperature = self.verifier_temperature
            self.brain.observe(Observation(domain=Domain.NL, text=text_nfc, lang=lang, tick=self.tick, episode_id=self.session_id))
            trace = dict(self.brain.think())
            out, analysis, pred_graph = self.brain._last_output, self.brain._last_analysis, self.brain._last_pred_graph
            assert out is not None and pred_graph is not None

            pk, pc, pg = trace.get("p_known"), trace.get("p_consistent"), trace.get("p_grounded")
            if pk is not None and not isinstance(pk, bool) and math.isfinite(float(pk)) and self.conformal_q_hat is not None:
                cset = conformal_predict_set([1.0 - float(pk), float(pk)], self.conformal_q_hat)
                trace["conformal_raw_mask"] = [bool(cset.mask[0].item()), bool(cset.mask[1].item())]
            if pk is not None and pc is not None and pg is not None:
                scaled_p = torch.tensor([float(pk), float(pc), float(pg)], dtype=torch.float32)
                vd = VerifierHead.decide_action(scaled_p, self.cfg.reasoning.verifier_thresholds, conformal_q_hat=self.conformal_q_hat)
                trace["conformal_set_size"], trace["verifier_decision"] = int(vd.conformal_set_size), vd.action
            elif out.p_ver is not None:
                src_v = out.logits_ver[0] if out.logits_ver is not None else out.p_ver[0]
                scaled_p = apply_temperature_scaling(src_v, self.verifier_temperature, from_logits=(out.logits_ver is not None)) if self.verifier_temperature is not None else out.p_ver[0]
                vd = VerifierHead.decide_action(scaled_p, self.cfg.reasoning.verifier_thresholds, conformal_q_hat=self.conformal_q_hat)
                trace["conformal_set_size"], trace["verifier_decision"] = int(vd.conformal_set_size), vd.action
            trace["conformal_q_hat"] = self.conformal_q_hat
            trace["verifier_temperature"] = list(self.verifier_temperature) if self.verifier_temperature is not None else None

            nt = len(analysis.tokens) if analysis is not None else 0
            ep_act = decide_epistemic_action(
                F.softmax(out.intent_logits[0].detach().float(), dim=-1),
                oov_ratio=(len(trace.get("oov_tokens") or ()) / float(nt)) if nt else 0.0,
                retrieval_hops_used=int(trace.get("retrieval_hops", 0)),
                max_hops=int(self.cfg.memory.retrieval.active_max_hops),
            )
            v_dec = trace.get("verifier_decision")
            if v_dec == "abstain":
                ep_act = "abstain"
            elif v_dec == "clarify" and ep_act == "answer":
                ep_act = "clarify"
            trace["epistemic_action"] = ep_act
            sel_cid = trace.get("selected_construction_id")
            tgt_lang = pred_graph.target_lang if pred_graph.target_lang in (Lang.EN, Lang.VI) else lang
            if sel_cid is not None and (rows := self.store.get_constructions(lang=tgt_lang.name, intent=pred_graph.intent.name, status=("SEED", "VERIFIED"))):
                turn_vec = masked_mean_pool(out.y_final.detach(), out.node_mask)
                scorer = self.brain.model.construction_scorer
                try:
                    pframe = SemanticFrame.from_bin_graph(pred_graph)
                    f_roles = {arg.role.name for arg in pframe.arguments}
                    f_pred = pframe.predicate
                    f_neg = bool(int(pframe.predicate_modifiers) & int(ModifierFlag.NEG))
                except (ValueError, KeyError):
                    f_roles, f_pred, f_neg = scorer.graph_structural_hints(pred_graph)
                scores, _ = scorer.score_rows(
                    turn_vec, rows, intent_id=pred_graph.intent, target_lang=tgt_lang, target_intent=pred_graph.intent,
                    frame_roles=f_roles, frame_predicate=f_pred, frame_has_neg=f_neg,
                )
                sel_idx = next((i for i, r in enumerate(rows) if str(r.get("construction_id")) == str(sel_cid)), None)
                if sel_idx is not None and sel_idx < int(scores.numel()):
                    trace["selected_construction_score"] = float(scores[sel_idx].item())

            trace["semantic_frame"], trace["semantic_frame_note"] = project_semantic_frame(
                pred_graph, max_entity_slots=int(self.cfg.structure.max_entity_slots), max_frame_depth=int(self.cfg.structure.max_frame_depth),
            )
            self.brain._last_trace = trace

            action = self.brain.act()
            abstain_txt = "Tôi chưa biết." if lang == Lang.VI else "I don't know."
            if int(trace.get("conformal_set_size", 0)) == 0 and self.brain.model.use_verifier_head:
                trace["epistemic_action"] = "abstain"
                action = Action(text_out=abstain_txt, lang=lang, domain=Domain.NL, graph=BinGraph(Domain.NL, Intent.ABSTAIN, (), (), target_lang=lang, source_lang=lang), abstain=True, trace=trace)
            elif not action.text_out.strip():
                trace["epistemic_action"] = "abstain"
                trace["realization_fallback"] = "unrealizable_decoded_graph->abstain"
                action = Action(text_out=abstain_txt, lang=lang, domain=Domain.NL, graph=action.graph, abstain=True, trace=trace)

            if not self._session_row_exists:
                self.store.upsert_session(self.session_id, current_tick=int(self.tick), active_lang=lang.name)
                self._session_row_exists = True
            self.store.append_working_turn(self.session_id, "user", lang.name, text_nfc, turn_graph=pred_graph.to_dict(), tick=self.tick)
            ol = action.lang.name if action.lang in (Lang.EN, Lang.VI) else lang.name
            self.store.append_working_turn(self.session_id, "assistant", ol, action.text_out, turn_graph=action.graph.to_dict() if action.graph else {}, tick=self.tick)
            ep_id = self.store.add_episode(lang.name, text_nfc, output_text=action.text_out, session_id=self.session_id, tick=self.tick, trace=trace)
            il_cpu = out.intent_logits[0].detach().cpu().float().clone()
            t_logits: dict[str, torch.Tensor] = {"intent": il_cpu} if bool(torch.isfinite(il_cpu).all().item()) else {}
            if out.verifier_logits is not None:
                vl_cpu = out.verifier_logits[0].detach().cpu().float().clone()
                if bool(torch.isfinite(vl_cpu).all().item()):
                    t_logits["verifier"] = vl_cpu
            def _fin_or(val: Any, default: float) -> float:
                if val is None or isinstance(val, bool):
                    return default
                fv = float(val)
                return fv if math.isfinite(fv) else default

            self.replay.record_wake_item(
                {"input_text": text_nfc, "output_text": action.text_out, "lang": lang.name, "pred_graph": pred_graph.to_dict()},
                bucket="new", episode_id=ep_id, created_tick=self.tick,
                p_known=(0.5 if pk is None else _fin_or(pk, 0.0)),
                p_consistent=_fin_or(trace.get("p_consistent"), 0.5),
                delta_error_ratio=_fin_or(trace.get("surprise_delta"), 0.0),
                teacher_logits=(t_logits or None),
            )

        self.last_user_text, self.last_assistant_text, self.last_episode_id = text_nfc, action.text_out, ep_id
        self.last_trace, self.last_pred_graph, self.last_teacher_logits = trace, pred_graph, t_logits
        self.save_session_state()
        return action

    def handle_line(self, raw_line: str) -> bool:
        """Process one input line. Returns ``False`` on ``/quit`` or ``/exit``."""
        line = normalize_nfc(raw_line).strip()
        if not line:
            return True
        if line.startswith("/"):
            cmd_tok, _, rest = line.partition(" ")
            cmd, arg = cmd_tok.lower(), rest.strip()
            if cmd in {"/quit", "/exit"}:
                self.save_session_state()
                self._saved_on_exit = True
                self.console.print("[dim]Saved S_t snapshot. Goodbye! / Tạm biệt![/dim]")
                self._should_exit = True
                return False
            self._saved_on_exit = False
            dispatch = {"/teach": handle_teach, "/fix": handle_fix, "/sleep": handle_sleep, "/candidates": render_candidates, "/approve": handle_approve, "/reject": handle_reject, "/world": handle_world, "/import": handle_import}
            if cmd == "/help":
                render_help(self.console)
            elif cmd == "/stats":
                render_stats(self)
            elif cmd == "/trace":
                sub = arg.lower()
                if sub in {"on", "off"}:
                    self.live_trace = sub == "on"
                    self.console.print(f"[cyan]Live /trace {'enabled (ON)' if self.live_trace else 'disabled (OFF)'}.[/cyan]")
                elif sub in {"", "last"}:
                    render_trace(self.console, self.last_trace, live_trace=self.live_trace)
                else:
                    self.console.print("[yellow]Usage: /trace [on|off|last][/yellow]")
            elif (fn := dispatch.get(cmd)) is not None:
                fn(self, arg)
            else:
                self.console.print(f"[yellow]Unknown command `{escape(cmd_tok)}`. Type `/help`.[/yellow]")
            return True

        action = self.handle_turn(line)
        tag = " [abstain]" if action.abstain else (" [clarify]" if action.clarify else "")
        self.console.print(Text.assemble(("bin", "bold magenta"), tag, ": ", action.text_out))
        if self.live_trace:
            render_trace(self.console, self.last_trace, live_trace=self.live_trace)
        return True

    def print_banner(self) -> None:
        body = Text(
            f"preset={self.cfg.preset_name} | variant={self.cfg.variant_name} | device={self.device} | weights={self.checkpoint_source or 'blank-slate init'}\n"
            f"session={self.session_id} | S_t={self.snapshot_byte_size() / 1024.0:.1f} KB ({'restored' if self.restored_snapshot else 'fresh'}) | trace={'ON' if self.live_trace else 'OFF'}\n"
            "Type EN or VI text to chat, or `/help` for commands (`/quit` to exit)."
        )
        self.console.print(Panel(body, title="bin Bilingual Wake-Sleep REPL", border_style="magenta"))


def build_arg_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="chat.py", description="Interactive bilingual EN/VI Wake-Sleep REPL for `bin`.")
    p.add_argument("--db-dir", type=str, default=None, help="Directory for base_knowledge.db & user_memory.db.")
    p.add_argument("--checkpoint", type=str, default=None, help="Checkpoint .pt/.safetensors/.binpkg or run dir.")
    p.add_argument("--preset", type=str, default=None, help="Model preset (e.g. bin-nano, bin-base).")
    p.add_argument("--variant", type=str, default=None, choices=("B0", "B1", "B2", "M1"), help="Model variant.")
    p.add_argument("--profile", type=str, default=None, help="Hardware profile override.")
    p.add_argument("--device", type=str, default="auto", help="Execution device (auto|cpu|cuda|cuda:<idx>).")
    p.add_argument("--ablation", action="append", default=None, help=f"Ablation flag (repeatable/comma-separated): {', '.join(SUPPORTED_ABLATIONS)}.")
    p.add_argument("--trace", action="store_true", help="Enable live /trace display after each Wake turn.")
    p.add_argument("--pack", action="append", default=[], help="Read-only .db Knowledge Pack (repeatable or comma-separated).")
    p.add_argument("--session-id", type=str, default="default", help="Session ID for S_t snapshot persistence.")
    p.add_argument("--seed", type=int, default=None, help="Random seed override.")
    p.add_argument("--seed-dir", type=str, default=None, help="Optional override seed JSON directory.")
    p.add_argument("--no-seed", action="store_true", help="Do not auto-load seed JSONs into an empty DB.")
    p.add_argument("--once", type=str, default=None, help="Run a single message or slash command and exit.")
    p.add_argument("--script", type=str, default=None, help="Execute commands/messages from a UTF-8 text file.")
    return p


def main(argv: list[str] | None = None) -> int:
    _configure_stdio_utf8()
    args = build_arg_parser().parse_args(argv)
    if args.script is not None and not pathlib.Path(args.script).expanduser().is_file():
        Console(stderr=True).print(Text(f"Script file not found: {args.script}", style="red"))
        return 2
    console = Console(highlight=False)
    try:
        session = ChatSession(
            db_dir=args.db_dir, checkpoint=args.checkpoint, preset=args.preset, variant=args.variant,
            profile=args.profile, device=args.device, ablations=args.ablation, trace=bool(args.trace),
            packs=args.pack, session_id=args.session_id, seed=args.seed,
            auto_seed=not bool(args.no_seed), seed_dir=args.seed_dir, console=console,
        )
    except Exception as exc:
        Console(stderr=True).print(Text(f"Failed to start chat session: {exc}", style="red"))
        return 1

    try:
        if args.once is not None:
            session.handle_line(args.once)
            return 0
        if args.script is not None:
            for line in pathlib.Path(args.script).expanduser().read_text(encoding="utf-8").splitlines():
                if not session.handle_line(line):
                    break
            return 0
        if not sys.stdin.isatty():
            for line in sys.stdin:
                if not session.handle_line(line):
                    break
            return 0
        session.print_banner()
        while True:
            try:
                raw = console.input("[bold green]you>[/bold green] ")
            except (EOFError, KeyboardInterrupt):
                console.print()
                session.save_session_state()
                session._saved_on_exit = True
                console.print("[dim]Saved S_t snapshot. Goodbye! / Tạm biệt![/dim]")
                break
            if not session.handle_line(raw):
                break
        return 0
    finally:
        session.close()


if __name__ == "__main__":
    raise SystemExit(main())
