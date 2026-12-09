"""Wake-Sleep training engine with AMP, EMA, Continual Backprop, WSD checkpoints & rollback (§3.3, §4.5)."""

from __future__ import annotations

import contextlib
import copy
import dataclasses
import inspect
import math
import os
import pathlib
import pickle
import random
import re
import uuid
import weakref
from collections.abc import Callable, Iterable, Iterator, Mapping, Sequence
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn as nn

from src.config import (
    AblationVariant,
    EffectiveConfig,
    LossWeights,
    ModelConfig,
    SleepSchedule,
    find_repo_root,
    get_default_model_config,
)
from src.core.layers import ensure_effective_config
from src.experiment import (
    RunPaths,
    append_jsonl,
    configure_torch_runtime,
    create_run_dir,
    get_git_revision,
    save_checkpoint_atomic,
)
from src.learning.losses import compute_staged_loss
from src.learning.plasticity import (
    ContinualBackprop,
    EMAModel,
    WSDScheduler,
    apply_shrink_perturb,
    build_optimizer,
)
from src.utils import require_finite_float, require_strict_int

if TYPE_CHECKING:
    from src.learning.formula_inducer import FormulaInducer
    from src.learning.replay import PrioritizedReplayManager

__all__ = [
    "CheckpointState", "ContinualBackprop", "EMAModel", "RegressionGateResult",
    "SleepCycleResult", "SleepStepMetrics", "SleepTrainer", "WSDScheduler",
    "apply_shrink_perturb", "build_optimizer", "make_g0_sanity_config",
]

_STEP_CKPT_RE = re.compile(r"^step_(\d+)\.pt$")


def _close_cbp_ref(cbp: ContinualBackprop) -> None:
    with contextlib.suppress(Exception):
        cbp.close()

def _clone_cpu(obj: Any) -> Any:
    if isinstance(obj, torch.Tensor):
        return obj.detach().cpu().clone()
    if isinstance(obj, dict):
        return {k: _clone_cpu(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return type(obj)(_clone_cpu(v) for v in obj)
    return copy.deepcopy(obj)


def _atomic_write_bytes(path: pathlib.Path, data: bytes) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(f"{path.name}.tmp.{os.getpid()}.{uuid.uuid4().hex[:10]}")
    try:
        with tmp.open("wb") as fh:
            fh.write(data)
            fh.flush()
            os.fsync(fh.fileno())
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


def _default_repo_root() -> pathlib.Path:
    try:
        return find_repo_root()
    except FileNotFoundError:
        return pathlib.Path.cwd()


def _positional_arity(fn: Callable[..., Any]) -> tuple[int, bool]:
    try:
        params = inspect.signature(fn).parameters.values()
    except (TypeError, ValueError):
        return 3, True
    count = 0
    for p in params:
        if p.kind is inspect.Parameter.VAR_POSITIONAL:
            return count, True
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD):
            count += 1
    return count, False


def _invoke_loss_fn(fn: Callable[..., Any], model: nn.Module, batch: Any, weights: LossWeights) -> Any:
    arity, has_var = _positional_arity(fn)
    return fn(model, batch, weights) if (has_var or arity >= 3) else (fn(model, batch) if arity == 2 else fn(batch))


def _invoke_batch_fn(fn: Callable[..., Any], step_idx: int, recs: list[Any] | None) -> Any:
    arity, has_var = _positional_arity(fn)
    return fn(step_idx, recs) if (has_var or arity >= 2) else (fn(step_idx) if arity == 1 else fn())


def _as_loss_tensor(obj: Any) -> torch.Tensor | None:
    if isinstance(obj, torch.Tensor):
        return obj
    for attr in ("loss", "total"):
        val = getattr(obj, attr, None)
        if isinstance(val, torch.Tensor):
            return val
    return None


def _unpack_loss_result(raw: Any, weights: LossWeights) -> tuple[torch.Tensor, dict[str, float], Any]:
    core, extras = raw if (isinstance(raw, tuple) and len(raw) == 2) else (raw, None)
    if isinstance(core, Mapping):
        unwrapped = {k: (t if (t := _as_loss_tensor(v)) is not None else v) for k, v in core.items()}
        total, comps = compute_staged_loss(unwrapped, weights)
        return total, comps, extras
    total = _as_loss_tensor(core)
    if total is None:
        raise TypeError(f"loss_fn must return a scalar Tensor, loss dataclass, component Mapping, or (loss, extras); got {type(raw).__name__}")
    if total.ndim != 0:
        raise ValueError(f"Scalar loss expected (0D), got shape {tuple(total.shape)}")
    comps = {"total": float(total.detach().float().item())}
    if isinstance(extras, Mapping) and isinstance(extras.get("components"), Mapping):
        for k, v in extras["components"].items():
            comps[str(k)] = float(v.detach().float().item() if isinstance(v, torch.Tensor) else v)
    return total, comps, extras


def _tensor_batch_norm(ds: torch.Tensor) -> float:
    f = ds.detach().float()
    return float(torch.linalg.vector_norm(f.flatten(1), ord=2, dim=-1).mean().item()) if f.ndim >= 2 else float(torch.linalg.vector_norm(f).item())


def _extract_diag(extras: Any, *, want_delta: bool) -> tuple[float | None, int | None]:
    if extras is None:
        return None, None
    delta_norm: float | None = None
    steps_run: int | None = None
    fwd_obj = None
    if isinstance(extras, Mapping):
        if extras.get("steps_run") is not None:
            steps_run = int(extras["steps_run"])
        if want_delta:
            if extras.get("delta_state_norm") is not None:
                v = extras["delta_state_norm"]
                delta_norm = float(v.detach().float().item() if isinstance(v, torch.Tensor) else v)
            elif isinstance(extras.get("delta_state"), torch.Tensor):
                delta_norm = _tensor_batch_norm(extras["delta_state"])
        fwd_obj = next((extras[k] for k in ("out", "output", "forward_out") if extras.get(k) is not None), None)
    else:
        fwd_obj = extras
    if fwd_obj is not None:
        if steps_run is None and getattr(fwd_obj, "steps_run", None) is not None:
            steps_run = int(fwd_obj.steps_run)
        if want_delta and delta_norm is None and isinstance(getattr(fwd_obj, "delta_state", None), torch.Tensor):
            delta_norm = _tensor_batch_norm(fwd_obj.delta_state)
    return delta_norm, steps_run


def _capture_rng_state() -> dict[str, Any]:
    ns = np.random.get_state()
    np_safe: Any = (str(ns[0]), [int(x) for x in ns[1].tolist()], int(ns[2]), int(ns[3]), float(ns[4])) if (isinstance(ns, tuple) and len(ns) == 5 and hasattr(ns[1], "tolist")) else ns
    return {"python": random.getstate(), "numpy": np_safe, "torch_cpu": torch.random.get_rng_state().clone(), "torch_cuda": [s.detach().cpu().clone() for s in torch.cuda.get_rng_state_all()] if torch.cuda.is_available() else None}

def _restore_rng_state(state: Mapping[str, Any]) -> None:
    if (ps := state.get("python")) is not None:
        if isinstance(ps, (list, tuple)) and len(ps) == 3 and isinstance(ps[1], (list, tuple)):
            ps = (int(ps[0]), tuple(int(x) for x in ps[1]), None if ps[2] is None else float(ps[2]))
        random.setstate(ps)
    if (ns := state.get("numpy")) is not None:
        if isinstance(ns, (list, tuple)) and len(ns) == 5:
            ns = (str(ns[0]), np.asarray(ns[1], dtype=np.uint32), int(ns[2]), int(ns[3]), float(ns[4]))
        np.random.set_state(ns)
    if isinstance(state.get("torch_cpu"), torch.Tensor):
        torch.random.set_rng_state(state["torch_cpu"].to(device="cpu", dtype=torch.uint8))
    if (cs := state.get("torch_cuda")) and torch.cuda.is_available() and len(cs) == torch.cuda.device_count():
        torch.cuda.set_rng_state_all([s.to(device="cpu", dtype=torch.uint8) for s in cs])


def _summarize_induction(res: Any) -> dict[str, Any] | None:
    if res is None:
        return None
    if isinstance(res, Mapping):
        return dict(res)
    out: dict[str, Any] = {"type": type(res).__name__}
    for attr in ("candidates", "admitted", "rejected", "persisted_ids"):
        val = getattr(res, attr, None)
        if val is not None and hasattr(val, "__len__"):
            out[f"num_{attr}"] = len(val)
    if isinstance(te := getattr(res, "total_examples", None), int) and not isinstance(te, bool):
        out["total_examples"] = te
    return out


def make_g0_sanity_config(cfg: EffectiveConfig | ModelConfig | None = None, *, preset: str = "bin-nano", profile: str = "cpu-debug", fixed_steps: int = 2) -> EffectiveConfig:
    """Build a §3.3 Gate ``G0`` sanity config (no Delta/Halting/Verifier/RLVR, fixed ``R=2``)."""
    r_fix = require_strict_int(fixed_steps, "fixed_steps", minimum=1)
    base = ensure_effective_config(cfg, preset=preset, variant="M1", profile=profile)
    mc = cfg if isinstance(cfg, ModelConfig) else get_default_model_config()
    return dataclasses.replace(
        base,
        variant=AblationVariant("G0 sanity: fixed depth, no Delta, no Verifier", False, True, False),
        hardware=dataclasses.replace(base.hardware, r_max_train=r_fix, r_max_eval=max(r_fix, base.hardware.r_max_eval)),
        reasoning=dataclasses.replace(base.reasoning, depth_sampling=dataclasses.replace(base.reasoning.depth_sampling, enabled=False), halting=dataclasses.replace(base.reasoning.halting, warmup_fixed_steps=r_fix)),
        loss_stage_name="stage_0_grounding",
        loss_weights=mc.loss_stages.get("stage_0_grounding", base.loss_weights),
    )


@dataclass(frozen=True)
class SleepStepMetrics:
    """Telemetry recorded for a single :meth:`SleepTrainer.train_step` call."""

    step: int
    loss_stage: str
    total_loss: float
    components: dict[str, float]
    lr: float
    grad_norm: float
    update_ratio: float
    delta_state_norm: float | None
    steps_run: int | None
    ema_mu: float | None
    cbp_replaced: int
    peak_vram_mib: float | None
    skipped_non_finite: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {**dataclasses.asdict(self), "components": dict(self.components)}


@dataclass(frozen=True)
class RegressionGateResult:
    """Outcome of the post-sleep regression gate and automatic pre-sleep rollback."""

    ran: bool
    baseline_score: float | None
    post_score: float | None
    drop: float | None
    max_allowed_drop: float
    passed: bool
    rolled_back: bool
    used_ema: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return dataclasses.asdict(self)


@dataclass(frozen=True)
class SleepCycleResult:
    """Summary returned by :meth:`SleepTrainer.run_sleep_cycle`."""

    schedule_name: str
    loss_stage: str
    steps_requested: int
    steps_completed: int
    start_global_step: int
    end_global_step: int
    lr_scale: float
    lr_schedule: str
    shrink_perturb_applied: bool
    total_cbp_replaced: int
    mean_loss: float
    final_loss: float
    step_metrics: tuple[SleepStepMetrics, ...]
    step_histogram: dict[int, int]
    induction_result: Any | None
    regression_gate: RegressionGateResult
    rolled_back: bool
    stable_ckpt_path: str | None
    last_ckpt_path: str | None
    best_ckpt_path: str | None
    run_dir: str | None
    replay_batches_sampled: int = 0

    def to_dict(self) -> dict[str, Any]:
        return {
            "schedule_name": self.schedule_name, "loss_stage": self.loss_stage,
            "steps_requested": self.steps_requested, "steps_completed": self.steps_completed,
            "start_global_step": self.start_global_step, "end_global_step": self.end_global_step,
            "lr_scale": self.lr_scale, "lr_schedule": self.lr_schedule,
            "shrink_perturb_applied": self.shrink_perturb_applied, "total_cbp_replaced": self.total_cbp_replaced,
            "mean_loss": self.mean_loss, "final_loss": self.final_loss,
            "step_histogram": dict(self.step_histogram),
            "induction_summary": _summarize_induction(self.induction_result),
            "regression_gate": self.regression_gate.to_dict(), "rolled_back": self.rolled_back,
            "stable_ckpt_path": self.stable_ckpt_path, "last_ckpt_path": self.last_ckpt_path,
            "best_ckpt_path": self.best_ckpt_path, "run_dir": self.run_dir,
            "replay_batches_sampled": self.replay_batches_sampled,
        }


@dataclass
class CheckpointState:
    """Metadata returned by :meth:`SleepTrainer.load_checkpoint`."""

    path: str
    global_step: int
    loss_stage: str
    git_rev: str
    best_score: float | None = None
    resolved_config: dict[str, Any] | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


class SleepTrainer:
    """Orchestrates staged training & Wake-Sleep consolidation cycles for ``BinCoreModel``."""

    def __init__(
        self, model: nn.Module, cfg: EffectiveConfig | ModelConfig | None = None, *,
        optimizer: torch.optim.Optimizer | None = None, scheduler: WSDScheduler | None = None,
        ema: EMAModel | None = None, cbp: ContinualBackprop | None = None,
        model_config: ModelConfig | None = None, device: torch.device | str | None = None,
        use_mup: bool | None = None, d_base: int | None = None, enable_ema: bool | None = None,
        enable_cbp: bool = True, total_steps: int = 1000, lr_scale: float = 1.0,
        configure_runtime: bool = False, repo_root: pathlib.Path | None = None,
        initial_ema_num_updates: int | None = None,
    ) -> None:
        raw_cfg = cfg if cfg is not None else getattr(model, "cfg", None)
        self._model_cfg: ModelConfig = raw_cfg if isinstance(raw_cfg, ModelConfig) else (model_config or get_default_model_config())
        self.cfg: EffectiveConfig = ensure_effective_config(raw_cfg)
        self.repo_root: pathlib.Path = (repo_root or _default_repo_root()).resolve()
        if configure_runtime:
            configure_torch_runtime(self.cfg)

        self.model = model
        first_p = next(model.parameters(), None)
        if device is not None or configure_runtime:
            self.device = torch.device(self.cfg.device if device is None else device)
            self.model.to(device=self.device, dtype=torch.float32)
        else:
            self.device = first_p.device if first_p is not None else torch.device(self.cfg.device)
            if first_p is not None and self.cfg.param_dtype == "float32" and first_p.dtype != torch.float32:
                self.model.to(dtype=torch.float32)

        self.device_type: str = self.device.type
        self.compute_dtype: torch.dtype = getattr(torch, self.cfg.compute_dtype) if self.device_type == "cuda" else torch.float32
        self.use_autocast: bool = bool(self.device_type == "cuda" and self.cfg.use_autocast and self.compute_dtype != torch.float32)
        self.use_grad_scaler: bool = bool(self.use_autocast and self.compute_dtype == torch.float16)
        self.scaler: torch.amp.GradScaler | None = torch.amp.GradScaler("cuda", enabled=True) if self.use_grad_scaler else None

        self.use_mup: bool = bool(getattr(model, "use_mup", False)) if use_mup is None else bool(use_mup)
        self.d_base: int = int(getattr(model, "d_base", 128)) if d_base is None else require_strict_int(d_base, "d_base", minimum=1)
        self._loss_stages: dict[str, LossWeights] = {**self._model_cfg.loss_stages, self.cfg.loss_stage_name: self.cfg.loss_weights}
        self._sleep_schedules: dict[str, SleepSchedule] = {**self._model_cfg.sleep_schedules, self.cfg.sleep_schedule_name: self.cfg.sleep_schedule}
        self.loss_stage_name, self.loss_weights = self.cfg.loss_stage_name, self.cfg.loss_weights

        self.optimizer = optimizer if optimizer is not None else build_optimizer(self.model, self.cfg, lr_scale=lr_scale, use_mup=self.use_mup, d_base=self.d_base)
        self.scheduler = scheduler if scheduler is not None else WSDScheduler.from_config(self.optimizer, self.cfg, total_steps=total_steps)
        want_ema = self.cfg.training.ema.enabled if enable_ema is None else bool(enable_ema)
        self.ema: EMAModel | None = ema if ema is not None else (EMAModel(self.model, cfg=self.cfg) if want_ema else None)
        if initial_ema_num_updates is not None and self.ema is not None:
            init_ema_u = require_strict_int(initial_ema_num_updates, "initial_ema_num_updates", minimum=0)
            if init_ema_u > 0:
                self.ema.num_updates = init_ema_u
        self._owns_cbp: bool = cbp is None and bool(enable_cbp)
        self.cbp: ContinualBackprop | None = cbp if cbp is not None else (ContinualBackprop(self.model, cfg=self.cfg, use_mup=self.use_mup) if enable_cbp else None)
        self._cbp_finalizer: weakref.finalize | None = weakref.finalize(self, _close_cbp_ref, self.cbp) if (self._owns_cbp and self.cbp is not None) else None
        self.global_step, self.best_score = 0, None
        self.g0_forward_kwargs: dict[str, Any] = {}

    @property
    def available_loss_stages(self) -> tuple[str, ...]:
        return tuple(self._loss_stages.keys())

    @property
    def available_sleep_schedules(self) -> tuple[str, ...]:
        return tuple(self._sleep_schedules.keys())

    def set_loss_stage(self, name: str, *, weights_override: LossWeights | None = None) -> LossWeights:
        """Switch active loss stage (``stage_0_grounding`` .. ``stage_3_interactive``)."""
        if weights_override is not None:
            weights = self._loss_stages[name] = weights_override
        elif name in self._loss_stages:
            weights = self._loss_stages[name]
        else:
            raise ValueError(f"Unknown loss stage {name!r}; expected {sorted(self._loss_stages)}")
        self.loss_stage_name, self.loss_weights = name, weights
        self.cfg = dataclasses.replace(self.cfg, loss_stage_name=name, loss_weights=weights)
        return weights

    def configure_g0_sanity(self, *, fixed_steps: int = 2) -> dict[str, Any]:
        """Configure ``stage_0_grounding`` & return fixed-depth ``G0`` forward kwargs (§3.3)."""
        self.set_loss_stage("stage_0_grounding")
        self.g0_forward_kwargs = {"fixed_steps": require_strict_int(fixed_steps, "fixed_steps", minimum=1), "enable_halting": False, "enable_delta_update": False}
        return dict(self.g0_forward_kwargs)

    def _trainable_params(self) -> list[nn.Parameter]:
        return [p for g in self.optimizer.param_groups for p in g["params"] if p.requires_grad]

    def _apply_lr_scale_to_optimizer(self, lr_scale: float) -> None:
        base_lr = float(self.cfg.training.lr) * float(lr_scale)
        for g in self.optimizer.param_groups:
            if "lr_mult" not in g:
                denom = max(float(self.cfg.training.lr) * float(g.get("base_lr_scale", 1.0)), 1e-12)
                g["lr_mult"] = float(g.get("initial_lr", g["lr"])) / denom
            glr = base_lr * float(g["lr_mult"])
            g["initial_lr"], g["lr"], g["base_lr_scale"] = glr, glr, float(lr_scale)

    def _discard_cbp(self) -> None:
        if self.cbp is not None:
            self.cbp.discard_step()

    def _handle_non_finite(self, msg: str, *, stage: str, loss_val: float, comps: dict[str, float], delta_norm: float | None, steps_run: int | None) -> SleepStepMetrics:
        self._discard_cbp()
        self.optimizer.zero_grad(set_to_none=True)
        if self.cfg.diagnostics.abort_on_non_finite:
            raise FloatingPointError(msg)
        return SleepStepMetrics(self.global_step, stage, loss_val, comps, float(self.optimizer.param_groups[0]["lr"]), float("nan"), 0.0, delta_norm, steps_run, (self.ema.last_decay if self.ema else None), 0, None, True)

    def train_step(self, batch: Any, *, loss_fn: Callable[..., Any], loss_stage: str | None = None, step_cbp: bool = True, update_ema: bool = True, step_scheduler: bool = True) -> SleepStepMetrics:
        """Execute one AMP training step with strict non-finite guard, EMA & single-step CBP."""
        stage = self.loss_stage_name if loss_stage is None else loss_stage
        weights = self.loss_weights if loss_stage is None else self._loss_stages.get(loss_stage)
        if weights is None:
            raise ValueError(f"Unknown loss stage {loss_stage!r}; expected {sorted(self._loss_stages)}")
        diag = self.cfg.diagnostics
        self.model.train()
        self._discard_cbp()
        self.optimizer.zero_grad(set_to_none=self.cfg.training.grad_set_to_none)
        with torch.amp.autocast(device_type=self.device_type, dtype=self.compute_dtype, enabled=self.use_autocast):
            raw_out = _invoke_loss_fn(loss_fn, self.model, batch, weights)
        total_loss, comps, extras = _unpack_loss_result(raw_out, weights)
        delta_norm, steps_run = _extract_diag(extras, want_delta=diag.log_delta_state_norm)
        loss_f32 = total_loss.float()
        loss_val = float(loss_f32.detach().item())
        if not math.isfinite(loss_val) or not bool(torch.isfinite(loss_f32).all().item()):
            return self._handle_non_finite(f"Non-finite loss at step {self.global_step + 1}: {loss_val!r}", stage=stage, loss_val=loss_val, comps=comps, delta_norm=delta_norm, steps_run=steps_run)
        if not bool(loss_f32.requires_grad):
            self._discard_cbp()
            return SleepStepMetrics(self.global_step, stage, loss_val, comps, float(self.optimizer.param_groups[0]["lr"]), 0.0, 0.0, delta_norm, steps_run, (self.ema.last_decay if self.ema else None), 0, None, False)
        if self.scaler is not None:
            self.scaler.scale(loss_f32).backward()
            self.scaler.unscale_(self.optimizer)
        else:
            loss_f32.backward()
        pwg = [p for p in self._trainable_params() if p.grad is not None]
        for p in pwg:
            if not bool(torch.isfinite(p.grad).all().item()):
                if self.scaler is not None:
                    prev_scale = float(self.scaler.get_scale())
                    self.scaler.update()
                    if prev_scale > 1.0:
                        self._discard_cbp()
                        self.optimizer.zero_grad(set_to_none=True)
                        return SleepStepMetrics(self.global_step, stage, loss_val, comps, float(self.optimizer.param_groups[0]["lr"]), float("inf"), 0.0, delta_norm, steps_run, (self.ema.last_decay if self.ema else None), 0, None, True)
                return self._handle_non_finite(f"Non-finite gradient at step {self.global_step + 1}", stage=stage, loss_val=loss_val, comps=comps, delta_norm=delta_norm, steps_run=steps_run)
        clip = float(self.cfg.training.grad_clip_norm)
        if pwg and clip > 0.0:
            grad_norm = float(torch.nn.utils.clip_grad_norm_(pwg, max_norm=clip).item())
        elif pwg and diag.log_grad_norm:
            grad_norm = math.sqrt(sum(float(p.grad.detach().float().pow(2).sum().item()) for p in pwg))
        else:
            grad_norm = 0.0
        lr_val = self.scheduler.step() if (step_scheduler and self.scheduler is not None) else float(self.optimizer.param_groups[0]["lr"])
        pre_w: list[torch.Tensor] | None = None
        pre_sq = 0.0
        if diag.log_update_ratio and pwg:
            with torch.no_grad():
                pre_w = [p.detach().clone() for p in pwg]
                pre_sq = sum(float(w.float().pow(2).sum().item()) for w in pre_w)
        if self.scaler is not None:
            self.scaler.step(self.optimizer)
            self.scaler.update()
        elif pwg:
            self.optimizer.step()
        update_ratio = 0.0
        if pre_w is not None:
            with torch.no_grad():
                diff_sq = sum(float((p.detach() - w).float().pow(2).sum().item()) for p, w in zip(pwg, pre_w, strict=True))
                update_ratio = math.sqrt(diff_sq) / max(math.sqrt(pre_sq), 1e-12)
            del pre_w
        self.global_step += 1
        ema_mu = self.ema.update(self.model, step=self.ema.num_updates) if (update_ema and self.ema is not None) else None
        cbp_rep = 0
        if self.cbp is not None and self.cbp.enabled:
            if step_cbp:
                self.cbp.commit_step()
                cbp_rep = sum(self.cbp.step_replace(optimizer=self.optimizer, ema=self.ema).values())
            else:
                self.cbp.discard_step()
        peak_vram = (float(torch.cuda.max_memory_allocated(self.device)) / (1024.0**2)) if (self.device_type == "cuda" and torch.cuda.is_available() and (self.global_step == 1 or self.global_step % diag.profile_vram_every_steps == 0)) else None
        return SleepStepMetrics(self.global_step, stage, loss_val, comps, float(lr_val), grad_norm, update_ratio, delta_norm, steps_run, ema_mu, cbp_rep, peak_vram, False)

    @torch.no_grad()
    def snapshot_weights(self) -> dict[str, Any]:
        """Deep CPU snapshot of live model parameters/buffers and EMA shadow state."""
        return {"model": {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()}, "ema": self.ema.clone_state(cpu=True) if self.ema is not None else None}

    @torch.no_grad()
    def restore_weights(self, snapshot: Mapping[str, Any]) -> None:
        """Restore live model weights and EMA shadow state from :meth:`snapshot_weights`."""
        self.model.load_state_dict(snapshot["model"], strict=True)
        if self.ema is not None and snapshot.get("ema") is not None:
            self.ema.load_state_dict(snapshot["ema"])

    @torch.no_grad()
    def snapshot_trainer_state(self) -> dict[str, Any]:
        """Full atomic pre-sleep CPU snapshot (model, EMA, optimizer, scaler, WSD, CBP, step)."""
        return {
            **self.snapshot_weights(),
            "optimizer": _clone_cpu(self.optimizer.state_dict()),
            "group_meta": [{"initial_lr": float(g.get("initial_lr", g["lr"])), "lr": float(g["lr"]), "base_lr_scale": g.get("base_lr_scale"), "lr_mult": g.get("lr_mult")} for g in self.optimizer.param_groups],
            "scaler": _clone_cpu(self.scaler.state_dict()) if self.scaler is not None else None,
            "had_scheduler": self.scheduler is not None,
            "scheduler": copy.deepcopy(self.scheduler.state_dict()) if self.scheduler is not None else None,
            "cbp": self.cbp.state_dict() if self.cbp is not None else None,
            "global_step": int(self.global_step), "best_score": self.best_score,
            "loss_stage_name": str(self.loss_stage_name),
            "loss_weights": copy.deepcopy(self.loss_weights),
            "rng_state": _capture_rng_state(),
        }

    @torch.no_grad()
    def restore_trainer_state(self, snapshot: Mapping[str, Any]) -> None:
        """Atomically restore full trainer state captured by :meth:`snapshot_trainer_state`."""
        self.restore_weights(snapshot)
        self.optimizer.zero_grad(set_to_none=True)
        if snapshot.get("optimizer") is not None:
            self.optimizer.state.clear()
            self.optimizer.load_state_dict(_clone_cpu(snapshot["optimizer"]))
        for g, meta in zip(self.optimizer.param_groups, snapshot.get("group_meta", ()), strict=False):
            g["initial_lr"], g["lr"] = float(meta["initial_lr"]), float(meta["lr"])
            for mk in ("base_lr_scale", "lr_mult"):
                if meta.get(mk) is not None:
                    g[mk] = meta[mk]
        if self.scaler is not None and snapshot.get("scaler") is not None:
            self.scaler.load_state_dict(_clone_cpu(snapshot["scaler"]))
        if not snapshot.get("had_scheduler", True):
            self.scheduler = None
        elif self.scheduler is not None and snapshot.get("scheduler") is not None:
            self.scheduler.load_state_dict(snapshot["scheduler"])
        if self.cbp is not None and snapshot.get("cbp") is not None:
            self.cbp.load_state_dict(snapshot["cbp"])
        self.global_step = int(snapshot.get("global_step", self.global_step))
        self.best_score = snapshot.get("best_score", self.best_score)
        if (lsn := snapshot.get("loss_stage_name")) is not None:
            ls_str = str(lsn)
            if ls_str in self._loss_stages:
                self.set_loss_stage(ls_str)
            else:
                self.loss_stage_name = ls_str
            if snapshot.get("loss_weights") is not None:
                self.loss_weights = copy.deepcopy(snapshot["loss_weights"])
        if isinstance(snapshot.get("rng_state"), Mapping):
            _restore_rng_state(snapshot["rng_state"])

    def evaluate_with_ema(self, eval_fn: Callable[[nn.Module], float]) -> tuple[float, bool]:
        """Evaluate *eval_fn(model)* in ``eval()`` + ``no_grad()`` using EMA weights if enabled."""
        use_ema = bool(self.ema is not None and self.cfg.training.ema.eval_use_ema)
        was_train = self.model.training
        prev_cbp = self.cbp.enabled if self.cbp is not None else None
        self.model.eval()
        if self.cbp is not None:
            self.cbp.enabled = False
        try:
            with torch.no_grad():
                if use_ema and self.ema is not None:
                    with self.ema.use_ema_weights(self.model):
                        return require_finite_float(eval_fn(self.model), "regression_eval score"), True
                return require_finite_float(eval_fn(self.model), "regression_eval score"), False
        finally:
            if self.cbp is not None and prev_cbp is not None:
                self.cbp.enabled = prev_cbp
            self.model.train(was_train)

    def save_checkpoint(self, path: str | pathlib.Path, *, metadata: Mapping[str, Any] | None = None, save_optimizer: bool | None = None, save_rng_state: bool | None = None) -> pathlib.Path:
        """Atomically persist full trainer state (model, EMA, optimizer, WSD, CBP, RNG, config, git)."""
        target, cc = pathlib.Path(path), self.cfg.checkpoint
        payload: dict[str, Any] = {
            "model": {k: v.detach().cpu().clone() for k, v in self.model.state_dict().items()},
            "ema": self.ema.state_dict() if self.ema is not None else None,
            "optimizer": self.optimizer.state_dict() if (cc.save_optimizer if save_optimizer is None else bool(save_optimizer)) else None,
            "scaler": self.scaler.state_dict() if self.scaler is not None else None,
            "scheduler": self.scheduler.state_dict() if self.scheduler is not None else None,
            "cbp": self.cbp.state_dict() if self.cbp is not None else None,
            "rng_state": _capture_rng_state() if (cc.save_rng_state if save_rng_state is None else bool(save_rng_state)) else None,
            "resolved_config": self.cfg.to_dict() if cc.save_resolved_config else None,
            "git_rev": get_git_revision(self.repo_root) if cc.save_git_rev else "disabled",
            "global_step": int(self.global_step), "loss_stage": str(self.loss_stage_name),
            "best_score": self.best_score, "metadata": dict(metadata) if metadata else {},
        }
        if cc.atomic_write:
            save_checkpoint_atomic(target, payload)
        else:
            target.parent.mkdir(parents=True, exist_ok=True)
            torch.save(payload, target)
        return target

    @staticmethod
    def _prune_rolling_checkpoints(run_dir: pathlib.Path, keep_last: int) -> None:
        indexed = sorted(((int(m.group(1)), e) for e in run_dir.iterdir() if e.is_file() and (m := _STEP_CKPT_RE.match(e.name))), key=lambda p: p[0])
        for _, stale in indexed[:-keep_last]:
            stale.unlink(missing_ok=True)

    def save_rolling_checkpoint(self, run_dir: str | pathlib.Path, *, step: int | None = None, keep_last: int | None = None, metadata: Mapping[str, Any] | None = None, prune: bool = True) -> pathlib.Path:
        """Save ``step_<N>.pt`` and optionally prune older rolling files beyond ``keep_last``."""
        out_dir = pathlib.Path(run_dir)
        step_num = self.global_step if step is None else require_strict_int(step, "step", minimum=0)
        limit = self.cfg.checkpoint.keep_last if keep_last is None else require_strict_int(keep_last, "keep_last", minimum=1)
        saved = self.save_checkpoint(out_dir / f"step_{step_num}.pt", metadata=metadata)
        if prune:
            self._prune_rolling_checkpoints(out_dir, limit)
        return saved

    def load_checkpoint(self, path: str | pathlib.Path, *, load_optimizer: bool = True, load_scheduler: bool = True, load_ema: bool = True, load_cbp: bool = True, load_rng_state: bool = True, strict: bool = True, allow_unsafe_pickle: bool = False) -> CheckpointState:
        """Restore model & trainer state; syncs EMA to loaded weights if ``load_ema=False`` or absent.

        Loads with ``weights_only=True`` by default (fail-closed). Pass
        ``allow_unsafe_pickle=True`` only for trusted legacy checkpoints.
        """
        if not isinstance(allow_unsafe_pickle, bool):
            raise TypeError(f"allow_unsafe_pickle must be a bool, got {type(allow_unsafe_pickle).__name__}")
        src = pathlib.Path(path)
        try:
            payload = torch.load(src, map_location="cpu", weights_only=not allow_unsafe_pickle)
        except (pickle.UnpicklingError, RuntimeError) as exc:
            if not allow_unsafe_pickle:
                raise ValueError(
                    f"Failed to load checkpoint {src} safely with weights_only=True "
                    f"(pass allow_unsafe_pickle=True only for trusted legacy checkpoints): {exc}"
                ) from exc
            raise
        if not isinstance(payload, Mapping):
            raise ValueError(f"Unsupported checkpoint payload in {src}: expected Mapping, got {type(payload).__name__}")
        self.model.load_state_dict(payload["model"], strict=strict)
        if self.ema is not None:
            if load_ema and payload.get("ema") is not None:
                self.ema.load_state_dict(payload["ema"])
            else:
                self.ema.load_from(self.model)
        if load_optimizer and payload.get("optimizer") is not None:
            self.optimizer.state.clear()
            self.optimizer.load_state_dict(payload["optimizer"])
        if self.scaler is not None and payload.get("scaler") is not None:
            self.scaler.load_state_dict(payload["scaler"])
        if load_scheduler and self.scheduler is not None and payload.get("scheduler") is not None:
            self.scheduler.load_state_dict(payload["scheduler"])
        if load_cbp and self.cbp is not None and payload.get("cbp") is not None:
            self.cbp.load_state_dict(payload["cbp"])
        self.global_step = require_strict_int(payload.get("global_step", 0), "global_step", minimum=0)
        self.best_score = payload.get("best_score", self.best_score)
        stage = str(payload.get("loss_stage", self.loss_stage_name))
        self.set_loss_stage(stage) if stage in self._loss_stages else setattr(self, "loss_stage_name", stage)
        if load_rng_state and isinstance(payload.get("rng_state"), Mapping):
            _restore_rng_state(payload["rng_state"])
        return CheckpointState(str(src), self.global_step, self.loss_stage_name, str(payload.get("git_rev", "unknown")), self.best_score, payload.get("resolved_config"), dict(payload.get("metadata") or {}))

    def run_sleep_cycle(
        self, schedule_name: str = "standard", *,
        batch_iter: Iterable[Any] | Iterator[Any] | Callable[..., Any] | None = None,
        loss_fn: Callable[..., Any],
        replay_manager: PrioritizedReplayManager | None = None,
        replay_batch_size: int | None = None, replay_seed: int | None = None,
        formula_inducer: FormulaInducer | None = None,
        induction_examples: Sequence[Any] | None = None, induction_persist: bool = True,
        regression_eval_fn: Callable[[nn.Module], float] | None = None, baseline_score: float | None = None,
        loss_stage: str | None = None, steps_override: int | None = None, warmup_override: int | None = None,
        run_dir: str | pathlib.Path | None = None, runs_root: str | pathlib.Path | None = None,
        tag: str | None = None, resume_from_stable: bool = False,
        save_checkpoints: bool = True, log_metrics: bool = True,
    ) -> SleepCycleResult:
        """Run a full Wake-Sleep consolidation cycle (``quick | standard | deep``)."""
        if schedule_name not in self._sleep_schedules:
            raise ValueError(f"Unknown sleep schedule {schedule_name!r}; expected {sorted(self._sleep_schedules)}")
        if batch_iter is None and replay_manager is None:
            raise ValueError("Either batch_iter or replay_manager must be provided")
        sched = self._sleep_schedules[schedule_name]
        n_steps = sched.steps if steps_override is None else require_strict_int(steps_override, "steps_override", minimum=1)
        pre_snap = self.snapshot_trainer_state()

        run_paths: RunPaths | None = None
        out_dir: pathlib.Path | None = None
        stable_path: pathlib.Path | None = None
        best_path: pathlib.Path | None = None
        prev_stable_bytes: bytes | None = None
        prev_best_bytes: bytes | None = None
        wrote_stable = False
        wrote_best = False
        created_rolling: list[pathlib.Path] = []
        overwritten_rolling: dict[pathlib.Path, bytes] = {}
        stable_ckpt = last_ckpt = best_ckpt = None

        def _rollback_cycle() -> None:
            nonlocal stable_ckpt, best_ckpt
            self.restore_trainer_state(pre_snap)
            if wrote_stable and stable_path is not None:
                if prev_stable_bytes is not None:
                    _atomic_write_bytes(stable_path, prev_stable_bytes)
                    stable_ckpt = str(stable_path)
                else:
                    stable_path.unlink(missing_ok=True)
                    stable_ckpt = None
            if wrote_best and best_path is not None:
                if prev_best_bytes is not None:
                    _atomic_write_bytes(best_path, prev_best_bytes)
                    best_ckpt = str(best_path)
                else:
                    best_path.unlink(missing_ok=True)
                    best_ckpt = None
            for rp in created_rolling:
                rp.unlink(missing_ok=True)
            for rp, raw_b in overwritten_rolling.items():
                _atomic_write_bytes(rp, raw_b)

        try:
            if loss_stage is not None:
                self.set_loss_stage(loss_stage)

            if run_dir is not None:
                out_dir = pathlib.Path(run_dir)
                out_dir.mkdir(parents=True, exist_ok=True)
            elif runs_root is not None:
                run_paths = create_run_dir(runs_root, self.cfg, tag=tag or f"sleep-{schedule_name}", repo_root=self.repo_root)
                out_dir = run_paths.run_dir
            metrics_file = (run_paths.metrics_file if run_paths else (out_dir / "metrics.jsonl")) if out_dir else None
            stable_path = (out_dir / "stable.pt") if out_dir is not None else None
            best_path = (out_dir / "best.pt") if out_dir is not None else None
            prev_stable_bytes = stable_path.read_bytes() if (stable_path is not None and stable_path.is_file()) else None
            prev_best_bytes = best_path.read_bytes() if (best_path is not None and best_path.is_file()) else None

            base_score = (
                (require_finite_float(baseline_score, "baseline_score") if baseline_score is not None else self.evaluate_with_ema(regression_eval_fn)[0])
                if (sched.run_regression_gate and regression_eval_fn is not None) else None
            )
            sp_applied = bool(sched.apply_shrink_perturb)
            if sp_applied:
                apply_shrink_perturb(self.model, cfg=self.cfg, use_mup=self.use_mup)

            self._apply_lr_scale_to_optimizer(sched.lr_scale)
            if warmup_override is not None:
                eff_warmup = 0 if resume_from_stable else require_strict_int(warmup_override, "warmup_override", minimum=0)
            elif resume_from_stable:
                eff_warmup = 0
            elif n_steps >= 8:
                eff_warmup = min(10, max(2, n_steps // 5))
            else:
                eff_warmup = 0 if sched.lr_schedule == "constant" else self.cfg.training.warmup_steps
            self.scheduler = WSDScheduler.from_config(self.optimizer, self.cfg, total_steps=n_steps, mode_override=sched.lr_schedule, warmup_override=eff_warmup)

            start_step = self.global_step
            rbs = self.cfg.hardware.batch_size if replay_batch_size is None else require_strict_int(replay_batch_size, "replay_batch_size", minimum=1)
            rng_replay = random.Random(self.cfg.runtime.seed if replay_seed is None else int(replay_seed))
            it: Iterator[Any] | None = None if (batch_iter is None or callable(batch_iter)) else iter(batch_iter)
            step_metrics: list[SleepStepMetrics] = []
            step_hist: dict[int, int] = {}
            total_cbp = replay_sampled = 0
            last_stable_saved_step = last_rolling_saved_step = None

            for idx in range(1, n_steps + 1):
                if callable(batch_iter):
                    recs = replay_manager.sample_mix(rbs, rng=rng_replay) if replay_manager is not None else None
                    replay_sampled += int(recs is not None)
                    batch = _invoke_batch_fn(batch_iter, idx, recs)
                elif it is not None:
                    try:
                        batch = next(it)
                    except StopIteration:
                        break
                else:
                    assert replay_manager is not None
                    batch = replay_manager.sample_mix(rbs, rng=rng_replay)
                    replay_sampled += 1

                prev_gstep = self.global_step
                sm = self.train_step(batch, loss_fn=loss_fn)
                step_metrics.append(sm)
                total_cbp += sm.cbp_replaced
                if sm.steps_run is not None:
                    step_hist[sm.steps_run] = step_hist.get(sm.steps_run, 0) + 1
                if log_metrics and metrics_file is not None and (idx == 1 or idx % self.cfg.diagnostics.log_every_steps == 0 or idx == n_steps):
                    append_jsonl(metrics_file, {"event": "sleep_step", "schedule": schedule_name, "cycle_step": idx, **sm.to_dict()})
                stepped = (not sm.skipped_non_finite) and (self.global_step > prev_gstep)
                if save_checkpoints and out_dir is not None and stepped:
                    if self.scheduler.is_stable_end and last_stable_saved_step != self.scheduler.current_step:
                        assert stable_path is not None
                        stable_ckpt = str(self.save_checkpoint(stable_path, metadata={"schedule": schedule_name, "phase": "stable_end", "cycle_step": idx}))
                        last_stable_saved_step, wrote_stable = self.scheduler.current_step, True
                    if self.global_step % self.cfg.checkpoint.save_every_steps == 0 and last_rolling_saved_step != self.global_step:
                        cand_roll = out_dir / f"step_{self.global_step}.pt"
                        if cand_roll.is_file() and cand_roll not in overwritten_rolling and cand_roll not in created_rolling:
                            overwritten_rolling[cand_roll] = cand_roll.read_bytes()
                        elif not cand_roll.exists() and cand_roll not in created_rolling:
                            created_rolling.append(cand_roll)
                        self.save_rolling_checkpoint(out_dir, metadata={"schedule": schedule_name, "cycle_step": idx}, prune=False)
                        last_rolling_saved_step = self.global_step

            max_drop = float(self.cfg.memory.regression_max_drop)
            if sched.run_regression_gate and regression_eval_fn is not None and base_score is not None:
                post_score, used_ema = self.evaluate_with_ema(regression_eval_fn)
                drop = base_score - post_score
                if drop > max_drop + 1e-12:
                    _rollback_cycle()
                    gate = RegressionGateResult(True, base_score, post_score, drop, max_drop, False, True, used_ema, f"regression drop {drop:.4f} > max_allowed {max_drop:.4f}")
                else:
                    gate = RegressionGateResult(True, base_score, post_score, drop, max_drop, True, False, used_ema, "passed")
                    if self.best_score is None or post_score > self.best_score:
                        self.best_score = post_score
                        if save_checkpoints and best_path is not None:
                            best_ckpt = str(self.save_checkpoint(best_path, metadata={"schedule": schedule_name, "score": post_score}))
                            wrote_best = True
            else:
                gate = RegressionGateResult(False, None, None, None, max_drop, True, False, bool(self.ema is not None and self.cfg.training.ema.eval_use_ema), "skipped")

            induction_res = (
                formula_inducer.induce_candidates(induction_examples, persist=induction_persist)
                if (not gate.rolled_back and sched.run_formula_induction and formula_inducer is not None and induction_examples)
                else None
            )
            if save_checkpoints and out_dir is not None:
                last_ckpt = str(self.save_checkpoint(out_dir / "last.pt", metadata={"schedule": schedule_name, "rolled_back": gate.rolled_back}))
                if not gate.rolled_back and (created_rolling or overwritten_rolling):
                    self._prune_rolling_checkpoints(out_dir, self.cfg.checkpoint.keep_last)
        except BaseException:
            _rollback_cycle()
            raise

        fl = [m.total_loss for m in step_metrics if not m.skipped_non_finite and math.isfinite(m.total_loss)]
        result = SleepCycleResult(
            schedule_name, self.loss_stage_name, n_steps, len(step_metrics), start_step, self.global_step,
            float(sched.lr_scale), sched.lr_schedule, sp_applied, total_cbp,
            (float(sum(fl) / len(fl)) if fl else 0.0), (float(fl[-1]) if fl else 0.0),
            tuple(step_metrics), step_hist, induction_res, gate, gate.rolled_back,
            stable_ckpt, last_ckpt, best_ckpt, (str(out_dir) if out_dir else None), replay_sampled,
        )
        if log_metrics and metrics_file is not None:
            append_jsonl(metrics_file, {"event": "sleep_cycle_end", **result.to_dict()})
        return result

    def close(self) -> None:
        if self._cbp_finalizer is not None:
            self._cbp_finalizer()
        elif self._owns_cbp and self.cbp is not None:
            self.cbp.close()
    def __enter__(self) -> SleepTrainer:
        return self
    def __exit__(self, *_exc: Any) -> None:
        self.close()
