"""EMA shadow weights, continual plasticity (CBP & Shrink-Perturb), optimizer & WSD schedule (§4.5)."""

from __future__ import annotations

import contextlib
import math
import weakref
from collections.abc import Iterator, Mapping
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn as nn

from src.config import VALID_LR_SCHEDULES, EffectiveConfig, EmaConfig, ModelConfig, PlasticityConfig
from src.core import dynamic_embed as _D
from src.core import layers as _L
from src.utils import require_finite_float, require_strict_int

__all__ = ["ContinualBackprop", "EMAModel", "WSDScheduler", "apply_shrink_perturb", "build_optimizer"]

_HALTV_SEGMENTS = frozenset({"halting_gate", "verifier", "active_retrieval_head"})
_WORLD_MODEL_SEGMENTS = frozenset({"world_model", "_fixed_world_model"})
_OPT_STATE_KEYS = ("exp_avg", "exp_avg_sq", "max_exp_avg_sq", "momentum_buffer")
_DEF_ALPHA_BIAS, _DEF_BETA_BIAS = 2.2, -1.9459


def _remove_hook_handles(handles: list[Any]) -> None:
    for h in handles:
        with contextlib.suppress(Exception):
            h.remove()
    handles.clear()


def _randn(shape: tuple[int, ...], device: torch.device, dtype: torch.dtype, std: float, gen: torch.Generator | None) -> torch.Tensor:
    if std == 0.0:
        return torch.zeros(shape, device=device, dtype=dtype)
    return torch.randn(shape, generator=gen, device=(device if gen is None else gen.device), dtype=torch.float32).mul_(std).to(device=device, dtype=dtype)


def _sub_cfg(cfg: Any, cls: type, attr: str) -> Any:
    return cfg if isinstance(cfg, cls) else (getattr(cfg.training, attr) if isinstance(cfg, (EffectiveConfig, ModelConfig)) else None)


def _param_role(name: str) -> str:
    """Assign LR multiplier group: only weight-shared ``shared_block`` gets ``recurrent_core``."""
    parts = name.split(".")
    if any(s in _HALTV_SEGMENTS for s in parts):
        return "halting_and_verifier"
    if any(s in _WORLD_MODEL_SEGMENTS for s in parts):
        return "surface_and_embed"
    return "recurrent_core" if "shared_block" in parts else "surface_and_embed"


class EMAModel:
    """FP32 shadow parameter tracker with warmup ``mu_t = min(decay, (1 + t) / (10 + t))`` (TRM 2025).

    ``step`` is 0-based by default (``t=0 -> 0.1``, ``t=1 -> 2/11``), matching ``LatentWorldModel``.
    """

    def __init__(self, model: nn.Module, *, decay: float | None = None, warmup: bool | None = None, cfg: EffectiveConfig | ModelConfig | EmaConfig | None = None, include_frozen: bool = False, device: torch.device | str | None = None) -> None:
        ec = _sub_cfg(cfg, EmaConfig, "ema")
        self.decay = require_finite_float((ec.decay if ec else 0.999) if decay is None else decay, "EMA decay", minimum=0.0, maximum=1.0)
        self.warmup = bool((ec.warmup if ec else True) if warmup is None else warmup)
        self.include_frozen = bool(include_frozen)
        self._target_device = None if device is None else torch.device(device)
        self.num_updates, self.last_decay = 0, 0.0
        self.shadow: dict[str, torch.Tensor] = {}
        self.load_from(model)

    def _pairs(self, model: nn.Module) -> Iterator[tuple[str, nn.Parameter, torch.Tensor]]:
        for name, p in model.named_parameters():
            sh = self.shadow.get(name)
            if sh is not None:
                if sh.shape != p.shape:
                    raise ValueError(f"EMA shape mismatch for {name!r}: {tuple(sh.shape)} != {tuple(p.shape)}")
                yield name, p, sh

    def compute_decay(self, step: int) -> float:
        t = require_strict_int(step, "EMA step", minimum=0)
        return min(self.decay, (1.0 + float(t)) / (10.0 + float(t))) if self.warmup else self.decay

    def to(self, device: torch.device | str) -> EMAModel:
        self._target_device = torch.device(device)
        self.shadow = {k: v.to(device=self._target_device, dtype=torch.float32) for k, v in self.shadow.items()}
        return self

    @torch.no_grad()
    def load_from(self, model: nn.Module) -> None:
        self.shadow = {
            n: p.detach().to(device=(self._target_device or p.device), dtype=torch.float32).clone()
            for n, p in model.named_parameters()
            if p.is_floating_point() and (self.include_frozen or p.requires_grad)
        }

    @torch.no_grad()
    def update(self, model: nn.Module, step: int | None = None) -> float:
        mu = self.compute_decay(self.num_updates if step is None else step)
        for _, p, sh in self._pairs(model):
            sh.lerp_(p.detach().to(device=sh.device, dtype=torch.float32), 1.0 - mu)
        self.num_updates += 1
        self.last_decay = float(mu)
        return self.last_decay

    @torch.no_grad()
    def copy_to(self, model: nn.Module) -> None:
        for _, p, sh in self._pairs(model):
            p.copy_(sh.to(device=p.device, dtype=p.dtype))

    @contextlib.contextmanager
    def use_ema_weights(self, model: nn.Module) -> Iterator[nn.Module]:
        backup: list[tuple[nn.Parameter, torch.Tensor]] = []
        try:
            with torch.no_grad():
                for _, p, sh in self._pairs(model):
                    saved = p.detach().clone()
                    src = sh.to(device=p.device, dtype=p.dtype)
                    backup.append((p, saved))
                    p.copy_(src)
            yield model
        finally:
            if backup:
                with torch.no_grad():
                    for p, saved in reversed(backup):
                        p.copy_(saved)

    def clone_state(self, *, cpu: bool = True) -> dict[str, Any]:
        return {"decay": self.decay, "warmup": self.warmup, "include_frozen": self.include_frozen, "num_updates": self.num_updates, "last_decay": self.last_decay, "shadow": {k: (v.detach().cpu() if cpu else v.detach()).clone() for k, v in self.shadow.items()}}

    def state_dict(self) -> dict[str, Any]:
        return self.clone_state(cpu=True)

    @torch.no_grad()
    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.decay = require_finite_float(state["decay"], "EMA decay", minimum=0.0, maximum=1.0)
        self.warmup = bool(state["warmup"])
        self.include_frozen = bool(state.get("include_frozen", self.include_frozen))
        self.num_updates = require_strict_int(state["num_updates"], "EMA num_updates", minimum=0)
        self.last_decay = float(state.get("last_decay", 0.0))
        loaded = state["shadow"]
        if not isinstance(loaded, Mapping):
            raise ValueError("EMA state_dict['shadow'] must be a mapping")
        out: dict[str, torch.Tensor] = {}
        for k, t in loaded.items():
            cur = self.shadow.get(k)
            if cur is not None and cur.shape != t.shape:
                raise ValueError(f"EMA load shape mismatch for {k!r}: {tuple(cur.shape)} != {tuple(t.shape)}")
            out[str(k)] = t.detach().to(device=(cur.device if cur is not None else (self._target_device or t.device)), dtype=torch.float32).clone()
        self.shadow = out


@dataclass
class _SwiGLUTracker:
    module: _L.SwiGLU
    d_ff: int
    utility: torch.Tensor
    age: torch.Tensor
    pending_sum: torch.Tensor
    param_keys: dict[str, tuple[str, ...]]
    pending_count: int = 0
    accumulator: float = 0.0


class ContinualBackprop:
    """SwiGLU utility tracking & zero-outgoing-column reset (Dohare et al., Nature 2024).

    Hooks ``w_down`` pre-forward ONLY under ``training and torch.is_grad_enabled()``, accumulating
    per-step activations across shared recurrent passes so :meth:`commit_step` applies **one**
    EMA update and ``age += 1`` per accepted optimizer step (use :meth:`discard_step` on skipped
    steps). Uses ``weakref`` hooks + ``weakref.finalize`` so unclosed instances leak zero hooks.
    """

    def __init__(self, model: nn.Module, *, cfg: EffectiveConfig | ModelConfig | PlasticityConfig | None = None, replacement_rate: float | None = None, maturity_steps: int | None = None, utility_decay: float = 0.99, enabled: bool = True, use_mup: bool = False, sigma_0: float = 0.02, init_std: float | None = None) -> None:
        pc = _sub_cfg(cfg, PlasticityConfig, "plasticity")
        self.replacement_rate = require_finite_float((pc.continual_backprop_rate if pc else 0.001) if replacement_rate is None else replacement_rate, "replacement_rate", minimum=0.0, maximum=1.0)
        self.maturity_steps = require_strict_int((pc.maturity_steps if pc else 500) if maturity_steps is None else maturity_steps, "maturity_steps", minimum=0)
        self.utility_decay = require_finite_float(utility_decay, "utility_decay", minimum=0.0, maximum=1.0, exclusive_max=True)
        self.use_mup = bool(use_mup)
        self.sigma_0 = require_finite_float(sigma_0, "sigma_0", minimum=0.0, exclusive_min=True)
        self.init_std: float | None = None if init_std is None else require_finite_float(init_std, "init_std", minimum=0.0)
        self.enabled, self.total_replaced = bool(enabled), 0
        self._trackers: dict[str, _SwiGLUTracker] = {}
        self._handles: list[Any] = []
        self_ref = weakref.ref(self)
        id_to_names: dict[int, list[str]] = {}
        for pname, param in model.named_parameters(remove_duplicate=False):
            id_to_names.setdefault(id(param), []).append(pname)
        seen: set[int] = set()
        for name, mod in model.named_modules():
            if isinstance(mod, _L.SwiGLU) and id(mod) not in seen:
                seen.add(id(mod))
                dev, key = mod.w_down.weight.device, (name or "<root>")
                pkeys = {
                    attr: tuple(id_to_names.get(id(param), ()))
                    for attr, param in (
                        ("w_gate.weight", mod.w_gate.weight),
                        ("w_up.weight", mod.w_up.weight),
                        ("w_down.weight", mod.w_down.weight),
                        ("w_gate.bias", mod.w_gate.bias),
                        ("w_up.bias", mod.w_up.bias),
                    )
                    if param is not None
                }
                tr = _SwiGLUTracker(mod, mod.d_ff, torch.zeros(mod.d_ff, device=dev), torch.zeros(mod.d_ff, device=dev, dtype=torch.long), torch.zeros(mod.d_ff, device=dev), pkeys)
                self._trackers[key] = tr
                hbox: list[Any] = []
                h = mod.w_down.register_forward_pre_hook(self._make_weak_hook(self_ref, key, hbox))
                hbox.append(h)
                self._handles.append(h)
        self._finalizer = weakref.finalize(self, _remove_hook_handles, self._handles)

    @staticmethod
    def _make_weak_hook(self_ref: weakref.ReferenceType[ContinualBackprop], key: str, hbox: list[Any]):
        def _pre_hook(_mod: nn.Module, args: tuple[Any, ...]) -> None:
            cbp = self_ref()
            if cbp is None:
                _remove_hook_handles(hbox)
                return
            tr = cbp._trackers.get(key)
            if tr is None or not cbp.enabled or not tr.module.training or not torch.is_grad_enabled():
                return
            if not args or not isinstance(args[0], torch.Tensor) or args[0].numel() == 0:
                return
            with torch.no_grad():
                flat = args[0].detach().to(torch.float32).reshape(-1, tr.d_ff)
                inst = flat.abs().mean(dim=0) * tr.module.w_down.weight.detach().to(flat.device, torch.float32).abs().sum(dim=0)
                if not bool(torch.isfinite(inst).all().item()):
                    return
                if tr.pending_sum.device != inst.device:
                    tr.utility, tr.age, tr.pending_sum = tr.utility.to(inst.device), tr.age.to(inst.device), tr.pending_sum.to(inst.device)
                tr.pending_sum.add_(inst)
                tr.pending_count += 1
        return _pre_hook

    @torch.no_grad()
    def commit_step(self) -> int:
        """Average accumulated per-step observations and apply ONE EMA + ``age += 1`` update."""
        committed = 0
        eta = self.utility_decay
        for tr in self._trackers.values():
            if tr.pending_count <= 0:
                continue
            mean_inst = tr.pending_sum / float(tr.pending_count)
            tr.utility.mul_(eta).add_(mean_inst, alpha=1.0 - eta)
            tr.age.add_(1)
            tr.pending_sum.zero_()
            tr.pending_count = 0
            committed += 1
        return committed

    @torch.no_grad()
    def discard_step(self) -> None:
        """Clear pending hook observations without mutating ``utility`` or ``age``."""
        for tr in self._trackers.values():
            if tr.pending_count > 0:
                tr.pending_sum.zero_()
                tr.pending_count = 0

    @property
    def module_names(self) -> tuple[str, ...]:
        return tuple(self._trackers.keys())

    def _bias_corrected(self, tr: _SwiGLUTracker) -> torch.Tensor:
        if self.utility_decay <= 0.0:
            return tr.utility
        pos = tr.age > 0
        denom = (1.0 - torch.pow(float(self.utility_decay), tr.age.clamp_min(1).to(torch.float32))).clamp_min(1e-12)
        return torch.where(pos, tr.utility / denom, torch.zeros_like(tr.utility))

    def get_utilities(self, *, bias_corrected: bool = False) -> dict[str, torch.Tensor]:
        return {k: (self._bias_corrected(tr) if bias_corrected else tr.utility).detach().clone() for k, tr in self._trackers.items()}

    def get_ages(self) -> dict[str, torch.Tensor]:
        return {k: tr.age.detach().clone() for k, tr in self._trackers.items()}

    @contextlib.contextmanager
    def no_track(self) -> Iterator[None]:
        prev, self.enabled = self.enabled, False
        try:
            yield
        finally:
            self.enabled = prev

    @torch.no_grad()
    def step_replace(self, *, optimizer: torch.optim.Optimizer | None = None, ema: EMAModel | None = None, generator: torch.Generator | None = None, rate_override: float | None = None, maturity_override: int | None = None, force_count: int | None = None) -> dict[str, int]:
        """Flush any pending observations once, then reset lowest-utility mature ``SwiGLU`` units."""
        rate = self.replacement_rate if rate_override is None else require_finite_float(rate_override, "rate_override", minimum=0.0, maximum=1.0)
        maturity = self.maturity_steps if maturity_override is None else require_strict_int(maturity_override, "maturity_override", minimum=0)
        fc = None if force_count is None else require_strict_int(force_count, "force_count", minimum=0)
        if any(tr.pending_count > 0 for tr in self._trackers.values()):
            self.commit_step()
        counts: dict[str, int] = {}
        for name, tr in self._trackers.items():
            mature = torch.nonzero(tr.age >= maturity, as_tuple=False).squeeze(-1)
            n_mat = int(mature.numel())
            if n_mat == 0:
                counts[name] = 0
                continue
            if fc is not None:
                k = min(fc, n_mat)
            else:
                tr.accumulator += float(n_mat) * rate
                k = min(int(math.floor(tr.accumulator)), n_mat)
                tr.accumulator -= float(k)
            if k <= 0:
                counts[name] = 0
                continue
            ranked_u = self._bias_corrected(tr).index_select(0, mature)
            sel = mature.index_select(0, torch.topk(ranked_u, k=k, largest=False, sorted=True).indices)
            mod = tr.module
            in_std = self.init_std if self.init_std is not None else ((1.0 / math.sqrt(max(1, mod.d_model))) if self.use_mup else self.sigma_0)
            for lin in (mod.w_gate, mod.w_up):
                w = lin.weight
                w.index_copy_(0, sel.to(w.device), _randn((k, mod.d_model), w.device, w.dtype, in_std, generator))
                if lin.bias is not None:
                    lin.bias.index_fill_(0, sel.to(lin.bias.device), 0.0)
            mod.w_down.weight.index_fill_(1, sel.to(mod.w_down.weight.device), 0.0)
            if ema is not None:
                sync_specs: list[tuple[str, torch.Tensor, int, bool]] = [
                    ("w_gate.weight", mod.w_gate.weight, 0, True),
                    ("w_up.weight", mod.w_up.weight, 0, True),
                    ("w_down.weight", mod.w_down.weight, 1, False),
                ]
                for attr, b in (("w_gate.bias", mod.w_gate.bias), ("w_up.bias", mod.w_up.bias)):
                    if b is not None:
                        sync_specs.append((attr, b, 0, False))
                seen_sh: set[int] = set()
                for attr, live_p, dim, copy_live in sync_specs:
                    for pkey in tr.param_keys.get(attr, ()):
                        sh = ema.shadow.get(pkey)
                        if sh is None or id(sh) in seen_sh:
                            continue
                        seen_sh.add(id(sh))
                        if sh.shape != live_p.shape:
                            raise ValueError(f"EMA shape mismatch for {pkey!r}: {tuple(sh.shape)} != {tuple(live_p.shape)}")
                        idx_sh = sel.to(sh.device)
                        if copy_live:
                            src = live_p.detach().index_select(dim, sel.to(live_p.device)).to(device=sh.device, dtype=sh.dtype)
                            sh.index_copy_(dim, idx_sh, src)
                        else:
                            sh.index_fill_(dim, idx_sh, 0.0)
            tr.age.index_fill_(0, sel, 0)
            tr.utility.index_fill_(0, sel, 0.0)
            if optimizer is not None:
                targets = [(mod.w_gate.weight, 0), (mod.w_up.weight, 0), (mod.w_down.weight, 1)]
                targets.extend((b, 0) for b in (mod.w_gate.bias, mod.w_up.bias) if b is not None)
                for p, dim in targets:
                    if isinstance(ps := optimizer.state.get(p), dict):
                        for bk in _OPT_STATE_KEYS:
                            if isinstance(buf := ps.get(bk), torch.Tensor) and buf.ndim > dim:
                                buf.index_fill_(dim, sel.to(buf.device), 0.0)
            counts[name] = k
            self.total_replaced += k
        return counts

    def close(self) -> None:
        self._finalizer()
        _remove_hook_handles(self._handles)

    def __enter__(self) -> ContinualBackprop:
        return self

    def __exit__(self, *_exc: Any) -> None:
        self.close()

    def state_dict(self) -> dict[str, Any]:
        return {
            "replacement_rate": self.replacement_rate, "maturity_steps": self.maturity_steps,
            "utility_decay": self.utility_decay, "enabled": self.enabled, "total_replaced": self.total_replaced,
            "use_mup": self.use_mup, "sigma_0": self.sigma_0, "init_std": self.init_std,
            "trackers": {k: {"utility": tr.utility.detach().cpu().clone(), "age": tr.age.detach().cpu().clone(), "accumulator": float(tr.accumulator)} for k, tr in self._trackers.items()},
        }

    @torch.no_grad()
    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.replacement_rate = require_finite_float(state["replacement_rate"], "replacement_rate", minimum=0.0, maximum=1.0)
        self.maturity_steps = require_strict_int(state["maturity_steps"], "maturity_steps", minimum=0)
        self.utility_decay = require_finite_float(state["utility_decay"], "utility_decay", minimum=0.0, maximum=1.0, exclusive_max=True)
        self.enabled = bool(state.get("enabled", self.enabled))
        self.total_replaced = require_strict_int(state.get("total_replaced", 0), "total_replaced", minimum=0)
        self.use_mup = bool(state.get("use_mup", self.use_mup))
        self.sigma_0 = require_finite_float(state.get("sigma_0", self.sigma_0), "sigma_0", minimum=0.0, exclusive_min=True)
        raw_is = state.get("init_std", self.init_std)
        self.init_std = None if raw_is is None else require_finite_float(raw_is, "init_std", minimum=0.0)
        loaded = state.get("trackers", {})
        if not isinstance(loaded, Mapping):
            raise ValueError("ContinualBackprop state_dict['trackers'] must be a mapping")
        for k, e in loaded.items():
            if (tr := self._trackers.get(k)) is None:
                continue
            u, a = e["utility"], e["age"]
            if u.shape != (tr.d_ff,) or a.shape != (tr.d_ff,):
                raise ValueError(f"CBP shape mismatch for {k!r}: expected ({tr.d_ff},)")
            dev = tr.module.w_down.weight.device
            tr.utility = u.detach().to(dev, torch.float32).clone()
            tr.age = a.detach().to(dev, torch.long).clone()
            tr.pending_sum = torch.zeros(tr.d_ff, device=dev, dtype=torch.float32)
            tr.pending_count = 0
            tr.accumulator = float(e.get("accumulator", 0.0))


@torch.no_grad()
def apply_shrink_perturb(model: nn.Module, *, shrink_lambda: float | None = None, perturb_noise: float | None = None, cfg: EffectiveConfig | ModelConfig | PlasticityConfig | None = None, generator: torch.Generator | None = None, sigma_0: float = 0.02, use_mup: bool = False, include_frozen: bool = False) -> dict[str, float]:
    """Apply ``theta <- lambda * theta + noise * theta_init`` preserving norms, pads, delta bias, frozen & skip-init tensors."""
    ref = cfg if cfg is not None else getattr(model, "cfg", None)
    pc = _sub_cfg(ref, PlasticityConfig, "plasticity")
    lam = require_finite_float((pc.shrink_perturb_lambda if pc else 0.995) if shrink_lambda is None else shrink_lambda, "shrink_lambda", minimum=0.0, maximum=1.0, exclusive_min=True)
    noise = require_finite_float((pc.shrink_perturb_noise if pc else 0.005) if perturb_noise is None else perturb_noise, "perturb_noise", minimum=0.0)
    sig = require_finite_float(sigma_0, "sigma_0", minimum=0.0, exclusive_min=True)
    r_bar = (4.0 if ref.variant.use_adaptive_recurrence else 1.0) if isinstance(ref, EffectiveConfig) else 1.0
    resid_scale = (1.0 / math.sqrt(2.0 * max(_D.compute_effective_depth(ref.preset.encoder_layers, ref.preset.reason_sublayers, r_bar), 1.0))) if isinstance(ref, EffectiveConfig) else 1.0
    dvals = {"alpha": ref.memory.delta_alpha_init_bias, "beta": ref.memory.delta_beta_init_bias} if isinstance(ref, (EffectiveConfig, ModelConfig)) else {"alpha": _DEF_ALPHA_BIAS, "beta": _DEF_BETA_BIAS}
    seen: set[int] = set()
    skipped: set[int] = {
        id(p)
        for m in model.modules()
        if _L.should_skip_init(m)
        for p in m.parameters(recurse=True)
    }
    def _claim(p: torch.Tensor) -> bool:
        pid = id(p)
        if not p.is_floating_point() or (not include_frozen and not p.requires_grad) or _L.should_skip_init(p) or pid in seen or pid in skipped:
            return False
        seen.add(pid)
        return True
    def _pt(p: torch.Tensor, std: float) -> None:
        p.mul_(lam)
        if noise > 0.0:
            p.add_(_randn(tuple(p.shape), p.device, p.dtype, std, generator), alpha=noise)

    for m in model.modules():
        if _L.should_skip_init(m):
            continue
        role, dk = _L.get_init_role(m), _L.get_delta_bias_kind(m)
        if isinstance(m, (_L.RMSNorm, nn.LayerNorm)):
            if m.weight is not None and _claim(m.weight):
                m.weight.mul_(lam).add_(1.0 - lam)
            if isinstance(getattr(m, "bias", None), torch.Tensor) and _claim(m.bias):
                m.bias.mul_(lam)
        elif isinstance(m, nn.Embedding) and _claim(m.weight):
            _pt(m.weight, sig)
            if m.padding_idx is not None:
                m.weight[m.padding_idx].zero_()
        elif isinstance(m, (nn.Linear, nn.Conv1d)):
            if _claim(m.weight):
                fan_in = max(1, m.in_features if isinstance(m, nn.Linear) else (m.in_channels // m.groups) * m.kernel_size[0])
                base = (1.0 / math.sqrt(fan_in)) if use_mup else sig
                _pt(m.weight, base * resid_scale if role == "residual_proj" else (sig if role == "input_proj" else base))
            if m.bias is not None and _claim(m.bias):
                m.bias.mul_(lam).add_((1.0 - lam) * dvals[dk]) if (isinstance(m, nn.Linear) and dk in dvals) else m.bias.mul_(lam)
        elif isinstance(m, (nn.GRU, nn.GRUCell)):
            for pn, p in m.named_parameters(recurse=False):
                if _claim(p):
                    p.mul_(lam) if "bias" in pn else _pt(p, (1.0 / math.sqrt(max(1, p.shape[-1]))) if use_mup else sig)
        elif dk in dvals and isinstance(getattr(m, "bias", None), nn.Parameter) and _claim(m.bias):
            m.bias.mul_(lam).add_((1.0 - lam) * dvals[dk])
    for p in model.parameters():
        if _claim(p):
            _pt(p, sig) if p.ndim >= 2 else p.mul_(lam)
    return {"shrink_lambda": lam, "perturb_noise": noise, "num_tensors": float(len(seen))}


def build_optimizer(model: nn.Module, cfg: EffectiveConfig | ModelConfig | None = None, *, lr_scale: float = 1.0, use_mup: bool = False, d_base: int = 128) -> torch.optim.Optimizer:
    """Build optimizer with fair module-group LR multipliers, optional muP & WD exclusions."""
    scale = require_finite_float(lr_scale, "lr_scale", minimum=0.0, exclusive_min=True)
    eff = _L.ensure_effective_config(cfg if cfg is not None else getattr(model, "cfg", None))
    tr, base_lr = eff.training, float(eff.training.lr) * scale
    rm = {"surface_and_embed": float(tr.lr_multipliers.surface_and_embed), "recurrent_core": float(tr.lr_multipliers.recurrent_core), "halting_and_verifier": float(tr.lr_multipliers.halting_and_verifier)}
    mup = _D.build_mup_lr_multipliers(model, eff.preset.d_model, d_base=d_base, use_mup=use_mup)
    by_mod = dict(model.named_modules())
    buckets: dict[tuple[str, bool, float], list[nn.Parameter]] = {}
    all_p: list[nn.Parameter] = []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        all_p.append(p)
        role = _param_role(name)
        own = by_mod.get(name.rsplit(".", 1)[0] if "." in name else "", model)
        no_wd = tr.exclude_norm_and_bias_wd and (p.ndim < 2 or name.endswith(".bias") or isinstance(own, (nn.Embedding, _L.RMSNorm, nn.LayerNorm)))
        buckets.setdefault((role, (not no_wd) and tr.weight_decay > 0.0, round(rm[role] * float(mup.get(name, 1.0)), 12)), []).append(p)
    if not all_p:
        raise ValueError("Model has no trainable parameters")
    groups, seen_names = [], set()
    for (role, use_wd, mult), plist in buckets.items():
        gn = f"{role}_{'decay' if use_wd else 'no_decay'}"
        gn = f"{gn}_x{mult:g}" if gn in seen_names else gn
        seen_names.add(gn)
        glr = base_lr * mult
        groups.append({"params": plist, "lr": glr, "initial_lr": glr, "lr_mult": mult, "base_lr_scale": scale, "weight_decay": float(tr.weight_decay) if use_wd else 0.0, "group_name": gn})
    opt_k = tr.optimizer.strip().lower()
    fused = bool(eff.use_fused_optimizer and all(p.is_cuda and p.dtype == torch.float32 for p in all_p))
    if opt_k == "adamw":
        return torch.optim.AdamW(groups, lr=base_lr, betas=tuple(tr.betas), eps=float(tr.eps), fused=fused)
    if opt_k == "adam":
        return torch.optim.Adam(groups, lr=base_lr, betas=tuple(tr.betas), eps=float(tr.eps), fused=fused)
    if opt_k == "sgd":
        return torch.optim.SGD(groups, lr=base_lr, momentum=float(tr.betas[0]))
    raise ValueError(f"Unsupported optimizer {tr.optimizer!r}; expected 'adamw', 'adam', or 'sgd'")


class WSDScheduler:
    """Warmup-Stable-Decay / constant / cosine LR scheduler preserving per-group ratios (§4.5)."""

    def __init__(self, optimizer: torch.optim.Optimizer, *, total_steps: int, mode: str = "wsd", warmup_steps: int = 0, decay_ratio: float = 0.15, min_lr_ratio: float = 0.1, apply_initial_lr: bool = False) -> None:
        if not optimizer.param_groups:
            raise ValueError("optimizer must have at least one param group")
        mk = mode.strip().lower()
        if mk not in VALID_LR_SCHEDULES:
            raise ValueError(f"Invalid LR schedule mode {mode!r}; expected {sorted(VALID_LR_SCHEDULES)}")
        self.optimizer, self.mode = optimizer, mk
        self.total_steps = require_strict_int(total_steps, "total_steps", minimum=1)
        self.warmup_steps = require_strict_int(warmup_steps, "warmup_steps", minimum=0)
        self.decay_ratio = require_finite_float(decay_ratio, "decay_ratio", minimum=0.0, maximum=1.0, exclusive_max=True)
        self.min_lr_ratio = require_finite_float(min_lr_ratio, "min_lr_ratio", minimum=0.0, maximum=1.0)
        self.base_lrs = [float(g.get("initial_lr", g["lr"])) for g in optimizer.param_groups]
        self.current_step, self._segment_start, self._last_lrs = 0, 0, list(self.base_lrs)
        if apply_initial_lr:
            self.set_step(0)

    @classmethod
    def from_config(cls, optimizer: torch.optim.Optimizer, cfg: EffectiveConfig | ModelConfig, *, total_steps: int, mode_override: str | None = None, warmup_override: int | None = None, decay_ratio_override: float | None = None, apply_initial_lr: bool = False) -> WSDScheduler:
        tr = cfg.training
        ratio = min(max(float(tr.min_lr) / max(float(tr.lr), 1e-12), 0.0), 1.0)
        return cls(optimizer, total_steps=total_steps, mode=tr.lr_schedule if mode_override is None else mode_override, warmup_steps=tr.warmup_steps if warmup_override is None else warmup_override, decay_ratio=tr.decay_ratio if decay_ratio_override is None else decay_ratio_override, min_lr_ratio=ratio, apply_initial_lr=apply_initial_lr)

    @property
    def decay_steps(self) -> int:
        return int(math.floor(self.decay_ratio * max(0, self.total_steps - self._segment_start))) if self.mode == "wsd" else 0

    @property
    def warmup_steps_eff(self) -> int:
        span = max(0, self.total_steps - self._segment_start)
        return min(self.warmup_steps, max(0, span - self.decay_steps))

    @property
    def stable_end_step(self) -> int:
        if self.mode == "wsd":
            return self.total_steps - self.decay_steps
        return self.total_steps if self.mode == "constant" else (self._segment_start + self.warmup_steps_eff)

    @property
    def phase(self) -> str:
        s_rel, w = max(0, self.current_step - self._segment_start), self.warmup_steps_eff
        if w > 0 and s_rel < w:
            return "warmup"
        if (self.mode == "wsd" and self.decay_steps > 0 and self.current_step > self.stable_end_step) or (self.mode == "cosine" and self.current_step > self.stable_end_step):
            return "decay"
        return "stable"

    @property
    def in_stable_phase(self) -> bool:
        return self.phase == "stable"

    @property
    def is_stable_end(self) -> bool:
        return self.mode == "wsd" and self.current_step == self.stable_end_step

    def lr_factor_at(self, step: int) -> float:
        s = require_strict_int(step, "step", minimum=0)
        s_rel, w = max(0, s - self._segment_start), self.warmup_steps_eff
        if w > 0 and s_rel <= w:
            return float(s_rel) / float(w)
        if self.mode == "constant":
            return 1.0
        if self.mode == "wsd":
            if s <= self.stable_end_step:
                return 1.0
            d = self.decay_steps
            return self.min_lr_ratio if (d <= 0 or s >= self.total_steps) else (self.min_lr_ratio + (1.0 - self.min_lr_ratio) * float(self.total_steps - s) / float(d))
        if s >= self.total_steps:
            return self.min_lr_ratio
        cos_start = self._segment_start + w
        return self.min_lr_ratio + 0.5 * (1.0 - self.min_lr_ratio) * (1.0 + math.cos(math.pi * float(max(0, s - cos_start)) / float(max(1, self.total_steps - cos_start))))

    def get_lrs_at(self, step: int) -> list[float]:
        f = self.lr_factor_at(step)
        return [b * f for b in self.base_lrs]

    def get_last_lr(self) -> list[float]:
        return list(self._last_lrs)

    def set_step(self, step: int) -> float:
        lrs = self.get_lrs_at(step)
        for g, lr in zip(self.optimizer.param_groups, lrs, strict=True):
            g["lr"] = lr
        self.current_step, self._last_lrs = int(step), lrs
        return lrs[0]

    def step(self, step: int | None = None) -> float:
        return self.set_step((self.current_step + 1) if step is None else int(step))

    def resume_from_stable(self, new_total_steps: int, *, decay_ratio: float | None = None, warmup_steps: int = 0, lr_scale: float | None = None, reset_step: bool = True) -> None:
        """Resume at ``eta_max`` from an end-of-stable checkpoint without cosine reset."""
        nt = require_strict_int(new_total_steps, "new_total_steps", minimum=1)
        ws = require_strict_int(warmup_steps, "warmup_steps", minimum=0)
        if decay_ratio is not None:
            self.decay_ratio = require_finite_float(decay_ratio, "decay_ratio", minimum=0.0, maximum=1.0, exclusive_max=True)
        if lr_scale is not None:
            sc = require_finite_float(lr_scale, "lr_scale", minimum=0.0, exclusive_min=True)
            self.base_lrs = [b * sc for b in self.base_lrs]
        if reset_step:
            self.total_steps, self.warmup_steps, self._segment_start = nt, ws, 0
            self.set_step(0)
        else:
            if nt <= self.current_step:
                raise ValueError(f"new_total_steps ({nt}) must exceed current_step ({self.current_step})")
            self._segment_start, self.total_steps, self.warmup_steps = self.current_step, nt, ws
            self.set_step(self.current_step)

    def state_dict(self) -> dict[str, Any]:
        return {"mode": self.mode, "total_steps": self.total_steps, "warmup_steps": self.warmup_steps, "decay_ratio": self.decay_ratio, "min_lr_ratio": self.min_lr_ratio, "base_lrs": list(self.base_lrs), "current_step": self.current_step, "segment_start": self._segment_start, "last_lrs": list(self._last_lrs)}

    def load_state_dict(self, state: Mapping[str, Any]) -> None:
        self.mode = str(state["mode"])
        self.total_steps = require_strict_int(state["total_steps"], "total_steps", minimum=1)
        self.warmup_steps = require_strict_int(state["warmup_steps"], "warmup_steps", minimum=0)
        self.decay_ratio = require_finite_float(state["decay_ratio"], "decay_ratio", minimum=0.0, maximum=1.0, exclusive_max=True)
        self.min_lr_ratio = require_finite_float(state["min_lr_ratio"], "min_lr_ratio", minimum=0.0, maximum=1.0)
        self.base_lrs = [float(x) for x in state["base_lrs"]]
        if len(self.base_lrs) != len(self.optimizer.param_groups):
            raise ValueError(f"WSDScheduler param group mismatch: saved {len(self.base_lrs)} != {len(self.optimizer.param_groups)}")
        self.current_step = require_strict_int(state["current_step"], "current_step", minimum=0)
        self._segment_start = require_strict_int(state.get("segment_start", 0), "segment_start", minimum=0)
        self._last_lrs = [float(x) for x in state.get("last_lrs", self.get_lrs_at(self.current_step))]
        for g, lr in zip(self.optimizer.param_groups, self._last_lrs, strict=True):
            g["lr"] = lr
