"""Split Conformal Prediction and epistemic calibration metrics (`§4.4(8)`).

Implements distribution-free finite-sample conformal calibration (Angelopoulos & Bates, 2021)
alongside ECE, Brier score, and AURC. All symbols are re-exported by `src.learning.losses`.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F

from src.utils import require_finite_float, require_strict_int

ArrayLike = torch.Tensor | np.ndarray | Sequence[Any]

__all__ = [
    "ConformalSetOutput", "apply_temperature_scaling", "calibrate_threshold", "compute_aurc",
    "compute_brier", "compute_conformal_coverage", "compute_ece", "conformal_predict_set",
    "fit_temperature_scaler", "nonconformity_scores", "probs_to_logits",
]


def _to_tensor(data: ArrayLike, *, dtype: torch.dtype) -> torch.Tensor:
    if isinstance(data, torch.Tensor):
        return data.detach().to(dtype=dtype)
    if isinstance(data, np.ndarray):
        return torch.from_numpy(np.asarray(data)).to(dtype=dtype)
    return torch.as_tensor(data, dtype=dtype)


def _to_index_tensor(
    data: ArrayLike, *, name: str, device: torch.device, allow_bool: bool = False
) -> torch.Tensor:
    """Convert discrete class indices without silent float truncation (reject float/complex)."""
    if isinstance(data, torch.Tensor):
        raw = data.detach()
    elif isinstance(data, np.ndarray):
        raw = torch.from_numpy(np.asarray(data))
    else:
        raw = torch.as_tensor(data)
        if raw.numel() == 0:
            return raw.to(device=device, dtype=torch.long)
    if raw.dtype.is_floating_point or raw.dtype.is_complex:
        raise ValueError(f"{name} must have integer dtype (no float truncation), got {raw.dtype}")
    if raw.dtype == torch.bool and not allow_bool:
        raise ValueError(f"{name} must have integer dtype, got {raw.dtype}")
    return raw.to(device=device, dtype=torch.long)


def _check_finite(tensor: torch.Tensor, name: str) -> None:
    if tensor.numel() > 0 and not bool(torch.isfinite(tensor).all().item()):
        raise ValueError(f"{name} contains NaN or Inf values")


@dataclass(frozen=True)
class ConformalSetOutput:
    """Prediction-set output of :func:`conformal_predict_set`."""

    mask: torch.Tensor  # [..., C] bool (True iff 1 - p <= q_hat)
    set_sizes: torch.Tensor  # [...] int64
    decisions: tuple[str, ...]  # 0 -> "abstain", 1 -> "answer", >1 -> "clarify"
    q_hat: float


def nonconformity_scores(
    probs: ArrayLike, targets: ArrayLike, *, mask: ArrayLike | None = None
) -> torch.Tensor:
    """Compute ``s_i = 1 - p_hat(y_i | x_i)`` in ``float32`` for 2D multiclass or 1D binary probs."""
    p = _to_tensor(probs, dtype=torch.float32)
    if p.ndim not in (1, 2):
        raise ValueError(f"probs expected 1D [N] or 2D [N, C], got shape {tuple(p.shape)}")
    n = int(p.shape[0])
    if p.ndim == 2:
        c = int(p.shape[1])
        if c < 1:
            raise ValueError(f"probs must have at least 1 class, got shape {tuple(p.shape)}")
        t = _to_index_tensor(targets, name="targets", device=p.device, allow_bool=(c == 2))
        if t.shape != (n,):
            raise ValueError(f"targets expected shape {(n,)}, got {tuple(t.shape)}")
        if mask is not None:
            m = _to_tensor(mask, dtype=torch.bool).to(device=p.device)
            if m.shape != (n,):
                raise ValueError(f"mask expected shape {(n,)}, got {tuple(m.shape)}")
            p, t = p[m], t[m]
        if p.shape[0] == 0:
            return torch.empty((0,), device=p.device, dtype=torch.float32)
        _check_finite(p, "probs")
        if bool(((t < 0) | (t >= c)).any().item()):
            raise ValueError(f"targets out of range [0, {c - 1}]")
        return 1.0 - p.gather(dim=-1, index=t.unsqueeze(-1)).squeeze(-1)

    t_f = _to_tensor(targets, dtype=torch.float32).to(device=p.device)
    if t_f.shape != (n,):
        raise ValueError(f"targets expected shape {(n,)}, got {tuple(t_f.shape)}")
    if mask is not None:
        m = _to_tensor(mask, dtype=torch.bool).to(device=p.device)
        if m.shape != (n,):
            raise ValueError(f"mask expected shape {(n,)}, got {tuple(m.shape)}")
        p, t_f = p[m], t_f[m]
    if p.shape[0] == 0:
        return torch.empty((0,), device=p.device, dtype=torch.float32)
    _check_finite(p, "probs")
    _check_finite(t_f, "targets")
    return 1.0 - torch.where(t_f > 0.5, p, 1.0 - p)


def calibrate_threshold(scores: ArrayLike, alpha: float = 0.05) -> float:
    """Exact finite-sample conformal quantile ``k = ceil((n + 1) * (1 - alpha))`` (`§4.4(8)`)."""
    alpha_f = require_finite_float(alpha, "alpha", minimum=0.0, maximum=1.0, exclusive_min=True, exclusive_max=True)
    s = _to_tensor(scores, dtype=torch.float32).reshape(-1)
    _check_finite(s, "scores")
    n = int(s.numel())
    k = int(math.ceil(Decimal(n + 1) * (Decimal(1) - Decimal(str(alpha_f)))))
    if k <= 0:
        return 0.0
    if k > n:
        return 1.0 if (n == 0 or bool((s <= 1.0).all().item())) else float("inf")
    return float(torch.sort(s)[0][k - 1].item())


def conformal_predict_set(probs: ArrayLike, q_hat: float) -> ConformalSetOutput:
    """Build prediction sets ``C(x) = {y : 1 - p_hat(y | x) <= q_hat}`` and selective decisions."""
    q_f = require_finite_float(q_hat, "q_hat")
    p = _to_tensor(probs, dtype=torch.float32)
    if p.ndim < 1 or p.shape[-1] < 1:
        raise ValueError(f"probs expected shape [..., C] with C >= 1, got {tuple(p.shape)}")
    _check_finite(p, "probs")
    mask = (1.0 - p) <= q_f
    set_sizes = mask.sum(dim=-1, dtype=torch.int64)
    decisions = tuple("abstain" if s == 0 else ("answer" if s == 1 else "clarify") for s in set_sizes.reshape(-1).tolist())
    return ConformalSetOutput(mask=mask, set_sizes=set_sizes, decisions=decisions, q_hat=q_f)


def compute_ece(probs_or_conf: ArrayLike, labels_or_correct: ArrayLike, *, n_bins: int = 15) -> float:
    """Expected Calibration Error ``sum_m (|B_m|/N) * |acc(B_m) - conf(B_m)|`` (`§4.4(8)`)."""
    n_bins_i = require_strict_int(n_bins, "n_bins", minimum=1)
    x = _to_tensor(probs_or_conf, dtype=torch.float32)
    if x.ndim == 2:
        n, c = int(x.shape[0]), int(x.shape[1])
        if n == 0:
            return 0.0
        _check_finite(x, "probs_or_conf")
        labels = _to_index_tensor(labels_or_correct, name="labels_or_correct", device=x.device, allow_bool=(c == 2))
        if labels.shape != (n,):
            raise ValueError(f"labels expected shape {(n,)}, got {tuple(labels.shape)}")
        if bool(((labels < 0) | (labels >= c)).any().item()):
            raise ValueError(f"labels out of range [0, {c - 1}]")
        conf, preds = x.max(dim=-1)
        correct = (preds == labels).float()
    elif x.ndim == 1:
        n = int(x.shape[0])
        if n == 0:
            return 0.0
        _check_finite(x, "probs_or_conf")
        correct = _to_tensor(labels_or_correct, dtype=torch.float32).to(device=x.device)
        if correct.shape != (n,):
            raise ValueError(f"correct expected shape {(n,)}, got {tuple(correct.shape)}")
        _check_finite(correct, "labels_or_correct")
        conf = x
    else:
        raise ValueError(f"probs_or_conf expected 1D or 2D, got shape {tuple(x.shape)}")

    conf = conf.clamp(0.0, 1.0)
    edges = torch.linspace(0.0, 1.0, steps=n_bins_i + 1, device=conf.device, dtype=torch.float32)
    ece, n_f = 0.0, float(conf.numel())
    for i in range(n_bins_i):
        in_bin = (conf >= edges[i]) & (conf <= edges[i + 1]) if i == 0 else (conf > edges[i]) & (conf <= edges[i + 1])
        cnt = int(in_bin.sum().item())
        if cnt > 0:
            ece += (cnt / n_f) * abs(float(correct[in_bin].mean().item()) - float(conf[in_bin].mean().item()))
    return float(ece)


def compute_brier(probs: ArrayLike, targets: ArrayLike) -> float:
    """Brier score for binary ``[N]`` (``[0, 1]``) or multiclass ``[N, C]`` (``[0, 2]``)."""
    p = _to_tensor(probs, dtype=torch.float32)
    if p.ndim == 1:
        if p.shape[0] == 0:
            return 0.0
        t = _to_tensor(targets, dtype=torch.float32).to(device=p.device)
        if t.shape != p.shape:
            raise ValueError(f"targets expected shape {tuple(p.shape)}, got {tuple(t.shape)}")
        _check_finite(p, "probs")
        _check_finite(t, "targets")
        return float((p - t).pow(2).mean().item())
    if p.ndim == 2:
        n, c = int(p.shape[0]), int(p.shape[1])
        if n == 0:
            return 0.0
        _check_finite(p, "probs")
        t_raw = targets.detach().to(device=p.device) if isinstance(targets, torch.Tensor) else torch.as_tensor(targets, device=p.device)
        if t_raw.ndim == 1:
            if t_raw.shape != (n,):
                raise ValueError(f"targets expected shape {(n,)}, got {tuple(t_raw.shape)}")
            t_idx = _to_index_tensor(targets, name="targets", device=p.device, allow_bool=(c == 2))
            if bool(((t_idx < 0) | (t_idx >= c)).any().item()):
                raise ValueError(f"targets out of range [0, {c - 1}]")
            y = F.one_hot(t_idx, num_classes=c).float()
        elif t_raw.shape == (n, c):
            y = t_raw.float()
            _check_finite(y, "targets")
        else:
            raise ValueError(f"targets expected shape {(n,)} or {(n, c)}, got {tuple(t_raw.shape)}")
        return float((p - y).pow(2).sum(dim=-1).mean().item())
    raise ValueError(f"probs expected 1D [N] or 2D [N, C], got shape {tuple(p.shape)}")


def compute_aurc(confidences: ArrayLike, correct: ArrayLike) -> float:
    """Area Under Risk-Coverage curve (tie-invariant discrete average risk; lower is better)."""
    conf = _to_tensor(confidences, dtype=torch.float32).reshape(-1)
    corr = _to_tensor(correct, dtype=torch.float32).to(device=conf.device).reshape(-1)
    if conf.shape != corr.shape:
        raise ValueError(f"confidences {tuple(conf.shape)} != correct {tuple(corr.shape)}")
    n = int(conf.numel())
    if n == 0:
        return 0.0
    _check_finite(conf, "confidences")
    _check_finite(corr, "correct")
    order = torch.argsort(conf, descending=True, stable=True)
    c_s, y_s = conf[order], corr[order]
    _, inv, counts = torch.unique_consecutive(c_s, return_inverse=True, return_counts=True)
    group_ends = torch.cumsum(counts, dim=0) - 1
    csum = torch.cumsum(y_s.to(dtype=torch.float64), dim=0)
    prev = torch.cat([torch.zeros((1,), device=conf.device, dtype=torch.float64), csum[group_ends[:-1]]])
    group_means = ((csum[group_ends] - prev) / counts.to(dtype=torch.float64)).to(dtype=torch.float32)
    y_avg = torch.where(counts[inv] > 1, group_means[inv], y_s)
    ranks = torch.arange(1, n + 1, device=conf.device, dtype=torch.float32)
    return float((torch.cumsum(1.0 - y_avg, dim=0) / ranks).mean().item())


def compute_conformal_coverage(probs: ArrayLike, targets: ArrayLike, q_hat: float) -> dict[str, float]:
    """Evaluate empirical conformal coverage, set size, and abstain/singleton/clarify rates."""
    q_f = require_finite_float(q_hat, "q_hat")
    p = _to_tensor(probs, dtype=torch.float32)
    was_1d = p.ndim == 1
    if was_1d:
        p = torch.stack([1.0 - p, p], dim=-1)
    if p.ndim != 2:
        raise ValueError(f"probs expected 1D [N] or 2D [N, C], got shape {tuple(p.shape)}")
    n, c = int(p.shape[0]), int(p.shape[1])
    t = _to_index_tensor(targets, name="targets", device=p.device, allow_bool=(was_1d or c == 2))
    if t.shape != (n,):
        raise ValueError(f"targets expected shape {(n,)}, got {tuple(t.shape)}")
    if n == 0:
        return {"coverage": 0.0, "avg_set_size": 0.0, "abstain_rate": 0.0, "singleton_rate": 0.0, "clarify_rate": 0.0}
    if bool(((t < 0) | (t >= c)).any().item()):
        raise ValueError(f"targets out of range [0, {c - 1}]")
    out = conformal_predict_set(p, q_f)
    covered = out.mask.gather(dim=-1, index=t.unsqueeze(-1)).squeeze(-1)
    sz = out.set_sizes
    return {
        "coverage": float(covered.float().mean().item()),
        "avg_set_size": float(sz.float().mean().item()),
        "abstain_rate": float((sz == 0).float().mean().item()),
        "singleton_rate": float((sz == 1).float().mean().item()),
        "clarify_rate": float((sz > 1).float().mean().item()),
    }


def _validate_temperatures(
    temperatures: float | Sequence[float] | torch.Tensor | np.ndarray,
    *,
    device: torch.device,
) -> torch.Tensor:
    """Validate strictly positive finite scalar or 1D per-head temperatures (rejects bool)."""
    if isinstance(temperatures, bool):
        raise ValueError("temperatures must be finite float(s) > 0, got bool")
    if isinstance(temperatures, (int, float)):
        t_val = require_finite_float(float(temperatures), "temperatures", minimum=0.0, exclusive_min=True)
        return torch.tensor(t_val, device=device, dtype=torch.float32)
    if isinstance(temperatures, torch.Tensor):
        if temperatures.dtype == torch.bool or temperatures.is_complex():
            raise ValueError(f"temperatures must be real numeric, got {temperatures.dtype}")
        t = temperatures.detach().to(device=device, dtype=torch.float32)
    elif isinstance(temperatures, np.ndarray):
        if temperatures.dtype == np.bool_ or np.iscomplexobj(temperatures):
            raise ValueError(f"temperatures must be real numeric, got {temperatures.dtype}")
        t = torch.from_numpy(np.asarray(temperatures)).to(device=device, dtype=torch.float32)
    elif isinstance(temperatures, Sequence) and not isinstance(temperatures, (str, bytes)):
        vals = [
            require_finite_float(
                float(v) if not isinstance(v, bool) else float("nan"),
                f"temperatures[{i}]",
                minimum=0.0,
                exclusive_min=True,
            )
            for i, v in enumerate(temperatures)
        ]
        if not vals:
            raise ValueError("temperatures sequence must be non-empty")
        return torch.tensor(vals, device=device, dtype=torch.float32)
    else:
        raise TypeError(f"Unsupported temperatures type: {type(temperatures).__name__}")
    if t.ndim not in (0, 1) or t.numel() == 0:
        raise ValueError(f"temperatures must be scalar or non-empty 1D, got shape {tuple(t.shape)}")
    _check_finite(t, "temperatures")
    if bool((t <= 0.0).any().item()):
        raise ValueError("temperatures must all be strictly > 0")
    return t


def probs_to_logits(probs: ArrayLike, *, eps: float = 1e-6) -> torch.Tensor:
    """Safe clamped inverse-sigmoid ``logit(clamp(probs, eps, 1 - eps))`` in ``float32``."""
    eps_f = require_finite_float(eps, "eps", minimum=0.0, maximum=0.5, exclusive_min=True, exclusive_max=True)
    p = _to_tensor(probs, dtype=torch.float32)
    _check_finite(p, "probs")
    if p.numel() == 0:
        return p.clone()
    return torch.logit(p.clamp(min=eps_f, max=1.0 - eps_f))


def apply_temperature_scaling(
    logits_or_probs: ArrayLike,
    temperatures: float | Sequence[float] | torch.Tensor,
    *,
    from_logits: bool = True,
    eps: float = 1e-6,
) -> torch.Tensor:
    """Return temperature-scaled binary probabilities ``sigmoid(logits / T)`` in ``[0, 1]``."""
    if not isinstance(from_logits, bool):
        raise TypeError(f"from_logits must be bool, got {type(from_logits).__name__}")
    raw = _to_tensor(logits_or_probs, dtype=torch.float32)
    _check_finite(raw, "logits_or_probs")
    logits = raw if from_logits else probs_to_logits(raw, eps=eps)
    temp = _validate_temperatures(temperatures, device=logits.device)
    if temp.ndim == 0 or temp.numel() == 1:
        scale = temp.reshape(())
    else:
        c = int(temp.numel())
        if logits.ndim < 1 or int(logits.shape[-1]) != c:
            raise ValueError(
                f"temperatures length {c} does not match last dimension of shape {tuple(logits.shape)}"
            )
        scale = temp.view(*([1] * (logits.ndim - 1)), c)
    return torch.sigmoid(logits / scale)


def _fit_1d_inv_temp(
    z: torch.Tensor, y: torch.Tensor, *, s_lo: float, s_hi: float, max_iter: int, lr: float
) -> float:
    """Minimize strictly convex ``mean(BCEWithLogits(s * z, y))`` over ``s = 1 / T in [s_lo, s_hi]``."""
    def _nll(s_val: float) -> float:
        sz = z * s_val
        return float((F.softplus(sz) - y * sz).mean().item())

    if s_hi <= s_lo + 1e-15:
        return s_lo

    grid = torch.exp(torch.linspace(math.log(s_lo), math.log(s_hi), steps=65, device=z.device, dtype=torch.float64))
    has_one = s_lo <= 1.0 <= s_hi
    if has_one:
        grid = torch.sort(torch.cat([grid, torch.tensor([1.0], device=z.device, dtype=torch.float64)])).values
    sz_all = grid.unsqueeze(1) * z.unsqueeze(0)
    losses = (F.softplus(sz_all) - y.unsqueeze(0) * sz_all).mean(dim=1)
    best_idx = int(torch.argmin(losses).item())
    s_cur = float(grid[best_idx].item())
    f_cur = float(losses[best_idx].item())

    # Damped Newton with monotone backtracking line search in exact float64.
    damp = max(1e-12, float(lr) * 1e-6)
    for _ in range(max_iter):
        sz = z * s_cur
        p = torch.sigmoid(sz)
        grad = float(((p - y) * z).mean().item())
        if abs(grad) <= 1e-12:
            break
        if (s_cur <= s_lo + 1e-15 and grad > 0.0) or (s_cur >= s_hi - 1e-15 and grad < 0.0):
            break
        hess = float((p * (1.0 - p) * (z * z)).mean().item())
        step = -grad / (hess + damp) if hess > 1e-14 else (-float(lr) * (1.0 if grad > 0.0 else -1.0) * s_cur)
        alpha_ls = 1.0
        improved = False
        while alpha_ls >= 1e-6:
            s_try = min(s_hi, max(s_lo, s_cur + alpha_ls * step))
            if abs(s_try - s_cur) <= 1e-15:
                break
            f_try = _nll(s_try)
            if f_try < f_cur:
                s_cur, f_cur, improved = s_try, f_try, True
                break
            alpha_ls *= 0.5
        if not improved:
            break

    # Final tie-break: keep exact T=1.0 (s=1.0) if no strictly better NLL was achieved.
    if has_one and _nll(1.0) <= f_cur + 1e-15:
        return 1.0
    return s_cur


def fit_temperature_scaler(
    logits_or_probs: ArrayLike,
    targets: ArrayLike,
    *,
    from_logits: bool = True,
    min_temp: float = 0.05,
    max_temp: float = 20.0,
    max_iter: int = 80,
    lr: float = 0.1,
    mask: ArrayLike | None = None,
    eps: float = 1e-6,
) -> tuple[float, ...]:
    """Fit per-head scalar temperature ``T_h > 0`` minimizing binary NLL via convex 1D optimization.

    Accepts ``[N]`` (returns 1-tuple) or ``[N, H]`` (e.g. ``[N, 3]`` for ``VerifierHead`` -> 3-tuple).
    Returns ``1.0`` for any head with ``< 2`` valid samples, constant labels, or all-zero logits.
    """
    if not isinstance(from_logits, bool):
        raise TypeError(f"from_logits must be bool, got {type(from_logits).__name__}")
    t_min = require_finite_float(min_temp, "min_temp", minimum=0.0, exclusive_min=True)
    t_max = require_finite_float(max_temp, "max_temp", minimum=t_min)
    max_it = require_strict_int(max_iter, "max_iter", minimum=1)
    lr_f = require_finite_float(lr, "lr", minimum=0.0, exclusive_min=True)

    raw = _to_tensor(logits_or_probs, dtype=torch.float32)
    if raw.ndim not in (1, 2):
        raise ValueError(f"logits_or_probs expected 1D [N] or 2D [N, H], got shape {tuple(raw.shape)}")
    tgt_raw = _to_tensor(targets, dtype=torch.float32).to(device=raw.device)
    if tgt_raw.shape != raw.shape:
        raise ValueError(f"targets expected shape {tuple(raw.shape)}, got {tuple(tgt_raw.shape)}")

    was_1d = raw.ndim == 1
    x2 = raw.unsqueeze(-1) if was_1d else raw
    y2 = tgt_raw.unsqueeze(-1) if was_1d else tgt_raw
    n, h_dim = int(x2.shape[0]), int(x2.shape[1])
    if h_dim < 1:
        raise ValueError(f"logits_or_probs must have at least 1 head, got shape {tuple(raw.shape)}")

    if mask is not None:
        m_raw = _to_tensor(mask, dtype=torch.bool).to(device=x2.device)
        if m_raw.shape == (n,):
            m2 = m_raw.unsqueeze(-1).expand(n, h_dim)
        elif not was_1d and m_raw.shape == (n, h_dim):
            m2 = m_raw
        else:
            raise ValueError(f"mask expected shape {(n,)} or {(n, h_dim)}, got {tuple(m_raw.shape)}")
    else:
        m2 = torch.ones((n, h_dim), device=x2.device, dtype=torch.bool)

    s_lo, s_hi = 1.0 / t_max, 1.0 / t_min
    default_t = 1.0 if (t_min <= 1.0 <= t_max) else float(math.sqrt(t_min * t_max))
    temps: list[float] = []
    for h in range(h_dim):
        mh = m2[:, h]
        xh, yh = x2[:, h][mh], y2[:, h][mh]
        _check_finite(xh, f"logits_or_probs[:, {h}]")
        _check_finite(yh, f"targets[:, {h}]")
        if int(xh.numel()) < 2:
            temps.append(1.0)
            continue
        if bool(((yh < 0.0) | (yh > 1.0)).any().item()):
            raise ValueError(f"targets[:, {h}] must lie in [0, 1]")
        zh = (xh if from_logits else probs_to_logits(xh, eps=eps)).to(dtype=torch.float64)
        yf = yh.to(dtype=torch.float64)
        if float((yf.max() - yf.min()).item()) <= 1e-12 or float(zh.abs().max().item()) <= 1e-12:
            temps.append(1.0)
            continue
        s_opt = _fit_1d_inv_temp(zh, yf, s_lo=s_lo, s_hi=s_hi, max_iter=max_it, lr=lr_f)
        t_opt = min(t_max, max(t_min, 1.0 / s_opt)) if s_opt > 0.0 else default_t
        temps.append(float(t_opt))
    return tuple(temps)
