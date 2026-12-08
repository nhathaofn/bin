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
    "ConformalSetOutput", "calibrate_threshold", "compute_aurc", "compute_brier",
    "compute_conformal_coverage", "compute_ece", "conformal_predict_set", "nonconformity_scores",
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
