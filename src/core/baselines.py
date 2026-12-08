"""Fair parameter-matched ablation matrix builders for ``B0 / B1 / B2 / M1`` (§3.8 & §4.6).

Reads boolean flags directly from ``src.config.AblationVariant`` and automatically searches
``d_ff_override`` (strictly multiples of ``16`` and strictly ``> d_model``) for ``B0/B1/B2``
so ``abs(params(variant) - params(M1)) / params(M1) <= 0.03`` across presets.
"""

from __future__ import annotations

import dataclasses
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import torch
import torch.nn as nn

from src.config import AblationVariant, EffectiveConfig, ModelConfig, get_default_model_config
from src.core.brain import BinBrain, BinCoreModel
from src.core.layers import ensure_effective_config
from src.representation.graph import Lang
from src.utils import require_strict_int

if TYPE_CHECKING:
    from src.memory.store import MemoryStore

__all__ = [
    "DEFAULT_DFF_MULTIPLE",
    "DEFAULT_MAX_BUDGET_REL_DIFF",
    "VARIANT_NAMES",
    "build_variant_brain",
    "build_variant_model",
    "count_parameters",
    "find_matched_d_ff",
    "format_budget_table",
    "measure_variant_budgets",
]

VARIANT_NAMES: tuple[str, ...] = ("B0", "B1", "B2", "M1")
VALID_COMPENSATION_SCOPES: frozenset[str] = frozenset({"core_first", "global"})
DEFAULT_MAX_BUDGET_REL_DIFF: float = 0.03
DEFAULT_DFF_MULTIPLE: int = 16
_CANONICAL_M1_VARIANT = AblationVariant(
    "Canonical M1 reference (Delta + Adaptive Recurrence + Verifier)", True, True, True
)

_MATCH_CACHE: dict[tuple[Any, ...], tuple[int, int, float]] = {}
_M1_REF_CACHE: dict[tuple[Any, ...], int] = {}


def _validate_d_ff_override(d_ff: int, d_model: int, *, step: int = DEFAULT_DFF_MULTIPLE) -> int:
    val = require_strict_int(d_ff, "d_ff_override", minimum=d_model + 1)
    if val % step != 0:
        raise ValueError(f"d_ff_override ({val}) must be a multiple of {step}")
    return val


def _round_up_multiple(val: int, step: int) -> int:
    return ((val + step - 1) // step) * step


def _structural_key(eff: EffectiveConfig) -> tuple[Any, ...]:
    p, r, st = eff.preset, eff.reasoning, eff.structure
    coda_layers = max(2, int(p.reason_sublayers))
    return (
        p.d_model, p.n_heads, p.d_head, p.d_ff, p.encoder_layers, p.reason_sublayers, coda_layers,
        p.oov_byte_dim, p.concept_vec_dim, st.max_entity_slots, r.dual_state_zy,
        r.input_injection, r.use_step_embeddings, r.norm_type, r.qk_norm,
        eff.hardware.r_max_eval, eff.memory.retrieval.max_total_facts,
    )


def _resolve_m1_effective(cfg: EffectiveConfig | ModelConfig | None, eff: EffectiveConfig) -> EffectiveConfig:
    """Always force canonical ``M1`` flags ``(True, True, True)`` to prevent cache poisoning."""
    if isinstance(cfg, ModelConfig) and "M1" in cfg.variants:
        base_m1 = ensure_effective_config(cfg, preset=eff.preset_name, variant="M1", profile=eff.profile_name)
    else:
        base_m1 = eff
    m1_var = get_default_model_config().variants.get("M1", _CANONICAL_M1_VARIANT)
    if not (m1_var.use_delta_state and m1_var.use_adaptive_recurrence and m1_var.use_verifier_head):
        m1_var = _CANONICAL_M1_VARIANT
    return dataclasses.replace(base_m1, variant_name="M1", variant=m1_var)


def _probe_param_count(
    eff: EffectiveConfig, *, d_ff_override: int | None, core_d_ff_override: int | None = None,
    unshared_reason_layers: int | None, use_active_retrieval: bool | None, use_world_model: bool,
) -> int:
    with torch.random.fork_rng(devices=[]):
        model = BinCoreModel(
            eff, d_ff_override=d_ff_override, core_d_ff_override=core_d_ff_override,
            unshared_reason_layers=unshared_reason_layers,
            use_active_retrieval=use_active_retrieval, use_world_model=use_world_model, init_model_weights=False,
        )
    return sum(int(p.numel()) for p in model.parameters())


def _reference_m1_params(
    cfg: EffectiveConfig | ModelConfig | None, eff: EffectiveConfig, *, use_world_model: bool
) -> int:
    m1_eff = _resolve_m1_effective(cfg, eff)
    v = m1_eff.variant
    coda_layers = max(2, int(m1_eff.preset.reason_sublayers))
    key = (_structural_key(m1_eff), v.use_delta_state, v.use_adaptive_recurrence, v.use_verifier_head, coda_layers, bool(use_world_model))
    cached = _M1_REF_CACHE.get(key)
    if cached is None:
        cached = _probe_param_count(
            m1_eff, d_ff_override=None, core_d_ff_override=None, unshared_reason_layers=None,
            use_active_retrieval=True, use_world_model=use_world_model,
        )
        _M1_REF_CACHE[key] = cached
    return cached


def count_parameters(module: nn.Module) -> dict[str, int]:
    """Return deduplicated parameter counts (``total``, ``trainable``, ``frozen`` + 9 groups)."""
    seen: set[int] = set()
    total = trainable = 0
    for param in module.parameters():
        pid = id(param)
        if pid in seen:
            continue
        seen.add(pid)
        n = int(param.numel())
        total += n
        if param.requires_grad:
            trainable += n
    out: dict[str, int] = {"total": total, "trainable": trainable, "frozen": total - trainable}
    if isinstance(module, BinCoreModel):
        for k, v in module.parameter_breakdown().items():
            if k != "total":
                out[k] = int(v)
    return out


def find_matched_d_ff(
    cfg: EffectiveConfig | ModelConfig | None,
    *,
    target_params: int,
    unshared_reason_layers: int | None = None,
    use_active_retrieval: bool | None = None,
    use_world_model: bool = True,
    max_rel_diff: float = DEFAULT_MAX_BUDGET_REL_DIFF,
    step: int = DEFAULT_DFF_MULTIPLE,
    strict_budget: bool = True,
    core_only: bool = False,
) -> tuple[int, int, float]:
    """Search ``d_ff`` (multiple of ``step``, strictly ``> d_model``) closest to ``target_params``."""
    eff = ensure_effective_config(cfg)
    tp = require_strict_int(target_params, "target_params", minimum=1)
    st = require_strict_int(step, "step", minimum=1)

    cache_key = (
        _structural_key(eff), eff.variant.use_delta_state, eff.variant.use_adaptive_recurrence,
        eff.variant.use_verifier_head, tp, unshared_reason_layers,
        use_active_retrieval, bool(use_world_model), st, bool(core_only),
    )
    cached = _MATCH_CACHE.get(cache_key)
    if cached is None:
        memo: dict[int, int] = {}

        def _eval(dff: int) -> int:
            if dff not in memo:
                memo[dff] = _probe_param_count(
                    eff,
                    d_ff_override=None if core_only else dff,
                    core_d_ff_override=dff if core_only else None,
                    unshared_reason_layers=unshared_reason_layers,
                    use_active_retrieval=use_active_retrieval,
                    use_world_model=use_world_model,
                )
            return memo[dff]

        min_dff = _round_up_multiple(eff.preset.d_model + 1, st)
        base_dff = max(min_dff, _round_up_multiple(eff.preset.d_ff, st))
        if _eval(min_dff) >= tp:
            lo = hi = min_dff
        elif _eval(base_dff) >= tp:
            lo, hi = min_dff, base_dff
        else:
            lo, span = base_dff, st * 4
            hi = lo + span
            while _eval(hi) < tp and hi < eff.preset.d_model * 32:
                lo, span = hi, span * 2
                hi = lo + span

        lo_i, hi_i = lo // st, hi // st
        while lo_i + 1 < hi_i:
            mid_i = (lo_i + hi_i) // 2
            if _eval(mid_i * st) < tp:
                lo_i = mid_i
            else:
                hi_i = mid_i

        cands = sorted({i * st for i in (lo_i - 1, lo_i, hi_i, hi_i + 1) if i * st >= min_dff})
        best_dff = min(cands, key=lambda d: (abs(_eval(d) - tp), abs(d - base_dff), d))
        best_cnt = _eval(best_dff)
        cached = (int(best_dff), int(best_cnt), float(abs(best_cnt - tp) / float(tp)))
        _MATCH_CACHE[cache_key] = cached

    best_dff, best_cnt, best_rel = cached
    if strict_budget and best_rel > max_rel_diff:
        raise ValueError(
            f"Cannot match {eff.preset_name}/{eff.variant_name} within {max_rel_diff:.1%}: "
            f"d_ff={best_dff} gives {best_cnt:,} vs target {tp:,} ({best_rel:.2%})"
        )
    return cached


def build_variant_model(
    cfg: EffectiveConfig | ModelConfig | None = None,
    *,
    preset: str | None = None,
    variant: str | None = None,
    profile: str | None = None,
    match_param_budget: bool = True,
    max_rel_diff: float = DEFAULT_MAX_BUDGET_REL_DIFF,
    strict_budget: bool = True,
    d_ff_override: int | None = None,
    core_d_ff_override: int | None = None,
    compensation_scope: str = "core_first",
    unshared_reason_layers: int | None = None,
    use_active_retrieval: bool | None = None,
    use_world_model: bool = True,
    use_mup: bool = False,
    d_base: int = 128,
    beta_scale_override: float | None = None,
) -> BinCoreModel:
    """Build a ``BinCoreModel`` for ``B0 / B1 / B2 / M1`` with optional fair budget matching."""
    if compensation_scope not in VALID_COMPENSATION_SCOPES:
        raise ValueError(f"compensation_scope must be in {sorted(VALID_COMPENSATION_SCOPES)}, got {compensation_scope!r}")
    eff = ensure_effective_config(cfg, preset=preset, variant=variant, profile=profile)
    active_ret = eff.variant.use_adaptive_recurrence if use_active_retrieval is None else bool(use_active_retrieval)
    ref_m1 = _reference_m1_params(cfg, eff, use_world_model=use_world_model)
    is_canonical_m1 = (
        eff.variant.use_delta_state and eff.variant.use_adaptive_recurrence
        and eff.variant.use_verifier_head and active_ret and unshared_reason_layers is None
    )

    resolved_dff: int | None = None
    resolved_core_dff: int | None = None
    if d_ff_override is not None or core_d_ff_override is not None:
        resolved_dff = None if d_ff_override is None else _validate_d_ff_override(d_ff_override, eff.preset.d_model)
        resolved_core_dff = None if core_d_ff_override is None else _validate_d_ff_override(core_d_ff_override, eff.preset.d_model)
    elif match_param_budget and not is_canonical_m1:
        if compensation_scope == "core_first":
            cdff, _, crel = find_matched_d_ff(
                eff, target_params=ref_m1, unshared_reason_layers=unshared_reason_layers,
                use_active_retrieval=active_ret, use_world_model=use_world_model,
                max_rel_diff=max_rel_diff, strict_budget=False, core_only=True,
            )
            if crel <= max_rel_diff and cdff <= eff.preset.d_model * 8:
                resolved_core_dff = cdff
            else:
                resolved_dff, _, _ = find_matched_d_ff(
                    eff, target_params=ref_m1, unshared_reason_layers=unshared_reason_layers,
                    use_active_retrieval=active_ret, use_world_model=use_world_model,
                    max_rel_diff=max_rel_diff, strict_budget=strict_budget, core_only=False,
                )
        else:
            resolved_dff, _, _ = find_matched_d_ff(
                eff, target_params=ref_m1, unshared_reason_layers=unshared_reason_layers,
                use_active_retrieval=active_ret, use_world_model=use_world_model,
                max_rel_diff=max_rel_diff, strict_budget=strict_budget, core_only=False,
            )

    model = BinCoreModel(
        eff, d_ff_override=resolved_dff, core_d_ff_override=resolved_core_dff,
        unshared_reason_layers=unshared_reason_layers, use_active_retrieval=active_ret,
        use_world_model=use_world_model, use_mup=use_mup, d_base=d_base,
        beta_scale_override=beta_scale_override,
    )
    model.reference_m1_params = ref_m1  # type: ignore[attr-defined]
    model.matched_param_budget = bool(match_param_budget and d_ff_override is None and core_d_ff_override is None)  # type: ignore[attr-defined]
    return model


def build_variant_brain(
    cfg: EffectiveConfig | ModelConfig | None = None,
    *,
    preset: str | None = None,
    variant: str | None = None,
    profile: str | None = None,
    store: MemoryStore | None = None,
    device: torch.device | str | None = None,
    match_param_budget: bool = True,
    max_rel_diff: float = DEFAULT_MAX_BUDGET_REL_DIFF,
    strict_budget: bool = True,
    d_ff_override: int | None = None,
    unshared_reason_layers: int | None = None,
    use_active_retrieval: bool | None = None,
    use_world_model: bool = True,
    use_mup: bool = False,
    d_base: int = 128,
    beta_scale_override: float | None = None,
    session_id: str | None = None,
    conformal_q_hat: float | None = None,
    force_no_abstain: bool = False,
    default_target_lang: Lang | None = None,
) -> BinBrain:
    """Build a ready-to-run ``BinBrain`` wrapping a budget-matched variant ``BinCoreModel``."""
    model = build_variant_model(
        cfg, preset=preset, variant=variant, profile=profile, match_param_budget=match_param_budget,
        max_rel_diff=max_rel_diff, strict_budget=strict_budget, d_ff_override=d_ff_override,
        unshared_reason_layers=unshared_reason_layers, use_active_retrieval=use_active_retrieval,
        use_world_model=use_world_model, use_mup=use_mup, d_base=d_base, beta_scale_override=beta_scale_override,
    )
    return BinBrain(
        model, store=store, device=device, session_id=session_id,
        conformal_q_hat=conformal_q_hat, force_no_abstain=force_no_abstain, default_target_lang=default_target_lang,
    )


def measure_variant_budgets(
    presets: Sequence[str] = ("bin-nano", "bin-base"),
    variants: Sequence[str] = VARIANT_NAMES,
    *,
    cfg: EffectiveConfig | ModelConfig | None = None,
    profile: str = "cpu-debug",
    match_param_budget: bool = True,
    max_rel_diff: float = DEFAULT_MAX_BUDGET_REL_DIFF,
    strict_budget: bool = False,
    use_world_model: bool = True,
) -> dict[str, dict[str, Any]]:
    """Measure exact ``sum(p.numel())`` and relative deltas vs ``M1`` across presets & variants."""
    report: dict[str, dict[str, Any]] = {}
    for preset_name in presets:
        m1_eff = ensure_effective_config(cfg, preset=preset_name, variant="M1", profile=profile)
        m1_params = _reference_m1_params(cfg, m1_eff, use_world_model=use_world_model)
        per_variant: dict[str, Any] = {}
        for var_name in variants:
            model = build_variant_model(
                cfg, preset=preset_name, variant=var_name, profile=profile,
                match_param_budget=match_param_budget, max_rel_diff=max_rel_diff,
                strict_budget=strict_budget, use_world_model=use_world_model,
            )
            breakdown = model.parameter_breakdown()
            total = breakdown["total"]
            delta = total - m1_params
            rel_diff = abs(delta) / float(m1_params)
            per_variant[var_name] = {
                "params": total,
                "trainable": sum(int(p.numel()) for p in model.parameters() if p.requires_grad),
                "m1_params": m1_params, "delta": delta, "rel_diff": rel_diff,
                "within_3pct": rel_diff <= DEFAULT_MAX_BUDGET_REL_DIFF,
                "d_model": model.cfg.preset.d_model, "base_d_ff": model.cfg.preset.d_ff, "d_ff_used": model.d_ff_used,
                "use_delta_state": model.use_delta_state, "use_adaptive_recurrence": model.use_adaptive_recurrence,
                "use_verifier_head": model.use_verifier_head, "use_active_retrieval": model.use_active_retrieval,
                "breakdown": breakdown,
            }
        report[preset_name] = per_variant
    return report


def format_budget_table(
    budgets: Mapping[str, Mapping[str, Any]] | None = None,
    *,
    presets: Sequence[str] = ("bin-nano", "bin-base"),
    variants: Sequence[str] = VARIANT_NAMES,
    match_param_budget: bool = True,
) -> str:
    """Format a compact aligned Markdown table comparing variant parameter budgets."""
    data = measure_variant_budgets(presets=presets, variants=variants, match_param_budget=match_param_budget) if budgets is None else budgets
    rows = [
        "| Preset     | Var | d_model | d_ff |     Params |  Delta vs M1 |  % Diff | Flags (D/R/V) | <=3% |",
        "| :--------- | :-- | ------: | ---: | ---------: | -----------: | ------: | :-----------: | :--: |",
    ]
    for preset_name, vmap in data.items():
        for var_name, info in vmap.items():
            flags = f"{'D' if info['use_delta_state'] else '-'}/{'R' if info['use_adaptive_recurrence'] else '-'}/{'V' if info['use_verifier_head'] else '-'}"
            ok = "OK" if info["within_3pct"] else "FAIL"
            rows.append(
                f"| {preset_name:<10} | {var_name:<3} | {info['d_model']:>7d} | {info['d_ff_used']:>4d} | "
                f"{info['params']:>10,d} | {info['delta']:>+12,d} | {info['rel_diff'] * 100:>6.2f}% | "
                f"    {flags}     | {ok:<4} |"
            )
    return "\n".join(rows)
