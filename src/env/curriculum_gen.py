"""Backward-compatible facade re-exporting :mod:`src.env.curriculum` public symbols.

The implementation was split into cohesive submodules under ``src/env/curriculum/``:
``catalogs``, ``models``, ``audit``, ``variations``, ``levels``, ``mlc``, and ``bundle``.
"""

from __future__ import annotations

from src.env.curriculum import (
    CROSS_LINGUAL_DIRECTIONS,
    DEFAULT_CALIBRATION_SIZE,
    DEFAULT_EVAL_ID_COUNTS,
    DEFAULT_NATURAL_VARIATION_RATE,
    DEFAULT_TRAIN_COUNTS,
    DEFAULT_UNKNOWN_BOUNDS,
    DEFAULT_UNKNOWN_RATE,
    DEFAULT_VARIATION_BOUNDS,
    VALID_LEVELS,
    VARIATION_TYPES,
    BilingualPair,
    ContextTurn,
    CurriculumBundle,
    CurriculumExample,
    CurriculumGenerator,
    CurriculumSplit,
    MLCEpisode,
    NonceLexeme,
    SplitAuditReport,
    apply_partial_unaccented_vi,
    has_unrendered_placeholder,
    verify_split_disjointness,
)

__all__ = [
    "BilingualPair",
    "CROSS_LINGUAL_DIRECTIONS",
    "ContextTurn",
    "CurriculumBundle",
    "CurriculumExample",
    "CurriculumGenerator",
    "CurriculumSplit",
    "DEFAULT_CALIBRATION_SIZE",
    "DEFAULT_EVAL_ID_COUNTS",
    "DEFAULT_NATURAL_VARIATION_RATE",
    "DEFAULT_TRAIN_COUNTS",
    "DEFAULT_UNKNOWN_BOUNDS",
    "DEFAULT_UNKNOWN_RATE",
    "DEFAULT_VARIATION_BOUNDS",
    "MLCEpisode",
    "NonceLexeme",
    "SplitAuditReport",
    "VALID_LEVELS",
    "VARIATION_TYPES",
    "apply_partial_unaccented_vi",
    "has_unrendered_placeholder",
    "verify_split_disjointness",
]
