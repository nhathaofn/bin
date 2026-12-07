"""Bilingual EN-VI Curriculum Generator package (Milestone M2)."""

from __future__ import annotations

from src.env.curriculum.audit import verify_split_disjointness
from src.env.curriculum.bundle import CurriculumGenerator
from src.env.curriculum.catalogs import (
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
)
from src.env.curriculum.models import (
    BilingualPair,
    ContextTurn,
    CurriculumBundle,
    CurriculumExample,
    CurriculumSplit,
    MLCEpisode,
    NonceLexeme,
    SplitAuditReport,
    apply_partial_unaccented_vi,
    has_unrendered_placeholder,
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
