"""Seed-grounded Mini-World ontology catalogs, enums, and identifier helpers.

All concept IDs are grounded strictly in ``data/seed/concepts.json``.
Shared across :mod:`src.env.world` and :mod:`src.env.curriculum`.
"""

from __future__ import annotations

import functools
import json
import pathlib
from enum import StrEnum
from typing import Any

from src.config import load_paths_config
from src.representation.graph import EdgeType, is_arbitrary_var_name

__all__ = [
    "AVAILABLE_ACTIONS",
    "CORE_ACTIONS",
    "EntityKind",
    "HEAVY_CONTAINER_CONCEPTS",
    "HELPER_ACTIONS",
    "LOCKABLE_CONTAINER_CONCEPTS",
    "OPENABLE_CONTAINER_CONCEPTS",
    "PORTABLE_CONTAINER_CONCEPTS",
    "SEED_AGENT_CONCEPTS",
    "SEED_AGENT_NAMES",
    "SEED_ANIMALS",
    "SEED_COLORS",
    "SEED_CONTAINERS",
    "SEED_CONTAINER_STATES",
    "SEED_EDIBLE_ITEMS",
    "SEED_EXTRA_LOCATIONS",
    "SEED_FIXED_ITEMS",
    "SEED_NUMERALS_0_10",
    "SEED_PORTABLE_ITEMS",
    "SEED_ROOMS",
    "SEED_SIZES",
    "SEED_SURFACES",
    "SPATIAL_REL_NAMES",
    "SPATIAL_REL_TO_CONCEPT",
    "SPATIAL_REL_TO_EDGE",
    "SpatialRel",
    "UNCOUNTABLE_CONCEPTS",
]

CORE_ACTIONS: tuple[str, ...] = (
    "move",
    "put",
    "take",
    "open",
    "close",
    "give",
    "eat",
    "count",
)
HELPER_ACTIONS: tuple[str, ...] = ("unlock", "lock")
AVAILABLE_ACTIONS: tuple[str, ...] = (*CORE_ACTIONS, *HELPER_ACTIONS)

SEED_ROOMS: tuple[str, ...] = (
    "CONCEPT:kitchen",
    "CONCEPT:bedroom",
    "CONCEPT:living_room",
    "CONCEPT:bathroom",
)
SEED_EXTRA_LOCATIONS: tuple[str, ...] = (
    "CONCEPT:garden",
    "CONCEPT:library",
    "CONCEPT:school",
    "CONCEPT:hospital",
)
SEED_CONTAINERS: tuple[str, ...] = (
    "CONCEPT:box",
    "CONCEPT:bag",
    "CONCEPT:cabinet",
    "CONCEPT:bottle",
    "CONCEPT:cup",
    "CONCEPT:glass_cup",
    "CONCEPT:bowl",
    "CONCEPT:fridge",
)
OPENABLE_CONTAINER_CONCEPTS: frozenset[str] = frozenset(
    {
        "CONCEPT:box",
        "CONCEPT:bag",
        "CONCEPT:cabinet",
        "CONCEPT:bottle",
        "CONCEPT:fridge",
    }
)
LOCKABLE_CONTAINER_CONCEPTS: frozenset[str] = frozenset(
    {
        "CONCEPT:box",
        "CONCEPT:cabinet",
        "CONCEPT:fridge",
    }
)
HEAVY_CONTAINER_CONCEPTS: frozenset[str] = frozenset(
    {
        "CONCEPT:cabinet",
        "CONCEPT:fridge",
    }
)
PORTABLE_CONTAINER_CONCEPTS: tuple[str, ...] = (
    "CONCEPT:box",
    "CONCEPT:bag",
    "CONCEPT:bowl",
    "CONCEPT:bottle",
    "CONCEPT:cup",
    "CONCEPT:glass_cup",
)

SEED_SURFACES: tuple[str, ...] = (
    "CONCEPT:table",
    "CONCEPT:dining_table",
    "CONCEPT:chair",
    "CONCEPT:bed",
)
SEED_EDIBLE_ITEMS: tuple[str, ...] = (
    "CONCEPT:apple",
    "CONCEPT:orange",
    "CONCEPT:bread",
    "CONCEPT:rice",
    "CONCEPT:sugar",
)
SEED_PORTABLE_ITEMS: tuple[str, ...] = (
    "CONCEPT:key",
    "CONCEPT:book",
    "CONCEPT:notebook",
    "CONCEPT:pocket_notebook",
    "CONCEPT:pen",
    "CONCEPT:ball",
    "CONCEPT:watch_obj",
    "CONCEPT:phone",
    "CONCEPT:knife",
    "CONCEPT:bat_stick",
    "CONCEPT:card",
    "CONCEPT:stone",
    "CONCEPT:leaf",
    "CONCEPT:clock",
    "CONCEPT:scale_obj",
)
SEED_FIXED_ITEMS: tuple[str, ...] = (
    "CONCEPT:lamp",
    "CONCEPT:computer",
    "CONCEPT:door",
    "CONCEPT:window",
)
SEED_ANIMALS: tuple[str, ...] = (
    "CONCEPT:cat",
    "CONCEPT:dog",
    "CONCEPT:bird",
    "CONCEPT:mouse",
    "CONCEPT:penguin",
)
SEED_AGENT_CONCEPTS: tuple[str, ...] = (
    "CONCEPT:person",
    "CONCEPT:student",
    "CONCEPT:teacher",
    "CONCEPT:doctor",
    "CONCEPT:friend",
    "CONCEPT:child",
    "CONCEPT:man",
    "CONCEPT:woman",
)
SEED_AGENT_NAMES: tuple[str, ...] = ("Nam", "Lan", "Minh", "Hoa", "An", "Linh")

SEED_COLORS: tuple[str, ...] = (
    "CONCEPT:red",
    "CONCEPT:blue",
    "CONCEPT:green",
    "CONCEPT:yellow",
    "CONCEPT:white",
    "CONCEPT:black",
    "CONCEPT:brown",
    "CONCEPT:orange_color",
)
SEED_SIZES: tuple[str, ...] = (
    "CONCEPT:small",
    "CONCEPT:big",
    "CONCEPT:tall",
    "CONCEPT:heavy",
    "CONCEPT:light_weight",
)
SEED_CONTAINER_STATES: frozenset[str] = frozenset(
    {
        "CONCEPT:open_adj",
        "CONCEPT:closed_adj",
        "CONCEPT:locked",
    }
)
SEED_NUMERALS_0_10: tuple[str, ...] = (
    "CONCEPT:zero",
    "CONCEPT:one",
    "CONCEPT:two",
    "CONCEPT:three",
    "CONCEPT:four",
    "CONCEPT:five",
    "CONCEPT:six",
    "CONCEPT:seven",
    "CONCEPT:eight",
    "CONCEPT:nine",
    "CONCEPT:ten",
)
_NUMERAL_CONCEPT_TO_INT: dict[str, int] = {
    cid: idx for idx, cid in enumerate(SEED_NUMERALS_0_10)
}
UNCOUNTABLE_CONCEPTS: frozenset[str] = frozenset(
    {
        "CONCEPT:food",
        "CONCEPT:fruit",
        "CONCEPT:rice",
        "CONCEPT:bread",
        "CONCEPT:milk",
        "CONCEPT:water",
        "CONCEPT:ice_water",
        "CONCEPT:coffee",
        "CONCEPT:sugar",
        "CONCEPT:wood",
        "CONCEPT:copper",
        "CONCEPT:ice",
        "CONCEPT:glass_mat",
        "CONCEPT:substance",
        "CONCEPT:fire",
        "CONCEPT:light_noun",
        "CONCEPT:biology",
        "CONCEPT:math",
    }
)

_INSTANCE_SUFFIXES: tuple[str, ...] = (
    "alpha",
    "beta",
    "gamma",
    "delta",
    "epsilon",
    "zeta",
    "theta",
    "kappa",
    "lambda",
    "sigma",
    "omega",
)


class EntityKind(StrEnum):
    """High-level entity role inside :class:`MiniWorld`."""

    ROOM = "ROOM"
    CONTAINER = "CONTAINER"
    SURFACE = "SURFACE"
    ITEM = "ITEM"
    AGENT = "AGENT"


class SpatialRel(StrEnum):
    """Supported seed-grounded spatial relation types matching :class:`EdgeType`."""

    AT_IN = "AT_IN"
    AT_ON = "AT_ON"
    AT_UNDER = "AT_UNDER"
    AT_NEAR = "AT_NEAR"
    AT_BESIDE = "AT_BESIDE"


SPATIAL_REL_NAMES: frozenset[str] = frozenset(r.value for r in SpatialRel)
SPATIAL_REL_TO_CONCEPT: dict[str, str] = {
    "AT_IN": "CONCEPT:at_in",
    "AT_ON": "CONCEPT:at_on",
    "AT_UNDER": "CONCEPT:at_under",
    "AT_NEAR": "CONCEPT:at_near",
    "AT_BESIDE": "CONCEPT:at_beside",
}
SPATIAL_REL_TO_EDGE: dict[str, EdgeType] = {
    "AT_IN": EdgeType.AT_IN,
    "AT_ON": EdgeType.AT_ON,
    "AT_UNDER": EdgeType.AT_UNDER,
    "AT_NEAR": EdgeType.AT_NEAR,
    "AT_BESIDE": EdgeType.AT_BESIDE,
}

# Canonical ontology-inheritance candidates with >= 3-4 hop IS_A chains in data/seed/concepts.json.
_ONTOLOGY_CHAIN_SEEDS: tuple[str, ...] = (
    "CONCEPT:apple",
    "CONCEPT:orange",
    "CONCEPT:cat",
    "CONCEPT:dog",
    "CONCEPT:penguin",
    "CONCEPT:glass_cup",
    "CONCEPT:pocket_notebook",
    "CONCEPT:dining_table",
    "CONCEPT:watch_obj",
    "CONCEPT:student",
    "CONCEPT:teacher",
    "CONCEPT:doctor",
)


@functools.lru_cache(maxsize=1)
def _load_seed_ontology() -> dict[str, dict[str, Any]]:
    """Load read-only concept metadata (parent_id, onto_type, default_props, glosses)."""
    paths = load_paths_config()
    seed_file = pathlib.Path(paths.storage["seed_dir"]) / "concepts.json"
    if not seed_file.is_file():
        return {}
    raw = json.loads(seed_file.read_text(encoding="utf-8"))
    out: dict[str, dict[str, Any]] = {}
    for row in raw:
        cid = str(row["concept_id"])
        out[cid] = {
            "concept_id": cid,
            "onto_type": str(row.get("onto_type", "ENTITY")),
            "parent_id": str(row["parent_id"]) if row.get("parent_id") is not None else None,
            "gloss_en": str(row.get("gloss_en", "")),
            "gloss_vi": str(row.get("gloss_vi", "")),
            "vi_classifier": row.get("vi_classifier"),
            "default_props": tuple(str(p) for p in row.get("default_props", ())),
        }
    return out


def _validate_identifier(ident: str, label: str = "entity_id") -> str:
    """Ensure *ident* is non-empty and passes the ReCOGS anti-arbitrary-var guard."""
    if not isinstance(ident, str) or not ident.strip():
        raise ValueError(f"{label} must be a non-empty string, got {ident!r}")
    if is_arbitrary_var_name(ident):
        raise ValueError(
            f"{label} {ident!r} violates ReCOGS is_arbitrary_var_name guard "
            "(do not use dummy suffixes like x_0, var_1, v0, e_1)"
        )
    return ident


def _concept_slug(concept_id: str) -> str:
    return concept_id.rsplit(":", 1)[-1].strip().lower()


def _quantity_to_token(quantity: int) -> str:
    if 0 <= quantity <= 10:
        return SEED_NUMERALS_0_10[quantity]
    return f"LITERAL:qty_{quantity}"


def _token_to_quantity(token: str) -> int | None:
    if token in _NUMERAL_CONCEPT_TO_INT:
        return _NUMERAL_CONCEPT_TO_INT[token]
    if token.startswith("LITERAL:qty_"):
        tail = token[len("LITERAL:qty_") :]
        if tail.isdigit():
            return int(tail)
    if token.isdigit():
        return int(token)
    return None


def _humanize_unknown_id(ident: str) -> str:
    """Convert an unregistered identifier into a clean surface label without raw prefixes."""
    tail = ident.rsplit(":", 1)[-1] if ":" in ident else ident
    cleaned = tail.replace("_", " ").strip()
    return cleaned or "unknown item"
