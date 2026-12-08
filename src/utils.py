"""Shared low-level utilities reused across memory, representation, config, and env modules.

Centralizes strict type/enum/bool/metadata parsing, Vietnamese Unicode NFC & diacritic
stripping, compact UTF-8 JSON helpers, and recursive ``MappingProxyType`` freezing/unfreezing
for immutable frozen dataclasses (note: in CPython 3.13 ``copy.deepcopy`` does not support
``MappingProxyType``, so use :func:`unfreeze_value` before deep-copying or serializing).
"""

from __future__ import annotations

import json
import math
import unicodedata
from collections.abc import Mapping, Sequence
from enum import IntEnum
from types import MappingProxyType
from typing import Any

_VI_STROKE_TRANSLATE = str.maketrans({"đ": "d", "Đ": "D"})


# ---------------------------------------------------------------------------
# Strict scalar / enum / metadata parsers
# ---------------------------------------------------------------------------


def is_strict_int(val: Any) -> bool:
    """Return True if *val* is an ``int`` and not a ``bool``."""
    return isinstance(val, int) and not isinstance(val, bool)


def is_strict_number(val: Any) -> bool:
    """Return True if *val* is an ``int`` or ``float`` and not a ``bool``."""
    return isinstance(val, (int, float)) and not isinstance(val, bool)


def require_strict_int(
    val: Any,
    name: str,
    *,
    minimum: int | None = None,
    maximum: int | None = None,
) -> int:
    """Validate that *val* is strictly an ``int`` (not ``bool``) within optional inclusive bounds."""
    if not is_strict_int(val):
        raise ValueError(f"{name} must be an int (not bool), got {val!r}")
    if minimum is not None and val < minimum:
        raise ValueError(f"{name} must be >= {minimum}, got {val!r}")
    if maximum is not None and val > maximum:
        raise ValueError(f"{name} must be <= {maximum}, got {val!r}")
    return int(val)


def require_finite_float(
    val: Any,
    name: str,
    *,
    minimum: float | None = None,
    maximum: float | None = None,
    exclusive_min: bool = False,
    exclusive_max: bool = False,
) -> float:
    """Validate that *val* is a finite ``int``/``float`` (not ``bool``) within optional bounds."""
    if not is_strict_number(val):
        raise ValueError(f"{name} must be a real number (not bool), got {val!r}")
    out = float(val)
    if not math.isfinite(out):
        raise ValueError(f"{name} must be finite, got {val!r}")
    if minimum is not None and (out <= minimum if exclusive_min else out < minimum):
        op = ">" if exclusive_min else ">="
        raise ValueError(f"{name} must be {op} {minimum}, got {val!r}")
    if maximum is not None and (out >= maximum if exclusive_max else out > maximum):
        op = "<" if exclusive_max else "<="
        raise ValueError(f"{name} must be {op} {maximum}, got {val!r}")
    return out


def parse_bool(raw: Any, field_name: str) -> bool:
    """Validate that *raw* is strictly a ``bool``, raising ``ValueError`` otherwise."""
    if isinstance(raw, bool):
        return raw
    raise ValueError(f"Expected bool for {field_name}, got {raw!r}")


def parse_enum[E: IntEnum](enum_cls: type[E], raw: Any, field_name: str) -> E:
    """Parse an :class:`IntEnum` member from an instance, exact member name, or strict int."""
    if isinstance(raw, enum_cls):
        return raw
    if isinstance(raw, str):
        try:
            return enum_cls[raw]
        except KeyError as exc:
            raise ValueError(f"Unknown {enum_cls.__name__} name for {field_name}: {raw!r}") from exc
    if is_strict_int(raw):
        try:
            return enum_cls(raw)
        except ValueError as exc:
            raise ValueError(
                f"Unknown {enum_cls.__name__} value for {field_name}: {raw!r}"
            ) from exc
    raise ValueError(f"Invalid {enum_cls.__name__} for {field_name}: {raw!r}")


def parse_metadata(raw: Any, field_name: str) -> tuple[tuple[str, str], ...]:
    """Parse optional metadata mapping or sequence of ``[key, value]`` pairs into a tuple."""
    if raw is None:
        return ()
    if isinstance(raw, Mapping):
        return tuple((str(k), str(v)) for k, v in raw.items())
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        out: list[tuple[str, str]] = []
        for idx, pair in enumerate(raw):
            if (
                not isinstance(pair, Sequence)
                or isinstance(pair, (str, bytes))
                or len(pair) != 2
            ):
                raise ValueError(f"{field_name}[{idx}] must be a 2-element [key, value] pair")
            out.append((pair[0], pair[1]))
        return tuple(out)
    raise ValueError(f"{field_name} must be a sequence of [key, value] pairs")


# ---------------------------------------------------------------------------
# Vietnamese Unicode normalization & diacritic stripping
# ---------------------------------------------------------------------------


def normalize_nfc(text: str) -> str:
    """Normalize *text* to Unicode Canonical Composition (NFC)."""
    return unicodedata.normalize("NFC", text)


def strip_vi_accents(text: str) -> str:
    """Strip Vietnamese tone/diacritic marks while mapping ``đ -> d`` and ``Đ -> D``."""
    decomposed = unicodedata.normalize("NFD", text)
    no_marks = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    return unicodedata.normalize("NFC", no_marks.translate(_VI_STROKE_TRANSLATE))


# ---------------------------------------------------------------------------
# Compact UTF-8 JSON helpers (transparently handle MappingProxyType)
# ---------------------------------------------------------------------------


def _json_default(obj: Any) -> Any:
    if isinstance(obj, Mapping):
        return dict(obj)
    raise TypeError(f"Object of type {type(obj).__name__} is not JSON serializable")


def json_dumps(obj: Any) -> str:
    """Serialize *obj* to compact UTF-8 JSON (supports ``MappingProxyType``)."""
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), default=_json_default)


def json_loads(raw: str) -> Any:
    """Deserialize a JSON string."""
    return json.loads(raw)


# ---------------------------------------------------------------------------
# Recursive MappingProxyType freezing & unfreezing
# ---------------------------------------------------------------------------


def freeze_value(val: Any, *, freeze_lists: bool = False) -> Any:
    """Recursively freeze ``Mapping`` values into read-only ``MappingProxyType`` copies.

    Primitives, tuples (with recursively frozen elements), and opaque immutable objects are
    preserved. Lists are defensively copied (keeping ``list`` equality for JSON/snapshot
    compatibility) unless ``freeze_lists=True``, which converts ``list`` -> ``tuple`` and
    ``set`` -> ``frozenset``.
    """
    if val is None or isinstance(val, (bool, int, float, str, bytes)):
        return val
    if isinstance(val, Mapping):
        return MappingProxyType(
            {k: freeze_value(v, freeze_lists=freeze_lists) for k, v in val.items()}
        )
    if isinstance(val, list):
        items = [freeze_value(item, freeze_lists=freeze_lists) for item in val]
        return tuple(items) if freeze_lists else items
    if isinstance(val, tuple):
        return tuple(freeze_value(item, freeze_lists=freeze_lists) for item in val)
    if isinstance(val, set):
        items_s = (freeze_value(item, freeze_lists=freeze_lists) for item in val)
        return frozenset(items_s) if freeze_lists else set(items_s)
    if isinstance(val, frozenset):
        return frozenset(freeze_value(item, freeze_lists=freeze_lists) for item in val)
    return val


def unfreeze_value(val: Any, *, tuples_to_lists: bool = False) -> Any:
    """Recursively convert ``MappingProxyType`` / ``Mapping`` into fresh mutable ``dict``s.

    Safe alternative to ``copy.deepcopy`` for nested trees containing ``MappingProxyType``
    (which CPython 3.13 cannot pickle/deepcopy directly).
    """
    if val is None or isinstance(val, (bool, int, float, str, bytes)):
        return val
    if isinstance(val, Mapping):
        return {k: unfreeze_value(v, tuples_to_lists=tuples_to_lists) for k, v in val.items()}
    if isinstance(val, list):
        return [unfreeze_value(item, tuples_to_lists=tuples_to_lists) for item in val]
    if isinstance(val, tuple):
        items = [unfreeze_value(item, tuples_to_lists=tuples_to_lists) for item in val]
        return items if tuples_to_lists else tuple(items)
    if isinstance(val, set):
        return {unfreeze_value(item, tuples_to_lists=tuples_to_lists) for item in val}
    if isinstance(val, frozenset):
        return frozenset(unfreeze_value(item, tuples_to_lists=tuples_to_lists) for item in val)
    return val


__all__ = [
    "freeze_value",
    "is_strict_int",
    "is_strict_number",
    "json_dumps",
    "json_loads",
    "normalize_nfc",
    "parse_bool",
    "parse_enum",
    "parse_metadata",
    "require_finite_float",
    "require_strict_int",
    "strip_vi_accents",
    "unfreeze_value",
]
