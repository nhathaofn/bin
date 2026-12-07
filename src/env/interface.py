"""Unified Environment <-> Brain contract shared across Mini-World (M2), Chat (M4), and Code (Phase 3).

Keeps the reasoning core strictly decoupled from every external environment via typed,
immutable (``MappingProxyType``-backed), JSON-serializable value objects
(``Observation``, ``Action``, ``Feedback``, ``ActionRejection``), config-backed reward helpers
reading :class:`src.config.RewardsConfig`, abstract base classes
(``BrainInterface``, ``EnvironmentInterface``), and the deterministic :func:`run_episode` loop.
"""

from __future__ import annotations

import math
from abc import ABC, abstractmethod
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from enum import IntEnum, StrEnum
from types import MappingProxyType, TracebackType
from typing import Any, Self

from src.config import ModelConfig, RewardsConfig, get_default_model_config
from src.representation.frames import SemanticFrame, validate_frame
from src.representation.graph import BinGraph, Domain, Lang, validate_bin_graph
from src.utils import (
    freeze_value,
    is_strict_int,
    is_strict_number,
    parse_bool,
    parse_enum,
    unfreeze_value,
)

_EMPTY_MAPPING: Mapping[str, Any] = MappingProxyType({})


# ---------------------------------------------------------------------------
# Internal helpers & config-backed defaults
# ---------------------------------------------------------------------------


def default_rewards_config(model_config: ModelConfig | None = None) -> RewardsConfig:
    """Return :class:`RewardsConfig` from *model_config* or the cached default project config."""
    cfg = get_default_model_config() if model_config is None else model_config
    return cfg.rewards


def _validate_str_mapping(val: Any, field_name: str) -> None:
    if not isinstance(val, Mapping):
        raise ValueError(f"{field_name} must be a mapping, got {type(val).__name__}")
    for key in val:
        if not isinstance(key, str):
            raise ValueError(f"{field_name} keys must be strings, got {type(key).__name__}")


def _serialize_value(val: Any) -> Any:
    """Convert *val* (incl. ``MappingProxyType``) into a fresh JSON-serializable plain tree."""
    if val is None or isinstance(val, (bool, str)):
        return str(val) if isinstance(val, StrEnum) else val
    if isinstance(val, IntEnum):
        return int(val)
    if isinstance(val, int):
        return val
    if isinstance(val, float):
        if not math.isfinite(val):
            raise ValueError(f"Non-finite float cannot be serialized: {val!r}")
        return val
    if isinstance(val, Mapping):
        out: dict[str, Any] = {}
        for k, v in val.items():
            if not isinstance(k, str):
                raise ValueError(f"Mapping key must be str, got {type(k).__name__}")
            out[k] = _serialize_value(v)
        return out
    if isinstance(val, (list, tuple)):
        return [_serialize_value(item) for item in val]
    to_dict_fn = getattr(val, "to_dict", None)
    if callable(to_dict_fn):
        return _serialize_value(to_dict_fn())
    return unfreeze_value(val, tuples_to_lists=True)


def _deserialize_mapping(
    raw: Any, field_name: str, *, allow_none: bool = False
) -> dict[str, Any] | None:
    if raw is None:
        return None if allow_none else {}
    _validate_str_mapping(raw, field_name)
    return {k: unfreeze_value(v) for k, v in raw.items()}


def _freeze_mapping_attr(obj: Any, attr_name: str, *, allow_none: bool = False) -> None:
    val = getattr(obj, attr_name)
    if val is None and allow_none:
        return
    if val is _EMPTY_MAPPING:
        return
    if isinstance(val, Mapping):
        object.__setattr__(obj, attr_name, freeze_value(val))


# ---------------------------------------------------------------------------
# Structured action rejection
# ---------------------------------------------------------------------------


class RejectionCode(StrEnum):
    """Canonical structured rejection codes across Mini-World, Chat, and Code Sandbox."""

    # General / protocol
    UNKNOWN_ACTION = "UNKNOWN_ACTION"
    INVALID_ARGS = "INVALID_ARGS"
    INVALID_DOMAIN = "INVALID_DOMAIN"
    EPISODE_DONE = "EPISODE_DONE"
    PRECONDITION_FAILED = "PRECONDITION_FAILED"

    # Mini-World spatial / container / object semantics
    NOT_FOUND = "NOT_FOUND"
    WRONG_ROOM = "WRONG_ROOM"
    OUT_OF_REACH = "OUT_OF_REACH"
    CONTAINER_CLOSED = "CONTAINER_CLOSED"
    CONTAINER_LOCKED = "CONTAINER_LOCKED"
    NOT_A_CONTAINER = "NOT_A_CONTAINER"
    NOT_OPENABLE = "NOT_OPENABLE"
    ALREADY_OPEN = "ALREADY_OPEN"
    ALREADY_CLOSED = "ALREADY_CLOSED"
    ALREADY_LOCKED = "ALREADY_LOCKED"
    ALREADY_UNLOCKED = "ALREADY_UNLOCKED"
    CONTAINMENT_CYCLE = "CONTAINMENT_CYCLE"
    NOT_PORTABLE = "NOT_PORTABLE"
    NOT_EDIBLE = "NOT_EDIBLE"
    NOT_HELD = "NOT_HELD"
    ALREADY_HELD = "ALREADY_HELD"
    SELF_TRANSFER = "SELF_TRANSFER"
    INSUFFICIENT_QUANTITY = "INSUFFICIENT_QUANTITY"
    MISSING_KEY = "MISSING_KEY"

    # Phase-3 Code Sandbox / tool execution
    TOOL_ERROR = "TOOL_ERROR"
    COMPILE_ERROR = "COMPILE_ERROR"
    TEST_FAILED = "TEST_FAILED"
    SANDBOX_TIMEOUT = "SANDBOX_TIMEOUT"
    PERMISSION_DENIED = "PERMISSION_DENIED"

    @classmethod
    def parse(cls, raw: Any) -> RejectionCode:
        """Parse a :class:`RejectionCode` from an enum instance or canonical string."""
        if isinstance(raw, cls):
            return raw
        if isinstance(raw, str):
            try:
                return cls(raw)
            except ValueError:
                try:
                    return cls[raw]
                except KeyError as exc:
                    raise ValueError(f"Unknown RejectionCode: {raw!r}") from exc
        raise ValueError(f"Invalid RejectionCode: {raw!r}")


@dataclass(frozen=True)
class ActionRejection:
    """Structured explanation returned in :attr:`Feedback.rejection` when an action is rejected."""

    code: RejectionCode
    message: str
    details: Mapping[str, Any] = _EMPTY_MAPPING

    def __post_init__(self) -> None:
        if isinstance(self.code, str) and not isinstance(self.code, RejectionCode):
            object.__setattr__(self, "code", RejectionCode.parse(self.code))
        _freeze_mapping_attr(self, "details")

    def validate(self) -> None:
        """Validate rejection code, non-empty message, and string-keyed details."""
        if not isinstance(self.code, RejectionCode):
            raise ValueError(f"ActionRejection.code must be RejectionCode, got {self.code!r}")
        if not isinstance(self.message, str) or not self.message.strip():
            raise ValueError("ActionRejection.message must be a non-empty string")
        _validate_str_mapping(self.details, "ActionRejection.details")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-serializable plain dict."""
        self.validate()
        return {
            "code": self.code.value,
            "message": self.message,
            "details": _serialize_value(self.details),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> ActionRejection:
        """Deserialize from a mapping produced by :meth:`to_dict`."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping for ActionRejection, got {type(data).__name__}")
        if "code" not in data or "message" not in data:
            raise ValueError("ActionRejection requires 'code' and 'message' keys")
        details = _deserialize_mapping(data.get("details"), "ActionRejection.details")
        assert details is not None
        obj = cls(
            code=RejectionCode.parse(data["code"]),
            message=data["message"],
            details=details,
        )
        obj.validate()
        return obj


# ---------------------------------------------------------------------------
# Core Environment <-> Brain value objects
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Observation:
    """Input delivered from an environment or teacher to a brain at a given tick."""

    text: str = ""
    lang: Lang = Lang.NEUTRAL
    domain: Domain = Domain.NL
    tick: int = 0
    episode_id: str | None = None
    graph: BinGraph | None = None
    frame: SemanticFrame | None = None
    state_delta: Mapping[str, Any] = _EMPTY_MAPPING
    available_actions: tuple[str, ...] = ()
    done: bool = False
    metadata: Mapping[str, Any] = _EMPTY_MAPPING

    def __post_init__(self) -> None:
        if isinstance(self.available_actions, list):
            object.__setattr__(self, "available_actions", tuple(self.available_actions))
        _freeze_mapping_attr(self, "state_delta")
        _freeze_mapping_attr(self, "metadata")

    def validate(
        self,
        *,
        max_entity_slots: int | None = None,
        max_frame_depth: int | None = None,
    ) -> None:
        """Validate field types, tick bounds, domain consistency, and attached graph/frame."""
        if not isinstance(self.text, str):
            raise ValueError(f"Observation.text must be str, got {type(self.text).__name__}")
        if not isinstance(self.lang, Lang):
            raise ValueError(f"Observation.lang must be Lang, got {self.lang!r}")
        if not isinstance(self.domain, Domain):
            raise ValueError(f"Observation.domain must be Domain, got {self.domain!r}")
        if not is_strict_int(self.tick) or self.tick < 0:
            raise ValueError(f"Observation.tick must be an int >= 0, got {self.tick!r}")
        if self.episode_id is not None and (
            not isinstance(self.episode_id, str) or not self.episode_id.strip()
        ):
            raise ValueError(
                f"Observation.episode_id must be None or a non-empty str, got {self.episode_id!r}"
            )
        if not isinstance(self.done, bool):
            raise ValueError(f"Observation.done must be bool, got {self.done!r}")
        _validate_str_mapping(self.state_delta, "Observation.state_delta")
        _validate_str_mapping(self.metadata, "Observation.metadata")
        if not isinstance(self.available_actions, tuple) or any(
            not isinstance(act, str) or not act.strip() for act in self.available_actions
        ):
            raise ValueError(
                "Observation.available_actions must be a tuple of non-empty action name strings"
            )
        if self.graph is not None:
            if not isinstance(self.graph, BinGraph):
                raise ValueError(
                    f"Observation.graph must be BinGraph or None, got {type(self.graph).__name__}"
                )
            validate_bin_graph(self.graph, max_entity_slots=max_entity_slots)
            if self.graph.domain != self.domain:
                raise ValueError(
                    f"Observation.graph.domain ({self.graph.domain.name}) does not match "
                    f"Observation.domain ({self.domain.name})"
                )
        if self.frame is not None:
            if not isinstance(self.frame, SemanticFrame):
                raise ValueError(
                    "Observation.frame must be SemanticFrame or None, "
                    f"got {type(self.frame).__name__}"
                )
            if self.domain != Domain.NL:
                raise ValueError(
                    f"Observation.frame is only valid for Domain.NL, got {self.domain.name}"
                )
            validate_frame(
                self.frame,
                max_entity_slots=max_entity_slots,
                max_frame_depth=max_frame_depth,
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-serializable plain dict."""
        self.validate()
        return {
            "text": self.text,
            "lang": self.lang.name,
            "domain": self.domain.name,
            "tick": self.tick,
            "episode_id": self.episode_id,
            "graph": self.graph.to_dict() if self.graph is not None else None,
            "frame": self.frame.to_dict() if self.frame is not None else None,
            "state_delta": _serialize_value(self.state_delta),
            "available_actions": list(self.available_actions),
            "done": self.done,
            "metadata": _serialize_value(self.metadata),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        max_entity_slots: int | None = None,
        max_frame_depth: int | None = None,
    ) -> Observation:
        """Deserialize an :class:`Observation` from a mapping produced by :meth:`to_dict`."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping for Observation, got {type(data).__name__}")
        raw_graph = data.get("graph")
        raw_frame = data.get("frame")
        raw_avail = data.get("available_actions", ())
        if isinstance(raw_avail, (str, bytes)) or not isinstance(raw_avail, Sequence):
            raise ValueError("Observation.available_actions must be a sequence of strings")
        state_delta = _deserialize_mapping(data.get("state_delta"), "Observation.state_delta")
        metadata = _deserialize_mapping(data.get("metadata"), "Observation.metadata")
        assert state_delta is not None and metadata is not None
        obj = cls(
            text=data.get("text", ""),
            lang=parse_enum(Lang, data.get("lang", Lang.NEUTRAL), "Observation.lang"),
            domain=parse_enum(Domain, data.get("domain", Domain.NL), "Observation.domain"),
            tick=data.get("tick", 0),
            episode_id=data.get("episode_id"),
            graph=(
                None
                if raw_graph is None
                else BinGraph.from_dict(raw_graph, max_entity_slots=max_entity_slots)
            ),
            frame=None if raw_frame is None else SemanticFrame.from_dict(raw_frame),
            state_delta=state_delta,
            available_actions=tuple(raw_avail),
            done=parse_bool(data.get("done", False), "Observation.done"),
            metadata=metadata,
        )
        obj.validate(max_entity_slots=max_entity_slots, max_frame_depth=max_frame_depth)
        return obj


@dataclass(frozen=True)
class Action:
    """Response, world command, or tool call emitted by a brain."""

    text_out: str = ""
    lang: Lang = Lang.NEUTRAL
    domain: Domain = Domain.NL
    action_cmd: str | None = None
    args: Mapping[str, Any] = _EMPTY_MAPPING
    graph: BinGraph | None = None
    frame: SemanticFrame | None = None
    tool_calls: tuple[Mapping[str, Any], ...] = ()
    abstain: bool = False
    clarify: bool = False
    trace: Mapping[str, Any] | None = None
    metadata: Mapping[str, Any] = _EMPTY_MAPPING

    def __post_init__(self) -> None:
        _freeze_mapping_attr(self, "args")
        if isinstance(self.tool_calls, (list, tuple)):
            frozen_tools = tuple(
                freeze_value(tc) if isinstance(tc, Mapping) else tc for tc in self.tool_calls
            )
            object.__setattr__(self, "tool_calls", frozen_tools)
        _freeze_mapping_attr(self, "trace", allow_none=True)
        _freeze_mapping_attr(self, "metadata")

    def validate(
        self,
        *,
        max_entity_slots: int | None = None,
        max_frame_depth: int | None = None,
    ) -> None:
        """Validate action types, mutual exclusions, tool-call payloads, and graph/frame."""
        if not isinstance(self.text_out, str):
            raise ValueError(f"Action.text_out must be str, got {type(self.text_out).__name__}")
        if not isinstance(self.lang, Lang):
            raise ValueError(f"Action.lang must be Lang, got {self.lang!r}")
        if not isinstance(self.domain, Domain):
            raise ValueError(f"Action.domain must be Domain, got {self.domain!r}")
        if self.action_cmd is not None and (
            not isinstance(self.action_cmd, str) or not self.action_cmd.strip()
        ):
            raise ValueError(
                f"Action.action_cmd must be None or a non-empty str, got {self.action_cmd!r}"
            )
        _validate_str_mapping(self.args, "Action.args")
        _validate_str_mapping(self.metadata, "Action.metadata")
        if self.trace is not None:
            _validate_str_mapping(self.trace, "Action.trace")
        if not isinstance(self.abstain, bool):
            raise ValueError(f"Action.abstain must be bool, got {self.abstain!r}")
        if not isinstance(self.clarify, bool):
            raise ValueError(f"Action.clarify must be bool, got {self.clarify!r}")
        if self.abstain and self.clarify:
            raise ValueError("Action cannot set both abstain=True and clarify=True")
        if not isinstance(self.tool_calls, tuple):
            raise ValueError(
                f"Action.tool_calls must be a tuple of mappings, got {type(self.tool_calls).__name__}"
            )
        for idx, tc in enumerate(self.tool_calls):
            _validate_str_mapping(tc, f"Action.tool_calls[{idx}]")
            if "name" in tc and (not isinstance(tc["name"], str) or not tc["name"].strip()):
                raise ValueError(
                    f"Action.tool_calls[{idx}]['name'] must be a non-empty str, got {tc['name']!r}"
                )
        if self.graph is not None:
            if not isinstance(self.graph, BinGraph):
                raise ValueError(
                    f"Action.graph must be BinGraph or None, got {type(self.graph).__name__}"
                )
            validate_bin_graph(self.graph, max_entity_slots=max_entity_slots)
            if self.graph.domain != self.domain:
                raise ValueError(
                    f"Action.graph.domain ({self.graph.domain.name}) does not match "
                    f"Action.domain ({self.domain.name})"
                )
        if self.frame is not None:
            if not isinstance(self.frame, SemanticFrame):
                raise ValueError(
                    f"Action.frame must be SemanticFrame or None, got {type(self.frame).__name__}"
                )
            if self.domain != Domain.NL:
                raise ValueError(
                    f"Action.frame is only valid for Domain.NL, got {self.domain.name}"
                )
            validate_frame(
                self.frame,
                max_entity_slots=max_entity_slots,
                max_frame_depth=max_frame_depth,
            )

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-serializable plain dict."""
        self.validate()
        return {
            "text_out": self.text_out,
            "lang": self.lang.name,
            "domain": self.domain.name,
            "action_cmd": self.action_cmd,
            "args": _serialize_value(self.args),
            "graph": self.graph.to_dict() if self.graph is not None else None,
            "frame": self.frame.to_dict() if self.frame is not None else None,
            "tool_calls": [_serialize_value(tc) for tc in self.tool_calls],
            "abstain": self.abstain,
            "clarify": self.clarify,
            "trace": _serialize_value(self.trace) if self.trace is not None else None,
            "metadata": _serialize_value(self.metadata),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        max_entity_slots: int | None = None,
        max_frame_depth: int | None = None,
    ) -> Action:
        """Deserialize an :class:`Action` from a mapping produced by :meth:`to_dict`."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping for Action, got {type(data).__name__}")
        raw_graph = data.get("graph")
        raw_frame = data.get("frame")
        raw_tools = data.get("tool_calls", ())
        if isinstance(raw_tools, (str, bytes)) or not isinstance(raw_tools, Sequence):
            raise ValueError("Action.tool_calls must be a sequence of mappings")
        tool_calls: list[dict[str, Any]] = []
        for idx, tc in enumerate(raw_tools):
            parsed_tc = _deserialize_mapping(tc, f"Action.tool_calls[{idx}]")
            if tc is None or parsed_tc is None:
                raise ValueError(f"Action.tool_calls[{idx}] must be a mapping, got None")
            tool_calls.append(parsed_tc)
        args = _deserialize_mapping(data.get("args"), "Action.args")
        trace = _deserialize_mapping(data.get("trace"), "Action.trace", allow_none=True)
        metadata = _deserialize_mapping(data.get("metadata"), "Action.metadata")
        assert args is not None and metadata is not None
        obj = cls(
            text_out=data.get("text_out", ""),
            lang=parse_enum(Lang, data.get("lang", Lang.NEUTRAL), "Action.lang"),
            domain=parse_enum(Domain, data.get("domain", Domain.NL), "Action.domain"),
            action_cmd=data.get("action_cmd"),
            args=args,
            graph=(
                None
                if raw_graph is None
                else BinGraph.from_dict(raw_graph, max_entity_slots=max_entity_slots)
            ),
            frame=None if raw_frame is None else SemanticFrame.from_dict(raw_frame),
            tool_calls=tuple(tool_calls),
            abstain=parse_bool(data.get("abstain", False), "Action.abstain"),
            clarify=parse_bool(data.get("clarify", False), "Action.clarify"),
            trace=trace,
            metadata=metadata,
        )
        obj.validate(max_entity_slots=max_entity_slots, max_frame_depth=max_frame_depth)
        return obj


@dataclass(frozen=True)
class Feedback:
    """Execution outcome, reward signal, optional correction/teach payload, and hop trace."""

    reward: float = 0.0
    accepted: bool = True
    correct: bool | None = None
    done: bool = False
    tick: int = 0
    rejection: ActionRejection | None = None
    correction_text: str | None = None
    correction_lang: Lang | None = None
    correction_graph: BinGraph | None = None
    teach_payload: Mapping[str, Any] | None = None
    expected_text: str | None = None
    expected_graph: BinGraph | None = None
    hop_chain: Mapping[str, Any] | None = None
    info: Mapping[str, Any] = _EMPTY_MAPPING

    def __post_init__(self) -> None:
        if is_strict_int(self.reward):
            object.__setattr__(self, "reward", float(self.reward))
        _freeze_mapping_attr(self, "teach_payload", allow_none=True)
        _freeze_mapping_attr(self, "hop_chain", allow_none=True)
        _freeze_mapping_attr(self, "info")

    def validate(self, *, max_entity_slots: int | None = None) -> None:
        """Validate reward finiteness, acceptance/rejection consistency, and attached graphs."""
        if not is_strict_number(self.reward) or not math.isfinite(float(self.reward)):
            raise ValueError(f"Feedback.reward must be a finite number, got {self.reward!r}")
        if not isinstance(self.accepted, bool):
            raise ValueError(f"Feedback.accepted must be bool, got {self.accepted!r}")
        if self.correct is not None and not isinstance(self.correct, bool):
            raise ValueError(f"Feedback.correct must be bool or None, got {self.correct!r}")
        if not isinstance(self.done, bool):
            raise ValueError(f"Feedback.done must be bool, got {self.done!r}")
        if not is_strict_int(self.tick) or self.tick < 0:
            raise ValueError(f"Feedback.tick must be an int >= 0, got {self.tick!r}")
        if self.rejection is not None:
            if not isinstance(self.rejection, ActionRejection):
                raise ValueError(
                    "Feedback.rejection must be ActionRejection or None, "
                    f"got {type(self.rejection).__name__}"
                )
            self.rejection.validate()
            if self.accepted:
                raise ValueError("Feedback cannot have accepted=True when rejection is present")
        if self.correction_text is not None and not isinstance(self.correction_text, str):
            raise ValueError(
                "Feedback.correction_text must be str or None, "
                f"got {type(self.correction_text).__name__}"
            )
        if self.correction_lang is not None and not isinstance(self.correction_lang, Lang):
            raise ValueError(
                f"Feedback.correction_lang must be Lang or None, got {self.correction_lang!r}"
            )
        if self.correction_graph is not None:
            if not isinstance(self.correction_graph, BinGraph):
                raise ValueError(
                    "Feedback.correction_graph must be BinGraph or None, "
                    f"got {type(self.correction_graph).__name__}"
                )
            validate_bin_graph(self.correction_graph, max_entity_slots=max_entity_slots)
        if self.teach_payload is not None:
            _validate_str_mapping(self.teach_payload, "Feedback.teach_payload")
        if self.expected_text is not None and not isinstance(self.expected_text, str):
            raise ValueError(
                "Feedback.expected_text must be str or None, "
                f"got {type(self.expected_text).__name__}"
            )
        if self.expected_graph is not None:
            if not isinstance(self.expected_graph, BinGraph):
                raise ValueError(
                    "Feedback.expected_graph must be BinGraph or None, "
                    f"got {type(self.expected_graph).__name__}"
                )
            validate_bin_graph(self.expected_graph, max_entity_slots=max_entity_slots)
        if self.hop_chain is not None:
            if isinstance(self.hop_chain, Mapping):
                _validate_str_mapping(self.hop_chain, "Feedback.hop_chain")
            elif not callable(getattr(self.hop_chain, "to_dict", None)):
                raise ValueError(
                    "Feedback.hop_chain must be None, a string-keyed mapping, "
                    f"or expose to_dict(), got {type(self.hop_chain).__name__}"
                )
        _validate_str_mapping(self.info, "Feedback.info")

    def to_dict(self) -> dict[str, Any]:
        """Serialize to a JSON-serializable plain dict."""
        self.validate()
        return {
            "reward": float(self.reward),
            "accepted": self.accepted,
            "correct": self.correct,
            "done": self.done,
            "tick": self.tick,
            "rejection": self.rejection.to_dict() if self.rejection is not None else None,
            "correction_text": self.correction_text,
            "correction_lang": (
                self.correction_lang.name if self.correction_lang is not None else None
            ),
            "correction_graph": (
                self.correction_graph.to_dict() if self.correction_graph is not None else None
            ),
            "teach_payload": (
                _serialize_value(self.teach_payload) if self.teach_payload is not None else None
            ),
            "expected_text": self.expected_text,
            "expected_graph": (
                self.expected_graph.to_dict() if self.expected_graph is not None else None
            ),
            "hop_chain": (
                _serialize_value(self.hop_chain) if self.hop_chain is not None else None
            ),
            "info": _serialize_value(self.info),
        }

    @classmethod
    def from_dict(
        cls,
        data: Mapping[str, Any],
        *,
        max_entity_slots: int | None = None,
    ) -> Feedback:
        """Deserialize a :class:`Feedback` from a mapping produced by :meth:`to_dict`."""
        if not isinstance(data, Mapping):
            raise ValueError(f"Expected mapping for Feedback, got {type(data).__name__}")
        raw_rej = data.get("rejection")
        raw_clang = data.get("correction_lang")
        raw_cgraph = data.get("correction_graph")
        raw_egraph = data.get("expected_graph")
        raw_correct = data.get("correct")
        if raw_correct is not None and not isinstance(raw_correct, bool):
            raise ValueError(f"Expected bool or None for Feedback.correct, got {raw_correct!r}")
        teach_payload = _deserialize_mapping(
            data.get("teach_payload"), "Feedback.teach_payload", allow_none=True
        )
        hop_chain = _deserialize_mapping(
            data.get("hop_chain"), "Feedback.hop_chain", allow_none=True
        )
        info = _deserialize_mapping(data.get("info"), "Feedback.info")
        assert info is not None
        obj = cls(
            reward=data.get("reward", 0.0),
            accepted=parse_bool(data.get("accepted", True), "Feedback.accepted"),
            correct=raw_correct,
            done=parse_bool(data.get("done", False), "Feedback.done"),
            tick=data.get("tick", 0),
            rejection=None if raw_rej is None else ActionRejection.from_dict(raw_rej),
            correction_text=data.get("correction_text"),
            correction_lang=(
                None
                if raw_clang is None
                else parse_enum(Lang, raw_clang, "Feedback.correction_lang")
            ),
            correction_graph=(
                None
                if raw_cgraph is None
                else BinGraph.from_dict(raw_cgraph, max_entity_slots=max_entity_slots)
            ),
            teach_payload=teach_payload,
            expected_text=data.get("expected_text"),
            expected_graph=(
                None
                if raw_egraph is None
                else BinGraph.from_dict(raw_egraph, max_entity_slots=max_entity_slots)
            ),
            hop_chain=hop_chain,
            info=info,
        )
        obj.validate(max_entity_slots=max_entity_slots)
        return obj


# ---------------------------------------------------------------------------
# Reward helpers backed by src/config.py (RewardsConfig)
# ---------------------------------------------------------------------------


def compute_reasoning_step_penalty(
    steps_used: int,
    target_steps: int = 1,
    *,
    rewards: RewardsConfig | None = None,
    model_config: ModelConfig | None = None,
) -> float:
    """Return the penalty for extra reasoning/environment steps beyond *target_steps*.

    ``rewards.extra_step_penalty`` is added directly per excess step (negative in
    ``configs/model.yaml``, e.g. ``-0.01``).
    """
    if not is_strict_int(steps_used) or steps_used < 0:
        raise ValueError(f"steps_used must be an int >= 0, got {steps_used!r}")
    if not is_strict_int(target_steps) or target_steps < 0:
        raise ValueError(f"target_steps must be an int >= 0, got {target_steps!r}")
    cfg = default_rewards_config(model_config) if rewards is None else rewards
    extra = max(0, steps_used - target_steps)
    return 0.0 if extra == 0 else float(extra * cfg.extra_step_penalty)


def compute_qa_reward(
    *,
    known: bool,
    abstained: bool,
    correct: bool | None = None,
    extra_steps: int = 0,
    rewards: RewardsConfig | None = None,
    model_config: ModelConfig | None = None,
) -> float:
    """Compute calibrated QA/verification reward using :class:`src.config.RewardsConfig`."""
    if not isinstance(known, bool):
        raise ValueError(f"known must be bool, got {known!r}")
    if not isinstance(abstained, bool):
        raise ValueError(f"abstained must be bool, got {abstained!r}")
    if correct is not None and not isinstance(correct, bool):
        raise ValueError(f"correct must be bool or None, got {correct!r}")
    if not is_strict_int(extra_steps) or extra_steps < 0:
        raise ValueError(f"extra_steps must be an int >= 0, got {extra_steps!r}")

    cfg = default_rewards_config(model_config) if rewards is None else rewards
    if abstained:
        base = cfg.unnecessary_abstain_known if known else cfg.calibrated_abstain_unknown
    elif not known:
        if correct is True:
            raise ValueError("Cannot mark a non-abstained answer as correct=True when known=False")
        base = cfg.wrong_or_contradiction
    else:
        if correct is None:
            raise ValueError("correct (bool) is required when known=True and abstained=False")
        base = cfg.correct_answer if correct else cfg.wrong_or_contradiction

    penalty = 0.0 if extra_steps == 0 else extra_steps * cfg.extra_step_penalty
    return float(base + penalty)


def compute_step_reward(
    *,
    accepted: bool,
    extra_steps: int = 0,
    apply_step_cost: bool = False,
    rewards: RewardsConfig | None = None,
    model_config: ModelConfig | None = None,
) -> float:
    """Compute reward for a non-QA environment transition (world action or sandbox tool call)."""
    if not isinstance(accepted, bool):
        raise ValueError(f"accepted must be bool, got {accepted!r}")
    if not isinstance(apply_step_cost, bool):
        raise ValueError(f"apply_step_cost must be bool, got {apply_step_cost!r}")
    if not is_strict_int(extra_steps) or extra_steps < 0:
        raise ValueError(f"extra_steps must be an int >= 0, got {extra_steps!r}")

    cfg = default_rewards_config(model_config) if rewards is None else rewards
    base = 0.0 if accepted else cfg.wrong_or_contradiction
    step_cost = cfg.extra_step_penalty if (accepted and apply_step_cost) else 0.0
    penalty = 0.0 if extra_steps == 0 else extra_steps * cfg.extra_step_penalty
    return float(base + step_cost + penalty)


# ---------------------------------------------------------------------------
# Abstract Brain & Environment contracts
# ---------------------------------------------------------------------------


class BrainInterface(ABC):
    """Abstract brain contract consuming :class:`Observation`, emitting :class:`Action`."""

    @abstractmethod
    def observe(self, obs: Observation) -> None:
        """Ingest the latest environment observation into working context."""

    def think(self) -> dict[str, Any] | None:
        """Optional internal reasoning pass before acting; may return diagnostic trace."""
        return None

    @abstractmethod
    def act(self) -> Action:
        """Produce the next action, utterance, or tool call."""

    @abstractmethod
    def feedback(self, fb: Feedback) -> None:
        """Consume outcome, reward, rejection, or teacher correction (Wake write)."""

    def reset(self, episode_id: str | None = None) -> None:
        """Reset transient per-episode working state."""
        return None

    def respond(self, obs: Observation) -> Action:
        """Convenience single-turn wrapper running ``observe -> think -> act``."""
        self.observe(obs)
        self.think()
        return self.act()


class EnvironmentInterface(ABC):
    """Abstract environment contract implemented by Mini-World, Chat REPL, and Code Sandbox."""

    @property
    @abstractmethod
    def domain(self) -> Domain:
        """Primary reasoning domain served by this environment (``NL`` or ``CODE``)."""

    @property
    @abstractmethod
    def tick(self) -> int:
        """Current monotonic environment tick (starts at ``0`` after :meth:`reset`)."""

    @abstractmethod
    def reset(self, seed: int | None = None) -> Observation:
        """Reset environment state deterministically from *seed* and return initial observation."""

    @abstractmethod
    def observe(self) -> Observation:
        """Return the current observation without mutating environment state."""

    @abstractmethod
    def step(self, action: Action) -> tuple[Observation, Feedback]:
        """Apply *action* and return ``(next_observation, feedback)``."""

    def close(self) -> None:
        """Release any held resources (DB connections, subprocesses, temp sandboxes)."""
        return None

    def __enter__(self) -> Self:
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> None:
        self.close()


# ---------------------------------------------------------------------------
# Episode execution driver
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class EpisodeStep:
    """Immutable record of a single ``observe -> think -> act -> step -> feedback`` transition."""

    observation: Observation
    action: Action
    feedback: Feedback
    next_observation: Observation
    think_trace: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        _freeze_mapping_attr(self, "think_trace", allow_none=True)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this step to a JSON-serializable plain dict."""
        return {
            "observation": self.observation.to_dict(),
            "action": self.action.to_dict(),
            "feedback": self.feedback.to_dict(),
            "next_observation": self.next_observation.to_dict(),
            "think_trace": (
                _serialize_value(self.think_trace) if self.think_trace is not None else None
            ),
        }


@dataclass(frozen=True)
class EpisodeResult:
    """Summary returned by :func:`run_episode`."""

    episode_id: str | None
    domain: Domain
    seed: int | None
    initial_observation: Observation
    final_observation: Observation
    steps: tuple[EpisodeStep, ...]
    total_reward: float
    done: bool
    truncated: bool

    @property
    def num_steps(self) -> int:
        """Return the number of environment steps executed."""
        return len(self.steps)

    def to_dict(self) -> dict[str, Any]:
        """Serialize this episode summary to a JSON-serializable plain dict."""
        return {
            "episode_id": self.episode_id,
            "domain": self.domain.name,
            "seed": self.seed,
            "initial_observation": self.initial_observation.to_dict(),
            "final_observation": self.final_observation.to_dict(),
            "steps": [step.to_dict() for step in self.steps],
            "total_reward": float(self.total_reward),
            "done": self.done,
            "truncated": self.truncated,
            "num_steps": self.num_steps,
        }


def run_episode(
    env: EnvironmentInterface,
    brain: BrainInterface,
    *,
    seed: int | None = None,
    max_steps: int = 64,
    run_think: bool = True,
) -> EpisodeResult:
    """Execute one complete interaction episode between *env* and *brain*."""
    if not is_strict_int(max_steps) or max_steps < 1:
        raise ValueError(f"max_steps must be an int >= 1, got {max_steps!r}")
    if not isinstance(run_think, bool):
        raise ValueError(f"run_think must be bool, got {run_think!r}")

    initial_obs = env.reset(seed=seed)
    brain.reset(episode_id=initial_obs.episode_id)

    obs = initial_obs
    steps: list[EpisodeStep] = []
    total_reward = 0.0
    reached_done = obs.done

    for _ in range(max_steps):
        if reached_done:
            break
        brain.observe(obs)
        think_trace = brain.think() if run_think else None
        action = brain.act()
        next_obs, fb = env.step(action)
        brain.feedback(fb)
        steps.append(
            EpisodeStep(
                observation=obs,
                action=action,
                feedback=fb,
                next_observation=next_obs,
                think_trace=think_trace,
            )
        )
        total_reward += float(fb.reward)
        obs = next_obs
        if fb.done or next_obs.done:
            reached_done = True
            break

    return EpisodeResult(
        episode_id=initial_obs.episode_id,
        domain=env.domain,
        seed=seed,
        initial_observation=initial_obs,
        final_observation=obs,
        steps=tuple(steps),
        total_reward=float(total_reward),
        done=reached_done,
        truncated=not reached_done,
    )


__all__ = [
    "Action",
    "ActionRejection",
    "BrainInterface",
    "EnvironmentInterface",
    "EpisodeResult",
    "EpisodeStep",
    "Feedback",
    "Observation",
    "RejectionCode",
    "compute_qa_reward",
    "compute_reasoning_step_penalty",
    "compute_step_reward",
    "default_rewards_config",
    "run_episode",
]
