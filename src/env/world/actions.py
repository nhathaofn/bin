"""Reachability checks, action execution, and direct step helpers for :class:`MiniWorld`."""

from __future__ import annotations

from collections import deque
from collections.abc import Mapping, Sequence
from dataclasses import replace
from typing import Any

from src.env.interface import (
    Action,
    ActionRejection,
    Feedback,
    Observation,
    RejectionCode,
    compute_qa_reward,
    compute_step_reward,
)
from src.env.world.models import HopChain, TickRecord, WorldEntity
from src.env.world.ontology import (
    AVAILABLE_ACTIONS,
    SPATIAL_REL_NAMES,
    EntityKind,
    SpatialRel,
    _concept_slug,
)
from src.env.world.queries import _build_children_map
from src.representation.frames import FrameArgument, FrameEntity, SemanticFrame
from src.representation.graph import (
    Domain,
    EdgeType,
    Intent,
    ModifierFlag,
    NodeKind,
    graphs_isomorphic,
)
from src.utils import is_strict_int

__all__ = ["_WorldActionsMixin"]


def _err(code: RejectionCode, message: str, /, **details: Any) -> ActionRejection:
    """Compact constructor for structured :class:`ActionRejection` payloads."""
    return ActionRejection(code=code, message=message, details=details)


class _WorldActionsMixin:
    """Mixin implementing structured action validation, execution, and convenience methods."""

    def _resolve_root(self, entity_id: str) -> tuple[str | None, str | None, list[tuple[str, str]]]:
        """Walk parents from *entity_id* outward.

        Returns ``(root_room_id, holding_agent_id, ancestors_inner_to_outer)`` where each entry
        in ``ancestors_inner_to_outer`` is ``(parent_id, child_rel_to_parent)`` for non-room,
        non-agent intermediate parents.
        """
        ancestors: list[tuple[str, str]] = []
        visited: set[str] = {entity_id}
        cur = self._entities.get(entity_id)
        if cur is None:
            return None, None, ancestors
        if cur.kind == EntityKind.ROOM:
            return cur.entity_id, None, ancestors
        if cur.kind == EntityKind.AGENT:
            return cur.location_id, cur.entity_id, ancestors

        while cur is not None:
            if cur.held_by is not None:
                holder = self._entities.get(cur.held_by)
                if holder is None:
                    return None, cur.held_by, ancestors
                return holder.location_id, holder.entity_id, ancestors
            if cur.location_id is None:
                return None, None, ancestors
            parent_id = cur.location_id
            rel = cur.location_rel
            if parent_id in visited:
                return None, None, ancestors
            visited.add(parent_id)
            parent = self._entities.get(parent_id)
            if parent is None:
                return None, None, ancestors
            if parent.kind == EntityKind.ROOM:
                return parent.entity_id, None, ancestors
            ancestors.append((parent_id, rel))
            cur = parent
        return None, None, ancestors

    def _is_ancestor(self, candidate_ancestor_id: str, node_id: str) -> bool:
        """Return True iff *candidate_ancestor_id* equals or strictly contains *node_id*."""
        if candidate_ancestor_id == node_id:
            return True
        visited: set[str] = {node_id}
        cur = self._entities.get(node_id)
        while cur is not None and cur.location_id is not None:
            pid = cur.location_id
            if pid == candidate_ancestor_id:
                return True
            if pid in visited:
                return False
            visited.add(pid)
            cur = self._entities.get(pid)
        return False

    def _check_reachable(
        self,
        agent_id: str,
        target_id: str,
        *,
        allow_held_by_self: bool = True,
        allow_held_by_other: bool = False,
    ) -> ActionRejection | None:
        """Verify *agent_id* can physically access *target_id* (same room & open ancestors)."""
        agent = self._entities[agent_id]
        target = self._entities[target_id]
        root_room, holder_id, ancestors_inner = self._resolve_root(target_id)

        if target.kind == EntityKind.ROOM:
            if agent.location_id != target.entity_id:
                return _err(
                           RejectionCode.WRONG_ROOM,
                           f"Agent {agent_id} is in {agent.location_id}, not {target.entity_id}",
                           agent_id=agent_id,
                           agent_room=agent.location_id,
                           target_id=target_id,
                           target_room=target.entity_id,
                       )
            return None

        if holder_id is not None:
            if holder_id == agent_id:
                if not allow_held_by_self and target.held_by == agent_id:
                    return _err(
                               RejectionCode.ALREADY_HELD,
                               f"Agent {agent_id} is already holding {target_id}",
                               agent_id=agent_id,
                               target_id=target_id,
                           )
            else:
                if root_room != agent.location_id:
                    return _err(
                               RejectionCode.WRONG_ROOM,
                               f"Target {target_id} is in another room ({root_room})",
                               agent_id=agent_id,
                               agent_room=agent.location_id,
                               target_id=target_id,
                               target_room=root_room,
                               held_by=holder_id,
                           )
                if not allow_held_by_other:
                    return _err(
                               RejectionCode.OUT_OF_REACH,
                               f"Target {target_id} is currently held by {holder_id}",
                               agent_id=agent_id,
                               target_id=target_id,
                               held_by=holder_id,
                           )
        else:
            if root_room is None:
                return _err(
                           RejectionCode.OUT_OF_REACH,
                           f"Target {target_id} is not currently placed in the world",
                           agent_id=agent_id,
                           target_id=target_id,
                       )
            if root_room != agent.location_id:
                return _err(
                           RejectionCode.WRONG_ROOM,
                           f"Agent {agent_id} is in {agent.location_id}, "
                        f"but {target_id} is in {root_room}",
                           agent_id=agent_id,
                           agent_room=agent.location_id,
                           target_id=target_id,
                           target_room=root_room,
                       )

        # Walk enclosing containers outermost -> innermost so outer locks/closures report first.
        for depth_from_outer, (anc_id, child_rel) in enumerate(reversed(ancestors_inner)):
            if child_rel != SpatialRel.AT_IN.value:
                continue
            anc = self._entities[anc_id]
            if anc.kind != EntityKind.CONTAINER:
                continue
            if anc.is_locked:
                return _err(
                           RejectionCode.CONTAINER_LOCKED,
                           f"Cannot access {target_id}: enclosing container {anc_id} is locked",
                           agent_id=agent_id,
                           target_id=target_id,
                           blocking_container=anc_id,
                           ancestor_index=depth_from_outer,
                       )
            if not anc.is_open:
                return _err(
                           RejectionCode.CONTAINER_CLOSED,
                           f"Cannot access {target_id}: enclosing container {anc_id} is closed",
                           agent_id=agent_id,
                           target_id=target_id,
                           blocking_container=anc_id,
                           ancestor_index=depth_from_outer,
                       )
        return None

    def _resolve_agent_arg(
        self, args: Mapping[str, Any], *, keys: Sequence[str] = ("agent", "agent_id", "from")
    ) -> tuple[str | None, ActionRejection | None]:
        raw: Any = None
        provided = False
        for k in keys:
            if k in args:
                raw = args[k]
                provided = True
                break
        if not provided or raw is None:
            if self._active_agent_id is None:
                return None, _err(RejectionCode.NOT_FOUND, "No active agent exists in MiniWorld")
            return self._active_agent_id, None
        if not isinstance(raw, str) or not raw.strip():
            return None, _err(
                             RejectionCode.INVALID_ARGS,
                             f"Agent id must be a non-empty string, got {raw!r}",
                             agent=raw,
                         )
        ent = self._entities.get(raw)
        if ent is None:
            return None, _err(RejectionCode.NOT_FOUND, f"Unknown agent {raw!r}", agent_id=raw)
        if ent.kind != EntityKind.AGENT:
            return None, _err(
                             RejectionCode.INVALID_ARGS,
                             f"Entity {raw!r} is a {ent.kind.value}, not an AGENT",
                             entity_id=raw,
                             kind=ent.kind.value,
                         )
        return raw, None

    @staticmethod
    def _pick_arg(args: Mapping[str, Any], keys: Sequence[str]) -> tuple[bool, Any]:
        for k in keys:
            if k in args and args[k] is not None:
                return True, args[k]
        return False, None


    def _reject(
        self,
        action_cmd: str,
        agent_id: str | None,
        args: Mapping[str, Any],
        rejection: ActionRejection | RejectionCode,
        message: str | None = None,
        /,
        *,
        info: Mapping[str, Any] | None = None,
        **details: Any,
    ) -> tuple[Observation, Feedback]:
        """Record a rejected attempt WITHOUT mutating world state or incrementing ``tick``."""
        if isinstance(rejection, RejectionCode):
            if message is None:
                raise ValueError("message is required when calling _reject with a RejectionCode")
            rejection = ActionRejection(code=rejection, message=message, details=dict(details))
        rejection.validate()
        seq = self._history_seq
        self._history_seq += 1
        rec = TickRecord(
            seq=seq,
            prev_tick=self._tick,
            tick=self._tick,
            action_cmd=action_cmd,
            agent_id=agent_id,
            args=dict(args),
            accepted=False,
            rejection=rejection,
            before={},
            after={},
            state_delta={},
            event_frame=None,
        )
        self._history.append(rec)
        self._last_state_delta = {}
        self._last_frame = None
        self._last_text = rejection.message
        reward = compute_step_reward(accepted=False, rewards=self._rewards_cfg)
        fb = Feedback(
            reward=reward,
            accepted=False,
            correct=False,
            done=self._done,
            tick=self._tick,
            rejection=rejection,
            info=dict(info) if info is not None else {"action_cmd": action_cmd},
        )
        fb.validate(max_entity_slots=self._structure_cfg.max_entity_slots)
        return self.observe(), fb

    def _commit(
        self,
        action_cmd: str,
        agent_id: str | None,
        args: Mapping[str, Any],
        *,
        updates: Mapping[str, WorldEntity],
        before: Mapping[str, Any],
        after: Mapping[str, Any],
        state_delta: Mapping[str, Any],
        event_frame: SemanticFrame | None,
        summary_text: str,
        info: Mapping[str, Any] | None = None,
        hop_chain: HopChain | None = None,
    ) -> tuple[Observation, Feedback]:
        """Atomically apply entity updates, increment ``tick``, and append a :class:`TickRecord`."""
        prev_tick = self._tick
        next_tick = prev_tick + 1
        for eid, ent in updates.items():
            stamped = replace(ent, updated_tick=next_tick)
            self._entities[eid] = stamped
        self._tick = next_tick
        self._refresh_fact_ticks()

        seq = self._history_seq
        self._history_seq += 1
        rec = TickRecord(
            seq=seq,
            prev_tick=prev_tick,
            tick=next_tick,
            action_cmd=action_cmd,
            agent_id=agent_id,
            args=dict(args),
            accepted=True,
            rejection=None,
            before=dict(before),
            after=dict(after),
            state_delta=dict(state_delta),
            event_frame=event_frame,
        )
        self._history.append(rec)
        self._last_state_delta = dict(state_delta)
        self._last_frame = event_frame
        self._last_text = summary_text

        reward = compute_step_reward(
            accepted=True,
            apply_step_cost=self._apply_step_cost,
            rewards=self._rewards_cfg,
        )
        fb_info: dict[str, Any] = {"action_cmd": action_cmd, "state_delta": dict(state_delta)}
        if info is not None:
            fb_info.update(info)
        fb = Feedback(
            reward=reward,
            accepted=True,
            correct=True,
            done=self._done,
            tick=next_tick,
            rejection=None,
            hop_chain=hop_chain.to_dict() if hop_chain is not None else None,
            info=fb_info,
        )
        fb.validate(max_entity_slots=self._structure_cfg.max_entity_slots)
        return self.observe(), fb

    def step(self, action: Action) -> tuple[Observation, Feedback]:
        """Execute a structured :class:`Action` and return ``(next_observation, feedback)``."""
        if not isinstance(action, Action):
            raise ValueError(f"Expected Action instance, got {type(action).__name__}")
        action.validate(
            max_entity_slots=self._structure_cfg.max_entity_slots,
            max_frame_depth=self._structure_cfg.max_frame_depth,
        )
        if action.domain != Domain.NL:
            return self._reject(
                       action.action_cmd or "invalid",
                       None,
                       action.args,
                       RejectionCode.INVALID_DOMAIN,
                       f"MiniWorld only supports Domain.NL, got {action.domain.name}",
                       domain=action.domain.name,
                   )
        if self._done:
            return self._reject(
                       action.action_cmd or "noop",
                       self._active_agent_id,
                       action.args,
                       RejectionCode.EPISODE_DONE,
                       "Episode is already done; call reset() to start a new episode",
                       tick=self._tick,
                   )

        # Interactive QA response when pending_query is active and no world action_cmd is given.
        if action.action_cmd is None and self._pending_query is not None:
            q_ent, q_rel, q_target = self._pending_query
            q_rel_up = str(q_rel).strip().upper()
            if q_target is not None and q_rel_up in (SPATIAL_REL_NAMES | {"LOCATION"}):
                chain = self.query_is_in(q_ent, q_target)
                if chain.known and q_rel_up in SPATIAL_REL_NAMES and q_rel_up != SpatialRel.AT_IN.value:
                    exact_match = any(
                        h.dst_id == q_target and h.rel_type == q_rel_up for h in chain.hops
                    )
                    chain = replace(
                        chain,
                        query_rel=q_rel_up,
                        answer_id=q_target if exact_match else chain.hops[-1].dst_id,
                        answer_value=exact_match,
                    )
            else:
                chain = self.query(q_ent, q_rel, target_entity=q_target)
            expected_graph = self.answer_to_bin_graph(chain)
            abstained = bool(action.abstain) or (
                action.graph is not None and action.graph.intent == Intent.ABSTAIN
            )
            correct: bool | None
            if abstained:
                correct = not chain.known
            elif not chain.known:
                correct = False
            elif "answer_id" in action.args:
                correct = action.args["answer_id"] == chain.answer_id
            elif "answer_value" in action.args:
                raw_av = action.args["answer_value"]
                if isinstance(chain.answer_value, bool):
                    correct = isinstance(raw_av, bool) and raw_av is chain.answer_value
                else:
                    correct = not isinstance(raw_av, bool) and raw_av == chain.answer_value
            elif action.graph is not None:
                correct = graphs_isomorphic(action.graph, expected_graph)
            else:
                correct = False
            qa_reward = compute_qa_reward(
                known=chain.known,
                abstained=abstained,
                correct=correct if not abstained else None,
                rewards=self._rewards_cfg,
            )
            self._pending_query = None
            self._tick += 1
            seq = self._history_seq
            self._history_seq += 1
            rec = TickRecord(
                seq=seq,
                prev_tick=self._tick - 1,
                tick=self._tick,
                action_cmd="answer",
                agent_id=self._active_agent_id,
                args=dict(action.args),
                accepted=True,
                state_delta={"answered_query": q_ent, "known": chain.known, "correct": correct},
                event_frame=self.answer_to_frame(chain),
            )
            self._history.append(rec)
            self._last_frame = rec.event_frame
            self._last_state_delta = dict(rec.state_delta)
            fb = Feedback(
                reward=qa_reward,
                accepted=True,
                correct=correct,
                done=self._done,
                tick=self._tick,
                expected_graph=expected_graph,
                hop_chain=chain.to_dict(),
                info={"known": chain.known, "abstained": abstained},
            )
            fb.validate(max_entity_slots=self._structure_cfg.max_entity_slots)
            return self.observe(), fb

        if action.action_cmd is None:
            return self._reject(
                       "missing",
                       self._active_agent_id,
                       action.args,
                       RejectionCode.INVALID_ARGS,
                       "Action.action_cmd is required for MiniWorld transitions",
                       available_actions=list(AVAILABLE_ACTIONS),
                   )

        cmd = action.action_cmd.strip().lower()
        handlers = {
            "move": self._exec_move,
            "put": self._exec_put,
            "take": self._exec_take,
            "open": self._exec_open,
            "close": self._exec_close,
            "give": self._exec_give,
            "eat": self._exec_eat,
            "count": self._exec_count,
            "unlock": self._exec_unlock,
            "lock": self._exec_lock,
        }
        handler = handlers.get(cmd)
        if handler is None:
            return self._reject(
                       cmd,
                       self._active_agent_id,
                       action.args,
                       RejectionCode.UNKNOWN_ACTION,
                       f"Unknown MiniWorld action_cmd: {action.action_cmd!r}",
                       action_cmd=action.action_cmd,
                       available=list(AVAILABLE_ACTIONS),
                   )
        return handler(action.args)

    # -- Action executors ---------------------------------------------------

    def _exec_move(self, args: Mapping[str, Any]) -> tuple[Observation, Feedback]:
        agent_id, err = self._resolve_agent_arg(args)
        if err is not None or agent_id is None:
            return self._reject("move", agent_id, args, err)  # type: ignore[arg-type]

        found_dst, raw_dst = self._pick_arg(
            args, ("destination", "room", "room_id", "to", "target")
        )
        if not found_dst or not isinstance(raw_dst, str) or not raw_dst.strip():
            return self._reject(
                       "move",
                       agent_id,
                       args,
                       RejectionCode.INVALID_ARGS,
                       "move requires a destination room_id string",
                       args=dict(args),
                   )
        dst = self._entities.get(raw_dst)
        if dst is None:
            return self._reject(
                       "move",
                       agent_id,
                       args,
                       RejectionCode.NOT_FOUND,
                       f"Destination room {raw_dst!r} does not exist",
                       destination=raw_dst,
                   )
        if dst.kind != EntityKind.ROOM:
            return self._reject(
                       "move",
                       agent_id,
                       args,
                       RejectionCode.INVALID_ARGS,
                       f"Cannot move to {raw_dst!r}: kind is {dst.kind.value}, expected ROOM",
                       destination=raw_dst,
                       kind=dst.kind.value,
                   )

        agent = self._entities[agent_id]
        prev_room = agent.location_id
        if prev_room == raw_dst:
            return self._reject(
                       "move",
                       agent_id,
                       args,
                       RejectionCode.PRECONDITION_FAILED,
                       f"Agent {agent_id} is already in {raw_dst}",
                       agent_id=agent_id,
                       room_id=raw_dst,
                       reason="already_in_room",
                   )
        if (
            self._room_adjacency is not None
            and prev_room is not None
            and raw_dst not in self._room_adjacency.get(prev_room, frozenset())
        ):
            return self._reject(
                       "move",
                       agent_id,
                       args,
                       RejectionCode.OUT_OF_REACH,
                       f"Room {raw_dst} is not directly reachable from {prev_room}",
                       from_room=prev_room,
                       destination=raw_dst,
                   )

        updated = replace(agent, location_id=raw_dst, location_rel=SpatialRel.AT_IN.value)
        ev_args = [
            FrameArgument(EdgeType.AGENT, self.entity_to_frame_entity(agent)),
            FrameArgument(EdgeType.GOAL, self.entity_to_frame_entity(dst)),
        ]
        if prev_room is not None and prev_room in self._entities:
            ev_args.insert(
                1, FrameArgument(EdgeType.SOURCE, self.entity_to_frame_entity(self._entities[prev_room]))
            )
        ev_frame = SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:go",
            arguments=tuple(ev_args),
        )
        return self._commit(
            "move",
            agent_id,
            args,
            updates={agent_id: updated},
            before={agent_id: {"location_id": prev_room}},
            after={agent_id: {"location_id": raw_dst}},
            state_delta={"moved": agent_id, "from": prev_room, "to": raw_dst},
            event_frame=ev_frame,
            summary_text=f"{agent.proper_name or agent_id} moved to {raw_dst}.",
        )

    def _exec_open(self, args: Mapping[str, Any]) -> tuple[Observation, Feedback]:
        agent_id, err = self._resolve_agent_arg(args)
        if err is not None or agent_id is None:
            return self._reject("open", agent_id, args, err)  # type: ignore[arg-type]

        found_c, raw_cid = self._pick_arg(args, ("container", "container_id", "target", "item"))
        if not found_c or not isinstance(raw_cid, str) or not raw_cid.strip():
            return self._reject(
                       "open",
                       agent_id,
                       args,
                       RejectionCode.INVALID_ARGS,
                       "open requires a container_id string",
                       args=dict(args),
                   )
        target = self._entities.get(raw_cid)
        if target is None:
            return self._reject(
                       "open",
                       agent_id,
                       args,
                       RejectionCode.NOT_FOUND,
                       f"Container {raw_cid!r} does not exist",
                       container_id=raw_cid,
                   )
        if not target.openable:
            return self._reject(
                       "open",
                       agent_id,
                       args,
                       RejectionCode.NOT_OPENABLE,
                       f"Entity {raw_cid!r} ({target.concept_id}) cannot be opened",
                       container_id=raw_cid,
                       kind=target.kind.value,
                   )
        reach_err = self._check_reachable(agent_id, raw_cid)
        if reach_err is not None:
            return self._reject("open", agent_id, args, reach_err)
        if target.is_locked:
            return self._reject(
                       "open",
                       agent_id,
                       args,
                       RejectionCode.CONTAINER_LOCKED,
                       f"Container {raw_cid!r} is locked and must be unlocked first",
                       container_id=raw_cid,
                       key_id=target.key_id,
                       locked_by=target.locked_by,
                   )
        if target.is_open:
            return self._reject(
                       "open",
                       agent_id,
                       args,
                       RejectionCode.ALREADY_OPEN,
                       f"Container {raw_cid!r} is already open",
                       container_id=raw_cid,
                   )

        updated = replace(target, is_open=True)
        agent = self._entities[agent_id]
        ev_frame = SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:open",
            arguments=(
                FrameArgument(EdgeType.AGENT, self.entity_to_frame_entity(agent)),
                FrameArgument(EdgeType.PATIENT, self.entity_to_frame_entity(target)),
            ),
        )
        return self._commit(
            "open",
            agent_id,
            args,
            updates={raw_cid: updated},
            before={raw_cid: {"is_open": False}},
            after={raw_cid: {"is_open": True}},
            state_delta={"opened": raw_cid, "agent": agent_id},
            event_frame=ev_frame,
            summary_text=f"{agent.proper_name or agent_id} opened {raw_cid}.",
        )

    def _exec_close(self, args: Mapping[str, Any]) -> tuple[Observation, Feedback]:
        agent_id, err = self._resolve_agent_arg(args)
        if err is not None or agent_id is None:
            return self._reject("close", agent_id, args, err)  # type: ignore[arg-type]

        found_c, raw_cid = self._pick_arg(args, ("container", "container_id", "target", "item"))
        if not found_c or not isinstance(raw_cid, str) or not raw_cid.strip():
            return self._reject(
                       "close",
                       agent_id,
                       args,
                       RejectionCode.INVALID_ARGS,
                       "close requires a container_id string",
                       args=dict(args),
                   )
        target = self._entities.get(raw_cid)
        if target is None:
            return self._reject(
                       "close",
                       agent_id,
                       args,
                       RejectionCode.NOT_FOUND,
                       f"Container {raw_cid!r} does not exist",
                       container_id=raw_cid,
                   )
        if not target.openable:
            return self._reject(
                       "close",
                       agent_id,
                       args,
                       RejectionCode.NOT_OPENABLE,
                       f"Entity {raw_cid!r} ({target.concept_id}) cannot be closed",
                       container_id=raw_cid,
                       kind=target.kind.value,
                   )
        reach_err = self._check_reachable(agent_id, raw_cid)
        if reach_err is not None:
            return self._reject("close", agent_id, args, reach_err)
        if not target.is_open:
            return self._reject(
                       "close",
                       agent_id,
                       args,
                       RejectionCode.ALREADY_CLOSED,
                       f"Container {raw_cid!r} is already closed",
                       container_id=raw_cid,
                       is_locked=target.is_locked,
                   )

        updated = replace(target, is_open=False)
        agent = self._entities[agent_id]
        ev_frame = SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:close",
            arguments=(
                FrameArgument(EdgeType.AGENT, self.entity_to_frame_entity(agent)),
                FrameArgument(EdgeType.PATIENT, self.entity_to_frame_entity(target)),
            ),
        )
        return self._commit(
            "close",
            agent_id,
            args,
            updates={raw_cid: updated},
            before={raw_cid: {"is_open": True}},
            after={raw_cid: {"is_open": False}},
            state_delta={"closed": raw_cid, "agent": agent_id},
            event_frame=ev_frame,
            summary_text=f"{agent.proper_name or agent_id} closed {raw_cid}.",
        )

    def _exec_unlock(self, args: Mapping[str, Any]) -> tuple[Observation, Feedback]:
        agent_id, err = self._resolve_agent_arg(args)
        if err is not None or agent_id is None:
            return self._reject("unlock", agent_id, args, err)  # type: ignore[arg-type]

        found_c, raw_cid = self._pick_arg(args, ("container", "container_id", "target"))
        if not found_c or not isinstance(raw_cid, str) or not raw_cid.strip():
            return self._reject(
                       "unlock",
                       agent_id,
                       args,
                       RejectionCode.INVALID_ARGS,
                       "unlock requires a container_id string",
                       args=dict(args),
                   )
        target = self._entities.get(raw_cid)
        if target is None:
            return self._reject(
                       "unlock",
                       agent_id,
                       args,
                       RejectionCode.NOT_FOUND,
                       f"Container {raw_cid!r} does not exist",
                       container_id=raw_cid,
                   )
        if not target.lockable:
            return self._reject(
                       "unlock",
                       agent_id,
                       args,
                       RejectionCode.PRECONDITION_FAILED,
                       f"Entity {raw_cid!r} does not have a lock",
                       container_id=raw_cid,
                   )
        reach_err = self._check_reachable(agent_id, raw_cid)
        if reach_err is not None:
            return self._reject("unlock", agent_id, args, reach_err)
        if not target.is_locked:
            return self._reject(
                       "unlock",
                       agent_id,
                       args,
                       RejectionCode.ALREADY_UNLOCKED,
                       f"Container {raw_cid!r} is already unlocked",
                       container_id=raw_cid,
                   )
        _, raw_key = self._pick_arg(args, ("key", "key_id"))
        if target.key_id is not None:
            if raw_key is not None and raw_key != target.key_id:
                return self._reject(
                           "unlock",
                           agent_id,
                           args,
                           RejectionCode.MISSING_KEY,
                           f"Wrong key {raw_key!r} for {raw_cid!r} (requires {target.key_id!r})",
                           container_id=raw_cid,
                           required_key=target.key_id,
                           key=raw_key,
                       )
            key_ent = self._entities.get(target.key_id)
            if key_ent is None or key_ent.held_by != agent_id:
                return self._reject(
                           "unlock",
                           agent_id,
                           args,
                           RejectionCode.MISSING_KEY,
                           f"Agent {agent_id} must hold key {target.key_id!r} to unlock {raw_cid!r}",
                           agent_id=agent_id,
                           container_id=raw_cid,
                           required_key=target.key_id,
                       )

        prev_locker = target.locked_by
        updated = replace(target, is_locked=False, locked_by=None)
        agent = self._entities[agent_id]
        # Seed-grounded frame: NEG CONCEPT:locked property assertion (unlock verb is not in seed).
        ev_frame = SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:be",
            predicate_modifiers=ModifierFlag.NEG,
            arguments=(
                FrameArgument(EdgeType.THEME, self.entity_to_frame_entity(updated)),
                FrameArgument(
                    EdgeType.HAS_PROP,
                    FrameEntity(concept_id="CONCEPT:locked", kind=NodeKind.PROPERTY),
                ),
            ),
        )
        return self._commit(
            "unlock",
            agent_id,
            args,
            updates={raw_cid: updated},
            before={raw_cid: {"is_locked": True, "locked_by": prev_locker}},
            after={raw_cid: {"is_locked": False, "locked_by": None}},
            state_delta={"unlocked": raw_cid, "agent": agent_id, "key_id": target.key_id},
            event_frame=ev_frame,
            summary_text=f"{agent.proper_name or agent_id} unlocked {raw_cid}.",
        )

    def _exec_lock(self, args: Mapping[str, Any]) -> tuple[Observation, Feedback]:
        agent_id, err = self._resolve_agent_arg(args)
        if err is not None or agent_id is None:
            return self._reject("lock", agent_id, args, err)  # type: ignore[arg-type]

        found_c, raw_cid = self._pick_arg(args, ("container", "container_id", "target"))
        if not found_c or not isinstance(raw_cid, str) or not raw_cid.strip():
            return self._reject(
                       "lock",
                       agent_id,
                       args,
                       RejectionCode.INVALID_ARGS,
                       "lock requires a container_id string",
                       args=dict(args),
                   )
        target = self._entities.get(raw_cid)
        if target is None:
            return self._reject(
                       "lock",
                       agent_id,
                       args,
                       RejectionCode.NOT_FOUND,
                       f"Container {raw_cid!r} does not exist",
                       container_id=raw_cid,
                   )
        if not target.lockable:
            return self._reject(
                       "lock",
                       agent_id,
                       args,
                       RejectionCode.PRECONDITION_FAILED,
                       f"Entity {raw_cid!r} does not have a lock",
                       container_id=raw_cid,
                   )
        reach_err = self._check_reachable(agent_id, raw_cid)
        if reach_err is not None:
            return self._reject("lock", agent_id, args, reach_err)
        if target.is_locked:
            return self._reject(
                       "lock",
                       agent_id,
                       args,
                       RejectionCode.ALREADY_LOCKED,
                       f"Container {raw_cid!r} is already locked",
                       container_id=raw_cid,
                   )
        if target.is_open:
            return self._reject(
                       "lock",
                       agent_id,
                       args,
                       RejectionCode.PRECONDITION_FAILED,
                       f"Container {raw_cid!r} must be closed before locking",
                       container_id=raw_cid,
                       is_open=True,
                   )
        _, raw_key = self._pick_arg(args, ("key", "key_id"))
        if target.key_id is not None:
            if raw_key is not None and raw_key != target.key_id:
                return self._reject(
                           "lock",
                           agent_id,
                           args,
                           RejectionCode.MISSING_KEY,
                           f"Wrong key {raw_key!r} for {raw_cid!r}",
                           container_id=raw_cid,
                           required_key=target.key_id,
                       )
            key_ent = self._entities.get(target.key_id)
            if key_ent is None or key_ent.held_by != agent_id:
                return self._reject(
                           "lock",
                           agent_id,
                           args,
                           RejectionCode.MISSING_KEY,
                           f"Agent {agent_id} must hold key {target.key_id!r} to lock {raw_cid!r}",
                           agent_id=agent_id,
                           container_id=raw_cid,
                           required_key=target.key_id,
                       )

        updated = replace(target, is_locked=True, locked_by=agent_id)
        agent = self._entities[agent_id]
        ev_frame = SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:lock",
            arguments=(
                FrameArgument(EdgeType.AGENT, self.entity_to_frame_entity(agent)),
                FrameArgument(EdgeType.PATIENT, self.entity_to_frame_entity(target)),
            ),
        )
        return self._commit(
            "lock",
            agent_id,
            args,
            updates={raw_cid: updated},
            before={raw_cid: {"is_locked": False, "locked_by": None}},
            after={raw_cid: {"is_locked": True, "locked_by": agent_id}},
            state_delta={"locked": raw_cid, "agent": agent_id},
            event_frame=ev_frame,
            summary_text=f"{agent.proper_name or agent_id} locked {raw_cid}.",
        )

    def _exec_take(self, args: Mapping[str, Any]) -> tuple[Observation, Feedback]:
        agent_id, err = self._resolve_agent_arg(args)
        if err is not None or agent_id is None:
            return self._reject("take", agent_id, args, err)  # type: ignore[arg-type]

        found_i, raw_iid = self._pick_arg(args, ("item", "item_id", "target"))
        if not found_i or not isinstance(raw_iid, str) or not raw_iid.strip():
            return self._reject(
                       "take",
                       agent_id,
                       args,
                       RejectionCode.INVALID_ARGS,
                       "take requires an item_id string",
                       args=dict(args),
                   )
        item = self._entities.get(raw_iid)
        if item is None:
            return self._reject(
                       "take",
                       agent_id,
                       args,
                       RejectionCode.NOT_FOUND,
                       f"Item {raw_iid!r} does not exist",
                       item_id=raw_iid,
                   )
        if item.held_by == agent_id:
            return self._reject(
                       "take",
                       agent_id,
                       args,
                       RejectionCode.ALREADY_HELD,
                       f"Agent {agent_id} is already holding {raw_iid!r}",
                       agent_id=agent_id,
                       item_id=raw_iid,
                   )
        if item.kind in {EntityKind.ROOM, EntityKind.AGENT} or not item.portable:
            return self._reject(
                       "take",
                       agent_id,
                       args,
                       RejectionCode.NOT_PORTABLE,
                       f"Entity {raw_iid!r} is not portable",
                       item_id=raw_iid,
                       kind=item.kind.value,
                   )
        has_qty, raw_qty = self._pick_arg(args, ("quantity", "count", "amount"))
        if has_qty and (not is_strict_int(raw_qty) or raw_qty < 1):
            return self._reject(
                       "take",
                       agent_id,
                       args,
                       RejectionCode.INVALID_ARGS,
                       f"take quantity must be an int >= 1, got {raw_qty!r}",
                       quantity=raw_qty,
                   )
        if item.quantity <= 0 or (has_qty and raw_qty > item.quantity):
            return self._reject(
                       "take",
                       agent_id,
                       args,
                       RejectionCode.INSUFFICIENT_QUANTITY,
                       f"Insufficient quantity of {raw_iid!r}: "
                        f"available={item.quantity}, requested={raw_qty if has_qty else 1}",
                       item_id=raw_iid,
                       available=item.quantity,
                       requested=raw_qty if has_qty else 1,
                   )

        reach_err = self._check_reachable(agent_id, raw_iid, allow_held_by_self=False)
        if reach_err is not None:
            return self._reject("take", agent_id, args, reach_err)

        prev_loc = item.location_id
        prev_rel = item.location_rel
        agent = self._entities[agent_id]

        if has_qty and raw_qty < item.quantity:
            split_id = self._next_entity_id(
                f"{_concept_slug(item.concept_id)}_split", color=item.color
            )
            rem = replace(item, quantity=item.quantity - raw_qty)
            taken = replace(
                item,
                entity_id=split_id,
                location_id=None,
                held_by=agent_id,
                quantity=raw_qty,
                created_tick=self._tick + 1,
                updated_tick=self._tick + 1,
            )
            updates = {raw_iid: rem, split_id: taken}
            before = {raw_iid: {"quantity": item.quantity, "location_id": prev_loc}}
            after = {
                raw_iid: {"quantity": rem.quantity, "location_id": prev_loc},
                split_id: {"quantity": raw_qty, "held_by": agent_id},
            }
            delta = {
                "taken": split_id,
                "source_item": raw_iid,
                "quantity": raw_qty,
                "from": prev_loc,
                "agent": agent_id,
            }
            theme_fe = self.entity_to_frame_entity(taken, include_quantity=True)
        else:
            updated = replace(item, location_id=None, held_by=agent_id)
            updates = {raw_iid: updated}
            before = {raw_iid: {"location_id": prev_loc, "location_rel": prev_rel, "held_by": None}}
            after = {raw_iid: {"location_id": None, "held_by": agent_id}}
            delta = {"taken": raw_iid, "quantity": item.quantity, "from": prev_loc, "agent": agent_id}
            theme_fe = self.entity_to_frame_entity(item)

        ev_args = [
            FrameArgument(EdgeType.AGENT, self.entity_to_frame_entity(agent)),
            FrameArgument(EdgeType.THEME, theme_fe),
        ]
        if prev_loc is not None and prev_loc in self._entities:
            ev_args.append(
                FrameArgument(EdgeType.SOURCE, self.entity_to_frame_entity(self._entities[prev_loc]))
            )
        ev_frame = SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:take",
            arguments=tuple(ev_args),
        )
        return self._commit(
            "take",
            agent_id,
            args,
            updates=updates,
            before=before,
            after=after,
            state_delta=delta,
            event_frame=ev_frame,
            summary_text=f"{agent.proper_name or agent_id} took {raw_iid}.",
        )

    def _exec_put(self, args: Mapping[str, Any]) -> tuple[Observation, Feedback]:
        agent_id, err = self._resolve_agent_arg(args)
        if err is not None or agent_id is None:
            return self._reject("put", agent_id, args, err)  # type: ignore[arg-type]

        found_i, raw_iid = self._pick_arg(args, ("item", "item_id"))
        found_d, raw_did = self._pick_arg(
            args, ("destination", "container", "container_id", "location", "target", "to")
        )
        if (
            not found_i
            or not isinstance(raw_iid, str)
            or not raw_iid.strip()
            or not found_d
            or not isinstance(raw_did, str)
            or not raw_did.strip()
        ):
            return self._reject(
                       "put",
                       agent_id,
                       args,
                       RejectionCode.INVALID_ARGS,
                       "put requires item_id and destination strings",
                       args=dict(args),
                   )
        item = self._entities.get(raw_iid)
        if item is None:
            return self._reject(
                       "put",
                       agent_id,
                       args,
                       RejectionCode.NOT_FOUND,
                       f"Item {raw_iid!r} does not exist",
                       item_id=raw_iid,
                   )
        dst = self._entities.get(raw_did)
        if dst is None:
            return self._reject(
                       "put",
                       agent_id,
                       args,
                       RejectionCode.NOT_FOUND,
                       f"Destination {raw_did!r} does not exist",
                       destination=raw_did,
                   )

        has_rel, raw_rel = self._pick_arg(args, ("rel", "rel_type", "relation"))
        if has_rel:
            if not isinstance(raw_rel, str) or raw_rel.strip().upper() not in SPATIAL_REL_NAMES:
                return self._reject(
                           "put",
                           agent_id,
                           args,
                           RejectionCode.INVALID_ARGS,
                           f"Invalid spatial relation {raw_rel!r}",
                           rel=raw_rel,
                           valid=sorted(SPATIAL_REL_NAMES),
                       )
            rel = raw_rel.strip().upper()
        else:
            rel = (
                SpatialRel.AT_ON.value
                if dst.kind == EntityKind.SURFACE
                else SpatialRel.AT_IN.value
            )

        # Reject self-containment and any containment cycle immediately.
        if self._is_ancestor(raw_iid, raw_did):
            return self._reject(
                       "put",
                       agent_id,
                       args,
                       RejectionCode.CONTAINMENT_CYCLE,
                       f"Cannot place {raw_iid!r} into/onto {raw_did!r}: creates containment cycle",
                       item_id=raw_iid,
                       destination=raw_did,
                   )

        if item.kind in {EntityKind.ROOM, EntityKind.AGENT} or not item.portable:
            return self._reject(
                       "put",
                       agent_id,
                       args,
                       RejectionCode.NOT_PORTABLE,
                       f"Entity {raw_iid!r} is not portable",
                       item_id=raw_iid,
                       kind=item.kind.value,
                   )

        if rel == SpatialRel.AT_IN.value and dst.kind not in {EntityKind.ROOM, EntityKind.CONTAINER}:
            return self._reject(
                       "put",
                       agent_id,
                       args,
                       RejectionCode.NOT_A_CONTAINER,
                       f"Destination {raw_did!r} ({dst.kind.value}) cannot contain items AT_IN",
                       destination=raw_did,
                       kind=dst.kind.value,
                       rel=rel,
                   )
        if rel == SpatialRel.AT_ON.value and dst.kind not in {
            EntityKind.SURFACE,
            EntityKind.CONTAINER,
        }:
            return self._reject(
                       "put",
                       agent_id,
                       args,
                       RejectionCode.NOT_A_CONTAINER,
                       f"Destination {raw_did!r} ({dst.kind.value}) cannot support items AT_ON",
                       destination=raw_did,
                       kind=dst.kind.value,
                       rel=rel,
                   )
        if rel in {
            SpatialRel.AT_UNDER.value,
            SpatialRel.AT_NEAR.value,
            SpatialRel.AT_BESIDE.value,
        } and dst.kind in {EntityKind.ROOM, EntityKind.AGENT}:
            return self._reject(
                       "put",
                       agent_id,
                       args,
                       RejectionCode.INVALID_ARGS,
                       f"Destination {raw_did!r} ({dst.kind.value}) is invalid for {rel}",
                       destination=raw_did,
                       kind=dst.kind.value,
                       rel=rel,
                   )

        if item.quantity <= 0:
            return self._reject(
                       "put",
                       agent_id,
                       args,
                       RejectionCode.INSUFFICIENT_QUANTITY,
                       f"Item {raw_iid!r} has quantity 0 and cannot be placed",
                       item_id=raw_iid,
                       quantity=item.quantity,
                   )

        # Ensure item is in the agent's room (or held) before checking destination.
        item_room, item_holder, _ = self._resolve_root(raw_iid)
        agent = self._entities[agent_id]
        if item_holder != agent_id:
            if item_room is not None and item_room != agent.location_id:
                return self._reject(
                           "put",
                           agent_id,
                           args,
                           RejectionCode.WRONG_ROOM,
                           f"Item {raw_iid!r} is in another room ({item_room})",
                           agent_id=agent_id,
                           agent_room=agent.location_id,
                           item_id=raw_iid,
                           item_room=item_room,
                       )

        # Check destination reachability (same room + open/unlocked enclosing ancestors).
        dst_reach_err = self._check_reachable(agent_id, raw_did)
        if dst_reach_err is not None:
            return self._reject("put", agent_id, args, dst_reach_err)

        # If placing inside a container, verify the container itself is unlocked and open.
        if rel == SpatialRel.AT_IN.value and dst.kind == EntityKind.CONTAINER:
            if dst.is_locked:
                return self._reject(
                           "put",
                           agent_id,
                           args,
                           RejectionCode.CONTAINER_LOCKED,
                           f"Cannot put {raw_iid!r} in {raw_did!r}: container is locked",
                           item_id=raw_iid,
                           destination=raw_did,
                       )
            if not dst.is_open:
                return self._reject(
                           "put",
                           agent_id,
                           args,
                           RejectionCode.CONTAINER_CLOSED,
                           f"Cannot put {raw_iid!r} in {raw_did!r}: container is closed",
                           item_id=raw_iid,
                           destination=raw_did,
                       )

        # Finally verify the agent is actually holding the item.
        if item.held_by != agent_id:
            return self._reject(
                       "put",
                       agent_id,
                       args,
                       RejectionCode.NOT_HELD,
                       f"Agent {agent_id} must hold {raw_iid!r} before putting it down",
                       agent_id=agent_id,
                       item_id=raw_iid,
                       held_by=item.held_by,
                   )

        updated = replace(item, held_by=None, location_id=raw_did, location_rel=rel)
        ev_frame = SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:put",
            arguments=(
                FrameArgument(EdgeType.AGENT, self.entity_to_frame_entity(agent)),
                FrameArgument(EdgeType.THEME, self.entity_to_frame_entity(item)),
                FrameArgument(EdgeType.GOAL, self.entity_to_frame_entity(dst)),
            ),
        )
        return self._commit(
            "put",
            agent_id,
            args,
            updates={raw_iid: updated},
            before={raw_iid: {"held_by": agent_id, "location_id": None}},
            after={raw_iid: {"held_by": None, "location_id": raw_did, "location_rel": rel}},
            state_delta={"put": raw_iid, "destination": raw_did, "rel": rel, "agent": agent_id},
            event_frame=ev_frame,
            summary_text=f"{agent.proper_name or agent_id} put {raw_iid} {rel} {raw_did}.",
        )

    def _exec_give(self, args: Mapping[str, Any]) -> tuple[Observation, Feedback]:
        agent_id, err = self._resolve_agent_arg(args)
        if err is not None or agent_id is None:
            return self._reject("give", agent_id, args, err)  # type: ignore[arg-type]

        found_i, raw_iid = self._pick_arg(args, ("item", "item_id"))
        found_r, raw_rid = self._pick_arg(args, ("recipient", "recipient_id", "to", "target"))
        if (
            not found_i
            or not isinstance(raw_iid, str)
            or not raw_iid.strip()
            or not found_r
            or not isinstance(raw_rid, str)
            or not raw_rid.strip()
        ):
            return self._reject(
                       "give",
                       agent_id,
                       args,
                       RejectionCode.INVALID_ARGS,
                       "give requires item_id and recipient_id strings",
                       args=dict(args),
                   )
        item = self._entities.get(raw_iid)
        if item is None:
            return self._reject(
                       "give",
                       agent_id,
                       args,
                       RejectionCode.NOT_FOUND,
                       f"Item {raw_iid!r} does not exist",
                       item_id=raw_iid,
                   )
        recipient = self._entities.get(raw_rid)
        if recipient is None:
            return self._reject(
                       "give",
                       agent_id,
                       args,
                       RejectionCode.NOT_FOUND,
                       f"Recipient {raw_rid!r} does not exist",
                       recipient_id=raw_rid,
                   )
        if recipient.kind != EntityKind.AGENT:
            return self._reject(
                       "give",
                       agent_id,
                       args,
                       RejectionCode.INVALID_ARGS,
                       f"Recipient {raw_rid!r} is a {recipient.kind.value}, expected AGENT",
                       recipient_id=raw_rid,
                       kind=recipient.kind.value,
                   )
        if raw_rid == agent_id:
            return self._reject(
                       "give",
                       agent_id,
                       args,
                       RejectionCode.SELF_TRANSFER,
                       f"Agent {agent_id} cannot give {raw_iid!r} to themselves",
                       agent_id=agent_id,
                       item_id=raw_iid,
                   )
        agent = self._entities[agent_id]
        if agent.location_id != recipient.location_id:
            return self._reject(
                       "give",
                       agent_id,
                       args,
                       RejectionCode.WRONG_ROOM,
                       f"Agent {agent_id} ({agent.location_id}) and recipient "
                        f"{raw_rid} ({recipient.location_id}) are in different rooms",
                       agent_id=agent_id,
                       agent_room=agent.location_id,
                       recipient_id=raw_rid,
                       recipient_room=recipient.location_id,
                   )
        if item.held_by != agent_id:
            return self._reject(
                       "give",
                       agent_id,
                       args,
                       RejectionCode.NOT_HELD,
                       f"Agent {agent_id} is not holding {raw_iid!r}",
                       agent_id=agent_id,
                       item_id=raw_iid,
                       held_by=item.held_by,
                   )

        has_qty, raw_qty = self._pick_arg(args, ("quantity", "count", "amount"))
        if has_qty and (not is_strict_int(raw_qty) or raw_qty < 1):
            return self._reject(
                       "give",
                       agent_id,
                       args,
                       RejectionCode.INVALID_ARGS,
                       f"give quantity must be an int >= 1, got {raw_qty!r}",
                       quantity=raw_qty,
                   )
        if item.quantity <= 0 or (has_qty and raw_qty > item.quantity):
            return self._reject(
                       "give",
                       agent_id,
                       args,
                       RejectionCode.INSUFFICIENT_QUANTITY,
                       f"Insufficient quantity of {raw_iid!r}: "
                        f"available={item.quantity}, requested={raw_qty if has_qty else 1}",
                       item_id=raw_iid,
                       available=item.quantity,
                       requested=raw_qty if has_qty else 1,
                   )

        if has_qty and raw_qty < item.quantity:
            gift_id = self._next_entity_id(
                f"{_concept_slug(item.concept_id)}_gift", color=item.color
            )
            rem = replace(item, quantity=item.quantity - raw_qty)
            gifted = replace(
                item,
                entity_id=gift_id,
                held_by=raw_rid,
                owner_id=raw_rid,
                location_id=None,
                quantity=raw_qty,
                created_tick=self._tick + 1,
                updated_tick=self._tick + 1,
            )
            updates = {raw_iid: rem, gift_id: gifted}
            before = {raw_iid: {"quantity": item.quantity, "held_by": agent_id}}
            after = {
                raw_iid: {"quantity": rem.quantity, "held_by": agent_id},
                gift_id: {"quantity": raw_qty, "held_by": raw_rid, "owner_id": raw_rid},
            }
            delta = {
                "given": gift_id,
                "source_item": raw_iid,
                "quantity": raw_qty,
                "from": agent_id,
                "to": raw_rid,
            }
            theme_fe = self.entity_to_frame_entity(gifted, include_quantity=True)
        else:
            prev_owner = item.owner_id
            updated = replace(item, held_by=raw_rid, owner_id=raw_rid, location_id=None)
            updates = {raw_iid: updated}
            before = {raw_iid: {"held_by": agent_id, "owner_id": prev_owner}}
            after = {raw_iid: {"held_by": raw_rid, "owner_id": raw_rid}}
            delta = {"given": raw_iid, "quantity": item.quantity, "from": agent_id, "to": raw_rid}
            theme_fe = self.entity_to_frame_entity(item)

        ev_frame = SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:give",
            arguments=(
                FrameArgument(EdgeType.AGENT, self.entity_to_frame_entity(agent)),
                FrameArgument(EdgeType.THEME, theme_fe),
                FrameArgument(EdgeType.RECIPIENT, self.entity_to_frame_entity(recipient)),
            ),
        )
        return self._commit(
            "give",
            agent_id,
            args,
            updates=updates,
            before=before,
            after=after,
            state_delta=delta,
            event_frame=ev_frame,
            summary_text=(
                f"{agent.proper_name or agent_id} gave {raw_iid} "
                f"to {recipient.proper_name or raw_rid}."
            ),
        )

    def _exec_eat(self, args: Mapping[str, Any]) -> tuple[Observation, Feedback]:
        agent_id, err = self._resolve_agent_arg(args)
        if err is not None or agent_id is None:
            return self._reject("eat", agent_id, args, err)  # type: ignore[arg-type]

        found_i, raw_iid = self._pick_arg(args, ("item", "item_id", "target"))
        if not found_i or not isinstance(raw_iid, str) or not raw_iid.strip():
            return self._reject(
                       "eat",
                       agent_id,
                       args,
                       RejectionCode.INVALID_ARGS,
                       "eat requires an item_id string",
                       args=dict(args),
                   )
        item = self._entities.get(raw_iid)
        if item is None:
            return self._reject(
                       "eat",
                       agent_id,
                       args,
                       RejectionCode.NOT_FOUND,
                       f"Item {raw_iid!r} does not exist",
                       item_id=raw_iid,
                   )

        has_qty, raw_qty = self._pick_arg(args, ("quantity", "count", "amount"))
        qty = 1 if not has_qty else raw_qty
        if not is_strict_int(qty) or qty < 1:
            return self._reject(
                       "eat",
                       agent_id,
                       args,
                       RejectionCode.INVALID_ARGS,
                       f"eat quantity must be an int >= 1, got {qty!r}",
                       quantity=qty,
                   )

        if item.kind in {EntityKind.ROOM, EntityKind.AGENT}:
            return self._reject(
                       "eat",
                       agent_id,
                       args,
                       RejectionCode.NOT_EDIBLE,
                       f"Entity {raw_iid!r} is not edible",
                       item_id=raw_iid,
                       kind=item.kind.value,
                   )
        if item.quantity == 0:
            if not item.edible:
                return self._reject(
                           "eat",
                           agent_id,
                           args,
                           RejectionCode.NOT_EDIBLE,
                           f"Item {raw_iid!r} ({item.concept_id}) is not edible",
                           item_id=raw_iid,
                           concept_id=item.concept_id,
                       )
            return self._reject(
                       "eat",
                       agent_id,
                       args,
                       RejectionCode.INSUFFICIENT_QUANTITY,
                       f"No {raw_iid!r} left to eat (quantity=0)",
                       item_id=raw_iid,
                       available=0,
                       requested=qty,
                   )

        reach_err = self._check_reachable(agent_id, raw_iid)
        if reach_err is not None:
            return self._reject("eat", agent_id, args, reach_err)

        if not item.edible:
            return self._reject(
                       "eat",
                       agent_id,
                       args,
                       RejectionCode.NOT_EDIBLE,
                       f"Item {raw_iid!r} ({item.concept_id}) is not edible",
                       item_id=raw_iid,
                       concept_id=item.concept_id,
                   )
        if item.quantity < qty:
            return self._reject(
                       "eat",
                       agent_id,
                       args,
                       RejectionCode.INSUFFICIENT_QUANTITY,
                       f"Cannot eat {qty} of {raw_iid!r}: only {item.quantity} available",
                       item_id=raw_iid,
                       available=item.quantity,
                       requested=qty,
                   )

        new_qty = item.quantity - qty
        updated = (
            replace(item, quantity=0, location_id=None, held_by=None)
            if new_qty == 0
            else replace(item, quantity=new_qty)
        )
        agent = self._entities[agent_id]
        eaten_view = replace(item, quantity=qty)
        patient_fe = (
            self.entity_to_frame_entity(eaten_view, include_quantity=True)
            if qty > 1
            else self.entity_to_frame_entity(item)
        )
        ev_frame = SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:eat",
            arguments=(
                FrameArgument(EdgeType.AGENT, self.entity_to_frame_entity(agent)),
                FrameArgument(EdgeType.PATIENT, patient_fe),
            ),
        )
        return self._commit(
            "eat",
            agent_id,
            args,
            updates={raw_iid: updated},
            before={
                raw_iid: {
                    "quantity": item.quantity,
                    "location_id": item.location_id,
                    "held_by": item.held_by,
                }
            },
            after={
                raw_iid: {
                    "quantity": updated.quantity,
                    "location_id": updated.location_id,
                    "held_by": updated.held_by,
                }
            },
            state_delta={
                "ate": raw_iid,
                "quantity_eaten": qty,
                "remaining_quantity": new_qty,
                "agent": agent_id,
            },
            event_frame=ev_frame,
            summary_text=f"{agent.proper_name or agent_id} ate {qty} of {raw_iid}.",
        )

    def _exec_count(self, args: Mapping[str, Any]) -> tuple[Observation, Feedback]:
        agent_id, err = self._resolve_agent_arg(args)
        if err is not None or agent_id is None:
            return self._reject("count", agent_id, args, err)  # type: ignore[arg-type]

        has_loc, raw_loc = self._pick_arg(
            args, ("location", "location_id", "container", "container_id", "room", "room_id", "target")
        )
        _, raw_concept = self._pick_arg(args, ("concept_id", "concept", "item_type"))
        _, raw_color = self._pick_arg(args, ("color",))
        _, raw_size = self._pick_arg(args, ("size",))
        recursive = bool(args.get("recursive", True))
        include_closed = bool(args.get("include_closed", False))

        if has_loc:
            if not isinstance(raw_loc, str) or not raw_loc.strip():
                return self._reject(
                           "count",
                           agent_id,
                           args,
                           RejectionCode.INVALID_ARGS,
                           f"count location must be a non-empty string, got {raw_loc!r}",
                           location=raw_loc,
                       )
            loc_ent = self._entities.get(raw_loc)
            if loc_ent is None:
                return self._reject(
                           "count",
                           agent_id,
                           args,
                           RejectionCode.NOT_FOUND,
                           f"Location {raw_loc!r} does not exist",
                           location=raw_loc,
                       )
            if loc_ent.kind == EntityKind.ITEM:
                return self._reject(
                           "count",
                           agent_id,
                           args,
                           RejectionCode.NOT_A_CONTAINER,
                           f"Cannot count inside plain item {raw_loc!r}",
                           location=raw_loc,
                           kind=loc_ent.kind.value,
                       )
            if loc_ent.kind == EntityKind.CONTAINER and not include_closed:
                reach_err = self._check_reachable(agent_id, raw_loc)
                if reach_err is not None:
                    return self._reject("count", agent_id, args, reach_err)
                if loc_ent.is_locked:
                    return self._reject(
                               "count",
                               agent_id,
                               args,
                               RejectionCode.CONTAINER_LOCKED,
                               f"Cannot count inside locked container {raw_loc!r}",
                               location=raw_loc,
                           )
                if not loc_ent.is_open:
                    return self._reject(
                               "count",
                               agent_id,
                               args,
                               RejectionCode.CONTAINER_CLOSED,
                               f"Cannot count inside closed container {raw_loc!r}",
                               location=raw_loc,
                           )
            elif loc_ent.kind in {EntityKind.ROOM, EntityKind.SURFACE} and not include_closed:
                reach_err = self._check_reachable(agent_id, raw_loc)
                if reach_err is not None:
                    return self._reject("count", agent_id, args, reach_err)
            elif loc_ent.kind == EntityKind.AGENT and raw_loc != agent_id and not include_closed:
                agent = self._entities[agent_id]
                if loc_ent.location_id != agent.location_id:
                    return self._reject(
                               "count",
                               agent_id,
                               args,
                               RejectionCode.WRONG_ROOM,
                               f"Agent {raw_loc!r} is in another room ({loc_ent.location_id})",
                               agent_id=agent_id,
                               target_agent=raw_loc,
                           )

        total, matched_ids = self._compute_count(
            location_id=raw_loc if has_loc else None,
            concept_id=str(raw_concept) if raw_concept is not None else None,
            color=str(raw_color) if raw_color is not None else None,
            size=str(raw_size) if raw_size is not None else None,
            recursive=recursive,
            include_closed=include_closed,
        )

        theme_cid = str(raw_concept) if raw_concept is not None else "CONCEPT:object"
        props = tuple(
            p for p in (str(raw_size) if raw_size else None, str(raw_color) if raw_color else None) if p
        )
        theme_mods = ModifierFlag.PLURAL if total != 1 else ModifierFlag.NONE
        theme_fe = FrameEntity(
            concept_id=theme_cid,
            kind=NodeKind.ENTITY,
            modifiers=theme_mods,
            properties=props,
            quantity=str(total),
        )
        ev_args = [FrameArgument(EdgeType.THEME, theme_fe)]
        if has_loc and raw_loc in self._entities:
            ev_args.append(
                FrameArgument(EdgeType.LOCATION, self.entity_to_frame_entity(self._entities[raw_loc]))
            )
        ev_frame = SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:exist",
            arguments=tuple(ev_args),
        )
        delta = {
            "count": total,
            "matched_ids": list(matched_ids),
            "location_id": raw_loc if has_loc else None,
            "concept_id": str(raw_concept) if raw_concept is not None else None,
            "color": str(raw_color) if raw_color is not None else None,
            "size": str(raw_size) if raw_size is not None else None,
        }
        return self._commit(
            "count",
            agent_id,
            args,
            updates={},
            before={},
            after={},
            state_delta=delta,
            event_frame=ev_frame,
            summary_text=f"Count result: {total}.",
            info={"count": total, "matched_ids": list(matched_ids)},
        )

    def _compute_count(
        self,
        *,
        location_id: str | None = None,
        concept_id: str | None = None,
        color: str | None = None,
        size: str | None = None,
        recursive: bool = True,
        include_closed: bool = True,
    ) -> tuple[int, tuple[str, ...]]:
        """Read-only item quantity summation matching optional location & attribute filters."""
        if location_id is None:
            candidates = [
                e
                for e in self._entities.values()
                if e.kind == EntityKind.ITEM
                and e.quantity > 0
                and (e.location_id is not None or e.held_by is not None)
            ]
            if not include_closed:
                visible: list[WorldEntity] = []
                for ent in candidates:
                    _, _, ancs = self._resolve_root(ent.entity_id)
                    blocked = any(
                        rel == SpatialRel.AT_IN.value
                        and self._entities[aid].kind == EntityKind.CONTAINER
                        and (not self._entities[aid].is_open or self._entities[aid].is_locked)
                        for aid, rel in ancs
                    )
                    if not blocked:
                        visible.append(ent)
                candidates = visible
        else:
            if location_id not in self._entities:
                return 0, ()
            by_loc, by_holder = _build_children_map(self._entities)
            candidates = []
            queue: deque[str] = deque([location_id])
            visited: set[str] = {location_id}
            while queue:
                cur_id = queue.popleft()
                cur_ent = self._entities[cur_id]
                cur_closed = (
                    not include_closed
                    and cur_ent.kind == EntityKind.CONTAINER
                    and (not cur_ent.is_open or cur_ent.is_locked)
                )
                children = (
                    by_holder.get(cur_id, ())
                    if cur_ent.kind == EntityKind.AGENT
                    else by_loc.get(cur_id, ())
                )
                for ent in children:
                    if ent.entity_id in visited:
                        continue
                    if cur_closed and ent.location_rel == SpatialRel.AT_IN.value:
                        continue
                    if ent.kind == EntityKind.ITEM and ent.quantity > 0:
                        candidates.append(ent)
                    elif (
                        concept_id is not None
                        and ent.concept_id == concept_id
                        and ent.kind in {EntityKind.CONTAINER, EntityKind.SURFACE}
                    ):
                        candidates.append(ent)
                    if recursive and ent.kind in {EntityKind.CONTAINER, EntityKind.SURFACE}:
                        visited.add(ent.entity_id)
                        queue.append(ent.entity_id)

        matched: list[str] = []
        total = 0
        for ent in sorted(candidates, key=lambda e: e.entity_id):
            if concept_id is not None and ent.concept_id != concept_id:
                continue
            if color is not None and ent.color != color:
                continue
            if size is not None and ent.size != size:
                continue
            matched.append(ent.entity_id)
            total += int(ent.quantity)
        return total, tuple(matched)

    # -- Direct convenience action methods ----------------------------------

    def move(self, destination: str, *, agent_id: str | None = None) -> Feedback:
        """Move *agent_id* (default active agent) to room *destination*."""
        args: dict[str, Any] = {"destination": destination}
        if agent_id is not None:
            args["agent"] = agent_id
        _, fb = self.step(Action(action_cmd="move", args=args))
        return fb

    def put(
        self,
        item_id: str,
        destination: str,
        *,
        agent_id: str | None = None,
        rel: str | None = None,
    ) -> Feedback:
        """Place held *item_id* into/onto *destination*."""
        args: dict[str, Any] = {"item": item_id, "destination": destination}
        if agent_id is not None:
            args["agent"] = agent_id
        if rel is not None:
            args["rel"] = rel
        _, fb = self.step(Action(action_cmd="put", args=args))
        return fb

    def take(
        self,
        item_id: str,
        *,
        agent_id: str | None = None,
        quantity: int | None = None,
    ) -> Feedback:
        """Pick up *item_id* (or a partial *quantity*) into *agent_id*'s inventory."""
        args: dict[str, Any] = {"item": item_id}
        if agent_id is not None:
            args["agent"] = agent_id
        if quantity is not None:
            args["quantity"] = quantity
        _, fb = self.step(Action(action_cmd="take", args=args))
        return fb

    def open_container(self, container_id: str, *, agent_id: str | None = None) -> Feedback:
        """Open an unlocked, closed container."""
        args: dict[str, Any] = {"container": container_id}
        if agent_id is not None:
            args["agent"] = agent_id
        _, fb = self.step(Action(action_cmd="open", args=args))
        return fb

    open = open_container

    def close_container(self, container_id: str, *, agent_id: str | None = None) -> Feedback:
        """Close an open container."""
        args: dict[str, Any] = {"container": container_id}
        if agent_id is not None:
            args["agent"] = agent_id
        _, fb = self.step(Action(action_cmd="close", args=args))
        return fb

    def close(  # type: ignore[override]
        self,
        container_id: str | None = None,
        *,
        agent_id: str | None = None,
    ) -> Feedback | None:
        """Close *container_id* when provided, or act as ``EnvironmentInterface.close()``."""
        if container_id is None:
            return None
        return self.close_container(container_id, agent_id=agent_id)

    def unlock(
        self,
        container_id: str,
        *,
        agent_id: str | None = None,
        key_id: str | None = None,
    ) -> Feedback:
        """Unlock a locked container (requires holding ``container.key_id`` if set)."""
        args: dict[str, Any] = {"container": container_id}
        if agent_id is not None:
            args["agent"] = agent_id
        if key_id is not None:
            args["key"] = key_id
        _, fb = self.step(Action(action_cmd="unlock", args=args))
        return fb

    def lock(
        self,
        container_id: str,
        *,
        agent_id: str | None = None,
        key_id: str | None = None,
    ) -> Feedback:
        """Lock a closed, lockable container."""
        args: dict[str, Any] = {"container": container_id}
        if agent_id is not None:
            args["agent"] = agent_id
        if key_id is not None:
            args["key"] = key_id
        _, fb = self.step(Action(action_cmd="lock", args=args))
        return fb

    def give(
        self,
        item_id: str,
        recipient_id: str,
        *,
        agent_id: str | None = None,
        quantity: int | None = None,
    ) -> Feedback:
        """Transfer held *item_id* (or partial *quantity*) to *recipient_id* in same room."""
        args: dict[str, Any] = {"item": item_id, "recipient": recipient_id}
        if agent_id is not None:
            args["agent"] = agent_id
        if quantity is not None:
            args["quantity"] = quantity
        _, fb = self.step(Action(action_cmd="give", args=args))
        return fb

    def eat(
        self,
        item_id: str,
        *,
        agent_id: str | None = None,
        quantity: int = 1,
    ) -> Feedback:
        """Consume *quantity* units of a reachable edible item."""
        args: dict[str, Any] = {"item": item_id, "quantity": quantity}
        if agent_id is not None:
            args["agent"] = agent_id
        _, fb = self.step(Action(action_cmd="eat", args=args))
        return fb

    def count(
        self,
        *,
        location_id: str | None = None,
        concept_id: str | None = None,
        color: str | None = None,
        size: str | None = None,
        agent_id: str | None = None,
        recursive: bool = True,
        include_closed: bool = False,
    ) -> Feedback:
        """Execute a ``count`` action (increments ``tick``; result in ``feedback.info['count']``)."""
        args: dict[str, Any] = {
            "recursive": recursive,
            "include_closed": include_closed,
        }
        if location_id is not None:
            args["location"] = location_id
        if concept_id is not None:
            args["concept_id"] = concept_id
        if color is not None:
            args["color"] = color
        if size is not None:
            args["size"] = size
        if agent_id is not None:
            args["agent"] = agent_id
        _, fb = self.step(Action(action_cmd="count", args=args))
        return fb

    def close_env(self) -> None:
        """Explicit no-op alias (note :meth:`close` closes a container by name)."""
        return None

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: Any,
    ) -> None:
        # Override base __exit__ because self.close() is the container-closing action.
        self.close_env()
