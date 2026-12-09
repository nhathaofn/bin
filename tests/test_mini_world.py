"""Milestone M2 test suite: Environment <-> Brain contract, Mini-World, and Curriculum.

Covers:
1. Interface contract (NL & CODE domains, BinGraph/SemanticFrame, serialization, rewards, loop).
2. 100% Mini-World seed determinism (same seed identical, different seeds diverge, global RNG untouched).
3. All 8 core actions (`move`, `put`, `take`, `open`, `close`, `give`, `eat`, `count`) + `lock`/`unlock`
   helpers, valid execution & structured rejections leaving world state and tick unchanged.
4. Full `tick` history & `TRANSIENT` superseding (`valid_to_tick`) vs `DEFINITIONAL` facts in `MemoryStore`.
5. 2-4 hop transitive reasoning + `HopChain` ground truth verified against `MemoryStore.hybrid_retrieve()`
   and iterative multi-hop retrieval over `1,000+` distractor facts.
6. `UNKNOWN` queries -> abstention target (`known=False`, `Intent.ABSTAIN`) + interactive QA scoring.
7. Level 0-3 symmetric EN & VI curriculum via `SurfaceRealizer` & `BinGraph` (`graphs_isomorphic`).
8. Compositional OOD split -> 0% combination leakage, 100% atomic concept coverage in train.
9. MLC dynamic episodes -> guaranteed-OOV nonces, in-context `IS_A`/`HAS_PROP`, cross-lingual queries.
10. Natural variation rate strictly inside `20-30%` across multiple seeds & all 5 variation types.
11. Independent calibration split -> disjoint from train & eval, `15-20%` `UNKNOWN`, `conformal_alpha`
    read from `src/config.py`.
"""

from __future__ import annotations

import ast
import dataclasses
import json
import math
import pathlib
import random
import re
import unicodedata
from collections.abc import Iterator
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any

import numpy as np
import pytest

import src.env as env_pkg
import src.env.curriculum as curriculum_pkg
import src.env.curriculum_gen as curriculum_facade
import src.env.interface as interface_mod
import src.env.mini_world as mini_world_facade
import src.env.world as world_pkg
import src.memory as memory_pkg
import src.memory.store as memory_store_mod
import src.representation as repr_pkg
import src.representation.en_surface as en_surface_mod
import src.representation.vi_surface as vi_surface_mod
from src.config import ModelConfig, RewardsConfig, load_model_config
from src.env.curriculum_gen import (
    CROSS_LINGUAL_DIRECTIONS,
    DEFAULT_CALIBRATION_SIZE,
    VALID_LEVELS,
    VARIATION_TYPES,
    CurriculumBundle,
    CurriculumGenerator,
    apply_partial_unaccented_vi,
    has_unrendered_placeholder,
    verify_split_disjointness,
)
from src.env.interface import (
    Action,
    ActionRejection,
    BrainInterface,
    EnvironmentInterface,
    EpisodeResult,
    EpisodeStep,
    Feedback,
    Observation,
    RejectionCode,
    compute_qa_reward,
    compute_reasoning_step_penalty,
    compute_step_reward,
    default_rewards_config,
    run_episode,
)
from src.env.mini_world import (
    CORE_ACTIONS,
    HopChain,
    MiniWorld,
    TickRecord,
    compute_query_embed,
    create_multihop_scenario,
    inject_distractor_facts,
    retrieve_multihop_facts,
)
from src.memory import MemoryStore
from src.representation import SurfaceRealizer
from src.representation.frames import FrameArgument, FrameEntity, SemanticFrame
from src.representation.graph import (
    BinGraph,
    Domain,
    EdgeType,
    GraphEdge,
    GraphNode,
    Intent,
    Lang,
    ModifierFlag,
    NodeKind,
    graphs_isomorphic,
    is_arbitrary_var_name,
)
from tests.conftest import REPO_ROOT, SEED_DIR, make_base_model_config, make_seeded_store

ROOT = REPO_ROOT
_RAW_PLACEHOLDER_RE = re.compile(r"\{[A-Z_]+\}|CONCEPT:|ENTITY:|FUNC:|LITERAL:")


# ---------------------------------------------------------------------------
# Shared test fixtures & helpers
# ---------------------------------------------------------------------------


def _base_model_config() -> ModelConfig:
    return make_base_model_config()


def _make_seeded_store(tmp_path: pathlib.Path, name: str = "m2_store") -> MemoryStore:
    return make_seeded_store(tmp_path, name)


@pytest.fixture(scope="module")
def _shared_seeded_store(
    tmp_path_factory: pytest.TempPathFactory,
) -> Iterator[MemoryStore]:
    base_dir = tmp_path_factory.mktemp("m2_shared_store")
    store = make_seeded_store(base_dir, "readonly_seed")
    try:
        yield store
    finally:
        store.close()


@pytest.fixture(scope="module")
def _cached_default_bundles(
    _shared_seeded_store: MemoryStore,
) -> dict[int, tuple[CurriculumBundle, tuple[int, int, int, int], tuple[int, int, int, int]]]:
    """Build each default CurriculumBundle once per seed (reused across read-only test classes)."""
    cache: dict[
        int, tuple[CurriculumBundle, tuple[int, int, int, int], tuple[int, int, int, int]]
    ] = {}
    for seed in (42, 7, 2026):
        before = (
            _table_count(_shared_seeded_store, "concepts"),
            _table_count(_shared_seeded_store, "lexicon_en"),
            _table_count(_shared_seeded_store, "lexicon_vi"),
            _table_count(_shared_seeded_store, "semantic_facts"),
        )
        bundle = CurriculumGenerator(_shared_seeded_store, seed=seed).generate_bundle(seed=seed)
        after = (
            _table_count(_shared_seeded_store, "concepts"),
            _table_count(_shared_seeded_store, "lexicon_en"),
            _table_count(_shared_seeded_store, "lexicon_vi"),
            _table_count(_shared_seeded_store, "semantic_facts"),
        )
        cache[seed] = (bundle, before, after)
    return cache


def _assert_clean_surface(text: str) -> None:
    assert isinstance(text, str) and text.strip(), f"Empty realized sentence: {text!r}"
    assert not _RAW_PLACEHOLDER_RE.search(text), f"Leaked internal token in surface text: {text!r}"


def _sample_nl_frame() -> SemanticFrame:
    return SemanticFrame(
        intent=Intent.ASSERT,
        predicate="CONCEPT:at_in",
        arguments=(
            FrameArgument(
                role=EdgeType.THEME,
                entity=FrameEntity(concept_id="CONCEPT:cat", modifiers=ModifierFlag.DEF),
            ),
            FrameArgument(
                role=EdgeType.LOCATION,
                entity=FrameEntity(
                    concept_id="CONCEPT:box",
                    modifiers=ModifierFlag.DEF,
                    properties=("CONCEPT:red",),
                ),
            ),
        ),
        target_lang=Lang.EN,
    )


def _sample_code_graph() -> BinGraph:
    return BinGraph(
        domain=Domain.CODE,
        intent=Intent.CODE_PATCH,
        nodes=(
            GraphNode(
                slot_id=0,
                kind=NodeKind.SYMBOL_CODE,
                concept_id="CODE:parse_header",
                modifiers=ModifierFlag.PURE,
            ),
            GraphNode(
                slot_id=1,
                kind=NodeKind.SYMBOL_CODE,
                concept_id="CODE:validate_length",
                modifiers=ModifierFlag.FAILING,
            ),
            GraphNode(
                slot_id=2,
                kind=NodeKind.TYPE_CODE,
                concept_id="CODE:bool",
            ),
        ),
        edges=(
            GraphEdge(src=0, dst=1, edge_type=EdgeType.CALLS),
            GraphEdge(src=1, dst=2, edge_type=EdgeType.RETURNS),
        ),
        query_slots=(1,),
    )


@dataclass(frozen=True)
class _DummyHopChain:
    depth: int
    bridge_entities: tuple[str, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "depth": self.depth,
            "bridge_entities": list(self.bridge_entities),
        }


class _ScriptedBrain(BrainInterface):
    def __init__(self, actions: list[Action]) -> None:
        self._actions = list(actions)
        self.reset_episodes: list[str | None] = []
        self.observations: list[Observation] = []
        self.feedbacks: list[Feedback] = []
        self.think_calls: int = 0

    def reset(self, episode_id: str | None = None) -> None:
        self.reset_episodes.append(episode_id)

    def observe(self, obs: Observation) -> None:
        self.observations.append(obs)

    def think(self) -> dict[str, Any] | None:
        self.think_calls += 1
        return {"step": self.think_calls, "halted": True}

    def act(self) -> Action:
        idx = min(len(self.observations) - 1, len(self._actions) - 1)
        return self._actions[idx]

    def feedback(self, fb: Feedback) -> None:
        self.feedbacks.append(fb)


class _DummyEnv(EnvironmentInterface):
    def __init__(self, domain: Domain = Domain.NL, *, finish_at_tick: int | None = 2) -> None:
        self._domain = domain
        self._tick = 0
        self._seed: int | None = None
        self._finish_at_tick = finish_at_tick
        self.closed = False
        self.done = False

    @property
    def domain(self) -> Domain:
        return self._domain

    @property
    def tick(self) -> int:
        return self._tick

    def reset(self, seed: int | None = None) -> Observation:
        self._seed = seed
        self._tick = 0
        self.done = self._finish_at_tick == 0
        return self.observe()

    def observe(self) -> Observation:
        return Observation(
            text=f"state@{self._tick}",
            lang=Lang.EN if self._domain == Domain.NL else Lang.NEUTRAL,
            domain=self._domain,
            tick=self._tick,
            episode_id=f"ep_{self._seed}",
            graph=_sample_code_graph() if self._domain == Domain.CODE else None,
            available_actions=("step", "run_tests") if self._domain == Domain.CODE else ("move",),
            done=self.done,
            metadata={"seed": self._seed},
        )

    def step(self, action: Action) -> tuple[Observation, Feedback]:
        action.validate()
        if action.action_cmd == "bad":
            rej = ActionRejection(
                code=RejectionCode.INVALID_ARGS,
                message="Invalid command requested",
                details={"cmd": action.action_cmd},
            )
            fb = Feedback(
                reward=compute_step_reward(accepted=False),
                accepted=False,
                done=False,
                tick=self._tick,
                rejection=rej,
            )
            return self.observe(), fb

        self._tick += 1
        if self._finish_at_tick is not None and self._tick >= self._finish_at_tick:
            self.done = True
        reward = compute_qa_reward(known=True, abstained=False, correct=True) if self.done else 0.0
        fb = Feedback(
            reward=reward,
            accepted=True,
            correct=True if self.done else None,
            done=self.done,
            tick=self._tick,
            info={"cmd": action.action_cmd},
        )
        return self.observe(), fb

    def close(self) -> None:
        self.closed = True


def _build_controlled_world(seed: int = 101) -> MiniWorld:
    """Create a clean, deterministic MiniWorld with rooms, nested containers, items, and agents."""
    w = MiniWorld(seed=seed, auto_populate=False)
    w.add_room("ENTITY:kitchen_main", concept_id="CONCEPT:kitchen")
    w.add_room("ENTITY:bedroom_main", concept_id="CONCEPT:bedroom")

    w.add_agent(
        "ENTITY:agent_nam",
        proper_name="Nam",
        concept_id="CONCEPT:student",
        room_id="ENTITY:kitchen_main",
        set_active=True,
    )
    w.add_agent(
        "ENTITY:agent_lan",
        proper_name="Lan",
        concept_id="CONCEPT:friend",
        room_id="ENTITY:kitchen_main",
    )
    w.add_agent(
        "ENTITY:agent_minh",
        proper_name="Minh",
        concept_id="CONCEPT:teacher",
        room_id="ENTITY:bedroom_main",
    )

    w.add_surface(
        "ENTITY:dining_table_wood",
        concept_id="CONCEPT:table",
        room_id="ENTITY:kitchen_main",
        color="CONCEPT:brown",
        portable=False,
    )
    w.add_container(
        "ENTITY:outer_box_red",
        concept_id="CONCEPT:box",
        location_id="ENTITY:kitchen_main",
        color="CONCEPT:red",
        size="CONCEPT:big",
        openable=True,
        is_open=True,
        portable=True,
    )
    w.add_container(
        "ENTITY:inner_bag_blue",
        concept_id="CONCEPT:bag",
        location_id="ENTITY:outer_box_red",
        color="CONCEPT:blue",
        size="CONCEPT:small",
        openable=True,
        is_open=True,
        portable=True,
    )
    w.add_container(
        "ENTITY:locked_cabinet_oak",
        concept_id="CONCEPT:cabinet",
        location_id="ENTITY:kitchen_main",
        color="CONCEPT:brown",
        size="CONCEPT:big",
        openable=True,
        is_open=False,
        lockable=True,
        is_locked=True,
        key_id="ENTITY:brass_key",
        portable=False,
    )
    w.add_container(
        "ENTITY:open_bowl_white",
        concept_id="CONCEPT:bowl",
        location_id="ENTITY:dining_table_wood",
        location_rel="AT_ON",
        color="CONCEPT:white",
        openable=False,
        is_open=True,
        portable=True,
    )

    w.add_item(
        "ENTITY:brass_key",
        concept_id="CONCEPT:key",
        location_id="ENTITY:dining_table_wood",
        location_rel="AT_ON",
        color="CONCEPT:yellow",
        edible=False,
        portable=True,
    )
    w.add_item(
        "ENTITY:red_apples",
        concept_id="CONCEPT:apple",
        location_id="ENTITY:inner_bag_blue",
        color="CONCEPT:red",
        quantity=4,
        edible=True,
        portable=True,
    )
    w.add_item(
        "ENTITY:green_apple_bedroom",
        concept_id="CONCEPT:apple",
        location_id="ENTITY:bedroom_main",
        color="CONCEPT:green",
        quantity=2,
        edible=True,
        portable=True,
    )
    w.add_item(
        "ENTITY:secret_book",
        concept_id="CONCEPT:book",
        location_id="ENTITY:locked_cabinet_oak",
        color="CONCEPT:blue",
        edible=False,
        portable=True,
    )
    w.add_item(
        "ENTITY:heavy_door",
        concept_id="CONCEPT:door",
        location_id="ENTITY:kitchen_main",
        color="CONCEPT:brown",
        edible=False,
        portable=False,
    )
    return w


def _assert_rejected_no_state_change(
    world: MiniWorld,
    action_fn: Any,
    expected_code: RejectionCode,
) -> Feedback:
    before_snap = world.snapshot()
    before_tick = world.tick
    before_hist_len = len(world.history)
    result = action_fn()
    fb = result[1] if isinstance(result, tuple) else result
    assert isinstance(fb, Feedback)
    assert fb.accepted is False
    assert fb.rejection is not None
    assert fb.rejection.code is expected_code
    assert fb.tick == before_tick
    assert world.tick == before_tick

    after_snap = world.snapshot()
    assert after_snap["entities"] == before_snap["entities"]
    assert after_snap["facts"] == before_snap["facts"]
    assert after_snap["tick"] == before_snap["tick"]
    assert len(world.history) == before_hist_len + 1
    assert world.history[-1].accepted is False
    assert world.history[-1].rejection is not None
    assert world.history[-1].rejection.code is expected_code
    return fb


# ---------------------------------------------------------------------------
# 1. Interface Contract Tests (NL & CODE domains, serialization, rewards, loop)
# ---------------------------------------------------------------------------


class TestInterfaceContract:
    def test_rejection_code_and_action_rejection_roundtrip(self) -> None:
        rej = ActionRejection(
            code="CONTAINER_CLOSED",  # type: ignore[arg-type]
            message="The red box is closed.",
            details={"container": "ENTITY:red_box", "nested": ["a", "b"]},
        )
        assert rej.code is RejectionCode.CONTAINER_CLOSED
        assert rej.code == "CONTAINER_CLOSED"
        payload = rej.to_dict()
        encoded = json.dumps(payload, ensure_ascii=False)
        restored = ActionRejection.from_dict(json.loads(encoded))
        assert restored == rej

        payload["details"]["nested"].append("mutated")
        assert rej.details["nested"] == ["a", "b"]

        with pytest.raises(ValueError, match="Unknown RejectionCode"):
            RejectionCode.parse("NO_SUCH_CODE")
        with pytest.raises(ValueError, match="non-empty"):
            ActionRejection(code=RejectionCode.NOT_FOUND, message="   ").validate()

    def test_observation_nl_and_code_roundtrip(self) -> None:
        frame = _sample_nl_frame()
        nl_graph = frame.to_bin_graph()
        obs_nl = Observation(
            text="The cat is in the red box.",
            lang=Lang.EN,
            domain=Domain.NL,
            tick=3,
            episode_id="mw_ep_001",
            graph=nl_graph,
            frame=frame,
            state_delta={"added": ["AT_IN(cat, red_box)"]},
            available_actions=("move", "put", "take", "open", "close", "give", "eat", "count"),
            done=False,
            metadata={"room": "CONCEPT:kitchen"},
        )
        raw_nl = json.loads(json.dumps(obs_nl.to_dict(), ensure_ascii=False))
        restored_nl = Observation.from_dict(raw_nl)
        assert restored_nl == obs_nl
        assert restored_nl.graph is not None
        assert graphs_isomorphic(restored_nl.graph, nl_graph)

        code_graph = _sample_code_graph()
        obs_code = Observation(
            text="FAILED tests/test_parser.py::test_header",
            lang=Lang.NEUTRAL,
            domain=Domain.CODE,
            tick=1,
            episode_id="sandbox_01",
            graph=code_graph,
            frame=None,
            state_delta={"modified_files": ["src/parser.py"]},
            available_actions=("edit", "compile", "run_tests"),
            done=False,
            metadata={"exit_code": 1},
        )
        raw_code = json.loads(json.dumps(obs_code.to_dict()))
        restored_code = Observation.from_dict(raw_code)
        assert restored_code == obs_code
        assert restored_code.domain is Domain.CODE

    def test_observation_validation_guards(self) -> None:
        code_graph = _sample_code_graph()
        nl_frame = _sample_nl_frame()

        with pytest.raises(ValueError, match="does not match"):
            Observation(domain=Domain.NL, graph=code_graph).validate()
        with pytest.raises(ValueError, match="Domain.NL"):
            Observation(domain=Domain.CODE, frame=nl_frame).validate()
        with pytest.raises(ValueError, match="tick"):
            Observation(tick=-1).validate()
        with pytest.raises(ValueError, match="tick"):
            Observation(tick=True).validate()  # type: ignore[arg-type]
        with pytest.raises(ValueError, match="available_actions"):
            Observation(available_actions=("move", "")).validate()

        bad_graph = BinGraph(
            domain=Domain.NL,
            intent=Intent.ASSERT,
            nodes=(GraphNode(slot_id=0, kind=NodeKind.ENTITY, concept_id="CONCEPT:x_0"),),
            edges=(),
        )
        with pytest.raises(ValueError):
            Observation(domain=Domain.NL, graph=bad_graph).validate()

    def test_action_nl_and_code_roundtrip_and_guards(self) -> None:
        nl_frame = _sample_nl_frame()
        act_nl = Action(
            text_out="Tôi chưa biết.",
            lang=Lang.VI,
            domain=Domain.NL,
            action_cmd=None,
            args={},
            graph=nl_frame.to_bin_graph(),
            frame=nl_frame,
            abstain=True,
            clarify=False,
            trace={"steps": 4, "p_known": 0.12},
            metadata={"source": "unit_test"},
        )
        restored_nl = Action.from_dict(json.loads(json.dumps(act_nl.to_dict(), ensure_ascii=False)))
        assert restored_nl == act_nl

        act_code = Action(
            text_out="Patch validate_length and run pytest.",
            lang=Lang.EN,
            domain=Domain.CODE,
            action_cmd="apply_patch",
            args={"file": "src/parser.py", "line": 42},
            graph=_sample_code_graph(),
            tool_calls=(
                {"name": "edit_file", "path": "src/parser.py"},
                {"name": "pytest", "args": ["-q", "tests/test_parser.py"]},
            ),
            trace={"r_steps": 6},
        )
        restored_code = Action.from_dict(json.loads(json.dumps(act_code.to_dict())))
        assert restored_code == act_code

        with pytest.raises(ValueError, match="abstain=True and clarify=True"):
            Action(abstain=True, clarify=True).validate()
        with pytest.raises(ValueError, match="action_cmd"):
            Action(action_cmd="   ").validate()
        with pytest.raises(ValueError, match="tool_calls"):
            Action(tool_calls=({"name": ""},)).validate()
        with pytest.raises(ValueError, match="Domain.NL"):
            Action(domain=Domain.CODE, frame=nl_frame).validate()

    def test_feedback_roundtrip_hop_chain_and_guards(self) -> None:
        nl_graph = _sample_nl_frame().to_bin_graph()
        rej = ActionRejection(code=RejectionCode.CONTAINER_LOCKED, message="Cabinet is locked.")
        fb_rej = Feedback(
            reward=-1.0,
            accepted=False,
            correct=False,
            done=False,
            tick=5,
            rejection=rej,
            correction_text="Unlock the cabinet first.",
            correction_lang=Lang.EN,
            correction_graph=nl_graph,
            teach_payload={"concept_id": "CONCEPT:blorf", "is_a": "CONCEPT:container"},
            expected_text="The cat is in the red box.",
            expected_graph=nl_graph,
            hop_chain={"depth": 3, "bridge_entities": ["ENTITY:box_a", "ENTITY:bag_b"]},
            info={"latency_ms": 1.25},
        )
        restored = Feedback.from_dict(json.loads(json.dumps(fb_rej.to_dict(), ensure_ascii=False)))
        assert restored == fb_rej

        fb_obj = Feedback(
            reward=1,
            accepted=True,
            correct=True,
            tick=2,
            hop_chain=_DummyHopChain(depth=2, bridge_entities=("ENTITY:box_a",)),  # type: ignore[arg-type]
        )
        assert isinstance(fb_obj.reward, float)
        dumped = fb_obj.to_dict()
        assert dumped["hop_chain"] == {"depth": 2, "bridge_entities": ["ENTITY:box_a"]}

        with pytest.raises(ValueError, match="accepted=True"):
            Feedback(accepted=True, rejection=rej).validate()
        with pytest.raises(ValueError, match="reward"):
            Feedback(reward=math.nan).validate()
        with pytest.raises(ValueError, match="reward"):
            Feedback(reward=math.inf).validate()
        with pytest.raises(ValueError, match="reward"):
            Feedback(reward=True).validate()  # type: ignore[arg-type]

    def test_reward_helpers_read_from_config(self) -> None:
        cfg = load_model_config()
        r = cfg.rewards
        assert default_rewards_config() == r
        assert default_rewards_config(cfg) == r

        assert compute_qa_reward(known=True, abstained=False, correct=True) == pytest.approx(
            r.correct_answer
        )
        assert compute_qa_reward(known=True, abstained=False, correct=False) == pytest.approx(
            r.wrong_or_contradiction
        )
        assert compute_qa_reward(known=False, abstained=True) == pytest.approx(
            r.calibrated_abstain_unknown
        )
        assert compute_qa_reward(known=True, abstained=True) == pytest.approx(
            r.unnecessary_abstain_known
        )
        assert compute_qa_reward(known=False, abstained=False) == pytest.approx(
            r.wrong_or_contradiction
        )
        assert compute_qa_reward(
            known=True, abstained=False, correct=True, extra_steps=4
        ) == pytest.approx(r.correct_answer + 4 * r.extra_step_penalty)

        custom = RewardsConfig(
            correct_answer=2.5,
            wrong_or_contradiction=-3.0,
            calibrated_abstain_unknown=0.5,
            unnecessary_abstain_known=-0.75,
            extra_step_penalty=-0.05,
        )
        assert compute_qa_reward(
            known=True, abstained=False, correct=True, extra_steps=2, rewards=custom
        ) == pytest.approx(2.4)
        assert compute_step_reward(
            accepted=True, apply_step_cost=True, rewards=custom
        ) == pytest.approx(-0.05)
        assert compute_step_reward(accepted=False, extra_steps=1, rewards=custom) == pytest.approx(
            -3.05
        )
        assert compute_reasoning_step_penalty(5, target_steps=2, rewards=custom) == pytest.approx(
            -0.15
        )
        assert compute_reasoning_step_penalty(2, target_steps=5, rewards=custom) == 0.0

        with pytest.raises(ValueError, match="correct=True when known=False"):
            compute_qa_reward(known=False, abstained=False, correct=True)
        with pytest.raises(ValueError, match="correct \\(bool\\) is required"):
            compute_qa_reward(known=True, abstained=False, correct=None)
        with pytest.raises(ValueError, match="extra_steps"):
            compute_qa_reward(known=False, abstained=True, extra_steps=-1)

    def test_run_episode_context_manager_and_code_domain(self) -> None:
        cfg = load_model_config()
        actions = [
            Action(action_cmd="bad"),
            Action(action_cmd="move"),
            Action(action_cmd="move"),
        ]
        brain = _ScriptedBrain(actions)
        with _DummyEnv(Domain.NL, finish_at_tick=2) as env:
            result = run_episode(env, brain, seed=7, max_steps=10)
            assert not env.closed
        assert env.closed

        assert isinstance(result, EpisodeResult)
        assert result.done is True
        assert result.truncated is False
        assert result.num_steps == 3
        assert all(isinstance(s, EpisodeStep) for s in result.steps)
        assert result.steps[0].feedback.accepted is False
        assert result.steps[0].feedback.rejection is not None
        assert result.steps[0].feedback.rejection.code is RejectionCode.INVALID_ARGS
        assert brain.reset_episodes == ["ep_7"]
        assert brain.think_calls == 3
        expected_total = cfg.rewards.wrong_or_contradiction + cfg.rewards.correct_answer
        assert result.total_reward == pytest.approx(expected_total)
        serialized = json.loads(json.dumps(result.to_dict()))
        assert serialized["num_steps"] == 3
        assert serialized["domain"] == "NL"

        env_trunc = _DummyEnv(Domain.CODE, finish_at_tick=10)
        code_brain = _ScriptedBrain([Action(domain=Domain.CODE, action_cmd="run_tests")])
        trunc_res = run_episode(env_trunc, code_brain, seed=99, max_steps=3, run_think=False)
        assert trunc_res.domain is Domain.CODE
        assert trunc_res.done is False
        assert trunc_res.truncated is True
        assert trunc_res.num_steps == 3
        assert code_brain.think_calls == 0

        obs = env_trunc.observe()
        reply = code_brain.respond(obs)
        assert reply.action_cmd == "run_tests"
        assert code_brain.think_calls == 1


# ---------------------------------------------------------------------------
# 2. Mini-World Seed Determinism & Global RNG Isolation
# ---------------------------------------------------------------------------


class TestMiniWorldDeterminism:
    def test_same_seed_identical_and_different_seeds_diverge(self) -> None:
        w1 = MiniWorld(seed=2026)
        w2 = MiniWorld(seed=2026)
        w3 = MiniWorld(seed=2027)

        assert w1.snapshot() == w2.snapshot()
        assert w1.get_active_facts() == w2.get_active_facts()
        assert w1.tick == w2.tick == 0
        assert w1.domain is Domain.NL
        assert w1.snapshot() != w3.snapshot()

        # Matching query results across identical worlds
        sample_item = sorted(w1.items)[0]
        assert w1.query_location(sample_item) == w2.query_location(sample_item)

        # Executing identical actions keeps trajectories identical; reset restores tick=0
        rooms = sorted(w1.rooms)
        target_room = rooms[-1]
        fb1 = w1.move(target_room)
        fb2 = w2.move(target_room)
        assert fb1 == fb2
        assert w1.snapshot() == w2.snapshot()

        w1.reset(seed=2026)
        w2.reset(seed=2026)
        assert w1.tick == 0
        assert w1.snapshot() == w2.snapshot()

    def test_global_rng_untouched(self, tmp_path: pathlib.Path) -> None:
        random.seed(98765)
        np.random.seed(54321)
        py_state_before = random.getstate()
        np_state_before = np.random.get_state()

        w = MiniWorld(seed=42)
        w.build_chain(hops=3)
        w.reset(seed=77)
        sc = create_multihop_scenario(seed=13, hops=4, scenario_type="spatial")
        with _make_seeded_store(tmp_path, "rng_iso") as store:
            sc.sync_to_store(store)
            inject_distractor_facts(store, count=100, seed=19, exclude_ids=sc.world.all_entity_and_concept_ids())

        assert random.getstate() == py_state_before
        np_state_after = np.random.get_state()
        assert np_state_after[0] == np_state_before[0]
        assert np.array_equal(np_state_after[1], np_state_before[1])
        assert np_state_after[2:] == np_state_before[2:]

    def test_no_arbitrary_var_names_in_entities_or_graphs(self) -> None:
        w = MiniWorld(seed=42)
        for eid in w.all_entity_and_concept_ids():
            assert not is_arbitrary_var_name(eid), f"ReCOGS violation on ID: {eid!r}"
        for g in w.state_to_bin_graphs():
            g.validate()
            for node in g.nodes:
                if node.concept_id is not None:
                    assert not is_arbitrary_var_name(node.concept_id)

        with pytest.raises(ValueError):
            w.add_item("ENTITY:x_0", concept_id="CONCEPT:key", location_id=sorted(w.rooms)[0])


# ---------------------------------------------------------------------------
# 3. All 8 Actions (Valid Execution + Structured Rejection & State Preservation)
# ---------------------------------------------------------------------------


class TestMiniWorldActionsAndRejections:
    def test_all_eight_core_actions_valid_execution(self) -> None:
        assert set(CORE_ACTIONS) == {"move", "put", "take", "open", "close", "give", "eat", "count"}
        w = _build_controlled_world()

        # count (recursive, open containers): 4 red apples inside inner_bag -> outer_box -> kitchen
        fb_cnt = w.count(location_id="ENTITY:kitchen_main", concept_id="CONCEPT:apple")
        assert fb_cnt.accepted is True
        assert fb_cnt.info["count"] == 4
        assert w.tick == 1

        # take key via step(Action)
        _, fb_take_key = w.step(Action(action_cmd="take", args={"item_id": "ENTITY:brass_key"}))
        assert fb_take_key.accepted is True
        assert w.get_entity("ENTITY:brass_key").held_by == "ENTITY:agent_nam"  # type: ignore[union-attr]
        assert w.tick == 2

        # unlock + open locked cabinet
        fb_unlock = w.unlock("ENTITY:locked_cabinet_oak", key_id="ENTITY:brass_key")
        assert fb_unlock.accepted is True
        fb_open = w.open("ENTITY:locked_cabinet_oak")
        assert fb_open.accepted is True
        assert w.get_entity("ENTITY:locked_cabinet_oak").is_open is True  # type: ignore[union-attr]

        # take partial apples (3 of 4) from nested open container
        fb_take_apples = w.take("ENTITY:red_apples", quantity=3)
        assert fb_take_apples.accepted is True
        assert w.get_entity("ENTITY:red_apples").quantity == 1  # type: ignore[union-attr]
        held_apples = [e for e in w.get_inventory("ENTITY:agent_nam") if e.concept_id == "CONCEPT:apple"]
        assert len(held_apples) == 1 and held_apples[0].quantity == 3
        held_apple_id = held_apples[0].entity_id

        # eat 1 apple -> 2 remaining
        fb_eat = w.eat(held_apple_id, quantity=1)
        assert fb_eat.accepted is True
        assert w.get_entity(held_apple_id).quantity == 2  # type: ignore[union-attr]

        # give 1 apple to Lan (same room)
        fb_give = w.give(held_apple_id, "ENTITY:agent_lan", quantity=1)
        assert fb_give.accepted is True
        assert w.get_entity(held_apple_id).quantity == 1  # type: ignore[union-attr]
        lan_apples = [e for e in w.get_inventory("ENTITY:agent_lan") if e.concept_id == "CONCEPT:apple"]
        assert len(lan_apples) == 1 and lan_apples[0].quantity == 1

        # put brass key into locked_cabinet_oak, close and lock it
        fb_put = w.put("ENTITY:brass_key", "ENTITY:locked_cabinet_oak")
        assert fb_put.accepted is True
        assert w.get_entity("ENTITY:brass_key").location_id == "ENTITY:locked_cabinet_oak"  # type: ignore[union-attr]

        fb_close = w.close("ENTITY:locked_cabinet_oak")
        assert fb_close is not None and fb_close.accepted is True
        assert w.get_entity("ENTITY:locked_cabinet_oak").is_open is False  # type: ignore[union-attr]

        # count with include_closed=False skips closed outer box
        assert w.close_container("ENTITY:outer_box_red").accepted is True
        fb_cnt_closed_skip = w.count(
            location_id="ENTITY:kitchen_main", concept_id="CONCEPT:apple", include_closed=False
        )
        assert fb_cnt_closed_skip.info["count"] == 0
        fb_cnt_closed_incl = w.count(
            location_id="ENTITY:kitchen_main", concept_id="CONCEPT:apple", include_closed=True
        )
        assert fb_cnt_closed_incl.info["count"] == 1

        # move Nam to bedroom via step(Action)
        obs_move, fb_move = w.step(
            Action(action_cmd="move", args={"destination": "ENTITY:bedroom_main"})
        )
        assert fb_move.accepted is True
        assert obs_move.tick == w.tick
        assert w.get_entity("ENTITY:agent_nam").location_id == "ENTITY:bedroom_main"  # type: ignore[union-attr]

        # eat all 2 green apples in bedroom -> consumed (quantity 0)
        assert w.take("ENTITY:green_apple_bedroom").accepted is True
        fb_eat_all = w.eat("ENTITY:green_apple_bedroom", quantity=2)
        assert fb_eat_all.accepted is True
        assert w.get_entity("ENTITY:green_apple_bedroom").quantity == 0  # type: ignore[union-attr]

    def test_structured_rejections_preserve_state_and_tick(self) -> None:
        w = _build_controlled_world()

        # Locked cabinet: cannot open, cannot take inside, cannot unlock without key
        _assert_rejected_no_state_change(
            w, lambda: w.open("ENTITY:locked_cabinet_oak"), RejectionCode.CONTAINER_LOCKED
        )
        _assert_rejected_no_state_change(
            w, lambda: w.take("ENTITY:secret_book"), RejectionCode.CONTAINER_LOCKED
        )
        _assert_rejected_no_state_change(
            w, lambda: w.unlock("ENTITY:locked_cabinet_oak"), RejectionCode.MISSING_KEY
        )

        # Nested closed ancestor: close outer_box_red while inner_bag_blue stays open
        assert w.close_container("ENTITY:outer_box_red").accepted is True
        _assert_rejected_no_state_change(
            w, lambda: w.take("ENTITY:red_apples"), RejectionCode.CONTAINER_CLOSED
        )
        assert w.take("ENTITY:brass_key").accepted is True
        _assert_rejected_no_state_change(
            w,
            lambda: w.put("ENTITY:brass_key", "ENTITY:inner_bag_blue"),
            RejectionCode.CONTAINER_CLOSED,
        )
        _assert_rejected_no_state_change(
            w, lambda: w.close_container("ENTITY:outer_box_red"), RejectionCode.ALREADY_CLOSED
        )
        assert w.open_container("ENTITY:outer_box_red").accepted is True
        _assert_rejected_no_state_change(
            w, lambda: w.open_container("ENTITY:outer_box_red"), RejectionCode.ALREADY_OPEN
        )

        # Non-openable container (bowl)
        _assert_rejected_no_state_change(
            w, lambda: w.open("ENTITY:open_bowl_white"), RejectionCode.NOT_OPENABLE
        )
        _assert_rejected_no_state_change(
            w, lambda: w.close("ENTITY:open_bowl_white"), RejectionCode.NOT_OPENABLE
        )

        # Nonexistent room / item
        _assert_rejected_no_state_change(
            w, lambda: w.move("ENTITY:nonexistent_room"), RejectionCode.NOT_FOUND
        )
        _assert_rejected_no_state_change(
            w, lambda: w.take("ENTITY:ghost_item"), RejectionCode.NOT_FOUND
        )

        # Wrong room (item in bedroom while Nam is in kitchen)
        _assert_rejected_no_state_change(
            w, lambda: w.take("ENTITY:green_apple_bedroom"), RejectionCode.WRONG_ROOM
        )

        # Non-portable item & surface
        _assert_rejected_no_state_change(
            w, lambda: w.take("ENTITY:heavy_door"), RejectionCode.NOT_PORTABLE
        )
        _assert_rejected_no_state_change(
            w, lambda: w.take("ENTITY:dining_table_wood"), RejectionCode.NOT_PORTABLE
        )

        # Non-edible item & insufficient quantity
        _assert_rejected_no_state_change(
            w, lambda: w.eat("ENTITY:brass_key"), RejectionCode.NOT_EDIBLE
        )
        _assert_rejected_no_state_change(
            w, lambda: w.eat("ENTITY:red_apples", quantity=99), RejectionCode.INSUFFICIENT_QUANTITY
        )

        # Giving unheld item, giving to self, giving to agent in another room
        _assert_rejected_no_state_change(
            w, lambda: w.give("ENTITY:red_apples", "ENTITY:agent_lan"), RejectionCode.NOT_HELD
        )
        _assert_rejected_no_state_change(
            w, lambda: w.give("ENTITY:brass_key", "ENTITY:agent_nam"), RejectionCode.SELF_TRANSFER
        )
        _assert_rejected_no_state_change(
            w, lambda: w.give("ENTITY:brass_key", "ENTITY:agent_minh"), RejectionCode.WRONG_ROOM
        )

        # Put container into itself & multi-level containment cycle (outer_box into inner_bag)
        assert w.take("ENTITY:outer_box_red").accepted is True
        _assert_rejected_no_state_change(
            w,
            lambda: w.put("ENTITY:outer_box_red", "ENTITY:outer_box_red"),
            RejectionCode.CONTAINMENT_CYCLE,
        )
        _assert_rejected_no_state_change(
            w,
            lambda: w.put("ENTITY:outer_box_red", "ENTITY:inner_bag_blue"),
            RejectionCode.CONTAINMENT_CYCLE,
        )

        # Unknown action & invalid domain via step()
        _assert_rejected_no_state_change(
            w,
            lambda: w.step(Action(action_cmd="teleport", args={})),
            RejectionCode.UNKNOWN_ACTION,
        )
        _assert_rejected_no_state_change(
            w,
            lambda: w.step(Action(domain=Domain.CODE, action_cmd="move", args={})),
            RejectionCode.INVALID_DOMAIN,
        )

    def test_run_episode_with_mini_world_context_manager(self) -> None:
        w = MiniWorld(seed=42)
        first_room = sorted(w.rooms)[0]
        second_room = sorted(w.rooms)[-1]
        brain = _ScriptedBrain(
            [
                Action(action_cmd="move", args={"destination": first_room}),
                Action(action_cmd="move", args={"destination": second_room}),
                Action(action_cmd="count", args={"location_id": second_room}),
            ]
        )
        with w as env:
            res = run_episode(env, brain, seed=42, max_steps=3)
        assert res.num_steps == 3
        assert res.truncated is True
        assert all(step.feedback.accepted for step in res.steps)
        assert w.tick == 3

    def test_take_from_held_containers_and_other_agents(self) -> None:
        w = MiniWorld(seed=131, auto_populate=False)
        w.add_room("ENTITY:kitchen_reg", concept_id="CONCEPT:kitchen")
        w.add_agent(
            "ENTITY:agent_nam",
            proper_name="Nam",
            concept_id="CONCEPT:student",
            room_id="ENTITY:kitchen_reg",
            set_active=True,
        )
        w.add_agent(
            "ENTITY:agent_lan",
            proper_name="Lan",
            concept_id="CONCEPT:friend",
            room_id="ENTITY:kitchen_reg",
        )

        # Held open bag containing a key + a nested closed pouch containing a coin/card
        w.add_container(
            "ENTITY:held_open_bag",
            concept_id="CONCEPT:bag",
            held_by="ENTITY:agent_nam",
            openable=True,
            is_open=True,
            portable=True,
        )
        w.add_item(
            "ENTITY:bag_key",
            concept_id="CONCEPT:key",
            location_id="ENTITY:held_open_bag",
            color="CONCEPT:yellow",
            portable=True,
        )
        w.add_container(
            "ENTITY:nested_closed_pouch",
            concept_id="CONCEPT:bag",
            location_id="ENTITY:held_open_bag",
            openable=True,
            is_open=False,
            portable=True,
        )
        w.add_item(
            "ENTITY:pouch_card",
            concept_id="CONCEPT:card",
            location_id="ENTITY:nested_closed_pouch",
            portable=True,
        )

        # Held closed bag containing a pen
        w.add_container(
            "ENTITY:held_closed_bag",
            concept_id="CONCEPT:bag",
            held_by="ENTITY:agent_nam",
            openable=True,
            is_open=False,
            portable=True,
        )
        w.add_item(
            "ENTITY:closed_bag_pen",
            concept_id="CONCEPT:pen",
            location_id="ENTITY:held_closed_bag",
            portable=True,
        )

        # Held locked portable box containing a watch, plus a notebook resting AT_ON it
        w.add_container(
            "ENTITY:held_locked_box",
            concept_id="CONCEPT:box",
            held_by="ENTITY:agent_nam",
            openable=True,
            is_open=False,
            lockable=True,
            is_locked=True,
            key_id="ENTITY:bag_key",
            portable=True,
        )
        w.add_item(
            "ENTITY:locked_box_watch",
            concept_id="CONCEPT:watch_obj",
            location_id="ENTITY:held_locked_box",
            portable=True,
        )
        w.add_item(
            "ENTITY:top_notebook",
            concept_id="CONCEPT:notebook",
            location_id="ENTITY:held_locked_box",
            location_rel="AT_ON",
            portable=True,
        )

        # Another agent's held open bag in the same room
        w.add_container(
            "ENTITY:lan_open_bag",
            concept_id="CONCEPT:bag",
            held_by="ENTITY:agent_lan",
            openable=True,
            is_open=True,
            portable=True,
        )
        w.add_item(
            "ENTITY:lan_book",
            concept_id="CONCEPT:book",
            location_id="ENTITY:lan_open_bag",
            portable=True,
        )

        # Directly held container still rejects with ALREADY_HELD
        _assert_rejected_no_state_change(
            w, lambda: w.take("ENTITY:held_open_bag"), RejectionCode.ALREADY_HELD
        )

        # Held closed / nested closed / locked containers reject with container codes (NOT ALREADY_HELD)
        _assert_rejected_no_state_change(
            w, lambda: w.take("ENTITY:closed_bag_pen"), RejectionCode.CONTAINER_CLOSED
        )
        _assert_rejected_no_state_change(
            w, lambda: w.take("ENTITY:pouch_card"), RejectionCode.CONTAINER_CLOSED
        )
        _assert_rejected_no_state_change(
            w, lambda: w.take("ENTITY:locked_box_watch"), RejectionCode.CONTAINER_LOCKED
        )

        # Item inside another agent's held open bag rejects with OUT_OF_REACH
        _assert_rejected_no_state_change(
            w, lambda: w.take("ENTITY:lan_book"), RejectionCode.OUT_OF_REACH
        )

        # Taking an item AT_ON a held locked box succeeds
        fb_top = w.take("ENTITY:top_notebook")
        assert fb_top.accepted is True
        assert w.get_entity("ENTITY:top_notebook").held_by == "ENTITY:agent_nam"  # type: ignore[union-attr]

        # Taking an item inside a held open bag succeeds, enabling unlock & give afterward
        fb_key = w.take("ENTITY:bag_key")
        assert fb_key.accepted is True
        assert w.get_entity("ENTITY:bag_key").held_by == "ENTITY:agent_nam"  # type: ignore[union-attr]

        assert w.unlock("ENTITY:held_locked_box", key_id="ENTITY:bag_key").accepted is True
        assert w.open("ENTITY:held_locked_box").accepted is True
        assert w.take("ENTITY:locked_box_watch").accepted is True
        assert w.give("ENTITY:locked_box_watch", "ENTITY:agent_lan").accepted is True
        assert w.get_entity("ENTITY:locked_box_watch").held_by == "ENTITY:agent_lan"  # type: ignore[union-attr]

    def test_count_and_query_contents_visibility_on_vs_in_closed_containers(self) -> None:
        w = MiniWorld(seed=132, auto_populate=False)
        w.add_room("ENTITY:kitchen_vis", concept_id="CONCEPT:kitchen")
        w.add_agent(
            "ENTITY:agent_nam",
            proper_name="Nam",
            concept_id="CONCEPT:student",
            room_id="ENTITY:kitchen_vis",
            set_active=True,
        )
        w.add_container(
            "ENTITY:closed_box",
            concept_id="CONCEPT:box",
            location_id="ENTITY:kitchen_vis",
            openable=True,
            is_open=False,
        )
        w.add_container(
            "ENTITY:locked_cabinet",
            concept_id="CONCEPT:cabinet",
            location_id="ENTITY:kitchen_vis",
            openable=True,
            is_open=False,
            lockable=True,
            is_locked=True,
            portable=False,
        )

        # Visible: AT_ON closed box / locked cabinet, plus inside an open bowl AT_ON closed box
        w.add_item(
            "ENTITY:apple_on_box",
            concept_id="CONCEPT:apple",
            location_id="ENTITY:closed_box",
            location_rel="AT_ON",
            quantity=2,
            edible=True,
        )
        w.add_container(
            "ENTITY:bowl_on_box",
            concept_id="CONCEPT:bowl",
            location_id="ENTITY:closed_box",
            location_rel="AT_ON",
            openable=False,
            is_open=True,
        )
        w.add_item(
            "ENTITY:pen_in_bowl",
            concept_id="CONCEPT:pen",
            location_id="ENTITY:bowl_on_box",
            location_rel="AT_IN",
            quantity=1,
        )
        w.add_item(
            "ENTITY:apple_on_cabinet",
            concept_id="CONCEPT:apple",
            location_id="ENTITY:locked_cabinet",
            location_rel="AT_ON",
            quantity=1,
            edible=True,
        )

        # Hidden: AT_IN closed box / locked cabinet, and items inside/AT_ON an inner open bag AT_IN closed box
        w.add_item(
            "ENTITY:apple_in_box",
            concept_id="CONCEPT:apple",
            location_id="ENTITY:closed_box",
            location_rel="AT_IN",
            quantity=3,
            edible=True,
        )
        w.add_container(
            "ENTITY:inner_open_bag",
            concept_id="CONCEPT:bag",
            location_id="ENTITY:closed_box",
            location_rel="AT_IN",
            openable=True,
            is_open=True,
        )
        w.add_item(
            "ENTITY:apple_in_inner_bag",
            concept_id="CONCEPT:apple",
            location_id="ENTITY:inner_open_bag",
            location_rel="AT_IN",
            quantity=1,
            edible=True,
        )
        w.add_item(
            "ENTITY:key_on_inner_bag",
            concept_id="CONCEPT:key",
            location_id="ENTITY:inner_open_bag",
            location_rel="AT_ON",
            quantity=1,
        )
        w.add_item(
            "ENTITY:apple_in_cabinet",
            concept_id="CONCEPT:apple",
            location_id="ENTITY:locked_cabinet",
            location_rel="AT_IN",
            quantity=4,
            edible=True,
        )

        # Global vs room-scoped query_count & count() exact parity with include_closed=False
        for cid, expected_vis, expected_all in (
            ("CONCEPT:apple", 3, 11),
            ("CONCEPT:pen", 1, 1),
            ("CONCEPT:key", 0, 1),
        ):
            global_vis = w.query_count(concept_id=cid, recursive=True, include_closed=False)
            room_vis = w.query_count(
                location_id="ENTITY:kitchen_vis",
                concept_id=cid,
                recursive=True,
                include_closed=False,
            )
            assert global_vis == room_vis == expected_vis

            fb_global = w.count(concept_id=cid, recursive=True, include_closed=False)
            fb_room = w.count(
                location_id="ENTITY:kitchen_vis",
                concept_id=cid,
                recursive=True,
                include_closed=False,
            )
            assert fb_global.accepted is True and fb_room.accepted is True
            assert fb_global.info["count"] == fb_room.info["count"] == expected_vis

            global_all = w.query_count(concept_id=cid, recursive=True, include_closed=True)
            room_all = w.query_count(
                location_id="ENTITY:kitchen_vis",
                concept_id=cid,
                recursive=True,
                include_closed=True,
            )
            assert global_all == room_all == expected_all

        # query_contents visibility check
        vis_ids = {
            e.entity_id
            for e in w.query_contents("ENTITY:kitchen_vis", recursive=True, include_closed=False)
        }
        assert {
            "ENTITY:apple_on_box",
            "ENTITY:bowl_on_box",
            "ENTITY:pen_in_bowl",
            "ENTITY:apple_on_cabinet",
        }.issubset(vis_ids)
        assert vis_ids.isdisjoint(
            {
                "ENTITY:apple_in_box",
                "ENTITY:inner_open_bag",
                "ENTITY:apple_in_inner_bag",
                "ENTITY:key_on_inner_bag",
                "ENTITY:apple_in_cabinet",
            }
        )

        # Direct count inside a closed container still rejects with CONTAINER_CLOSED
        _assert_rejected_no_state_change(
            w,
            lambda: w.count(location_id="ENTITY:closed_box", include_closed=False),
            RejectionCode.CONTAINER_CLOSED,
        )


# ---------------------------------------------------------------------------
# 4. Tick History & TRANSIENT vs DEFINITIONAL Facts in MemoryStore
# ---------------------------------------------------------------------------


class TestMiniWorldHistoryAndStoreSync:
    def test_tick_history_and_transient_superseding_vs_definitional(
        self, tmp_path: pathlib.Path
    ) -> None:
        w = _build_controlled_world(seed=55)
        with _make_seeded_store(tmp_path, "sync_test") as store:
            # Verify existing seed concept stays intact after sync
            before_cat = store.get_concept("CONCEPT:cat")
            assert before_cat is not None

            map_t0 = w.sync_to_store(store)
            assert map_t0
            # Idempotent repeated sync at same tick does not create duplicate active facts
            map_t0_again = w.sync_to_store(store)
            assert map_t0_again == map_t0
            assert store.get_concept("CONCEPT:cat") == before_cat

            # Brass key starts AT_ON dining_table_wood (tick=0)
            active_key_t0 = store.query_hop("ENTITY:brass_key", active_only=True)
            assert any(
                f["rel_type"] == "AT_ON" and f["dst_id"] == "ENTITY:dining_table_wood"
                for f in active_key_t0
            )
            assert any(
                f["rel_type"] == "IS_A"
                and f["dst_id"] == "CONCEPT:key"
                and f["fact_kind"] == "DEFINITIONAL"
                for f in active_key_t0
            )
            assert any(
                f["rel_type"] == "HAS_PROP"
                and f["dst_id"] == "CONCEPT:yellow"
                and f["fact_kind"] == "DEFINITIONAL"
                for f in active_key_t0
            )

            # Tick 1: take brass_key -> cross-relation AT_ON superseded by POSSESSOR
            assert w.take("ENTITY:brass_key").accepted is True
            assert w.tick == 1
            w.sync_to_store(store)

            all_key_t1 = store.query_hop("ENTITY:brass_key", active_only=False)
            superseded_at_on = [
                f
                for f in all_key_t1
                if f["rel_type"] == "AT_ON" and f["dst_id"] == "ENTITY:dining_table_wood"
            ]
            assert len(superseded_at_on) == 1
            assert superseded_at_on[0]["valid_to_tick"] == 1

            active_key_t1 = store.query_hop("ENTITY:brass_key", active_only=True)
            assert any(
                f["rel_type"] == "POSSESSOR" and f["dst_id"] == "ENTITY:agent_nam"
                for f in active_key_t1
            )
            assert not any(f["rel_type"] == "AT_ON" for f in active_key_t1)

            # Tick 2: put brass_key into outer_box_red -> POSSESSOR superseded by AT_IN
            assert w.put("ENTITY:brass_key", "ENTITY:outer_box_red").accepted is True
            assert w.tick == 2
            w.sync_to_store(store)

            all_key_t2 = store.query_hop("ENTITY:brass_key", active_only=False)
            superseded_poss = [f for f in all_key_t2 if f["rel_type"] == "POSSESSOR"]
            assert len(superseded_poss) == 1
            assert superseded_poss[0]["valid_to_tick"] == 2

            active_key_t2 = store.query_hop("ENTITY:brass_key", active_only=True)
            assert any(
                f["rel_type"] == "AT_IN" and f["dst_id"] == "ENTITY:outer_box_red"
                for f in active_key_t2
            )
            # DEFINITIONAL facts remain active & unsuperseded throughout
            def_facts = [f for f in active_key_t2 if f["fact_kind"] == "DEFINITIONAL"]
            assert all(f["valid_to_tick"] is None for f in def_facts)
            assert {(f["rel_type"], f["dst_id"]) for f in def_facts} >= {
                ("IS_A", "CONCEPT:key"),
                ("HAS_PROP", "CONCEPT:yellow"),
            }

            # Container state HAS_PROP (open_adj -> closed_adj) supersedes cleanly without dropping color!
            assert w.close_container("ENTITY:outer_box_red").accepted is True
            w.sync_to_store(store)
            active_box = store.query_hop("ENTITY:outer_box_red", active_only=True)
            box_props = {f["dst_id"] for f in active_box if f["rel_type"] == "HAS_PROP"}
            assert "CONCEPT:closed_adj" in box_props
            assert "CONCEPT:open_adj" not in box_props
            assert "CONCEPT:red" in box_props  # intrinsic color DEFINITIONAL preserved

            # Tick history records monotonic ticks & structured before/after deltas
            accepted_recs = w.accepted_history
            assert [r.tick for r in accepted_recs] == [1, 2, 3]
            assert all(isinstance(r, TickRecord) and r.state_delta for r in accepted_recs)


# ---------------------------------------------------------------------------
# 5. Multi-Hop (2-4 hops) Transitive Reasoning & Retrieval Over 1,000+ Distractors
# ---------------------------------------------------------------------------


class TestMultiHopAndDistractorRetrieval:
    @pytest.mark.parametrize("hops", [2, 3, 4])
    def test_spatial_multihop_chain_and_hybrid_retrieve_over_1200_distractors(
        self, tmp_path: pathlib.Path, hops: int
    ) -> None:
        scenario = create_multihop_scenario(seed=300 + hops, hops=hops, scenario_type="spatial")
        with _make_seeded_store(tmp_path, f"spatial_{hops}hop") as store:
            synced = scenario.sync_to_store(store)
            chain = synced.chain
            assert isinstance(chain, HopChain)
            assert chain.known is True
            assert chain.depth == hops
            assert len(chain.hops) == hops
            assert len(chain.bridge_entities) == hops - 1
            assert len(chain.bridge_relations) == hops
            assert len(chain.fact_ids) == hops
            assert chain.answer_id == scenario.target_entity

            # Every fact_id matches the exact SQLite row in MemoryStore
            for step, fid in zip(chain.hops, chain.fact_ids, strict=True):
                assert step.fact_id == fid
                row = store.get_fact(fid)
                assert row is not None
                assert (row["src_id"], row["rel_type"], row["dst_id"]) == (
                    step.src_id,
                    step.rel_type,
                    step.dst_id,
                )

            # Inject 1,200 distractor facts with zero collision & zero ReCOGS violations
            exclude = scenario.world.all_entity_and_concept_ids()
            distractor_ids = inject_distractor_facts(
                store, count=1200, seed=900 + hops, exclude_ids=exclude
            )
            assert len(distractor_ids) == 1200
            assert set(distractor_ids).isdisjoint(set(chain.fact_ids))

            # Sample distractor entity IDs satisfy ReCOGS validator
            for dfid in distractor_ids[:25]:
                row = store.get_fact(dfid)
                assert row is not None
                assert not is_arbitrary_var_name(row["src_id"])
                assert not is_arbitrary_var_name(row["dst_id"])

            # Tier-1 single-shot MemoryStore.hybrid_retrieve recovers full spatial chain
            q_embed = compute_query_embed(scenario.query_entity, scenario.query_rel)
            cfg = _base_model_config()
            tier1 = store.hybrid_retrieve(
                seed_entities=[scenario.query_entity],
                query_embed=q_embed,
                top_k=cfg.memory.retrieval.initial_topk,
            )
            tier1_ids = {rf.fact_id for rf in tier1}
            assert set(chain.fact_ids).issubset(tier1_ids), (
                f"{hops}-hop spatial Tier-1 hybrid_retrieve missed facts: "
                f"{set(chain.fact_ids) - tier1_ids}"
            )

            # Tier-2 iterative retrieve_multihop_facts also recovers 100% of hop chain
            tier2 = retrieve_multihop_facts(
                store,
                seed_entities=[scenario.query_entity],
                query_rel=scenario.query_rel,
                query_embed=q_embed,
            )
            assert set(chain.fact_ids).issubset({rf.fact_id for rf in tier2})

            # Feedback serialization preserves full HopChain payload
            fb = Feedback(
                reward=compute_qa_reward(known=True, abstained=False, correct=True),
                accepted=True,
                correct=True,
                hop_chain=chain.to_dict(),
            )
            fb_roundtrip = Feedback.from_dict(json.loads(json.dumps(fb.to_dict())))
            assert fb_roundtrip.hop_chain is not None
            assert fb_roundtrip.hop_chain["depth"] == hops
            assert fb_roundtrip.hop_chain["fact_ids"] == list(chain.fact_ids)

    @pytest.mark.parametrize(
        ("scenario_type", "hops"),
        [
            ("ownership", 2),
            ("ownership", 3),
            ("ownership", 4),
            ("ontology", 2),
            ("ontology", 3),
            ("ontology", 4),
            ("locked", 2),
            ("locked", 3),
            ("locked", 4),
            ("property", 2),
            ("property", 3),
        ],
    )
    def test_other_multihop_scenario_types_with_1000_distractors(
        self, tmp_path: pathlib.Path, scenario_type: str, hops: int
    ) -> None:
        scenario = create_multihop_scenario(seed=500 + hops, hops=hops, scenario_type=scenario_type)
        with _make_seeded_store(tmp_path, f"{scenario_type}_{hops}") as store:
            chain = scenario.sync_to_store(store).chain
            assert chain.known is True
            assert chain.depth == hops
            assert len(chain.bridge_entities) == hops - 1
            assert len(chain.fact_ids) == hops

            inject_distractor_facts(
                store,
                count=1050,
                seed=700 + hops,
                exclude_ids=scenario.world.all_entity_and_concept_ids(),
            )
            q_embed = compute_query_embed(scenario.query_entity, scenario.query_rel)
            retrieved = retrieve_multihop_facts(
                store,
                seed_entities=[scenario.query_entity],
                query_rel=scenario.query_rel,
                query_embed=q_embed,
            )
            retrieved_ids = {rf.fact_id for rf in retrieved}
            assert set(chain.fact_ids).issubset(retrieved_ids), (
                f"{scenario_type} {hops}-hop missed: {set(chain.fact_ids) - retrieved_ids}"
            )


# ---------------------------------------------------------------------------
# 6. UNKNOWN Queries, Abstention Targets & Bilingual Frame Realization
# ---------------------------------------------------------------------------


class TestUnknownQueriesAndRealization:
    def test_unknown_queries_produce_abstain_and_calibrated_rewards(self) -> None:
        w = _build_controlled_world(seed=88)
        cfg = _base_model_config()

        unknown_cases = [
            w.query_location("ENTITY:missing_object"),
            w.query_owner("ENTITY:brass_key"),  # unheld & no owner set
            w.query_property("ENTITY:brass_key", prop_kind="size"),  # unset size
            w.query_locked_by("ENTITY:outer_box_red"),  # unlocked container
            w.query("ENTITY:missing_object", "AT_IN"),
        ]
        for chain in unknown_cases:
            assert chain.known is False
            assert chain.hops == ()
            assert chain.depth == 0
            assert chain.answer_id is None
            assert chain.answer_value is None

            ans_frame = w.answer_to_frame(chain)
            ans_graph = w.answer_to_bin_graph(chain)
            assert ans_frame.intent is Intent.ABSTAIN
            assert ans_graph.intent is Intent.ABSTAIN
            ans_graph.validate()

        # Interactive pending UNKNOWN query: abstaining earns calibrated_abstain_unknown
        w.set_pending_query("ENTITY:missing_object", "AT_IN")
        _, fb_abstain = w.step(Action(abstain=True, text_out="I do not know.", lang=Lang.EN))
        assert fb_abstain.accepted is True
        assert fb_abstain.correct is True
        assert fb_abstain.reward == pytest.approx(cfg.rewards.calibrated_abstain_unknown)

        # Hallucinating on UNKNOWN query incurs wrong_or_contradiction
        w.set_pending_query("ENTITY:missing_object", "AT_IN")
        _, fb_halluc = w.step(Action(args={"answer_id": "ENTITY:kitchen_main"}))
        assert fb_halluc.correct is False
        assert fb_halluc.reward == pytest.approx(cfg.rewards.wrong_or_contradiction)

        # Unnecessary abstention on KNOWN query incurs unnecessary_abstain_known
        w.set_pending_query("ENTITY:brass_key", "AT_IN")
        _, fb_unnec = w.step(Action(abstain=True))
        assert fb_unnec.correct is False
        assert fb_unnec.reward == pytest.approx(cfg.rewards.unnecessary_abstain_known)

        # Correct answer on KNOWN query earns correct_answer
        w.set_pending_query("ENTITY:brass_key", "AT_IN")
        _, fb_ok = w.step(Action(args={"answer_id": "ENTITY:kitchen_main"}))
        assert fb_ok.correct is True
        assert fb_ok.reward == pytest.approx(cfg.rewards.correct_answer)

    def test_mini_world_frames_are_language_neutral_and_realize_en_vi(
        self, tmp_path: pathlib.Path
    ) -> None:
        w = _build_controlled_world(seed=42)
        with _make_seeded_store(tmp_path, "realize_mw") as store:
            realizer = SurfaceRealizer(store)
            for frame in w.state_to_frames():
                assert frame.source_lang is None
                assert frame.target_lang is None
                graph = frame.to_bin_graph()
                graph.validate()
                en_text = realizer.realize(frame, lang=Lang.EN)
                vi_text = realizer.realize(frame, lang=Lang.VI)
                _assert_clean_surface(en_text)
                _assert_clean_surface(vi_text)

            # Query + answer realization (known + unknown)
            known_chain = w.query_location("ENTITY:red_apples")
            for f in (
                w.query_to_frame("ENTITY:red_apples", "AT_IN"),
                w.answer_to_frame(known_chain),
                w.answer_to_frame(w.query_location("ENTITY:unknown_ghost")),
            ):
                _assert_clean_surface(realizer.realize(f, lang=Lang.EN))
                _assert_clean_surface(realizer.realize(f, lang=Lang.VI))

    def test_pending_ask_yn_spatial_queries_and_strict_bool_grading(
        self, tmp_path: pathlib.Path
    ) -> None:
        w = _build_controlled_world(seed=133)
        w.add_item(
            "ENTITY:blue_pen",
            concept_id="CONCEPT:pen",
            location_id="ENTITY:outer_box_red",
            location_rel="AT_IN",
            color="CONCEPT:blue",
            portable=True,
        )
        cfg = _base_model_config()

        with _make_seeded_store(tmp_path, "yn_spatial") as store:
            realizer = SurfaceRealizer(store)

            # AT_IN -> False (brass_key is in kitchen, NOT bedroom)
            obs_in_false = w.set_pending_query(
                "ENTITY:brass_key", "AT_IN", target_entity="ENTITY:bedroom_main"
            )
            assert obs_in_false.frame is not None and obs_in_false.frame.intent is Intent.ASK_YN
            _, fb_in_false = w.step(Action(args={"answer_value": False}))
            assert fb_in_false.accepted is True
            assert fb_in_false.correct is True
            assert fb_in_false.reward == pytest.approx(cfg.rewards.correct_answer)
            assert fb_in_false.expected_graph is not None
            exp_in_frame = SemanticFrame.from_bin_graph(fb_in_false.expected_graph)
            assert bool(exp_in_frame.predicate_modifiers & ModifierFlag.NEG)
            en_in = realizer.realize(fb_in_false.expected_graph, lang=Lang.EN)
            vi_in = realizer.realize(fb_in_false.expected_graph, lang=Lang.VI)
            _assert_clean_surface(en_in)
            _assert_clean_surface(vi_in)
            assert "not" in en_in.lower()
            assert "không" in vi_in.lower()

            # Strict bool vs int: 0 must NOT match False
            w.set_pending_query("ENTITY:brass_key", "AT_IN", target_entity="ENTITY:bedroom_main")
            _, fb_zero = w.step(Action(args={"answer_value": 0}))
            assert fb_zero.correct is False
            assert fb_zero.reward == pytest.approx(cfg.rewards.wrong_or_contradiction)

            # AT_IN -> True (brass_key is in kitchen) + strict bool vs int: 1 must NOT match True
            w.set_pending_query("ENTITY:brass_key", "AT_IN", target_entity="ENTITY:kitchen_main")
            _, fb_in_true = w.step(Action(args={"answer_value": True}))
            assert fb_in_true.correct is True
            assert fb_in_true.reward == pytest.approx(cfg.rewards.correct_answer)

            w.set_pending_query("ENTITY:brass_key", "AT_IN", target_entity="ENTITY:kitchen_main")
            _, fb_one = w.step(Action(args={"answer_value": 1}))
            assert fb_one.correct is False
            assert fb_one.reward == pytest.approx(cfg.rewards.wrong_or_contradiction)

            # AT_ON -> False (blue_pen is AT_IN outer_box_red, NOT AT_ON dining_table_wood)
            obs_on_false = w.set_pending_query(
                "ENTITY:blue_pen", "AT_ON", target_entity="ENTITY:dining_table_wood"
            )
            assert obs_on_false.frame is not None and obs_on_false.frame.intent is Intent.ASK_YN
            _, fb_on_false = w.step(Action(args={"answer_value": False}))
            assert fb_on_false.accepted is True
            assert fb_on_false.correct is True
            assert fb_on_false.reward == pytest.approx(cfg.rewards.correct_answer)
            assert fb_on_false.expected_graph is not None
            exp_on_frame = SemanticFrame.from_bin_graph(fb_on_false.expected_graph)
            assert bool(exp_on_frame.predicate_modifiers & ModifierFlag.NEG)
            en_on = realizer.realize(fb_on_false.expected_graph, lang=Lang.EN)
            vi_on = realizer.realize(fb_on_false.expected_graph, lang=Lang.VI)
            _assert_clean_surface(en_on)
            _assert_clean_surface(vi_on)
            assert "not" in en_on.lower()
            assert "không" in vi_on.lower()

            w.set_pending_query(
                "ENTITY:blue_pen", "AT_ON", target_entity="ENTITY:dining_table_wood"
            )
            _, fb_on_wrong = w.step(Action(args={"answer_value": True}))
            assert fb_on_wrong.correct is False
            assert fb_on_wrong.reward == pytest.approx(cfg.rewards.wrong_or_contradiction)

            # AT_ON -> True (brass_key is directly AT_ON dining_table_wood)
            w.set_pending_query(
                "ENTITY:brass_key", "AT_ON", target_entity="ENTITY:dining_table_wood"
            )
            _, fb_on_true = w.step(Action(args={"answer_value": True}))
            assert fb_on_true.correct is True
            assert fb_on_true.reward == pytest.approx(cfg.rewards.correct_answer)
            assert fb_on_true.expected_graph is not None
            exp_on_true_frame = SemanticFrame.from_bin_graph(fb_on_true.expected_graph)
            assert not (exp_on_true_frame.predicate_modifiers & ModifierFlag.NEG)


# ---------------------------------------------------------------------------
# 7. Level 0-3 Symmetric EN & VI Curriculum via SurfaceRealizer & BinGraph
# ---------------------------------------------------------------------------


def _table_count(store: MemoryStore, table: str) -> int:
    row = store.conn.execute(f"SELECT COUNT(*) FROM {table}").fetchone()
    assert row is not None
    return int(row[0])


def _load_seed_lexicon_surfaces() -> tuple[set[str], set[str]]:
    en_rows = json.loads((SEED_DIR / "lexicon_en.json").read_text(encoding="utf-8"))
    vi_rows = json.loads((SEED_DIR / "lexicon_vi.json").read_text(encoding="utf-8"))
    en_set = {unicodedata.normalize("NFC", r["surface"]).strip().lower() for r in en_rows}
    vi_set = {unicodedata.normalize("NFC", r["surface"]).strip().lower() for r in vi_rows}
    return en_set, vi_set


def _load_seed_wrapper_ids() -> set[str]:
    rows = json.loads((SEED_DIR / "pragmatic_wrappers.json").read_text(encoding="utf-8"))
    return {r["wrapper_id"] for r in rows}


def _all_bundle_splits(bundle: CurriculumBundle) -> tuple[Any, ...]:
    return (bundle.train, bundle.eval_id, bundle.eval_ood, bundle.calibration)


class TestCurriculumSymmetryAndLevels:
    def test_package_exports_complete_m2_api(self) -> None:
        required = {
            "Observation",
            "Action",
            "Feedback",
            "ActionRejection",
            "RejectionCode",
            "BrainInterface",
            "EnvironmentInterface",
            "run_episode",
            "compute_qa_reward",
            "MiniWorld",
            "HopStep",
            "HopChain",
            "MultiHopScenario",
            "create_multihop_scenario",
            "inject_distractor_facts",
            "retrieve_multihop_facts",
            "CurriculumGenerator",
            "CurriculumBundle",
            "CurriculumSplit",
            "CurriculumExample",
            "BilingualPair",
            "MLCEpisode",
            "SplitAuditReport",
            "verify_split_disjointness",
        }
        assert required.issubset(set(env_pkg.__all__))
        for name in env_pkg.__all__:
            assert hasattr(env_pkg, name)

    def test_curriculum_determinism_and_global_rng_isolation(
        self, tmp_path: pathlib.Path
    ) -> None:
        random.seed(112233)
        np.random.seed(445566)
        py_before = random.getstate()
        np_before = np.random.get_state()

        with _make_seeded_store(tmp_path, "curr_det") as store:
            gen_a = CurriculumGenerator(store, seed=42)
            gen_b = CurriculumGenerator(store, seed=42)
            gen_c = CurriculumGenerator(store, seed=99)

            b_a = gen_a.generate_bundle(seed=42, calibration_size=120)
            b_b = gen_b.generate_bundle(seed=42, calibration_size=120)
            b_c = gen_c.generate_bundle(seed=99, calibration_size=120)

            assert [(e.input_text, e.target_text) for e in b_a.train.examples] == [
                (e.input_text, e.target_text) for e in b_b.train.examples
            ]
            assert [(e.input_text, e.target_text) for e in b_a.calibration.examples] == [
                (e.input_text, e.target_text) for e in b_b.calibration.examples
            ]
            assert [(e.input_text, e.target_text) for e in b_a.train.examples] != [
                (e.input_text, e.target_text) for e in b_c.train.examples
            ]

        assert random.getstate() == py_before
        np_after = np.random.get_state()
        assert np_after[0] == np_before[0]
        assert np.array_equal(np_after[1], np_before[1])
        assert np_after[2:] == np_before[2:]

    def test_levels_0_to_3_bilingual_symmetry_realization_and_multihop_sync(
        self,
        tmp_path: pathlib.Path,
        _cached_default_bundles: dict[int, tuple[CurriculumBundle, Any, Any]],
    ) -> None:
        en_lex, vi_lex = _load_seed_lexicon_surfaces()
        bundle, _, _ = _cached_default_bundles[42]
        assert bundle.audit.passed is True, f"Audit failed: {bundle.audit.issues}"
        assert bundle.audit.unrendered_placeholder_count == 0
        assert bundle.audit.bilingual_isomorphism_rate == pytest.approx(1.0)

        # Levels 0..3 present in both train and eval_id
        assert {e.level for e in bundle.train.examples} == set(VALID_LEVELS)
        assert {e.level for e in bundle.eval_id.examples} == set(VALID_LEVELS)

        # Every bilingual pair across ALL splits + MLC episodes is strictly graph-isomorphic
        total_pairs = 0
        for split in _all_bundle_splits(bundle):
            for pair in split.pairs:
                total_pairs += 1
                assert pair.is_isomorphic() is True
                assert graphs_isomorphic(pair.en.input_graph, pair.vi.input_graph)
                assert graphs_isomorphic(pair.en.target_graph, pair.vi.target_graph)
            for ep in split.mlc_episodes:
                for pair in (*ep.support_pairs, *ep.query_pairs):
                    total_pairs += 1
                    assert pair.is_isomorphic() is True
                    assert graphs_isomorphic(pair.en.input_graph, pair.vi.input_graph)
                    assert graphs_isomorphic(pair.en.target_graph, pair.vi.target_graph)
        assert total_pairs > 0

        # Zero leaked placeholders, valid BinGraphs, ReCOGS-clean concept_ids, valid Observations
        for split in _all_bundle_splits(bundle):
            for ex in split.examples:
                assert not has_unrendered_placeholder(ex.input_text)
                assert not has_unrendered_placeholder(ex.target_text)
                _assert_clean_surface(ex.input_text)
                _assert_clean_surface(ex.target_text)
                for ct in ex.context_turns:
                    assert not has_unrendered_placeholder(ct.text)
                    _assert_clean_surface(ct.text)
                for g in (ex.input_graph, ex.target_graph, ex.surface_graph):
                    g.validate()
                    for node in g.nodes:
                        if node.concept_id is not None:
                            assert not is_arbitrary_var_name(node.concept_id)

        sample_obs = bundle.train.examples[0].to_observation()
        sample_obs.validate()
        assert sample_obs.domain is Domain.NL
        json.dumps(bundle.train.examples[0].to_dict(), ensure_ascii=False)
        json.dumps(bundle.audit.to_dict(), ensure_ascii=False)

        # Level 0: covers OOV detection (absent from seed lexicons) and counts 0..10
        l0_all = bundle.train.by_level(0) + bundle.eval_id.by_level(0)
        l0_oov = [tok for ex in l0_all for tok in ex.oov_tokens]
        assert len(l0_oov) > 0
        for tok in l0_oov:
            norm = unicodedata.normalize("NFC", tok).strip().lower()
            assert norm not in en_lex and norm not in vi_lex

        l0_quantities = {
            node.literal_value
            for ex in l0_all
            for g in (ex.input_graph, ex.target_graph)
            for node in g.nodes
            if node.kind == NodeKind.QUANTITY and node.literal_value is not None
        }
        assert {str(n) for n in range(11)}.issubset(l0_quantities)

        # Level 1: includes affirmative & negative examples
        l1_all = bundle.train.by_level(1) + bundle.eval_id.by_level(1)
        assert any(bool(ex.input_frame.predicate_modifiers & ModifierFlag.NEG) for ex in l1_all)
        assert any(
            not (ex.input_frame.predicate_modifiers & ModifierFlag.NEG) for ex in l1_all
        )

        # Level 2: all 4 cross-lingual directions observed
        l2_dirs = {
            ex.direction for ex in (bundle.train.by_level(2) + bundle.eval_id.by_level(2))
        }
        assert set(CROSS_LINGUAL_DIRECTIONS).issubset(l2_dirs)

        # Level 3: 2-4 hop chains, compound connectors (AND/BECAUSE/IF_THEN), UNKNOWN abstention
        l3_all = bundle.train.by_level(3) + bundle.eval_id.by_level(3)
        hop_depths = {
            ex.hop_depth for ex in l3_all if ex.hop_chain is not None and ex.hop_chain.known
        }
        assert {2, 3, 4}.issubset(hop_depths)

        connectors = {sub.connector for ex in l3_all for sub in ex.input_frame.sub_clauses}
        assert {EdgeType.AND, EdgeType.BECAUSE, EdgeType.IF_THEN}.issubset(connectors)

        l3_unknowns = [ex for ex in l3_all if ex.is_unknown]
        assert len(l3_unknowns) > 0
        assert all(ex.target_graph.intent is Intent.ABSTAIN for ex in l3_unknowns)

        # Sync a 3-hop Level-3 example's world to an isolated store + 1,050 distractors
        three_hop = next(
            ex for ex in l3_all if ex.hop_depth == 3 and ex.sync_world_to_store is not None
        )
        with _make_seeded_store(tmp_path, "curr_l3_sync") as sync_store:
            synced_chain = three_hop.sync_world_to_store(sync_store)
            assert synced_chain.known is True
            assert synced_chain.depth == 3
            assert len(synced_chain.fact_ids) == 3
            exclude = {s.src_id for s in synced_chain.hops} | {
                s.dst_id for s in synced_chain.hops
            }
            inject_distractor_facts(sync_store, count=1050, seed=777, exclude_ids=exclude)
            q_emb = compute_query_embed(synced_chain.query_entity, synced_chain.query_rel)
            retrieved = retrieve_multihop_facts(
                sync_store,
                seed_entities=[synced_chain.query_entity],
                query_rel=synced_chain.query_rel,
                query_embed=q_emb,
            )
            assert set(synced_chain.fact_ids).issubset({rf.fact_id for rf in retrieved})


# ---------------------------------------------------------------------------
# 8. Compositional OOD Split (0% Leakage + Atomic Coverage in Train)
# ---------------------------------------------------------------------------


class TestCompositionalOODSplit:
    @pytest.mark.parametrize("seed", [42, 7, 2026])
    def test_zero_combination_leakage_and_full_atomic_coverage(
        self,
        _cached_default_bundles: dict[int, tuple[CurriculumBundle, Any, Any]],
        seed: int,
    ) -> None:
        bundle, _, _ = _cached_default_bundles[seed]
        assert bundle.eval_ood.size > 0
        assert all(ex.is_ood for ex in bundle.eval_ood.examples)

        train_combos = bundle.train.combo_keys
        eval_id_combos = bundle.eval_id.combo_keys
        ood_combos = bundle.eval_ood.combo_keys
        cal_combos = bundle.calibration.combo_keys

        assert len(ood_combos) > 0
        assert ood_combos.isdisjoint(train_combos)
        assert ood_combos.isdisjoint(eval_id_combos)
        assert ood_combos.isdisjoint(cal_combos)

        assert bundle.train.signatures.isdisjoint(bundle.eval_ood.signatures)
        assert bundle.eval_id.signatures.isdisjoint(bundle.eval_ood.signatures)
        assert bundle.calibration.signatures.isdisjoint(bundle.eval_ood.signatures)

        # Every atomic concept/predicate/property in eval_ood appears in train
        missing_atoms = bundle.eval_ood.atomic_concepts - bundle.train.atomic_concepts
        assert missing_atoms == set(), f"Missing OOD atoms in train (seed={seed}): {missing_atoms}"
        assert bundle.audit.ood_combo_leakage_train == 0
        assert bundle.audit.ood_combo_leakage_calibration == 0
        assert bundle.audit.missing_ood_atomic_concepts == ()


# ---------------------------------------------------------------------------
# 9. MLC Dynamic Episodes (Guaranteed-OOV Nonces, Cross-Lingual, Clean Store)
# ---------------------------------------------------------------------------


class TestMLCDynamicEpisodes:
    def test_mlc_nonces_are_oov_compositional_cross_lingual_and_non_mutating(
        self,
        tmp_path: pathlib.Path,
        _shared_seeded_store: MemoryStore,
        _cached_default_bundles: dict[int, tuple[CurriculumBundle, Any, Any]],
    ) -> None:
        en_lex, vi_lex = _load_seed_lexicon_surfaces()
        bundle, before_counts, after_counts = _cached_default_bundles[42]

        # Generating MLC episodes MUST NOT mutate the underlying seed DB
        assert after_counts == before_counts

        train_eps = bundle.train.mlc_episodes
        eval_eps = bundle.eval_ood.mlc_episodes
        assert len(train_eps) >= 1 and len(eval_eps) >= 1

        train_nonces: set[str] = set()
        eval_nonces: set[str] = set()

        for bucket, target_set in ((train_eps, train_nonces), (eval_eps, eval_nonces)):
            for ep in bucket:
                assert len(ep.nonce_lexemes) >= 1
                assert len(ep.support_turns) >= 1
                assert len(ep.query_examples) >= 1

                # Nonce surfaces are guaranteed OOV, distinct EN/VI, and ReCOGS-clean
                nonce_ids = set()
                for nl in ep.nonce_lexemes:
                    assert not is_arbitrary_var_name(nl.concept_id)
                    nonce_ids.add(nl.concept_id)
                    en_norm = unicodedata.normalize("NFC", nl.en_surface).strip().lower()
                    vi_norm = unicodedata.normalize("NFC", nl.vi_surface).strip().lower()
                    assert en_norm and vi_norm
                    assert en_norm not in en_lex and en_norm not in vi_lex
                    assert vi_norm not in en_lex and vi_norm not in vi_lex
                    assert en_norm != vi_norm
                    target_set.update({en_norm, vi_norm})

                # Support turns include IS_A and HAS_PROP introductions realized cleanly
                support_edges = {
                    edge.edge_type for turn in ep.support_turns for edge in turn.graph.edges
                }
                assert EdgeType.IS_A in support_edges
                assert EdgeType.HAS_PROP in support_edges
                for turn in ep.support_turns:
                    _assert_clean_surface(turn.text)

                # Query examples cover cross-lingual directions and reference the nonce concepts
                q_dirs = {q.direction for q in ep.query_examples}
                assert "EN->VI" in q_dirs or "VI->EN" in q_dirs
                q_concepts = {
                    node.concept_id
                    for q in ep.query_examples
                    for node in (*q.input_graph.nodes, *q.target_graph.nodes)
                    if node.concept_id is not None
                }
                assert nonce_ids & q_concepts
                for q in ep.query_examples:
                    _assert_clean_surface(q.input_text)
                    _assert_clean_surface(q.target_text)

                json.dumps(ep.to_dict(), ensure_ascii=False)

        assert train_nonces.isdisjoint(eval_nonces)
        assert bundle.audit.mlc_oov_leakage_count == 0

        # Opt-in registration into an isolated store works cleanly
        sample_ep = train_eps[0]
        with _make_seeded_store(tmp_path, "mlc_isolated") as iso_store:
            sample_ep.register_in_store(iso_store)
            for nl in sample_ep.nonce_lexemes:
                assert iso_store.get_concept(nl.concept_id) is not None
        # Base store still untouched
        assert _shared_seeded_store.get_concept(sample_ep.nonce_lexemes[0].concept_id) is None


# ---------------------------------------------------------------------------
# 10. Natural Variation Rate (20-30%) & All 5 Variation Types
# ---------------------------------------------------------------------------


class TestNaturalVariation:
    @pytest.mark.parametrize("seed", [42, 7, 2026])
    def test_variation_rate_within_bounds_and_all_five_types_observed(
        self,
        _cached_default_bundles: dict[int, tuple[CurriculumBundle, Any, Any]],
        seed: int,
    ) -> None:
        valid_wrapper_ids = _load_seed_wrapper_ids()
        bundle, _, _ = _cached_default_bundles[seed]
        audit = bundle.audit

        assert 0.20 <= audit.overall_variation_rate <= 0.30
        assert 0.20 <= audit.level_1_to_3_variation_rate <= 0.30
        for split_name, rate in audit.split_variation_rates.items():
            assert 0.20 <= rate <= 0.30, (
                f"Split {split_name} variation rate {rate:.3f} out of [0.20, 0.30] (seed={seed})"
            )

        assert set(VARIATION_TYPES) == {
            "pro_drop",
            "topic_comment",
            "polysemy_homonym",
            "partial_unaccented_vi",
            "pragmatic_wrapper",
        }
        assert audit.missing_variation_types == ()
        for vtype in VARIATION_TYPES:
            assert audit.variation_type_counts.get(vtype, 0) > 0, (
                f"Missing variation type {vtype!r} for seed={seed}"
            )

        # Structural verification of individual variation examples
        all_examples = [ex for s in _all_bundle_splits(bundle) for ex in s.examples]
        pro_drops = [ex for ex in all_examples if "pro_drop" in ex.variation_tags]
        assert pro_drops
        for ex in pro_drops:
            has_flag = bool(ex.surface_frame.predicate_modifiers & ModifierFlag.PRO_DROP) or any(
                bool(node.modifiers & ModifierFlag.PRO_DROP) for node in ex.surface_graph.nodes
            )
            assert has_flag, f"pro_drop example missing ModifierFlag.PRO_DROP: {ex.example_id}"
            assert len(ex.context_turns) >= 1, (
                f"pro_drop example missing subject context turn: {ex.example_id}"
            )

        topic_comments = [ex for ex in all_examples if "topic_comment" in ex.variation_tags]
        assert topic_comments
        for ex in topic_comments:
            assert any(e.edge_type == EdgeType.TOPIC for e in ex.surface_graph.edges)

        wrapped = [ex for ex in all_examples if "pragmatic_wrapper" in ex.variation_tags]
        assert wrapped
        for ex in wrapped:
            assert len(ex.wrapper_ids) >= 1
            assert set(ex.wrapper_ids).issubset(valid_wrapper_ids)

        unaccented = [ex for ex in all_examples if "partial_unaccented_vi" in ex.variation_tags]
        assert unaccented
        for ex in unaccented:
            assert ex.input_lang is Lang.VI
            assert ex.input_text == unicodedata.normalize("NFC", ex.input_text)

    def test_partial_unaccented_vi_helper_and_zero_variation_rate(
        self, tmp_path: pathlib.Path
    ) -> None:
        rng = random.Random(123)
        original = "Con mèo nhỏ ở trong cái hộp màu đỏ."
        noisy, dropped_idx = apply_partial_unaccented_vi(original, rng, drop_ratio=0.5)
        assert noisy == unicodedata.normalize("NFC", noisy)
        assert len(dropped_idx) >= 1
        assert noisy != original

        with _make_seeded_store(tmp_path, "var_zero") as store:
            gen = CurriculumGenerator(store, seed=42, natural_variation_rate=0.0)
            bundle = gen.generate_bundle(
                seed=42, calibration_size=120, natural_variation_rate=0.0
            )
            assert bundle.train.natural_variation_rate == 0.0
            assert bundle.eval_id.natural_variation_rate == 0.0
            assert bundle.eval_ood.natural_variation_rate == 0.0
            assert bundle.calibration.natural_variation_rate == 0.0


# ---------------------------------------------------------------------------
# 11. Independent Calibration Split, Conformal Config & Repo Hygiene
# ---------------------------------------------------------------------------


class TestCalibrationSplitAndHygiene:
    @pytest.mark.parametrize("seed", [42, 7, 2026])
    def test_calibration_split_disjoint_unknown_rate_and_conformal_alpha(
        self,
        _shared_seeded_store: MemoryStore,
        _cached_default_bundles: dict[int, tuple[CurriculumBundle, Any, Any]],
        seed: int,
    ) -> None:
        cfg = _base_model_config()
        bundle, _, _ = _cached_default_bundles[seed]
        cal = bundle.calibration

        assert cal.size == DEFAULT_CALIBRATION_SIZE
        assert cal.conformal_alpha == pytest.approx(cfg.training.conformal_alpha)
        assert bundle.conformal_alpha == pytest.approx(cfg.training.conformal_alpha)

        # Strictly disjoint from train, eval_id, and eval_ood
        assert cal.signatures.isdisjoint(bundle.train.signatures)
        assert cal.signatures.isdisjoint(bundle.eval_id.signatures)
        assert cal.signatures.isdisjoint(bundle.eval_ood.signatures)
        assert cal.combo_keys.isdisjoint(bundle.train.combo_keys)
        assert cal.combo_keys.isdisjoint(bundle.eval_ood.combo_keys)

        # UNKNOWN rate strictly inside [0.15, 0.20] and all UNKNOWN target ABSTAIN
        assert 0.15 <= cal.unknown_rate <= 0.20, (
            f"Calibration unknown_rate={cal.unknown_rate:.3f} outside [0.15, 0.20]"
        )
        cal_unknowns = [ex for ex in cal.examples if ex.is_unknown]
        assert len(cal_unknowns) > 0
        assert all(ex.target_graph.intent is Intent.ABSTAIN for ex in cal_unknowns)

        # Standalone verify_split_disjointness agrees
        report = verify_split_disjointness(bundle, store=_shared_seeded_store, model_config=cfg)
        assert report.passed is True
        assert report.issues == ()
        assert report.train_calibration_overlap == 0
        assert report.eval_id_calibration_overlap == 0
        assert report.eval_ood_calibration_overlap == 0

    def test_conformal_alpha_respects_custom_model_config(
        self, tmp_path: pathlib.Path
    ) -> None:
        base_cfg = _base_model_config()
        custom_training = dataclasses.replace(base_cfg.training, conformal_alpha=0.10)
        custom_cfg = dataclasses.replace(base_cfg, training=custom_training)
        with _make_seeded_store(tmp_path, "cal_custom") as store:
            gen = CurriculumGenerator(store, seed=42, model_config=custom_cfg)
            bundle = gen.generate_bundle(seed=42, calibration_size=200)
            assert bundle.conformal_alpha == pytest.approx(0.10)
            assert bundle.calibration.size == 200
            assert bundle.calibration.conformal_alpha == pytest.approx(0.10)
            assert bundle.audit.conformal_alpha == pytest.approx(0.10)
            assert bundle.audit.passed is True

    def test_seed_loader_idempotent_and_no_stray_db_files_in_data(
        self, tmp_path: pathlib.Path
    ) -> None:
        with _make_seeded_store(tmp_path, "idem_seed") as store:
            before = (
                _table_count(store, "concepts"),
                _table_count(store, "lexicon_en"),
                _table_count(store, "lexicon_vi"),
                _table_count(store, "constructions"),
                _table_count(store, "pragmatic_wrappers"),
            )
            store.load_seed_dir(SEED_DIR)
            after = (
                _table_count(store, "concepts"),
                _table_count(store, "lexicon_en"),
                _table_count(store, "lexicon_vi"),
                _table_count(store, "constructions"),
                _table_count(store, "pragmatic_wrappers"),
            )
            assert after == before

        data_dir = ROOT / "data"
        stray = [
            p.name
            for p in data_dir.rglob("*")
            if p.is_file() and p.name.endswith((".db", "-wal", "-shm"))
        ]
        assert stray == [], f"Stray SQLite files found inside data/: {stray}"


# ---------------------------------------------------------------------------
# 12. Immutability, Bounded History, EdgeType.LOCKED_BY & Facade Re-Exports
# ---------------------------------------------------------------------------


class TestHardeningAndFacadeParity:
    def test_frozen_dataclass_mapping_proxy_immutability(
        self,
        _shared_seeded_store: MemoryStore,
        _cached_default_bundles: dict[int, tuple[CurriculumBundle, Any, Any]],
    ) -> None:
        # interface.py dataclasses reject mutation & ignore caller dict aliasing
        raw_meta = {"room": "kitchen", "nested": {"k": 1}}
        obs = Observation(text="hi", state_delta=raw_meta, metadata=raw_meta)
        raw_meta["room"] = "HACKED"
        raw_meta["nested"]["k"] = 999  # type: ignore[index]
        assert isinstance(obs.metadata, MappingProxyType)
        assert isinstance(obs.metadata["nested"], MappingProxyType)
        assert obs.metadata["room"] == "kitchen"
        assert obs.metadata["nested"]["k"] == 1
        with pytest.raises(TypeError):
            obs.metadata["room"] = "NOPE"  # type: ignore[index]
        with pytest.raises(TypeError):
            obs.metadata["nested"]["k"] = 2

        raw_tc = {"name": "pytest", "args": {"flag": "-q"}}
        act = Action(action_cmd="run", args={"x": 1}, tool_calls=(raw_tc,), trace={"r": 2})
        raw_tc["name"] = "HACKED"
        assert isinstance(act.args, MappingProxyType)
        assert isinstance(act.tool_calls[0], MappingProxyType)
        assert isinstance(act.trace, MappingProxyType)
        assert act.tool_calls[0]["name"] == "pytest"
        with pytest.raises(TypeError):
            act.args["x"] = 2  # type: ignore[index]
        with pytest.raises(TypeError):
            act.tool_calls[0]["name"] = "NOPE"  # type: ignore[index]

        rej = ActionRejection(code=RejectionCode.NOT_FOUND, message="missing", details={"id": "a"})
        fb = Feedback(
            reward=-1.0,
            accepted=False,
            rejection=rej,
            teach_payload={"concept": "CONCEPT:cat"},
            hop_chain={"depth": 1},
            info={"ok": False},
        )
        assert isinstance(rej.details, MappingProxyType)
        assert isinstance(fb.teach_payload, MappingProxyType)
        assert isinstance(fb.hop_chain, MappingProxyType)
        assert isinstance(fb.info, MappingProxyType)
        with pytest.raises(TypeError):
            fb.info["ok"] = True  # type: ignore[index]
        assert type(fb.to_dict()["info"]) is dict

        step = EpisodeStep(
            observation=obs,
            action=act,
            feedback=fb,
            next_observation=obs,
            think_trace={"halted": True},
        )
        assert isinstance(step.think_trace, MappingProxyType)
        with pytest.raises(TypeError):
            step.think_trace["halted"] = False  # type: ignore[index]

        # TickRecord mappings are frozen
        w = _build_controlled_world(seed=141)
        assert w.move("ENTITY:bedroom_main").accepted is True
        rec = w.history[-1]
        assert isinstance(rec.args, MappingProxyType)
        assert isinstance(rec.state_delta, MappingProxyType)
        with pytest.raises(TypeError):
            rec.state_delta["injected"] = True  # type: ignore[index]
        assert type(rec.to_dict()["state_delta"]) is dict

        # CurriculumExample & SplitAuditReport freeze mappings + share world_snapshot per pair
        bundle, _, _ = _cached_default_bundles[42]
        assert isinstance(bundle.audit.split_variation_rates, MappingProxyType)
        assert isinstance(bundle.audit.level_variation_rates, MappingProxyType)
        assert isinstance(bundle.audit.variation_type_counts, MappingProxyType)
        with pytest.raises(TypeError):
            bundle.audit.variation_type_counts["pro_drop"] = 0  # type: ignore[index]
        snap_pair = next(
            p for p in bundle.train.pairs if p.en.world_snapshot is not None
        )
        assert isinstance(snap_pair.en.world_snapshot, MappingProxyType)
        assert isinstance(snap_pair.en.metadata, MappingProxyType)
        assert snap_pair.en.world_snapshot is snap_pair.vi.world_snapshot
        with pytest.raises(TypeError):
            snap_pair.en.world_snapshot["tick"] = -1  # type: ignore[index]
        assert type(snap_pair.en.to_dict()["world_snapshot"]) is dict

        # include_world_snapshots=False omits snapshot cleanly
        no_snap_exs, _ = CurriculumGenerator(
            _shared_seeded_store, seed=42, include_world_snapshots=False
        ).generate_level_3(count_pairs=8, seed=42)
        assert no_snap_exs and all(ex.world_snapshot is None for ex in no_snap_exs)

    def test_mini_world_max_history_eviction_and_validation(self) -> None:
        w = MiniWorld(seed=42, max_history=3)
        assert w.max_history == 3
        rooms = sorted(w.rooms)
        for idx in range(6):
            fb = w.move(rooms[idx % len(rooms)])
            assert fb.accepted is True
        assert w.tick == 6
        assert len(w.history) == 3
        # Monotonic TickRecord.seq preserved across eviction
        assert [rec.seq for rec in w.history] == [3, 4, 5] or [
            rec.tick for rec in w.history
        ] == [4, 5, 6]
        assert [rec.tick for rec in w.history] == [4, 5, 6]
        seqs = [rec.seq for rec in w.history]
        assert seqs == sorted(seqs) and len(set(seqs)) == 3 and seqs[-1] > seqs[0]

        w_zero = MiniWorld(seed=42, max_history=0)
        assert w_zero.max_history == 0
        assert w_zero.move(rooms[0]).accepted is True
        assert w_zero.tick == 1
        assert len(w_zero.history) == 0

        with pytest.raises(AttributeError):
            w.max_history = 10  # type: ignore[misc]
        with pytest.raises(ValueError):
            MiniWorld(seed=42, max_history=-1)
        with pytest.raises(ValueError):
            MiniWorld(seed=42, max_history=True)  # type: ignore[arg-type]

    def test_edge_type_locked_by_and_tensor_bitmask_roundtrip(self) -> None:
        assert int(EdgeType.LOCKED_BY) == 61
        assert len(EdgeType) == 62
        g = BinGraph(
            domain=Domain.NL,
            intent=Intent.ASSERT,
            nodes=(
                GraphNode(slot_id=0, kind=NodeKind.ENTITY, concept_id="CONCEPT:cabinet"),
                GraphNode(slot_id=1, kind=NodeKind.ENTITY, concept_id="CONCEPT:student"),
            ),
            edges=(GraphEdge(src=0, dst=1, edge_type=EdgeType.LOCKED_BY),),
        )
        tensors = g.to_tensors()
        mask_val = int(tensors["E_mask"][0, 1])
        assert mask_val == (1 << 61) and mask_val > 0
        rebuilt = BinGraph.from_tensors(
            {
                "node_mask": tensors["node_mask"],
                "node_kind": tensors["node_kind"],
                "node_modifier_bits": tensors["node_modifier_bits"],
                "E_mask": tensors["E_mask"],
                "query_mask": tensors["query_mask"],
                "root_meta": tensors["root_meta"],
            },
            concept_ids={0: "CONCEPT:cabinet", 1: "CONCEPT:student"},
        )
        assert graphs_isomorphic(g, rebuilt)

    def test_facade_reexport_parity_and_acyclic_surface(self) -> None:
        # src.env <-> interface, world/mini_world, curriculum/curriculum_gen
        assert set(mini_world_facade.__all__) == set(world_pkg.__all__)
        assert len(mini_world_facade.__all__) == 41
        for sym in mini_world_facade.__all__:
            assert getattr(mini_world_facade, sym) is getattr(world_pkg, sym)
            assert getattr(env_pkg, sym) is getattr(world_pkg, sym)

        assert set(curriculum_facade.__all__) == set(curriculum_pkg.__all__)
        assert len(curriculum_facade.__all__) == 22
        for sym in curriculum_facade.__all__:
            assert getattr(curriculum_facade, sym) is getattr(curriculum_pkg, sym)
            assert getattr(env_pkg, sym) is getattr(curriculum_pkg, sym)

        for sym in interface_mod.__all__:
            assert getattr(env_pkg, sym) is getattr(interface_mod, sym)

        expected_env = (
            set(interface_mod.__all__) | set(world_pkg.__all__) | set(curriculum_pkg.__all__)
        )
        assert set(env_pkg.__all__) == expected_env
        assert len(env_pkg.__all__) == len(expected_env) == 77

        # src.memory <-> src.memory.store
        for sym in memory_pkg.__all__:
            assert getattr(memory_pkg, sym) is getattr(memory_store_mod, sym)

        # src.representation <-> en_surface / vi_surface + zero en_surface imports in vi_surface
        for sym in repr_pkg.__all__:
            assert hasattr(repr_pkg, sym)
        for sym in ("SurfaceRealizer", "EnglishRealizer", "EnglishSurfaceFrontend", "EnglishMorphology"):
            assert getattr(en_surface_mod, sym) is getattr(repr_pkg, sym)
        for sym in ("VietnameseRealizer", "VietnameseSurfaceFrontend", "normalize_vi", "tokenize_vi"):
            assert getattr(vi_surface_mod, sym) is getattr(repr_pkg, sym)

        vi_tree = ast.parse(
            (ROOT / "src" / "representation" / "vi_surface.py").read_text(encoding="utf-8")
        )
        for node in ast.walk(vi_tree):
            if isinstance(node, ast.ImportFrom) and node.module:
                assert "en_surface" not in node.module, (
                    f"vi_surface.py must not import from en_surface (found {node.module})"
                )


class TestWave2CurriculumAndVerifierFixes:
    """Regression coverage for V-P0-04/05/06, EV-04..08, EV-13, and EV-14."""

    def test_l1_modifier_schedule_no_aliasing_and_ev14_ev08_fixes(
        self,
        _shared_seeded_store: MemoryStore,
        _cached_default_bundles: dict[int, tuple[CurriculumBundle, Any, Any]],
        monkeypatch: pytest.MonkeyPatch,
    ) -> None:
        from src.env.curriculum.levels import (
            _L1_MOD_NAME_BY_FLAG,
            _L1_MOD_SCHEDULE,
            _build_state_tracking_world,
        )

        gen = CurriculumGenerator(
            _shared_seeded_store,
            seed=42,
            natural_variation_rate=0.0,
            include_world_snapshots=False,
        )
        l1_exs, _ = gen.generate_level_1(count_pairs=48, split="train", seed=42)
        seen_flags = {int(ex.target_frame.predicate_modifiers) for ex in l1_exs}
        expected_flags = {flag for _, flag in _L1_MOD_SCHEDULE}
        assert expected_flags.issubset(seen_flags)
        for ex in l1_exs:
            assert ex.metadata["morph_tag"] == _L1_MOD_NAME_BY_FLAG[int(ex.target_frame.predicate_modifiers)]
        assert any(
            ex.target_frame.predicate == "CONCEPT:come"
            and ex.target_frame.get_arg(EdgeType.SOURCE) is not None
            for ex in l1_exs
        )
        assert any(
            (ag := ex.input_frame.get_arg(EdgeType.AGENT)) is not None
            and not (ag.modifiers & ModifierFlag.PLURAL)
            for ex in l1_exs
        )
        assert any(
            (ag := ex.input_frame.get_arg(EdgeType.AGENT)) is not None
            and ag.literal_value is not None
            for ex in l1_exs
        )
        assert any(
            ex.task_type == "simple_qa"
            and ex.target_frame.predicate in {"CONCEPT:at_in", "CONCEPT:at_on", "CONCEPT:at_under", "CONCEPT:at_near", "CONCEPT:at_beside"}
            for ex in l1_exs
        )

        # EV-14(1): generate_level_0 respects small count_pairs 1..3
        for n in (1, 2, 3):
            exs0, pairs0 = gen.generate_level_0(count_pairs=n, split="train", seed=42)
            assert len(pairs0) == n and len(exs0) == 2 * n

        # EV-14(2): state-tracking mode 3 consumes the taken split food stack
        w_st, _, _, _ = _build_state_tracking_world(42, 3, _base_model_config())
        assert all(not w_st.get_inventory(ag) for ag in w_st.agents)

        # EV-14(3): _scenario_hop_context_pair drops atomically when VI realization fails
        sc = create_multihop_scenario(42, hops=2, scenario_type="spatial", model_config=_base_model_config())
        orig_realize = gen._realize_with_id

        def _fail_vi(frame: Any, lang: Lang, **kwargs: Any) -> tuple[str, str]:
            if lang == Lang.VI:
                raise LookupError("synthetic VI failure")
            return orig_realize(frame, lang, **kwargs)

        monkeypatch.setattr(gen, "_realize_with_id", _fail_vi)
        assert gen._scenario_hop_context_pair(sc, frozenset()) is None

        # EV-08: unknown_abstain carries distracting context turns; MLC queries stay source-language only
        bundle, _, _ = _cached_default_bundles[42]
        for sp in (bundle.train, bundle.eval_id, bundle.calibration):
            for ex in sp.examples:
                if ex.is_unknown:
                    assert len(ex.context_turns) >= 1
        for ep in (*bundle.train.mlc_episodes, *bundle.eval_ood.mlc_episodes):
            for qex in ep.query_examples:
                assert len(qex.context_turns) >= 1
                assert all(ct.lang is qex.input_lang for ct in qex.context_turns)

    def test_verifier_canonical_dedup_cross_lingual_and_exhaustion(
        self, _shared_seeded_store: MemoryStore
    ) -> None:
        from src.env.curriculum.g3_eval import (
            _UNK_EN_TMPL,
            _UNKNOWN_TOPICS,
            _norm_claim,
            _unknown_claim_key,
            generate_verifier_dataset,
        )

        cfg = _base_model_config()
        va = generate_verifier_dataset(
            num_positive=16, num_unknown=12, num_contradiction=16, num_ungrounded=16,
            seed=42, store=_shared_seeded_store, model_config=cfg, shuffle=False,
        )
        ka = {ex.claim_key for ex in va}
        ca = {_norm_claim(ex.claim_text) for ex in va}
        assert len(ka) == len(va) and len(ca) == len(va)

        # Passing only single-language exclude_claims still blocks EN<->VI canonical claim keys
        vb = generate_verifier_dataset(
            num_positive=16, num_unknown=12, num_contradiction=16, num_ungrounded=16,
            seed=42, store=_shared_seeded_store, model_config=cfg, shuffle=False,
            exclude_claims=ca,
        )
        assert ka.isdisjoint({ex.claim_key for ex in vb})
        assert ca.isdisjoint({_norm_claim(ex.claim_text) for ex in vb})

        # CurriculumGenerator.generate_verifier_examples forwards all exclusion kwargs
        gen = CurriculumGenerator(_shared_seeded_store, seed=42, model_config=cfg)
        blocked_combos = {("CONCEPT:be", "CONCEPT:dog", "CONCEPT:mammal")}
        vc = gen.generate_verifier_examples(
            num_positive=8, num_unknown=8, num_contradiction=8, num_ungrounded=8,
            seed=77, exclude_claim_keys=ka, exclude_combo_keys=blocked_combos,
        )
        assert ka.isdisjoint({ex.claim_key for ex in vc})

        all_unk_keys = {
            _unknown_claim_key(slug, mi)
            for slug, _, _ in _UNKNOWN_TOPICS
            for mi in range(len(_UNK_EN_TMPL))
        }
        with pytest.raises(RuntimeError, match="unknown"):
            generate_verifier_dataset(
                num_positive=0, num_unknown=1, num_contradiction=0, num_ungrounded=0,
                seed=42, store=_shared_seeded_store, model_config=cfg,
                exclude_claim_keys=all_unk_keys,
            )
        reused = generate_verifier_dataset(
            num_positive=0, num_unknown=1, num_contradiction=0, num_ungrounded=0,
            seed=42, store=_shared_seeded_store, model_config=cfg,
            exclude_claim_keys=all_unk_keys, allow_duplicates=True,
        )
        assert len(reused) == 1

    def test_verifier_ev04_ev05_ev06_ev07_invariants(
        self, _shared_seeded_store: MemoryStore
    ) -> None:
        from src.env.curriculum.g3_eval import (
            _add_colored_transient_world,
            _ontology_def_pools,
            generate_ungrounded_examples,
            generate_verifier_dataset,
        )
        from src.env.world.ontology import _load_seed_ontology

        cfg = _base_model_config()
        # EV-04: extra-world items placed on surfaces use AT_ON
        ew = _add_colored_transient_world(42, cfg, "test_ev04", 1)
        surf_set = set(ew.surfaces)
        for ent in ew.entities.values():
            if ent.entity_id.startswith("ENTITY:g3x_") and ent.location_id in surf_set:
                assert ent.location_rel == "AT_ON"

        # EV-05: no FUNCTION pronouns, no water IS_A beverage contradiction, no HAS_PROP label overlap
        onto = _load_seed_ontology()
        pos_def, cd_def = _ontology_def_pools()
        assert all(onto[s].get("onto_type") != "FUNCTION" for s, _, _ in pos_def)
        assert all(onto[s].get("onto_type") != "FUNCTION" for s, _, _, _, _ in cd_def)
        assert not any(s == "CONCEPT:water" and r == "IS_A" and w == "CONCEPT:beverage" for s, _, w, r, _ in cd_def)
        cd_hp = {(s, w) for s, _, w, r, _ in cd_def if r == "HAS_PROP"}
        ugs = generate_ungrounded_examples(count=80, seed=42, store=_shared_seeded_store, model_config=cfg)
        for ex in ugs:
            if ex.fact_kind == "DEFINITIONAL":
                src, rel, dst = ex.metadata["claim_triple"]
                if rel == "HAS_PROP":
                    assert (src, dst) not in cd_hp

        # EV-06 & EV-07: unknown predicate/2nd-arg fidelity + anti-shortcut distributions
        ds = generate_verifier_dataset(
            num_positive=32, num_unknown=24, num_contradiction=32, num_ungrounded=32,
            seed=42, store=_shared_seeded_store, model_config=cfg, shuffle=False,
        )
        unks = [ex for ex in ds if ex.category == "unknown"]
        assert len({ex.metadata["predicate"] for ex in unks}) >= 3
        assert any(ex.claim_graph.intent is Intent.ASSERT for ex in unks)
        for ex in unks:
            assert len(ex.claim_graph.edges) >= 2
        cds = [ex for ex in ds if ex.category == "contradiction_definitional"]
        assert all(len(ex.evidence_facts) >= 2 for ex in cds)
        poss = [ex for ex in ds if ex.category == "positive"]
        assert any(ex.metadata.get("polarity") == -1 for ex in poss)
        assert any(ex.metadata.get("entailment") == "multihop" for ex in poss)
        assert any(ex.metadata.get("polarity") == -1 for ex in ds if ex.category.startswith("contradiction_"))
        assert any(
            str(ex.metadata["claim_triple"][0]).startswith("ENTITY:")
            and ex.metadata["claim_triple"][1] in {"AT_IN", "AT_ON"}
            for ex in ds if ex.category == "ungrounded"
        )

    def test_combo_triple_extraction_and_audit_blind_spots(
        self,
        _shared_seeded_store: MemoryStore,
        _cached_default_bundles: dict[int, tuple[CurriculumBundle, Any, Any]],
    ) -> None:
        from src.env.curriculum.models import (
            CurriculumSplit,
            _extract_frame_combo_triples,
        )

        put_f = SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:put",
            arguments=(
                FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:student")),
                FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:key")),
                FrameArgument(EdgeType.GOAL, FrameEntity("CONCEPT:box")),
            ),
        )
        assert ("CONCEPT:at_in", "CONCEPT:key", "CONCEPT:box") in _extract_frame_combo_triples(put_f)

        give_f = SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:give",
            arguments=(
                FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:student")),
                FrameArgument(EdgeType.THEME, FrameEntity("CONCEPT:book")),
                FrameArgument(EdgeType.RECIPIENT, FrameEntity("CONCEPT:teacher")),
            ),
        )
        assert ("CONCEPT:have", "CONCEPT:teacher", "CONCEPT:book") in _extract_frame_combo_triples(give_f)

        come_f = SemanticFrame(
            intent=Intent.ASSERT,
            predicate="CONCEPT:come",
            arguments=(
                FrameArgument(EdgeType.AGENT, FrameEntity("CONCEPT:student")),
                FrameArgument(EdgeType.SOURCE, FrameEntity("CONCEPT:kitchen")),
            ),
        )
        assert ("CONCEPT:come", "CONCEPT:student", "CONCEPT:kitchen") in _extract_frame_combo_triples(come_f)

        nested_ent = FrameEntity(
            "CONCEPT:key",
            relations=(
                (EdgeType.HAS_PROP, FrameEntity("CONCEPT:red", kind=NodeKind.PROPERTY)),
                (EdgeType.POSSESSOR, FrameEntity("CONCEPT:student")),
            ),
        )
        nested_triples = _extract_frame_combo_triples(
            SemanticFrame(intent=Intent.ASSERT, predicate="CONCEPT:exist", arguments=(FrameArgument(EdgeType.THEME, nested_ent),))
        )
        assert ("CONCEPT:be", "CONCEPT:key", "CONCEPT:red") in nested_triples
        assert ("CONCEPT:have", "CONCEPT:student", "CONCEPT:key") in nested_triples

        # Audit catches cross-split non-L2 calibration triple overlap & VI nonce surface collisions
        bundle, _, _ = _cached_default_bundles[42]
        assert bundle.audit.passed is True
        assert bundle.audit.train_calibration_triple_overlap == 0
        assert bundle.audit.eval_id_calibration_triple_overlap == 0
        assert bundle.audit.ood_combo_leakage_eval_id == 0
        assert bundle.audit.mlc_nonce_overlap_count == 0

        tr_ep = bundle.train.mlc_episodes[0]
        ev_ep = bundle.eval_ood.mlc_episodes[0]
        colliding_nl = dataclasses.replace(ev_ep.nonce_lexemes[0], vi_surface=tr_ep.nonce_lexemes[0].vi_surface)
        bad_ev_ep = dataclasses.replace(ev_ep, nonce_lexemes=(colliding_nl, *ev_ep.nonce_lexemes[1:]))
        bad_ood = CurriculumSplit(
            name=bundle.eval_ood.name,
            examples=bundle.eval_ood.examples,
            pairs=bundle.eval_ood.pairs,
            mlc_episodes=(bad_ev_ep, *bundle.eval_ood.mlc_episodes[1:]),
        )
        rep_nonce = verify_split_disjointness(
            train=bundle.train, eval_id=bundle.eval_id, eval_ood=bad_ood, calibration=bundle.calibration,
            check_variation_bounds=False, check_unknown_bounds=False, model_config=_base_model_config(),
        )
        assert not rep_nonce.passed and rep_nonce.mlc_nonce_overlap_count > 0

        tr_l1 = next(ex for ex in bundle.train.examples if ex.level == 1 and ex.combo_key is None)
        cloned_l1 = dataclasses.replace(
            tr_l1, example_id="synthetic_cal_leak", split="calibration", signature="SYNTH|cal_leak",
            input_text="synthetic input", target_text="synthetic target",
        )
        bad_cal = CurriculumSplit(
            name="calibration",
            examples=(*bundle.calibration.examples, cloned_l1),
            pairs=bundle.calibration.pairs,
            mlc_episodes=(),
            conformal_alpha=bundle.conformal_alpha,
        )
        rep_cal = verify_split_disjointness(
            train=bundle.train, eval_id=bundle.eval_id, eval_ood=bundle.eval_ood, calibration=bad_cal,
            check_variation_bounds=False, check_unknown_bounds=False, model_config=_base_model_config(),
        )
        assert not rep_cal.passed and rep_cal.train_calibration_triple_overlap > 0

        # Standalone generate_level_2 excludes held-out eval_ood combo keys (including MLC)
        gen = CurriculumGenerator(_shared_seeded_store, seed=42, include_world_snapshots=False)
        l2_exs, l2_pairs, l2_mlc = gen.generate_level_2(8, split="train", seed=42, mlc_episode_count=2)
        l2_sp = CurriculumSplit(name="train", examples=tuple(l2_exs), pairs=tuple(l2_pairs), mlc_episodes=tuple(l2_mlc))
        from src.env.curriculum.models import _extract_split_combo_triples

        assert _extract_split_combo_triples(l2_sp).isdisjoint(bundle.held_out_combo_keys)

    def test_polysemy_homonym_whole_token_and_no_unmodified_fallback(
        self, _cached_default_bundles: dict[int, tuple[CurriculumBundle, Any, Any]]
    ) -> None:
        from src.env.curriculum.variations import _has_standalone_poly_surface

        assert not _has_standalone_poly_surface("The key is in the bathroom.", "bat", Lang.EN)
        assert _has_standalone_poly_surface("She placed the key on the desk.", "place", Lang.EN)
        vi_comps = (("xanh", "dương"), ("xanh", "lá"))
        assert not _has_standalone_poly_surface("Chiếc hộp xanh dương ở trong nhà.", "xanh", Lang.VI, vi_comps)
        assert _has_standalone_poly_surface("Chiếc hộp màu xanh ở trong nhà.", "xanh", Lang.VI, vi_comps)
        assert not _has_standalone_poly_surface("Căn phòng rất lớn.", "ăn", Lang.VI)

        bundle, _, _ = _cached_default_bundles[42]
        poly_exs = [
            ex for sp in _all_bundle_splits(bundle) for ex in sp.examples if "polysemy_homonym" in ex.variation_tags
        ]
        assert poly_exs
        for ex in poly_exs:
            assert "default_input_text" in ex.metadata
            assert ex.input_text != ex.metadata["default_input_text"]

