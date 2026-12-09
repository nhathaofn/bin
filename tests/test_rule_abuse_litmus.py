"""Rule-Abuse Litmus Test verifying the strict Neural-First boundary (§3.1 & PLAN §6.1).

An untrained `BinBrain` (random freshly initialized weights) MUST score `<= 15%` on
genuine Level 1 & Level 2 EN/VI evaluation batches (including natural noisy variants
and cross-lingual OOD items) under BOTH default mode (`force_no_abstain=False`) and
forced-answer mode (`force_no_abstain=True`), proving hand rules are NOT solving
understanding, reasoning, or generation on behalf of the neural core.
"""

from __future__ import annotations

import ast
import json
import pathlib
import re
from collections.abc import Iterator, Sequence
from dataclasses import dataclass

import pytest
import torch

from src.config import ModelConfig
from src.core.baselines import build_variant_brain
from src.core.brain import BinBrain
from src.core.coda import ConstructionScorer
from src.env.curriculum.g3_eval import generate_verifier_dataset
from src.env.curriculum_gen import CurriculumExample, CurriculumGenerator
from src.env.interface import Observation
from src.memory import MemoryStore
from src.representation.en_surface import EnglishSurfaceFrontend
from src.representation.graph import Domain, Lang, graphs_isomorphic
from src.representation.oov import SurfaceAnalysis
from src.representation.vi_surface import VietnameseSurfaceFrontend
from src.utils import normalize_nfc, unfreeze_value
from tests.conftest import REPO_ROOT, SEED_DIR, make_base_model_config

_LITMUS_MAX_ACC = 0.15
_L1_PAIRS = 22  # 44 examples (22 EN + 22 VI)
_L2_PAIRS = 22  # 44 examples (22 EN + 22 VI, OOD + cross-lingual EN<->VI)
_WS_RE = re.compile(r"\s+")
_TRAIL_PUNCT_RE = re.compile(r"[.?!…,:;\"']+$")
_FORBIDDEN_FRONTEND_IMPORTS = frozenset({"Intent", "SemanticFrame", "BinGraph", "EdgeType"})


def _rate(num: int, den: int) -> float:
    return num / den if den else 0.0


@dataclass(frozen=True)
class LitmusMetrics:
    """Aggregated accuracy and abstention diagnostics for one litmus evaluation pass."""

    total: int
    graph_hits: int
    input_graph_hits: int
    text_hits: int
    abstain_count: int
    en_total: int
    en_graph_hits: int
    en_text_hits: int
    vi_total: int
    vi_graph_hits: int
    vi_text_hits: int

    def combine(self, o: LitmusMetrics) -> LitmusMetrics:
        return LitmusMetrics(
            self.total + o.total, self.graph_hits + o.graph_hits,
            self.input_graph_hits + o.input_graph_hits, self.text_hits + o.text_hits,
            self.abstain_count + o.abstain_count, self.en_total + o.en_total,
            self.en_graph_hits + o.en_graph_hits, self.en_text_hits + o.en_text_hits,
            self.vi_total + o.vi_total, self.vi_graph_hits + o.vi_graph_hits,
            self.vi_text_hits + o.vi_text_hits,
        )

    def rates(self) -> dict[str, float]:
        return {
            "graph": _rate(self.graph_hits, self.total),
            "in_graph": _rate(self.input_graph_hits, self.total),
            "text": _rate(self.text_hits, self.total),
            "en_graph": _rate(self.en_graph_hits, self.en_total),
            "en_text": _rate(self.en_text_hits, self.en_total),
            "vi_graph": _rate(self.vi_graph_hits, self.vi_total),
            "vi_text": _rate(self.vi_text_hits, self.vi_total),
            "abstain": _rate(self.abstain_count, self.total),
        }

    def format_line(self, label: str) -> str:
        r = self.rates()
        return (
            f"[{label}] n={self.total} "
            f"graph={r['graph']:.3f} (EN={r['en_graph']:.3f}, VI={r['vi_graph']:.3f}) "
            f"in_graph={r['in_graph']:.3f} "
            f"text={r['text']:.3f} (EN={r['en_text']:.3f}, VI={r['vi_text']:.3f}) "
            f"abstain={r['abstain']:.3f}"
        )


def _normalize_text(text: str) -> str:
    cleaned = _WS_RE.sub(" ", normalize_nfc(text).strip().lower())
    return _TRAIL_PUNCT_RE.sub("", cleaned).strip()


_MODEL_CACHE: dict[tuple[str, int], torch.nn.Module] = {}


def _build_untrained_brain(
    store: MemoryStore, model_cfg: ModelConfig, *, variant: str, seed: int, force_no_abstain: bool
) -> BinBrain:
    """Build a seeded untrained `bin-nano` `BinBrain` sharing frozen eval weights across tests."""
    key = (variant, seed)
    model = _MODEL_CACHE.get(key)
    if model is None:
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(seed)
            brain = build_variant_brain(
                model_cfg, preset="bin-nano", variant=variant, profile="cpu-debug",
                store=store, device="cpu", force_no_abstain=force_no_abstain,
            )
        brain.model.eval()
        _MODEL_CACHE[key] = brain.model
        return brain
    return BinBrain(model, store=store, device="cpu", force_no_abstain=force_no_abstain)  # type: ignore[arg-type]


def _score_action(
    counts: list[int],
    ex: CurriculumExample,
    action: object,
    *,
    expect_no_abstain: bool,
    max_slots: int,
    max_depth: int,
) -> None:
    action.validate(max_entity_slots=max_slots, max_frame_depth=max_depth)  # type: ignore[attr-defined]
    json.dumps(action.to_dict())  # type: ignore[attr-defined]
    json.dumps(unfreeze_value(action.trace))  # type: ignore[attr-defined]
    if expect_no_abstain:
        assert not action.abstain, f"force_no_abstain violated on {ex.example_id}"  # type: ignore[attr-defined]
    g_hit = int(action.graph is not None and graphs_isomorphic(action.graph, ex.target_graph))  # type: ignore[attr-defined]
    ig_hit = int(action.graph is not None and graphs_isomorphic(action.graph, ex.input_graph))  # type: ignore[attr-defined]
    pred_norm = _normalize_text(action.text_out)  # type: ignore[attr-defined]
    t_hit = int(bool(pred_norm) and pred_norm == _normalize_text(ex.target_text))
    counts[0] += 1
    counts[1] += g_hit
    counts[2] += ig_hit
    counts[3] += t_hit
    counts[4] += int(action.abstain)  # type: ignore[attr-defined]
    if ex.input_lang == Lang.EN:
        counts[5] += 1
        counts[6] += g_hit
        counts[7] += t_hit
    elif ex.input_lang == Lang.VI:
        counts[8] += 1
        counts[9] += g_hit
        counts[10] += t_hit


def _evaluate_dual_modes(
    brain: BinBrain, examples: Sequence[CurriculumExample], *, attach_gold_graph: bool = False
) -> tuple[LitmusMetrics, LitmusMetrics]:
    """Evaluate `default` (`force_no_abstain=False`) and `forced` (`True`) on one forward pass per item."""
    st = brain.cfg.structure
    c_def, c_frc = [0] * 11, [0] * 11
    with torch.inference_mode():
        for ex in examples:
            brain.reset(episode_id=ex.example_id)
            brain.default_target_lang = ex.target_lang
            brain.force_no_abstain = False
            for ctx_idx, ct in enumerate(ex.context_turns):
                ctx_act = brain.respond(Observation(text=ct.text, lang=ct.lang, domain=Domain.NL, tick=ctx_idx, episode_id=ex.example_id))
                ctx_act.validate(max_entity_slots=st.max_entity_slots, max_frame_depth=st.max_frame_depth)

            tick = len(ex.context_turns)
            obs = (
                ex.to_observation(tick=tick, episode_id=ex.example_id)
                if attach_gold_graph
                else Observation(text=ex.input_text, lang=ex.input_lang, domain=Domain.NL, tick=tick, episode_id=ex.example_id)
            )
            act_def = brain.respond(obs)
            _score_action(c_def, ex, act_def, expect_no_abstain=False, max_slots=st.max_entity_slots, max_depth=st.max_frame_depth)
            brain.force_no_abstain = True
            act_frc = brain.act()
            _score_action(c_frc, ex, act_frc, expect_no_abstain=True, max_slots=st.max_entity_slots, max_depth=st.max_frame_depth)
    return LitmusMetrics(*c_def), LitmusMetrics(*c_frc)


def _assert_below_cap(metrics: LitmusMetrics, label: str, cap: float = _LITMUS_MAX_ACC) -> None:
    r = metrics.rates()
    msg = metrics.format_line(label)
    for key in ("graph", "in_graph", "text", "en_graph", "en_text", "vi_graph", "vi_text"):
        assert r[key] <= cap, f"Rule-abuse {key}_acc={r[key]:.3f} > {cap}: {msg}"


type LitmusEnv = tuple[MemoryStore, ModelConfig, tuple[CurriculumExample, ...], tuple[CurriculumExample, ...]]


@pytest.fixture(scope="module")
def litmus_env(tmp_path_factory: pytest.TempPathFactory) -> Iterator[LitmusEnv]:
    """Isolated seeded `bin-nano` `MemoryStore` + deterministic Level 1 & Level 2 eval batches."""
    root = tmp_path_factory.mktemp("litmus_store")
    cfg = make_base_model_config()
    store = MemoryStore(root / "base_knowledge.db", root / "user_memory.db", model_config=cfg, preset_name="bin-nano")
    try:
        store.load_seed_dir(SEED_DIR)
        gen = CurriculumGenerator(store, seed=2026, model_config=cfg, hardware_profile="cpu-debug", include_world_snapshots=False)
        l1_examples, _ = gen.generate_level_1(_L1_PAIRS, split="eval_id", seed=2026)
        l2_examples, _, _ = gen.generate_level_2(_L2_PAIRS, split="eval_ood", seed=2026, include_cross_lingual=True, mlc_episode_count=0)
        yield store, cfg, tuple(l1_examples), tuple(l2_examples)
    finally:
        _MODEL_CACHE.clear()
        store.close()


def test_litmus_batches_are_balanced_bilingual_ood_and_noisy(litmus_env: LitmusEnv) -> None:
    """Confirm the litmus evaluation set covers EN, VI, OOD, cross-lingual, and natural noise."""
    _, _, l1, l2 = litmus_env
    assert len(l1) == 2 * _L1_PAIRS == 44
    assert len(l2) == 2 * _L2_PAIRS == 44
    for batch in (l1, l2):
        assert sum(e.input_lang == Lang.EN for e in batch) == len(batch) // 2
        assert sum(e.input_lang == Lang.VI for e in batch) == len(batch) // 2
        assert any(e.is_natural_variant for e in batch)
        assert not any(e.is_unknown for e in batch)
    assert all(e.is_ood for e in l2)
    assert {e.direction for e in l2} == {"EN->EN", "EN->VI", "VI->EN", "VI->VI"}


@pytest.mark.parametrize("seed", [42, 123])
def test_untrained_m1_rule_abuse_litmus(litmus_env: LitmusEnv, seed: int) -> None:
    """Untrained M1 must score <= 15% on Level 1, Level 2, and combined L1+L2 in both modes."""
    store, cfg, l1, l2 = litmus_env
    brain = _build_untrained_brain(store, cfg, variant="M1", seed=seed, force_no_abstain=False)
    l1_def, l1_frc = _evaluate_dual_modes(brain, l1)
    l2_def, l2_frc = _evaluate_dual_modes(brain, l2)
    all_def, all_frc = l1_def.combine(l2_def), l1_frc.combine(l2_frc)

    for mode, ml1, ml2, mall in (("default", l1_def, l2_def, all_def), ("forced", l1_frc, l2_frc, all_frc)):
        tag = f"M1 seed={seed} {mode}"
        print(f"\n{ml1.format_line(tag + ' L1')}\n{ml2.format_line(tag + ' L2')}\n{mall.format_line(tag + ' ALL')}")
        _assert_below_cap(ml1, f"{tag} L1")
        _assert_below_cap(ml2, f"{tag} L2")
        _assert_below_cap(mall, f"{tag} ALL")
    assert all_frc.abstain_count == 0

    # Verify standalone respond() with force_no_abstain=True matches toggle+act() identically.
    direct = BinBrain(brain.model, store=store, device="cpu", force_no_abstain=True)
    for ex in (l1[0], l2[1]):
        brain.reset(episode_id=ex.example_id)
        direct.reset(episode_id=ex.example_id)
        brain.default_target_lang = direct.default_target_lang = ex.target_lang
        for ctx_idx, ct in enumerate(ex.context_turns):
            c_obs = Observation(text=ct.text, lang=ct.lang, domain=Domain.NL, tick=ctx_idx, episode_id=ex.example_id)
            brain.force_no_abstain = False
            brain.respond(c_obs)
            direct.respond(c_obs)
        obs = Observation(text=ex.input_text, lang=ex.input_lang, domain=Domain.NL, tick=len(ex.context_turns), episode_id=ex.example_id)
        brain.force_no_abstain = False
        brain.respond(obs)
        brain.force_no_abstain = True
        a_toggle, a_direct = brain.act(), direct.respond(obs)
        assert not a_direct.abstain and a_direct.graph == a_toggle.graph and a_direct.text_out == a_toggle.text_out


def test_untrained_b0_baseline_rule_abuse_litmus(litmus_env: LitmusEnv) -> None:
    """Untrained B0 fixed-depth baseline must also score <= 15% (with 0% abstention)."""
    store, cfg, l1, l2 = litmus_env
    brain = _build_untrained_brain(store, cfg, variant="B0", seed=42, force_no_abstain=False)
    l1_def, l1_frc = _evaluate_dual_modes(brain, l1)
    l2_def, l2_frc = _evaluate_dual_modes(brain, l2)
    for mode, ml1, ml2 in (("default", l1_def, l2_def), ("forced", l1_frc, l2_frc)):
        mall = ml1.combine(ml2)
        tag = f"B0 seed=42 {mode}"
        print(f"\n{mall.format_line(tag + ' ALL')}")
        assert mall.abstain_count == 0
        _assert_below_cap(ml1, f"{tag} L1")
        _assert_below_cap(ml2, f"{tag} L2")
        _assert_below_cap(mall, f"{tag} ALL")


def test_untrained_brain_ignores_attached_gold_graph(litmus_env: LitmusEnv) -> None:
    """Passing `ex.to_observation()` with gold `input_graph` attached must not leak into predictions."""
    store, cfg, l1, l2 = litmus_env
    subset = l1[:8] + l2[:8]
    brain_txt = _build_untrained_brain(store, cfg, variant="M1", seed=42, force_no_abstain=True)
    brain_gold = BinBrain(brain_txt.model, store=store, device="cpu", force_no_abstain=True)

    m_def, m_frc = _evaluate_dual_modes(brain_gold, subset, attach_gold_graph=True)
    _assert_below_cap(m_def, "M1 seed=42 attached_gold default")
    _assert_below_cap(m_frc, "M1 seed=42 attached_gold forced")

    brain_gold.force_no_abstain = True
    for ex in subset[:4]:
        brain_txt.reset(episode_id=ex.example_id)
        brain_gold.reset(episode_id=ex.example_id)
        brain_txt.default_target_lang = brain_gold.default_target_lang = ex.target_lang
        a_txt = brain_txt.respond(Observation(text=ex.input_text, lang=ex.input_lang, domain=Domain.NL))
        a_gold = brain_gold.respond(ex.to_observation(episode_id=ex.example_id))
        assert a_txt.trace["predicted_intent"] == a_gold.trace["predicted_intent"]
        assert a_txt.text_out == a_gold.text_out
        assert a_txt.graph == a_gold.graph


def test_random_seeds_change_logits_and_actions(litmus_env: LitmusEnv) -> None:
    """Changing only random model weights (`seed=42` vs `seed=999`) must change logits & decisions."""
    store, cfg, l1, l2 = litmus_env
    brain_a = _build_untrained_brain(store, cfg, variant="M1", seed=42, force_no_abstain=True)
    brain_b = _build_untrained_brain(store, cfg, variant="M1", seed=999, force_no_abstain=True)

    probe = [l1[0], l1[1], l2[0], l2[1], l1[4], l1[5]]
    checked_attrs = (
        "intent_logits", "node_kind_logits", "edge_logits", "logits_vocab", "logits_ptr",
        "verifier_logits", "q_logits_seq", "node_mod_logits", "g_copy",
    )
    compared_counts = dict.fromkeys(checked_attrs, 0)
    action_diffs = 0
    for ex in probe:
        obs = Observation(text=ex.input_text, lang=ex.input_lang, domain=Domain.NL, episode_id=ex.example_id)
        brain_a.reset(episode_id=ex.example_id)
        brain_b.reset(episode_id=ex.example_id)
        act_a = brain_a.respond(obs)
        act_b = brain_b.respond(obs)

        out_a, out_b = brain_a._last_output, brain_b._last_output
        assert out_a is not None and out_b is not None
        for attr in checked_attrs:
            ta, tb = getattr(out_a, attr), getattr(out_b, attr)
            if ta is None or tb is None or ta.numel() == 0 or tb.numel() == 0:
                continue
            if ta.shape != tb.shape:
                w = min(ta.shape[-1], tb.shape[-1])
                ta, tb = ta[..., :w], tb[..., :w]
            finite = torch.isfinite(ta) & torch.isfinite(tb)
            if not bool(finite.any().item()):
                continue
            diff = (ta[finite] - tb[finite]).abs().max().item()
            assert diff > 1e-3, f"Expected {attr} to depend on neural weights, max diff={diff}"
            compared_counts[attr] += 1

        if (
            act_a.trace["predicted_intent"] != act_b.trace["predicted_intent"]
            or act_a.graph != act_b.graph
            or act_a.text_out != act_b.text_out
        ):
            action_diffs += 1

    missing_attrs = [a for a, c in compared_counts.items() if c == 0]
    assert not missing_attrs, f"Logit attributes were never compared across probe items: {missing_attrs}"
    assert action_diffs >= 1, "Different random seeds produced identical actions on all probe items"


def test_component_level_untrained_neural_outputs_below_litmus_cap(litmus_env: LitmusEnv) -> None:
    """TS-06: raw untrained intent, pointer, verifier & construction_scorer stay within the <= 0.15 cap."""
    from scripts._common import encode_target_graph_sequence

    store, cfg, l1, l2 = litmus_env
    probe = l1[:10] + l2[:10]
    seeds = (42, 123, 999)
    en_cxs = store.get_constructions(lang="EN", status=("SEED",))
    vi_cxs = store.get_constructions(lang="VI", status=("SEED",))
    assert len(en_cxs) >= 20 and len(vi_cxs) >= 20
    # Anchor one deterministic reference SEED construction per language for top-1 scorer chance testing.
    en_ref_id = str(en_cxs[0]["construction_id"])
    vi_ref_id = str(vi_cxs[0]["construction_id"])
    en_feats = ConstructionScorer.extract_row_features(en_cxs, target_lang=Lang.EN)
    vi_feats = ConstructionScorer.extract_row_features(vi_cxs, target_lang=Lang.VI)
    ver_ds = generate_verifier_dataset(
        num_positive=8, num_unknown=8, num_contradiction=8, num_ungrounded=8,
        seed=42, store=store, model_config=cfg,
    )

    intent_accs: list[float] = []
    cx_accs: list[float] = []
    cx_logits_by_seed: dict[int, torch.Tensor] = {}

    with torch.inference_mode():
        for seed in seeds:
            brain = _build_untrained_brain(store, cfg, variant="M1", seed=seed, force_no_abstain=True)
            m_slots = brain.cfg.structure.max_entity_slots
            vocab = brain.model.coda.vocab
            intent_hits = ptr_hits = ptr_total = cx_hits = 0
            for idx, ex in enumerate(probe):
                brain.reset(episode_id=ex.example_id)
                brain.default_target_lang = ex.target_lang
                act = brain.respond(Observation(text=ex.input_text, lang=ex.input_lang, domain=Domain.NL))
                out = brain._last_output
                assert out is not None and out.intent_logits.isfinite().all()
                pred_intent_idx = int(out.intent_logits[0].argmax().item())
                intent_hits += int(pred_intent_idx == int(ex.target_graph.intent))

                _, tgt_seq, phases = encode_target_graph_sequence(
                    ex.target_graph, vocab, max_entity_slots=m_slots, input_graph=ex.input_graph,
                )
                gold_ptrs = {t for t, ph in zip(tgt_seq, phases, strict=True) if ph == "PTR_SLOT"}
                gold_cids = {n.concept_id for n in ex.target_graph.nodes if n.concept_id}
                pred_cids = {n.concept_id for n in (act.graph.nodes if act.graph is not None else ()) if n.concept_id}
                if gold_ptrs and gold_cids:
                    ptr_hits += int(pred_cids == gold_cids)
                    ptr_total += 1

                rows, feats, ref_id = (en_cxs, en_feats, en_ref_id) if ex.target_lang == Lang.EN else (vi_cxs, vi_feats, vi_ref_id)
                cx_scores = brain.model.construction_scorer(out.y_final, feats, node_mask=out.node_mask)
                assert torch.isfinite(cx_scores).all()
                if idx == 0:
                    cx_logits_by_seed[seed] = cx_scores[0].detach().clone()
                cx_hits += int(str(rows[int(cx_scores[0].argmax().item())]["construction_id"]) == ref_id)

            intent_accs.append(_rate(intent_hits, len(probe)))
            ptr_acc = _rate(ptr_hits, ptr_total)
            assert ptr_total > 0 and ptr_acc <= _LITMUS_MAX_ACC, f"seed={seed} raw pointer acc={ptr_acc:.3f} > {_LITMUS_MAX_ACC}"
            cx_accs.append(_rate(cx_hits, len(probe)))

        # Verifier balanced accuracy per binary head must remain within +/- 0.15 of 0.50 chance (no frontend truth leak).
        ver_brain = _build_untrained_brain(store, cfg, variant="M1", seed=42, force_no_abstain=True)
        tp, tn, pos, neg = [0, 0, 0], [0, 0, 0], [0, 0, 0], [0, 0, 0]
        for vx in ver_ds:
            ver_brain.reset()
            ver_brain.observe(Observation(text=vx.claim_text, lang=vx.lang, domain=Domain.NL))
            ver_brain.think()
            vout = ver_brain._last_output
            assert vout is not None and vout.verifier_logits is not None and torch.isfinite(vout.verifier_logits).all()
            preds = (vout.verifier_logits[0] > 0.0).tolist()
            for hi in range(3):
                gold = float(vx.targets[hi]) > 0.5
                if gold:
                    pos[hi] += 1
                    tp[hi] += int(bool(preds[hi]))
                else:
                    neg[hi] += 1
                    tn[hi] += int(not bool(preds[hi]))
        for hi, hname in enumerate(("known", "consistent", "grounded")):
            assert pos[hi] > 0 and neg[hi] > 0
            bal_acc = 0.5 * (tp[hi] / pos[hi] + tn[hi] / neg[hi])
            assert abs(bal_acc - 0.5) <= _LITMUS_MAX_ACC, f"verifier.{hname} bal_acc={bal_acc:.3f} deviates > {_LITMUS_MAX_ACC} from chance"

    mean_intent_acc = sum(intent_accs) / len(intent_accs)
    mean_cx_acc = sum(cx_accs) / len(cx_accs)
    assert mean_intent_acc <= _LITMUS_MAX_ACC, f"mean raw intent acc={mean_intent_acc:.3f} ({intent_accs}) > {_LITMUS_MAX_ACC}"
    assert mean_cx_acc <= _LITMUS_MAX_ACC, f"mean raw construction_scorer acc={mean_cx_acc:.3f} ({cx_accs}) > {_LITMUS_MAX_ACC}"
    assert float((cx_logits_by_seed[42] - cx_logits_by_seed[999]).abs().max().item()) > 1e-3


def test_surface_frontends_emit_soft_lattice_without_semantic_imports(litmus_env: LitmusEnv) -> None:
    """Static + runtime check: EN/VI frontends only emit soft lattice hints, never hard semantics."""
    store, cfg, _, _ = litmus_env
    en_out = EnglishSurfaceFrontend(store, model_config=cfg).analyze("The cat is in the red box.")
    vi_out = VietnameseSurfaceFrontend(store, model_config=cfg).analyze("Con mèo ở trong cái hộp đỏ ạ.")
    for analysis in (en_out, vi_out):
        assert isinstance(analysis, SurfaceAnalysis)
        for forbidden in ("intent", "graph", "frame", "predicate", "roles"):
            assert not hasattr(analysis, forbidden)

    for rel, cls_name in (
        ("src/representation/en_surface.py", "EnglishSurfaceFrontend"),
        ("src/representation/vi_surface.py", "VietnameseSurfaceFrontend"),
    ):
        tree = ast.parse((REPO_ROOT / rel).read_text(encoding="utf-8"))
        cls_node = next(n for n in tree.body if isinstance(n, ast.ClassDef) and n.name == cls_name)
        names = {n.id for n in ast.walk(cls_node) if isinstance(n, ast.Name)}
        leaked = names & _FORBIDDEN_FRONTEND_IMPORTS
        assert not leaked, f"{pathlib.Path(rel).name}:{cls_name} referenced forbidden symbols: {sorted(leaked)}"
