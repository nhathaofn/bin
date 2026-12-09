"""Shared evaluation dataset construction, WM snapshot, retrieval trace & batch helpers."""

from __future__ import annotations

import contextlib
import dataclasses
import math
import pathlib
import random
import re
import shutil
import sys
import tempfile
import time
from collections.abc import Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from scripts._common import (  # noqa: E402
    DEFAULT_INCLUDE_WORLD_SNAPSHOTS,
    align_graph_slots_to_tokens,
    encode_batch_facts,
    extract_surface_concepts,
    make_curriculum_generator,
    open_memory_store,
    temporary_memory_store,
)
from src.config import EffectiveConfig, ModelConfig, PathsConfig  # noqa: E402
from src.core.brain import BinBrain, BinCoreModel  # noqa: E402
from src.core.layers import masked_mean_pool  # noqa: E402
from src.core.working_memory import WorkingMemoryBuffer  # noqa: E402
from src.env.curriculum.g3_eval import (  # noqa: E402
    MIN_RECALL_TURNS,
    AssociativeRecallEpisode,
    VerifierExample,
    generate_associative_recall_suite,
    generate_verifier_dataset,
    render_frame,
)
from src.env.curriculum.models import _extract_split_combo_triples  # noqa: E402
from src.env.curriculum_gen import CurriculumExample, MLCEpisode  # noqa: E402
from src.env.interface import Observation  # noqa: E402
from src.env.mini_world import (  # noqa: E402
    MiniWorld,
    MultiHopScenario,
    create_multihop_scenario,
    inject_distractor_facts,
)
from src.learning.calibration import probs_to_logits  # noqa: E402
from src.memory.store import MemoryStore  # noqa: E402
from src.representation.graph import BinGraph, Domain, Lang, graphs_isomorphic  # noqa: E402
from src.representation.realizer import SurfaceRealizer  # noqa: E402
from src.representation.surface_common import scoped_store_cache  # noqa: E402
from src.utils import normalize_nfc  # noqa: E402

_WS_RE = re.compile(r"\s+")
_TRAIL_PUNCT_RE = re.compile(r"[.?!…,:;\"']+$")
_MH_TYPES: dict[int, tuple[str, ...]] = {
    1: ("spatial", "ontology", "property"),
    2: ("spatial", "ownership", "locked", "ontology", "property"),
    3: ("spatial", "ownership", "locked", "ontology", "property"),
    4: ("spatial", "ownership", "locked", "ontology"),
}
_SMOKE_TRAIN_COUNTS: dict[int, int] = {0: 4, 1: 4, 2: 6, 3: 4}
_FULL_TRAIN_COUNTS: dict[int, int] = {0: 24, 1: 32, 2: 32, 3: 24}
G3_CAL_SEED_OFFSET: int = 10_000
G3_FULL_VER_PER_CLASS: int = 80
G3_FULL_VER_CAL_PER_CLASS: int = 80
G3_SMOKE_VER_PER_CLASS: int = 2
G3_SMOKE_VER_CAL_PER_CLASS: int = 4


def _rate(num: int, den: int) -> float:
    return float(num) / float(den) if den > 0 else 0.0


def _mean(vals: Sequence[float]) -> float:
    return float(sum(vals)) / float(len(vals)) if vals else 0.0


def _norm_claim(text: str) -> str:
    return " ".join(normalize_nfc(text).strip().lower().split())


def _norm_text(text: str) -> str:
    return _TRAIL_PUNCT_RE.sub("", _WS_RE.sub(" ", normalize_nfc(text).strip().lower())).strip()


def _graph_concepts(graph: BinGraph | None) -> set[str]:
    return {str(n.concept_id) for n in graph.nodes if n.concept_id} if graph is not None else set()


def _fork_rng_for(device: torch.device | None = None) -> contextlib.AbstractContextManager[Any]:
    """Fork CPU RNG and, when running on CUDA, that CUDA device's RNG."""
    devices = [device] if (device is not None and device.type == "cuda") else []
    return torch.random.fork_rng(devices=devices)


def _stratified_two_fold_indices(
    labels: Sequence[Any], *, frac_first: float = 0.4
) -> tuple[list[int], list[int]]:
    """Deterministically split indices into two disjoint stratified folds (``fit``, ``cal``)."""
    n = len(labels)
    if n < 2:
        return [], list(range(n))
    by_lbl: dict[Any, list[int]] = {}
    for idx, lbl in enumerate(labels):
        by_lbl.setdefault(lbl, []).append(idx)
    first: list[int] = []
    second: list[int] = []
    for lbl in sorted(by_lbl, key=str):
        grp = by_lbl[lbl]
        if len(grp) <= 1:
            second.extend(grp)
            continue
        k = max(1, min(len(grp) - 1, int(round(len(grp) * frac_first))))
        first.extend(grp[:k])
        second.extend(grp[k:])
    if not second and first:
        second.append(first.pop())
    first.sort()
    second.sort()
    return first, second


@dataclass
class _AccBucket:
    n: int = 0
    g: int = 0
    intent: int = 0
    t: int = 0
    abstain: int = 0
    steps: float = 0.0
    concept: int = 0
    sa_hit: int = 0
    sa_tot: int = 0

    def add(
        self, g_hit: int, i_hit: int, t_hit: int, abstain: int = 0, steps: float = 1.0,
        concept_hit: int = 0, slot_hit: int = 0, slot_tot: int = 0,
    ) -> None:
        self.n, self.g, self.intent, self.t = self.n + 1, self.g + g_hit, self.intent + i_hit, self.t + t_hit
        self.abstain, self.steps, self.concept = self.abstain + abstain, self.steps + float(steps), self.concept + concept_hit
        self.sa_hit, self.sa_tot = self.sa_hit + slot_hit, self.sa_tot + slot_tot

    def merge(self, o: _AccBucket) -> None:
        self.n, self.g, self.intent, self.t = self.n + o.n, self.g + o.g, self.intent + o.intent, self.t + o.t
        self.abstain, self.steps, self.concept = self.abstain + o.abstain, self.steps + o.steps, self.concept + o.concept
        self.sa_hit, self.sa_tot = self.sa_hit + o.sa_hit, self.sa_tot + o.sa_tot

    def to_dict(self, *, include_concept: bool = False) -> dict[str, Any]:
        out: dict[str, Any] = {
            "count": int(self.n), "graph_acc": _rate(self.g, self.n),
            "intent_acc": _rate(self.intent, self.n), "text_acc": _rate(self.t, self.n),
            "slot_align_acc": _rate(self.sa_hit, self.sa_tot), "slot_align_count": int(self.sa_tot),
            "abstain_rate": _rate(self.abstain, self.n),
            "mean_steps_run": (self.steps / float(self.n)) if self.n > 0 else 0.0,
        }
        if include_concept:
            out["answer_concept_hit"] = _rate(self.concept, self.n)
        return out


def _snapshot_wm(wm: WorkingMemoryBuffer) -> dict[str, Any]:
    """Capture complete ``WorkingMemoryBuffer`` state including rolling ``M_local`` turns."""
    return {
        "turns": [t.detach().clone() for t in wm._turns],
        "turn_count": int(wm.turn_count),
        "local_mask": wm.local_mask.detach().clone(),
        "delta_state": (wm.delta_state.detach().clone() if wm.delta_state is not None else None),
        "surprise_ema": float(wm.surprise_ema),
        "seen_concepts": (tuple(wm.seen_concepts()) if hasattr(wm, "seen_concepts") else ()),
    }


def _restore_wm(wm: WorkingMemoryBuffer, snap: Mapping[str, Any]) -> None:
    """Restore ``WorkingMemoryBuffer`` turns, mask, turn_count, ``S_t``, and ``surprise_ema``."""
    wm.reset()
    for t in snap["turns"]:
        wm._turns.append(t.detach().clone())
    wm.local_mask = wm._make_local_mask(len(wm._turns))
    wm.turn_count = int(snap["turn_count"])
    ds = snap["delta_state"]
    wm.set_delta_state(ds.detach().clone() if ds is not None else None)
    wm.surprise_ema = float(snap["surprise_ema"])
    if hasattr(wm, "add_seen_concepts") and (seen_c := snap.get("seen_concepts")):
        wm.add_seen_concepts(seen_c)


def _roll_surface_turns(
    brain: BinBrain, turns_batch: Mapping[str, Any], *, wm: WorkingMemoryBuffer | None = None,
) -> bool:
    """Advance ``wm`` (default ``brain.working_memory``) via sequential ``BinCoreModel`` steps."""
    n_turns = int(turns_batch.get("num_turns", 0))
    if n_turns == 0:
        return True
    target_wm, all_fin, dev = (brain.working_memory if wm is None else wm), True, brain.device
    ac = torch.amp.autocast(dev.type, dtype=getattr(torch, brain.cfg.compute_dtype)) if brain.use_autocast else contextlib.nullcontext()
    sb, sm, cc, cv, cm = (turns_batch[k].to(dev) for k in ("surf_bytes", "surf_mask", "cand_closed_ids", "cand_concept_vecs", "cand_mask"))
    turn_concepts = turns_batch.get("turn_concepts")
    raw_analyses = turns_batch.get("analyses")
    dec_ids = torch.tensor([[brain.model.coda.vocab.bos_id]], device=dev, dtype=torch.long)
    was_train = brain.model.training
    brain.model.eval()
    try:
        with torch.inference_mode(), ac:
            for t in range(n_turns):
                ml, lm = target_wm.get_local_window(device=dev)
                out = brain.model(sb[t : t + 1], sm[t : t + 1], cc[t : t + 1], cv[t : t + 1], cand_mask=cm[t : t + 1], m_local=ml, local_mask=lm, delta_state=target_wm.delta_state, dec_input_ids=dec_ids, enable_delta_update=True)
                surp = float(out.surprise_delta[0].item()) if out.surprise_delta is not None else None
                target_wm.push_turn(masked_mean_pool(out.y_final, out.node_mask), surprise=surp, delta_state=out.delta_state)
                if hasattr(target_wm, "add_seen_concepts"):
                    if turn_concepts is not None and t < len(turn_concepts):
                        target_wm.add_seen_concepts(turn_concepts[t])
                    elif raw_analyses is not None and t < len(raw_analyses):
                        target_wm.add_seen_concepts(extract_surface_concepts(raw_analyses[t]))
                if not math.isfinite(target_wm.delta_state_norm()):
                    all_fin = False
    finally:
        brain.model.train(was_train)
    return all_fin


def _compute_slot_align(brain: BinBrain, ref_graph: BinGraph | None) -> tuple[int, int]:
    """Measure exact token->slot argmax hit/total from ``brain._last_output.prelude_out.slot_attn``."""
    last_out, analysis = getattr(brain, "_last_output", None), getattr(brain, "_last_analysis", None)
    if ref_graph is None or last_out is None or analysis is None or not analysis.tokens:
        return 0, 0
    sa = getattr(last_out.prelude_out, "slot_attn", None)
    if not isinstance(sa, torch.Tensor) or sa.ndim != 3:
        return 0, 0
    m_slots = int(brain.cfg.structure.max_entity_slots)
    n_tok = min(len(analysis.tokens), int(sa.shape[1]))
    if n_tok <= 0 or int(sa.shape[2]) < m_slots:
        return 0, 0
    tgt, _ = align_graph_slots_to_tokens(ref_graph, analysis, max_entity_slots=m_slots, seq_len=n_tok)
    pred = sa[0, :n_tok, :m_slots].detach().float().argmax(dim=0).cpu().tolist()
    hits = tot = 0
    for sid, gold_tok in enumerate(tgt.tolist()):
        if 0 <= gold_tok < n_tok:
            tot += 1
            hits += int(pred[sid] == gold_tok)
    return hits, tot


def _score_query_dual(
    brain: BinBrain, text: str, lang: Lang, target_lang: Lang, expected_text: str, expected_graph: BinGraph,
    *, tick: int = 0, episode_id: str | None = None, input_graph: BinGraph | None = None, expected_concepts: Sequence[str] = (),
) -> dict[str, Any]:
    """Run one ``BinBrain.respond()`` pass, score default & forced modes + slot alignment, and restore flags."""
    st, prev_lang, prev_force = brain.cfg.structure, brain.default_target_lang, brain.force_no_abstain
    try:
        brain.default_target_lang, brain.force_no_abstain = target_lang, False
        ad = brain.respond(Observation(text=text, lang=lang, domain=Domain.NL, tick=tick, episode_id=episode_id))
        ad.validate(max_entity_slots=st.max_entity_slots, max_frame_depth=st.max_frame_depth)
        sa_hit, sa_tot = _compute_slot_align(brain, input_graph if input_graph is not None else expected_graph)
        brain.force_no_abstain = True
        af = brain.act()
        af.validate(max_entity_slots=st.max_entity_slots, max_frame_depth=st.max_frame_depth)
    finally:
        brain.default_target_lang, brain.force_no_abstain = prev_lang, prev_force

    tn, pd, pf, tr = _norm_text(expected_text), _norm_text(ad.text_out), _norm_text(af.text_out), ad.trace
    gc = _graph_concepts(af.graph) if expected_concepts else set()
    return {
        "def_g": int(ad.graph is not None and graphs_isomorphic(ad.graph, expected_graph)),
        "def_ig": int(input_graph is not None and ad.graph is not None and graphs_isomorphic(ad.graph, input_graph)),
        "def_i": int(ad.graph is not None and ad.graph.intent == expected_graph.intent),
        "def_t": int(bool(pd) and pd == tn), "def_abstain": int(ad.abstain),
        "frc_g": int(af.graph is not None and graphs_isomorphic(af.graph, expected_graph)),
        "frc_ig": int(input_graph is not None and af.graph is not None and graphs_isomorphic(af.graph, input_graph)),
        "frc_i": int(af.graph is not None and af.graph.intent == expected_graph.intent),
        "frc_t": int(bool(pf) and pf == tn), "frc_abstain": int(af.abstain),
        "slot_hit": int(sa_hit), "slot_tot": int(sa_tot),
        "concept_hit": int(any(c and c in gc for c in expected_concepts)),
        "steps_run": int(tr.get("steps_run", 1)), "halted_at": int(tr.get("halted_at", tr.get("steps_run", 1))),
        "retrieval_hops": int(tr.get("retrieval_hops", 0)), "retrieval_trace": list(tr.get("retrieval_trace", ())),
        "tier1_cnt": int(tr.get("retrieval_tier1_count", 0)), "buf_cnt": int(tr.get("total_facts_buffered", 0)),
        "delta_norm": float(tr.get("delta_state_norm", 0.0)), "oov_detected": bool(tr.get("oov_tokens")),
    }


def _eval_curriculum_item(brain: BinBrain, ex: CurriculumExample) -> dict[str, Any]:
    st = brain.cfg.structure
    brain.reset(episode_id=ex.example_id)
    for idx, ct in enumerate(ex.context_turns):
        brain.respond(Observation(text=ct.text, lang=ct.lang, domain=Domain.NL, tick=idx, episode_id=ex.example_id)).validate(max_entity_slots=st.max_entity_slots, max_frame_depth=st.max_frame_depth)
    return _score_query_dual(brain, ex.input_text, ex.input_lang, ex.target_lang, ex.target_text, ex.target_graph, tick=len(ex.context_turns), episode_id=ex.example_id, input_graph=ex.input_graph)


@contextlib.contextmanager
def _trace_store_retrieval(ms: MemoryStore, *, max_total_facts: int) -> Iterator[dict[str, Any]]:
    """Record exact Tier-1 ``hybrid_retrieve`` and Tier-2 ``query_hop`` facts & latency inside ``think()``."""
    orig_hybrid, orig_hop = ms.hybrid_retrieve, ms.query_hop
    rec: dict[str, Any] = {"t1_ordered": [], "t2_by_id": {}, "t1_ms": 0.0, "t2_ms": 0.0}

    def _wrapped_hybrid(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        hits = orig_hybrid(*args, **kwargs)
        rec["t1_ms"] += (time.perf_counter() - t0) * 1000.0
        seen: set[tuple[str, str, str, int]] = set()
        for h in hits:
            if len(rec["t1_ordered"]) >= max_total_facts:
                break
            fk = (str(h.src_id), str(h.rel_type), str(h.dst_id), int(h.polarity))
            if fk not in seen:
                seen.add(fk)
                rec["t1_ordered"].append((fk[0], fk[1], fk[2]))
        return hits

    def _wrapped_hop(*args: Any, **kwargs: Any) -> Any:
        t0 = time.perf_counter()
        rows = orig_hop(*args, **kwargs)
        rec["t2_ms"] += (time.perf_counter() - t0) * 1000.0
        for row in rows:
            rec["t2_by_id"][int(row["fact_id"])] = (str(row["src_id"]), str(row["rel_type"]), str(row["dst_id"]))
        return rows

    ms.hybrid_retrieve = _wrapped_hybrid  # type: ignore[method-assign]
    ms.query_hop = _wrapped_hop  # type: ignore[method-assign]
    try:
        yield rec
    finally:
        ms.hybrid_retrieve = orig_hybrid  # type: ignore[method-assign]
        ms.query_hop = orig_hop  # type: ignore[method-assign]


def _batched_eval_forward(
    model: BinCoreModel, batch: Mapping[str, Any], *, device: torch.device,
    use_autocast: bool, compute_dtype: torch.dtype, chunk_size: int = 32,
    enable_delta_update: bool = True,
) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None]:
    """Return ``(intent_logits, p_ver, logits_ver)`` on CPU in ``float32``."""
    n, ip, vp, lp, was_tr = int(batch["num_examples"]), [], [], [], model.training
    model.eval()
    try:
        with torch.inference_mode():
            for s in range(0, n, chunk_size):
                e = min(n, s + chunk_size)
                sub = {k: (v[s:e].to(device) if isinstance(v, torch.Tensor) else v) for k, v in batch.items()}
                ac = torch.amp.autocast(device.type, dtype=compute_dtype) if use_autocast else contextlib.nullcontext()
                with ac:
                    me, em = encode_batch_facts(model, sub, device=device)
                    out = model(sub["surf_bytes"], sub["surf_mask"], sub["cand_closed_ids"], sub["cand_concept_vecs"], cand_mask=sub.get("cand_mask"), m_ext=me, ext_mask=em, enable_delta_update=enable_delta_update)
                ip.append(out.intent_logits.detach().float().cpu())
                if out.p_ver is not None:
                    p_cpu = out.p_ver.detach().float().cpu()
                    vp.append(p_cpu)
                    lv = getattr(out, "logits_ver", None)
                    if lv is None:
                        lv = getattr(out, "verifier_logits", None)
                    lp.append(lv.detach().float().cpu() if lv is not None else probs_to_logits(p_cpu))
    finally:
        model.train(was_tr)
    return torch.cat(ip, dim=0), (torch.cat(vp, dim=0) if vp else None), (torch.cat(lp, dim=0) if lp else None)


def snapshot_store_pair(store: MemoryStore, dest_dir: pathlib.Path, *, stem: str = "eval_base") -> tuple[pathlib.Path, pathlib.Path]:
    """Snapshot both ``base`` and ``user`` SQLite DBs without mutating the source store."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    base_snap, user_snap = dest_dir / f"{stem}_base.db", dest_dir / f"{stem}_user.db"
    store.safe_snapshot(base_snap, which="base")
    store.safe_snapshot(user_snap, which="user")
    return base_snap, user_snap


@contextlib.contextmanager
def open_cloned_store(
    *, base_snap: pathlib.Path | None, user_snap: pathlib.Path | None = None, model_config: ModelConfig,
    paths_config: PathsConfig, preset_name: str, repo_root: pathlib.Path, prefix: str = "bin_eval_clone_",
) -> Iterator[MemoryStore]:
    """Open an isolated writable clone of ``base_snap``/``user_snap`` (or a fresh seeded store)."""
    if base_snap is None:
        with temporary_memory_store(model_config=model_config, paths_config=paths_config, preset_name=preset_name, load_seed=True, repo_root=repo_root, prefix=prefix) as (ms, _):
            yield ms
        return
    tmp_root = pathlib.Path(paths_config.cache["tmp"])
    tmp_root.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix=prefix, dir=tmp_root) as td:
        tdir = pathlib.Path(td)
        sb, su = tdir / "base_knowledge.db", tdir / "user_memory.db"
        shutil.copy2(base_snap, sb)
        if user_snap is not None and user_snap.is_file():
            shutil.copy2(user_snap, su)
        with open_memory_store(base_db_path=sb, user_db_path=su, model_config=model_config, paths_config=paths_config, preset_name=preset_name, auto_seed=False, repo_root=repo_root) as ms:
            yield ms


def prepare_distractor_snapshot(
    *, model_config: ModelConfig, paths_config: PathsConfig, preset_name: str, distractors: int,
    seed: int, work_dir: pathlib.Path, repo_root: pathlib.Path,
    source_base_db: pathlib.Path | None = None, source_user_db: pathlib.Path | None = None,
) -> tuple[pathlib.Path, int]:
    """Create one clean WAL-checkpointed base DB snapshot populated with *distractors* facts."""
    snap = work_dir / "mh_template_base.db"
    with open_cloned_store(base_snap=source_base_db, user_snap=source_user_db, model_config=model_config, paths_config=paths_config, preset_name=preset_name, repo_root=repo_root, prefix="bin_eval_dist_") as ts:
        if distractors > 0:
            inject_distractor_facts(ts, count=distractors, seed=seed + 10_007)
        fc = int(ts.table_counts()["semantic_facts"])
        ts.safe_snapshot(snap, which="base")
    return snap, fc


@dataclass(frozen=True)
class MultiHopQueryItem:
    scenario_id: str
    hops: int
    scenario_type: str
    lang: Lang
    query_text: str
    expected_text: str
    expected_graph: BinGraph
    expected_answer_id: str
    expected_answer_concept: str
    scenario: MultiHopScenario


@dataclass(frozen=True)
class StateTrackSequence:
    seq_id: str
    lang: Lang
    turns: tuple[tuple[str, Lang], ...]
    query_text: str
    expected_text: str
    expected_graph: BinGraph
    expected_answer_concept: str


@dataclass(frozen=True)
class EvalDatasetBundle:
    """Shared deterministic, leak-free evaluation splits (``include_world_snapshots=False``)."""

    seed: int
    smoke: bool
    l0_id: tuple[CurriculumExample, ...]
    l1_id: tuple[CurriculumExample, ...]
    l2_ood: tuple[CurriculumExample, ...]
    mlc_episodes: tuple[MLCEpisode, ...]
    multihop_items: tuple[MultiHopQueryItem, ...]
    state_sequences: tuple[StateTrackSequence, ...]
    recall_episodes: tuple[AssociativeRecallEpisode, ...]
    cal_examples: tuple[CurriculumExample, ...]
    cal_eval_examples: tuple[CurriculumExample, ...]
    verifier_cal: tuple[VerifierExample, ...]
    verifier_eval: tuple[VerifierExample, ...]
    litmus_l1: tuple[CurriculumExample, ...]
    litmus_l2: tuple[CurriculumExample, ...]
    ws_old_examples: tuple[CurriculumExample, ...]
    ws_new_examples: tuple[CurriculumExample, ...]
    held_out_combo_keys: frozenset[tuple[str, str, str]] = frozenset()
    overlap_audit: Mapping[str, int] = dataclasses.field(default_factory=dict)

    def summary(self) -> dict[str, Any]:
        return {
            "include_world_snapshots": DEFAULT_INCLUDE_WORLD_SNAPSHOTS,
            "l0_id_count": len(self.l0_id), "l1_id_count": len(self.l1_id), "l2_ood_count": len(self.l2_ood),
            "held_out_combo_count": len(self.held_out_combo_keys), "mlc_episode_count": len(self.mlc_episodes),
            "multihop_query_count": len(self.multihop_items), "state_sequence_count": len(self.state_sequences),
            "recall_episode_count": len(self.recall_episodes),
            "recall_turn_counts": [int(ep.num_turns) for ep in self.recall_episodes],
            "calibration_split_count": len(self.cal_examples), "calibration_eval_count": len(self.cal_eval_examples),
            "verifier_cal_count": len(self.verifier_cal), "verifier_eval_count": len(self.verifier_eval),
            "litmus_count": len(self.litmus_l1) + len(self.litmus_l2),
            "wake_sleep_old_count": len(self.ws_old_examples), "wake_sleep_new_count": len(self.ws_new_examples),
            "overlap_audit": {str(k): int(v) for k, v in self.overlap_audit.items()},
            "zero_leakage_verified": all(int(v) == 0 for v in self.overlap_audit.values()),
        }


def _build_state_sequences(store: MemoryStore, mc: ModelConfig, *, seed: int, count: int, n_toggles: int) -> tuple[StateTrackSequence, ...]:
    rz, ms, md, out = SurfaceRealizer(store), int(mc.structure.max_entity_slots), int(mc.structure.max_frame_depth), []
    with scoped_store_cache(store):
        for idx in range(count):
            lang = Lang.EN if idx % 2 == 0 else Lang.VI
            w, rng = MiniWorld(seed=seed + 500 + idx, model_config=mc, max_history=64), random.Random(seed + 700 + idx)
            rooms, agent = list(w.rooms), w.agents[0]
            openables = [c for c in w.containers if (ce := w.get_entity(c)) and ce.openable and not ce.is_locked]
            items = [it for it in w.items if (ie := w.get_entity(it)) and ie.portable and ie.held_by is None and ie.location_id in rooms]
            turns, tracked = [], (items[0] if items else None)
            for step in range(n_toggles):
                rec = None
                if openables and step % 2 == 0:
                    ct, ce, ae = openables[0], w.get_entity(openables[0]), w.get_entity(agent)
                    if ce and ae and ce.location_id and ae.location_id != ce.location_id and w.move(ce.location_id, agent_id=agent).accepted:
                        rec = w.history[-1]
                    elif ce is not None and (w.close_container(ct, agent_id=agent) if ce.is_open else w.open_container(ct, agent_id=agent)).accepted:
                        rec = w.history[-1]
                elif tracked is not None:
                    ie, ae = w.get_entity(tracked), w.get_entity(agent)
                    if ie and ie.held_by == agent and ae and ae.location_id:
                        dest = rng.choice([r for r in rooms if r != ae.location_id] or rooms)
                        if w.move(dest, agent_id=agent).accepted and (fm := w.event_to_frame(w.history[-1], source_lang=lang, target_lang=lang)):
                            turns.append((render_frame(fm, lang, realizer=rz), lang))
                        if w.put(tracked, dest, agent_id=agent).accepted:
                            rec = w.history[-1]
                    elif ie and ae and ie.location_id in rooms:
                        if ae.location_id != ie.location_id and w.move(ie.location_id, agent_id=agent).accepted:
                            if fm := w.event_to_frame(w.history[-1], source_lang=lang, target_lang=lang):
                                turns.append((render_frame(fm, lang, realizer=rz), lang))
                        if w.take(tracked, agent_id=agent).accepted:
                            rec = w.history[-1]
                if rec is None:
                    cur = (ae.location_id if (ae := w.get_entity(agent)) else None) or rooms[0]
                    if w.move(next((r for r in rooms if r != cur), rooms[0]), agent_id=agent).accepted:
                        rec = w.history[-1]
                if rec is not None and (fr := w.event_to_frame(rec, source_lang=lang, target_lang=lang)):
                    turns.append((render_frame(fr, lang, realizer=rz), lang))
            qe = tracked if (tracked and w.query_location(tracked).known) else agent
            ch = w.query_location(qe, transitive=True)
            qf, af, ea = w.query_to_frame(qe, "LOCATION", source_lang=lang, target_lang=lang), w.answer_to_frame(ch, source_lang=lang, target_lang=lang), w.get_entity(ch.answer_id or "")
            out.append(StateTrackSequence(f"st_{idx:02d}_{lang.name.lower()}", lang, tuple(turns), render_frame(qf, lang, realizer=rz), render_frame(af, lang, realizer=rz), af.to_bin_graph(max_entity_slots=ms, max_frame_depth=md), ea.concept_id if ea else str(ch.answer_id or "")))
    return tuple(out)


def _build_multihop_items(store: MemoryStore, mc: ModelConfig, *, seed: int, per_hop: int, both_langs: bool) -> tuple[MultiHopQueryItem, ...]:
    rz, ms, md, items = SurfaceRealizer(store), int(mc.structure.max_entity_slots), int(mc.structure.max_frame_depth), []
    with scoped_store_cache(store):
        for hops in (1, 2, 3, 4):
            types = _MH_TYPES[hops]
            for i in range(per_hop):
                st = types[i % len(types)]
                sc = create_multihop_scenario(seed=seed + hops * 100 + i * 7, hops=hops, scenario_type=st, model_config=mc)
                ae = sc.world.get_entity(sc.target_entity)
                acid = ae.concept_id if ae is not None else sc.target_entity
                for lg in ((Lang.EN, Lang.VI) if both_langs else (Lang.EN if (hops + i) % 2 == 1 else Lang.VI,)):
                    qf, af = dataclasses.replace(sc.query_frame, source_lang=lg, target_lang=lg), dataclasses.replace(sc.answer_frame, source_lang=lg, target_lang=lg)
                    items.append(MultiHopQueryItem(f"mh_h{hops}_{st}_{i:02d}_{lg.name.lower()}", hops, st, lg, render_frame(qf, lg, realizer=rz), render_frame(af, lg, realizer=rz), af.to_bin_graph(max_entity_slots=ms, max_frame_depth=md), sc.target_entity, acid, sc))
    return tuple(items)


def _collect_combo_keys(examples: Sequence[CurriculumExample]) -> set[tuple[str, str, str]]:
    return {e.combo_key for e in examples if e.combo_key is not None}


def _gen_verifier_with_combo_fallback(
    *, num_positive: int, num_unknown: int, num_contradiction: int, num_ungrounded: int,
    seed: int, store: MemoryStore, model_config: ModelConfig, shuffle: bool = True,
    exclude_claims: Collection[str] | None = None,
    exclude_claim_keys: Collection[str] | None = None,
    exclude_combo_keys: Collection[tuple[str, str, str]] | None = None,
) -> list[VerifierExample]:
    try:
        return generate_verifier_dataset(
            num_positive=num_positive, num_unknown=num_unknown,
            num_contradiction=num_contradiction, num_ungrounded=num_ungrounded,
            seed=seed, store=store, model_config=model_config, shuffle=shuffle,
            exclude_claims=exclude_claims, exclude_claim_keys=exclude_claim_keys,
            exclude_combo_keys=exclude_combo_keys,
        )
    except RuntimeError as exc:
        if "Exhausted unique verifier pool" not in str(exc) or not exclude_combo_keys:
            raise
        return generate_verifier_dataset(
            num_positive=num_positive, num_unknown=num_unknown,
            num_contradiction=num_contradiction, num_ungrounded=num_ungrounded,
            seed=seed, store=store, model_config=model_config, shuffle=shuffle,
            exclude_claims=exclude_claims, exclude_claim_keys=exclude_claim_keys,
        )


def _collect_g3_verifier_exclusions(
    store: MemoryStore, model_config: ModelConfig, *, seed: int, smoke: bool,
    ver_n: int | None = None, ver_cal_n: int | None = None,
    extra_ver_pairs: Sequence[tuple[int, int]] = (),
    exclude_combo_keys: Collection[tuple[str, str, str]] | None = None,
) -> tuple[set[str], set[str], set[str], set[str]]:
    """Collect G3 train & calibration verifier claims and canonical keys at *seed* dynamically."""
    tr_claims: set[str] = set()
    cal_claims: set[str] = set()
    tr_keys: set[str] = set()
    cal_keys: set[str] = set()
    raw_pairs: list[tuple[int, int]] = (
        [(G3_SMOKE_VER_PER_CLASS, G3_SMOKE_VER_CAL_PER_CLASS), (G3_FULL_VER_PER_CLASS, G3_FULL_VER_CAL_PER_CLASS)]
        if smoke
        else [(G3_FULL_VER_PER_CLASS, G3_FULL_VER_CAL_PER_CLASS)]
    )
    if ver_n is not None or ver_cal_n is not None:
        raw_pairs.append((
            G3_FULL_VER_PER_CLASS if ver_n is None else max(1, int(ver_n)),
            G3_FULL_VER_CAL_PER_CLASS if ver_cal_n is None else max(1, int(ver_cal_n)),
        ))
    for evn, evcn in extra_ver_pairs:
        if int(evn) >= 1 and int(evcn) >= 1:
            raw_pairs.append((int(evn), int(evcn)))
    for vn, vcn in dict.fromkeys(raw_pairs):
        v_tr = _gen_verifier_with_combo_fallback(
            num_positive=vn, num_unknown=vn, num_contradiction=vn, num_ungrounded=vn,
            seed=seed, store=store, model_config=model_config, shuffle=False,
            exclude_combo_keys=exclude_combo_keys,
        )
        raw_tr = {e.claim_text for e in v_tr}
        raw_tr_k = {e.claim_key for e in v_tr}
        tr_claims.update(_norm_claim(c) for c in raw_tr)
        tr_keys.update(raw_tr_k)
        v_cal = _gen_verifier_with_combo_fallback(
            num_positive=vcn, num_unknown=vcn, num_contradiction=vcn, num_ungrounded=vcn,
            seed=seed + G3_CAL_SEED_OFFSET, store=store, model_config=model_config,
            shuffle=False, exclude_claims=raw_tr, exclude_claim_keys=raw_tr_k,
            exclude_combo_keys=exclude_combo_keys,
        )
        cal_claims.update(_norm_claim(e.claim_text) for e in v_cal)
        cal_keys.update(e.claim_key for e in v_cal)
    return tr_claims, cal_claims, tr_keys, cal_keys


def _collect_g3_verifier_claims(
    store: MemoryStore, model_config: ModelConfig, *, seed: int, smoke: bool,
    ver_n: int | None = None, ver_cal_n: int | None = None,
    extra_ver_pairs: Sequence[tuple[int, int]] = (),
    exclude_combo_keys: Collection[tuple[str, str, str]] | None = None,
) -> tuple[set[str], set[str]]:
    """Collect G3 train & calibration verifier claims at *seed* so eval splits stay 100% disjoint."""
    tr_claims, cal_claims, _, _ = _collect_g3_verifier_exclusions(
        store, model_config, seed=seed, smoke=smoke,
        ver_n=ver_n, ver_cal_n=ver_cal_n, extra_ver_pairs=extra_ver_pairs,
        exclude_combo_keys=exclude_combo_keys,
    )
    return tr_claims, cal_claims


def build_eval_datasets(
    store: MemoryStore, eff: EffectiveConfig, *, model_config: ModelConfig, seed: int, smoke: bool,
    ver_n: int | None = None, ver_cal_n: int | None = None,
    extra_ver_pairs: Sequence[tuple[int, int]] = (),
) -> EvalDatasetBundle:
    """Build deterministic, disjoint evaluation splits aligned with ``generate_bundle(seed)``."""
    gen = make_curriculum_generator(store, eff, model_config=model_config, seed=seed, distractor_count=0)
    if smoke:
        tr_counts, eid_counts, (ood_pairs, mlc_tr, mlc_ev) = dict(_SMOKE_TRAIN_COUNTS), {0: 6, 1: 12, 2: 2, 3: 0}, (6, 1, 1)
        mh_ph, mh_bl, st_cnt, st_tog = 1, False, 2, 4
        rec_tc, rec_q, rec_lg, rec_ep = (MIN_RECALL_TURNS,), 4, (Lang.EN,), 1
        cal_sz, (vp, vu, vc, vg) = 20, (6, 4, 6, 4)
        lit_l1, lit_l2, ws_o, ws_n = 8, 8, 4, 4
    else:
        tr_counts, eid_counts, (ood_pairs, mlc_tr, mlc_ev) = dict(_FULL_TRAIN_COUNTS), {0: 14, 1: 28, 2: 12, 3: 8}, (36, 3, 4)
        mh_ph, mh_bl, st_cnt, st_tog = 3, True, 6, 10
        rec_tc, rec_q, rec_lg, rec_ep = (50, 100, 150, 200), 8, (Lang.EN, Lang.VI), 4
        cal_sz, (vp, vu, vc, vg) = 200, (50, 50, 50, 50)
        lit_l1, lit_l2, ws_o, ws_n = 22, 22, 12, 12

    bundle = gen.generate_bundle(
        seed=seed, train_counts=tr_counts, eval_id_counts=eid_counts, eval_ood_pairs=ood_pairs,
        calibration_size=cal_sz, mlc_train_episodes=mlc_tr, mlc_eval_episodes=mlc_ev,
        distractor_count=0, include_world_snapshots=DEFAULT_INCLUDE_WORLD_SNAPSHOTS,
    )
    l0_id = tuple(e for e in bundle.eval_id.examples if e.level == 0)
    l1_id = tuple(e for e in bundle.eval_id.examples if e.level == 1)
    l2_ood, mlc_eps, cal_examples = tuple(bundle.eval_ood.examples), tuple(bundle.eval_ood.mlc_episodes), tuple(bundle.calibration.examples)

    tr_sigs, eid_sigs, ood_sigs, cal_sigs = set(bundle.train.signatures), set(bundle.eval_id.signatures), set(bundle.eval_ood.signatures), set(bundle.calibration.signatures)
    used_sigs = tr_sigs | eid_sigs | ood_sigs | cal_sigs
    held_out_ck = frozenset(bundle.held_out_combo_keys)
    tr_ck = set(bundle.train.combo_keys) | set(_extract_split_combo_triples(bundle.train))
    eid_ck, ood_ck, cal_ck = set(bundle.eval_id.combo_keys), set(bundle.eval_ood.combo_keys), set(bundle.calibration.combo_keys)
    excl_cal_ck = tr_ck | eid_ck | ood_ck | set(held_out_ck) | cal_ck | set(_extract_split_combo_triples(bundle.eval_ood))

    cal_ev_sp = gen.generate_calibration_split(
        size=cal_sz, seed=seed + 202, exclude_signatures=used_sigs,
        exclude_combo_keys=excl_cal_ck, include_world_snapshots=DEFAULT_INCLUDE_WORLD_SNAPSHOTS,
    )
    cal_eval_examples, cal_ev_sigs, cal_ev_ck = tuple(cal_ev_sp.examples), set(cal_ev_sp.signatures), set(cal_ev_sp.combo_keys)
    used_sigs |= cal_ev_sigs
    all_forbidden_ck = excl_cal_ck | cal_ev_ck

    # Exclude G3 train + cal verifier claims, canonical claim_keys & held-out combo keys dynamically.
    g3_train_claims, g3_cal_claims, g3_train_keys, g3_cal_keys = _collect_g3_verifier_exclusions(
        store, model_config, seed=seed, smoke=smoke,
        ver_n=ver_n, ver_cal_n=ver_cal_n, extra_ver_pairs=extra_ver_pairs,
        exclude_combo_keys=held_out_ck,
    )
    g3_all_claims = g3_train_claims | g3_cal_claims
    g3_all_keys = g3_train_keys | g3_cal_keys
    v_cal = _gen_verifier_with_combo_fallback(
        num_positive=vp, num_unknown=vu, num_contradiction=vc, num_ungrounded=vg,
        seed=seed + 303, store=store, model_config=model_config,
        exclude_claims=g3_all_claims, exclude_claim_keys=g3_all_keys,
        exclude_combo_keys=held_out_ck,
    )
    v_cal_claims = {_norm_claim(x.claim_text) for x in v_cal}
    v_cal_keys = {x.claim_key for x in v_cal}
    v_ev = _gen_verifier_with_combo_fallback(
        num_positive=vp, num_unknown=vu, num_contradiction=vc, num_ungrounded=vg,
        seed=seed + 404, store=store, model_config=model_config,
        exclude_claims=g3_all_claims | v_cal_claims,
        exclude_claim_keys=g3_all_keys | v_cal_keys,
        exclude_combo_keys=held_out_ck,
    )
    v_ev_claims = {_norm_claim(x.claim_text) for x in v_ev}
    v_ev_keys = {x.claim_key for x in v_ev}

    lit_sigs = set(used_sigs)
    lit1, _ = gen.generate_level_1(lit_l1, split="eval_id", seed=seed + 601, reserved_signatures=lit_sigs, forbidden_combo_keys=held_out_ck)
    lit2, _, _ = gen.generate_level_2(lit_l2, split="eval_ood", seed=seed + 602, include_cross_lingual=True, mlc_episode_count=0, reserved_signatures=lit_sigs)

    ws_sigs = set(used_sigs)
    ws_o0, _ = gen.generate_level_0(max(1, ws_o // 2), split="eval_id", seed=seed + 701, reserved_signatures=ws_sigs, forbidden_combo_keys=held_out_ck)
    ws_o1, _ = gen.generate_level_1(max(1, ws_o - ws_o // 2), split="eval_id", seed=seed + 702, reserved_signatures=ws_sigs, forbidden_combo_keys=held_out_ck)
    ws_old = tuple(ws_o0 + ws_o1)
    ws_old_sigs = {e.signature for e in ws_old}
    ws_new_list, _ = gen.generate_level_1(ws_n, split="train", seed=seed + 703, reserved_signatures=ws_sigs, forbidden_combo_keys=all_forbidden_ck)
    ws_new = tuple(ws_new_list)
    ws_new_sigs = {e.signature for e in ws_new}

    rec_eps = generate_associative_recall_suite(
        num_episodes=rec_ep, turn_counts=rec_tc, num_queries=rec_q, langs=rec_lg, seed=seed + 801,
        include_world_snapshots=DEFAULT_INCLUDE_WORLD_SNAPSHOTS, store=store, model_config=model_config, allow_short_debug=False,
    )
    overlap_audit = {
        "ood_vs_train_combo_overlap": len(ood_ck & tr_ck),
        "ood_vs_eval_id_combo_overlap": len(ood_ck & eid_ck),
        "eval_id_vs_train_sig_overlap": len(eid_sigs & tr_sigs),
        "cal_vs_train_sig_overlap": len(cal_sigs & tr_sigs),
        "cal_vs_cal_eval_sig_overlap": len(cal_sigs & cal_ev_sigs),
        "cal_vs_cal_eval_combo_overlap": len(cal_ck & cal_ev_ck),
        "cal_eval_vs_train_sig_overlap": len(cal_ev_sigs & tr_sigs),
        "cal_eval_vs_ood_combo_overlap": len(cal_ev_ck & (ood_ck | set(held_out_ck))),
        "verifier_cal_vs_eval_claim_overlap": len(v_cal_claims & v_ev_claims),
        "verifier_cal_vs_g3_train_claim_overlap": len(v_cal_claims & g3_train_claims),
        "verifier_eval_vs_g3_train_claim_overlap": len(v_ev_claims & g3_train_claims),
        "verifier_cal_vs_g3_cal_claim_overlap": len(v_cal_claims & g3_cal_claims),
        "verifier_eval_vs_g3_cal_claim_overlap": len(v_ev_claims & g3_cal_claims),
        "verifier_cal_vs_eval_key_overlap": len(v_cal_keys & v_ev_keys),
        "verifier_cal_vs_g3_train_key_overlap": len(v_cal_keys & g3_train_keys),
        "verifier_eval_vs_g3_train_key_overlap": len(v_ev_keys & g3_train_keys),
        "verifier_cal_vs_g3_cal_key_overlap": len(v_cal_keys & g3_cal_keys),
        "verifier_eval_vs_g3_cal_key_overlap": len(v_ev_keys & g3_cal_keys),
        "verifier_cal_self_duplicates": len(v_cal) - len(v_cal_claims),
        "verifier_eval_self_duplicates": len(v_ev) - len(v_ev_claims),
        "ws_old_vs_new_sig_overlap": len(ws_old_sigs & ws_new_sigs),
        "ws_old_vs_ood_combo_overlap": len(_collect_combo_keys(ws_old) & (ood_ck | set(held_out_ck))),
        "ws_new_vs_ood_combo_overlap": len(_collect_combo_keys(ws_new) & (ood_ck | set(held_out_ck))),
    }
    return EvalDatasetBundle(
        seed, smoke, l0_id, l1_id, l2_ood, mlc_eps,
        _build_multihop_items(store, model_config, seed=seed, per_hop=mh_ph, both_langs=mh_bl),
        _build_state_sequences(store, model_config, seed=seed, count=st_cnt, n_toggles=st_tog),
        tuple(rec_eps), cal_examples, cal_eval_examples, tuple(v_cal), tuple(v_ev),
        tuple(lit1), tuple(lit2), ws_old, ws_new, held_out_ck, overlap_audit,
    )


__all__ = [
    "G3_CAL_SEED_OFFSET", "G3_FULL_VER_CAL_PER_CLASS", "G3_FULL_VER_PER_CLASS",
    "G3_SMOKE_VER_CAL_PER_CLASS", "G3_SMOKE_VER_PER_CLASS",
    "EvalDatasetBundle", "MultiHopQueryItem", "StateTrackSequence",
    "_AccBucket", "_batched_eval_forward", "_compute_slot_align", "_eval_curriculum_item",
    "_fork_rng_for", "_graph_concepts", "_mean", "_norm_claim", "_norm_text", "_rate",
    "_restore_wm", "_roll_surface_turns", "_score_query_dual", "_snapshot_wm",
    "_stratified_two_fold_indices", "_trace_store_retrieval",
    "build_eval_datasets", "open_cloned_store", "prepare_distractor_snapshot", "snapshot_store_pair",
]
