"""Slash-command handlers and Rich renderers for ``scripts/chat.py``."""

from __future__ import annotations

import math
import pathlib
import re
import shlex
import sqlite3
from collections.abc import Mapping, Sequence
from typing import TYPE_CHECKING, Any

import numpy as np
import torch
import torch.nn.functional as F
from rich.console import Console
from rich.markup import escape
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from scripts._common import (
    SurfaceBatchCollator,
    encode_batch_facts,
    is_der_pp_enabled,
    make_curriculum_generator,
    move_batch_to_device,
)
from scripts._train_helpers import compute_batch_loss, eval_composite_metrics
from src.core import count_parameters
from src.core.brain import _VI_CHARS
from src.core.layers import masked_mean_pool
from src.env.curriculum_gen import CurriculumExample
from src.env.interface import Action, Feedback
from src.env.mini_world import AVAILABLE_ACTIONS, MiniWorld
from src.learning.formula_inducer import CorePatternSlot, ObservedUtterance
from src.learning.losses import compute_staged_loss, der_pp_loss, parse_loss, simpo_loss
from src.learning.replay import ReplayRecord
from src.learning.sleep_trainer import SleepCycleResult, SleepTrainer
from src.memory.facts import MULTI_VALUED_REL_TYPES
from src.memory.store import VALID_FACT_KINDS, MemoryStore
from src.representation.frames import SemanticFrame, validate_frame
from src.representation.graph import BinGraph, Domain, EdgeType, Intent, Lang, ModifierFlag
from src.representation.surface_common import (
    clear_store_cache,
    scoped_store_cache,
    select_construction_parsed,
)
from src.utils import json_loads, normalize_nfc, strip_vi_accents

if TYPE_CHECKING:
    from scripts.chat import ChatSession

_SLUG_RE = re.compile(r"[^a-z0-9]+")
_REL_ALIASES: dict[str, str] = {
    "IS_A": "IS_A", "ISA": "IS_A", "IN": "AT_IN", "AT_IN": "AT_IN", "ON": "AT_ON", "AT_ON": "AT_ON",
    "UNDER": "AT_UNDER", "AT_UNDER": "AT_UNDER", "NEAR": "AT_NEAR", "AT_NEAR": "AT_NEAR",
    "BESIDE": "AT_BESIDE", "AT_BESIDE": "AT_BESIDE", "PROP": "HAS_PROP", "HAS_PROP": "HAS_PROP",
    "PART_OF": "PART_OF", "LOCKED_BY": "LOCKED_BY", "HAS": "POSSESSOR", "OWNS": "POSSESSOR",
    "COLOR": "HAS_PROP", "SIZE": "HAS_PROP",
}
_VALID_POS = frozenset({"NOUN", "VERB", "ADJ", "ADV", "PRON", "DET", "ADP", "CONJ", "NUM", "CLF", "PART", "PROPN"})
_JSON_ARRAY_SIGNATURES: tuple[tuple[frozenset[str], str], ...] = (
    (frozenset({"concept_id", "onto_type"}), "concepts"),
    (frozenset({"construction_id", "pattern"}), "constructions"),
    (frozenset({"wrapper_id", "nuance_tag"}), "pragmatic_wrappers"),
    (frozenset({"head_id", "dep_id"}), "collocations"),
    (frozenset({"lemma", "form_tag", "inflected"}), "morphology_irregular"),
    (frozenset({"surface", "lemma", "concept_id"}), "lexicon_en"),
    (frozenset({"surface", "concept_id"}), "lexicon_vi"),
)
COMMAND_SPECS: tuple[tuple[str, str, str], ...] = (
    ("/help", "Show bilingual command guide / Hiện hướng dẫn lệnh", "/help"),
    ("/teach ...", "Wake write concept or fact (0-backward) / Dạy khái niệm, sự thật", "/teach flamingo | hồng hạc | bird"),
    ("/fix ...", "Record correction for SimPO/DER++ (0-backward) / Ghi sửa câu", "/fix bad => good"),
    ("/sleep [sched] [N]", "Run Wake-Sleep consolidation / Hợp nhất ký ức", "/sleep quick 2"),
    ("/trace [on|off|last]", "Toggle live trace or show last turn / Xem trace", "/trace last"),
    ("/candidates [status]", "List induced CxG candidates / Liệt kê mẫu ứng viên", "/candidates"),
    ("/approve <id>", "Promote candidate to VERIFIED / Duyệt mẫu ứng viên", "/approve 1"),
    ("/reject <id>", "Reject candidate to REJECTED / Từ chối mẫu ứng viên", "/reject 2"),
    ("/world [...]", "MiniWorld: status|reset|step|ask|sync", "/world status"),
    ("/import <file>", "Import .binpkg, attach RO .db pack, or load .json", "/import pack.db"),
    ("/stats", "Show DB, model, S_t snapshot & VRAM stats / Thống kê", "/stats"),
    ("/quit, /exit", "Save S_t snapshot and exit / Lưu S_t và thoát", "/quit"),
)


def detect_lang_text(text: str, default: Lang = Lang.EN) -> Lang:
    """Detect EN vs VI from NFC Vietnamese diacritics without rule-based parsing."""
    return Lang.VI if any(c in _VI_CHARS for c in normalize_nfc(text)) else (default if default in (Lang.EN, Lang.VI) else Lang.EN)


def _slugify(raw: str) -> str:
    return _SLUG_RE.sub("_", strip_vi_accents(normalize_nfc(raw)).strip().lower()).strip("_") or "item"


def _parse_int(raw: str) -> int | None:
    s = raw.strip()
    return int(s) if (s and (s[1:] if s.startswith(("+", "-")) else s).isdigit()) else None


def _split_shell(raw: str) -> list[str]:
    try:
        return shlex.split(raw, posix=True)
    except ValueError:
        return raw.split()


def _resolve_concept_id(store: MemoryStore, raw: str) -> str:
    tok = normalize_nfc(raw).strip()
    if not tok:
        raise ValueError("Empty concept/entity identifier")
    if ":" in tok:
        p, r = tok.split(":", 1)
        return f"{p.strip().upper()}:{r.strip()}"
    direct = f"CONCEPT:{_slugify(tok)}"
    if store.get_concept(direct) is not None:
        return direct
    if hits := store.lookup_lexicon_en(tok.lower(), limit=1):
        return str(hits[0]["concept_id"])
    if hits := store.lookup_lexicon_vi(tok.lower(), allow_no_accent=True, limit=1):
        return str(hits[0]["concept_id"])
    return direct


def _resolve_rel_type(raw: str) -> str:
    key = normalize_nfc(raw).strip().upper().replace("-", "_")
    mapped = _REL_ALIASES.get(key, key)
    if mapped in EdgeType.__members__ and mapped != "NO_EDGE":
        return mapped
    raise ValueError(f"Unknown relation {raw!r}. Common: IS_A, AT_IN, AT_ON, AT_UNDER, AT_NEAR, AT_BESIDE, HAS_PROP, PART_OF, LOCKED_BY")


def _proto_blob(session: ChatSession, *cids: str) -> bytes | None:
    if int(session.store.concept_vec_dim) != int(session.cfg.preset.concept_vec_dim):
        return None
    vecs: list[np.ndarray] = []
    with torch.no_grad():
        for cid in cids:
            try:
                vecs.append(np.asarray(session.brain.model.concept_encoder.concept_prototype_d_c(session.store, cid), dtype=np.float32))
            except ValueError:
                continue
    return session.store.pack_embed(np.mean(np.stack(vecs, axis=0), axis=0, dtype=np.float32)) if vecs else None


def _format_pattern(raw: Any) -> str:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return str(raw)
    out: list[str] = []
    for it in raw:
        if isinstance(it, Mapping):
            try:
                out.append(CorePatternSlot.from_realizer_dict(it).notation())
            except Exception:
                out.append(str(it.get("kind", "?")))
        else:
            out.append(str(it))
    return " ".join(out) or "(empty)"


def _format_graph(g: BinGraph) -> str:
    ns = ", ".join(f"S{n.slot_id}:{n.kind.name}({n.concept_id or 'OOV'}{f',mod=0x{int(n.modifiers):x}' if int(n.modifiers) else ''})" for n in g.nodes)
    es = ", ".join(f"S{e.src}-[{e.edge_type.name}]->S{e.dst}" for e in g.edges)
    sl, tl = (g.source_lang.name if g.source_lang else "?"), (g.target_lang.name if g.target_lang else "?")
    qs = ",".join(f"S{q}" for q in g.query_slots) or "-"
    return f"domain={g.domain.name} intent={g.intent.name} lang={sl}->{tl} query=[{qs}]\nnodes({len(g.nodes)}): [{ns or 'none'}]\nedges({len(g.edges)}): [{es or 'none'}]"


def project_semantic_frame(graph: BinGraph, *, max_entity_slots: int, max_frame_depth: int) -> tuple[dict[str, Any] | None, str | None]:
    """Project ``BinGraph`` to a validated ``SemanticFrame`` view, returning ``(info, err)``."""
    try:
        frame = SemanticFrame.from_bin_graph(graph, max_frame_depth=max_frame_depth, max_entity_slots=max_entity_slots)
        validate_frame(frame, max_entity_slots=max_entity_slots, max_frame_depth=max_frame_depth)
    except (ValueError, KeyError, TypeError) as exc:
        return None, str(exc)
    args = [f"{a.role.name}={a.entity.concept_id or a.entity.literal_value or a.entity.kind.name}{'?' if a.entity.is_query else ''}" for a in frame.arguments]
    subs = [f"{sc.connector.name}({sc.frame.intent.name})" for sc in frame.sub_clauses]
    parts = [f"pred={frame.predicate or 'NONE'}"]
    if args:
        parts.append(f"args=[{', '.join(args)}]")
    if subs:
        parts.append(f"sub=[{', '.join(subs)}]")
    if frame.pragmatic_tags:
        parts.append(f"prag={list(frame.pragmatic_tags)}")
    return {"intent": frame.intent.name, "predicate": frame.predicate, "arguments": args, "sub_clauses": subs, "pragmatic_tags": list(frame.pragmatic_tags), "summary": f"{frame.intent.name}({', '.join(parts)})"}, None


# -- Renderers: /help, /trace, /stats, /candidates, /approve, /reject -------


def render_help(console: Console) -> None:
    """Print bilingual EN/VI command reference table."""
    tbl = Table(title="bin Chat Commands / Lệnh hội thoại song ngữ EN-VI")
    tbl.add_column("Command", style="bold cyan", no_wrap=True)
    tbl.add_column("Description / Mô tả")
    tbl.add_column("Example / Ví dụ", style="dim")
    for cmd, desc, ex in COMMAND_SPECS:
        tbl.add_row(Text(cmd), Text(desc), Text(ex))
    console.print(tbl)


def render_trace(console: Console, trace: Mapping[str, Any] | None, *, live_trace: bool) -> None:
    """Render full Wake turn trace matching PLAN.md §5 M4."""
    status = "ON" if live_trace else "OFF"
    if trace is None:
        console.print(f"[yellow]No Wake turn yet. Live /trace is {status}. (Chưa có lượt chat)[/yellow]")
        return
    tbl = Table(show_header=False, box=None, pad_edge=False)
    tbl.add_column("Field", style="bold cyan", no_wrap=True)
    tbl.add_column("Value")
    gd = trace.get("graph")
    try:
        g_str = _format_graph(BinGraph.from_dict(gd)) if isinstance(gd, Mapping) else "none"
    except Exception:
        g_str = str(gd)
    tbl.add_row("BinGraph", Text(g_str))
    fi = trace.get("semantic_frame")
    tbl.add_row("SemanticFrame", Text(str(fi["summary"])) if (isinstance(fi, Mapping) and fi.get("summary")) else Text(f"not a single valid frame ({trace.get('semantic_frame_note') or 'invalid projection'})", style="dim"))
    hd = trace.get("retrieval_trace") or []
    hs = f"{trace.get('retrieval_hops', 0)} active hop(s) | tier1={trace.get('retrieval_tier1_count', 0)} | buffered={trace.get('total_facts_buffered', 0)}"
    if hd:
        hs += " [" + "; ".join(f"r={h.get('step')} g={float(h.get('gate', 0.0)):.2f} slot={h.get('bridge_slot')} rel={h.get('rel_type')} +{h.get('num_added', 0)}" for h in hd) + "]"
    tbl.add_row("retrieval_hops", Text(hs))
    tbl.add_row("R", Text(f"{trace.get('steps_run', 0)} (halted_at={trace.get('halted_at', 0)})"))
    tbl.add_row("δ_r", Text("[" + ", ".join(f"{float(d):.4f}" for d in (trace.get("state_deltas") or ())) + "]"))
    pk, pc, pg, vt = trace.get("p_known"), trace.get("p_consistent"), trace.get("p_grounded"), trace.get("verifier_temperature")
    ts = f"  T=({float(vt[0]):.3f},{float(vt[1]):.3f},{float(vt[2]):.3f})" if (isinstance(vt, Sequence) and not isinstance(vt, (str, bytes)) and len(vt) == 3) else ""
    tbl.add_row("Verifier", Text("N/A (no VerifierHead)" if pk is None else f"p_known={float(pk):.4f}  p_consistent={float(pc):.4f}  p_grounded={float(pg):.4f}{ts}"))
    qh = trace.get("conformal_q_hat")
    qs = f"{float(qh):.4f}" if qh is not None else "uncalibrated (threshold fallback)"
    tbl.add_row("|C(x)|", Text(f"{trace.get('conformal_set_size', 0)}  (q_hat={qs}, decision={trace.get('verifier_decision', '?')}, epistemic={trace.get('epistemic_action', '?')})"))
    cx, cs = trace.get("selected_construction_id"), trace.get("selected_construction_score")
    tbl.add_row("construction", Text(f"{cx} (score={float(cs):.3f})" if (cx and cs is not None) else str(cx or "none")))
    mp = [f"lang={trace.get('lang', '?')}", f"domain={trace.get('domain', '?')}"]
    if trace.get("surprise_delta") is not None:
        mp.append(f"surprise={float(trace['surprise_delta']):.4f}")
    for key in ("oov_tokens", "wrappers", "realization_fallback"):
        if trace.get(key):
            mp.append(f"{key.removesuffix('_tokens')}={trace[key]}")
    tbl.add_row("surface/meta", Text(" | ".join(mp)))
    console.print(Panel(tbl, title=f"Wake Trace (live={status})", border_style="cyan"))


def render_stats(session: ChatSession) -> None:
    """Render model, session, ``S_t`` snapshot, calibration, VRAM, and SQLite counts."""
    counts, p_info, sb = session.store.table_counts(include_packs=False), count_parameters(session.brain.model), session.snapshot_byte_size()
    qs = f"{session.conformal_q_hat:.4f}" if session.conformal_q_hat is not None else "uncalibrated"
    st = Table(title="bin Session & Model Stats / Thống kê phiên")
    st.add_column("Metric", style="bold cyan")
    st.add_column("Value")
    for k, v in (
        ("Preset / Variant", f"{session.cfg.preset_name} / {session.cfg.variant_name}"),
        ("Profile / Device", f"{session.cfg.profile_name} / {session.device}"),
        ("Compute / Snapshot dtype", f"{session.cfg.compute_dtype} / {session.cfg.state_snapshot_dtype}"),
        ("Parameters", f"{p_info['total']:,} total ({p_info['trainable']:,} trainable)"),
        ("Session ID / Turns / Tick", f"{session.session_id} / {session.turn_count} / {session.tick}"),
        ("S_t snapshot size", f"{sb:,} B ({sb / 1024.0:.1f} KB) | norm={session.brain.working_memory.delta_state_norm():.4f}"),
        ("Conformal q_hat (alpha)", f"{qs} (alpha={session.cfg.training.conformal_alpha})"),
        ("Verifier temperature", f"T=({vt[0]:.3f},{vt[1]:.3f},{vt[2]:.3f})" if (vt := session.verifier_temperature) is not None else "none (raw)"),
        ("Surprise EMA", f"{session.replay.ema_surprise:.4f}"),
        ("EMA weights active", session.ema_status_label()),
        ("base_knowledge.db", str(session.store.base_db_path)),
        ("user_memory.db", str(session.store.user_db_path)),
        ("Attached RO packs", ", ".join(f"{k}={v.name}" for k, v in session.store.attached_packs.items()) or "none"),
    ):
        st.add_row(k, Text(str(v)))
    if session.device.type == "cuda" and torch.cuda.is_available():
        mib = 1024.0**2
        st.add_row("CUDA VRAM (MiB)", Text(f"alloc={torch.cuda.memory_allocated(session.device) / mib:.1f}  reserved={torch.cuda.memory_reserved(session.device) / mib:.1f}  peak={torch.cuda.max_memory_allocated(session.device) / mib:.1f}"))
    else:
        st.add_row("CUDA VRAM", Text("CPU mode"))
    dt = Table(title="SQLite Table Counts")
    dt.add_column("Table", style="bold green")
    dt.add_column("Rows", justify="right")
    for name in sorted(counts):
        dt.add_row(Text(str(name)), f"{int(counts[name]):,}")
    session.console.print(st)
    session.console.print(dt)


def render_candidates(session: ChatSession, arg: str) -> None:
    """List induction candidates from SQLite ``induction_candidates``."""
    status_f: str | Sequence[str] | None = "CANDIDATE"
    lang_f: str | None = None
    for tok in _split_shell(arg):
        up = tok.strip().upper()
        if up == "ALL":
            status_f = ("CANDIDATE", "VERIFIED", "REJECTED", "SEED")
        elif up in {"CANDIDATE", "VERIFIED", "REJECTED", "SEED"}:
            status_f = up
        elif up in {"EN", "VI"}:
            lang_f = up
        else:
            session.console.print(Text(f"Unknown filter {tok!r}. Usage: /candidates [CANDIDATE|VERIFIED|REJECTED|all] [EN|VI]", style="yellow"))
            return
    rows = session.store.list_induction_candidates(status=status_f, lang=lang_f)
    if not rows:
        session.console.print(Text(f"No induction candidates (status={status_f}, lang={lang_f or 'ANY'}).", style="dim"))
        return
    tbl = Table(title="Induction Candidates / Mẫu Construction ứng viên")
    for col, kw in (("ID", {"justify": "right", "style": "bold cyan"}), ("Lang", {"justify": "center"}), ("Intent", {}), ("Pattern", {}), ("Matches", {"justify": "right"}), ("mdl_gain", {"justify": "right"}), ("Accuracy", {"justify": "right"}), ("Status", {"style": "bold"})):
        tbl.add_column(col, **kw)  # type: ignore[arg-type]
    for r in rows:
        acc = r.get("roundtrip_acc")
        tbl.add_row(Text(str(r["candidate_id"])), Text(str(r["lang"])), Text(str(r["intent"])), Text(_format_pattern(r.get("pattern", ()))), Text(str(r.get("match_count", 0))), f"{float(r.get('mdl_gain', 0.0)):.2f}", f"{float(acc) * 100:.1f}% ({r.get('roundtrip_samples', 0)})" if acc is not None else "-", Text(str(r["status"])))
    session.console.print(tbl)


def handle_approve(session: ChatSession, arg: str) -> None:
    """Promote candidate ``<id>`` to ``VERIFIED`` via ``FormulaInducer`` / ``MemoryStore``."""
    toks = _split_shell(arg)
    pos = [t for t in toks if t != "--force"]
    cid = _parse_int(pos[0]) if len(pos) == 1 else None
    if cid is None or cid < 1:
        session.console.print("[yellow]Usage / Cách dùng: /approve <candidate_id> [--force][/yellow]")
        return
    row = next((r for r in session.store.list_induction_candidates(status=("CANDIDATE", "VERIFIED", "REJECTED", "SEED")) if int(r["candidate_id"]) == cid), None)
    if row is None:
        session.console.print(f"[red]Candidate #{cid} not found / Không tìm thấy ứng viên #{cid}.[/red]")
        return
    if str(row["status"]).upper() == "REJECTED" and "--force" not in toks:
        session.console.print(f"[yellow]Candidate #{cid} is REJECTED; pass `--force` to override.[/yellow]")
        return
    try:
        cx_id = session.inducer.approve_candidate(cid, force=True, updated_tick=session.tick)
        session.console.print(Text(f"Approved candidate #{cid} -> VERIFIED `{cx_id}` (Đã duyệt).", style="green"))
    except (KeyError, ValueError) as exc:
        session.console.print(Text(f"Approve failed: {exc}", style="red"))


def handle_reject(session: ChatSession, arg: str) -> None:
    """Reject candidate ``<id>`` to ``REJECTED`` via ``FormulaInducer`` / ``MemoryStore``."""
    toks = _split_shell(arg)
    cid = _parse_int(toks[0]) if len(toks) == 1 else None
    if cid is None or cid < 1:
        session.console.print("[yellow]Usage / Cách dùng: /reject <candidate_id>[/yellow]")
        return
    try:
        session.inducer.reject_candidate(cid, updated_tick=session.tick)
        session.console.print(Text(f"Rejected candidate #{cid} -> REJECTED (Đã từ chối).", style="green"))
    except (KeyError, ValueError) as exc:
        session.console.print(Text(f"Reject failed: {exc}", style="red"))


# -- /teach & /fix (strictly 0-backward Wake writes) ------------------------


def _print_teach_usage(console: Console) -> None:
    console.print(Panel(
        Text(
            "EN: /teach [concept] <en> | <vi> | <parent> [| <onto>] [| <vi_clf>]\n"
            "    /teach fact <subj> <rel> <obj> [transient|definitional] [--force] [--neg]\n"
            "    /teach fact subj=cat rel=AT_IN obj=box kind=transient\n"
            "    /teach confirm  |  /teach cancel  (resolve DEFINITIONAL conflict)\n"
            "VI: /teach penguin | chim cánh cụt | bird  |  /teach fact cat AT_IN box transient"
        ),
        title="/teach Usage (0-backward Wake write)", border_style="yellow",
    ))


def _is_competing_fact(row_dst: str, row_pol: int, dst_id: str, pol: int, is_exclusive: bool) -> bool:
    return (row_dst == dst_id and row_pol != pol) or (is_exclusive and pol == 1 and row_pol == 1 and row_dst != dst_id)


def _find_competing_definitional(store: MemoryStore, src_id: str, rel_type: str, dst_id: str, pol: int, *, exclude_main_id: int | None = None) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return ``(main_competing, pack_competing)`` active SEED/VERIFIED ``DEFINITIONAL`` & ontology rows."""
    is_excl, main_c, pack_c = (rel_type not in MULTI_VALUED_REL_TYPES), [], []
    seen_pos: set[tuple[str, str, str, str]] = set()
    for db in ("main", *store.attached_packs):
        if db != "main" and store.conn.execute(f'SELECT 1 FROM "{db}".sqlite_master WHERE type=? AND name=?', ("table", "semantic_facts")).fetchone() is None:
            continue
        rows = store.conn.execute(f'SELECT fact_id, src_id, rel_type, dst_id, polarity, status FROM "{db}".semantic_facts WHERE src_id = ? AND rel_type = ? AND fact_kind = \'DEFINITIONAL\' AND valid_to_tick IS NULL AND status IN (\'SEED\', \'VERIFIED\') ORDER BY fact_id ASC', (src_id, rel_type)).fetchall()
        for r in rows:
            if db == "main" and exclude_main_id is not None and int(r["fact_id"]) == int(exclude_main_id):
                continue
            r_dst, r_pol = str(r["dst_id"]), int(r["polarity"])
            if r_pol == 1:
                seen_pos.add((db, str(r["src_id"]), str(r["rel_type"]), r_dst))
            if _is_competing_fact(r_dst, r_pol, dst_id, pol, is_excl):
                (main_c if db == "main" else pack_c).append({"fact_id": int(r["fact_id"]), "src_id": str(r["src_id"]), "rel_type": str(r["rel_type"]), "dst_id": r_dst, "polarity": r_pol, "status": str(r["status"]), "source_db": db, "source_table": "semantic_facts"})
    for r in store.get_concept_relations(src_id=src_id, rel_type=rel_type, status=("SEED", "VERIFIED"), include_packs=True):
        db, r_dst = str(r.get("source_db", "main")), str(r["dst_id"])
        key = (db, str(r["src_id"]), str(r["rel_type"]), r_dst)
        if key in seen_pos:
            continue
        if _is_competing_fact(r_dst, 1, dst_id, pol, is_excl):
            (main_c if db == "main" else pack_c).append({"fact_id": None, "rel_id": r.get("rel_id"), "src_id": str(r["src_id"]), "rel_type": str(r["rel_type"]), "dst_id": r_dst, "polarity": 1, "status": str(r["status"]), "source_db": db, "source_table": "concept_relations"})
    return main_c, pack_c


def _sync_ontology_relation(store: MemoryStore, src_id: str, rel_type: str, dst_id: str, pol: int, expired_main: Sequence[Mapping[str, Any]]) -> None:
    """Keep ``main.concept_relations`` aligned with active ``DEFINITIONAL`` assertions/overrides/negations."""
    if rel_type not in {"IS_A", "HAS_PROP", "PART_OF"}:
        return
    stale = {str(r["dst_id"]) for r in expired_main if int(r.get("polarity", 1)) == 1 and (pol == -1 or str(r["dst_id"]) != dst_id)}
    if pol == -1:
        stale.add(dst_id)
    changed = False
    if stale:
        with store.transaction():
            for sd in sorted(stale):
                cur = store.conn.execute("UPDATE main.concept_relations SET status = 'REJECTED' WHERE src_id = ? AND rel_type = ? AND dst_id = ? AND status != 'REJECTED'", (src_id, rel_type, sd))
                changed = changed or cur.rowcount > 0
    if pol == 1:
        store.add_concept_relation(src_id, rel_type, dst_id, status="VERIFIED")
        changed = True
    if changed:
        store.invalidate_graph_cache()
        clear_store_cache(store)


def _discard_pending_candidate(store: MemoryStore, pc: Mapping[str, Any] | None) -> None:
    if not pc:
        return
    with store.transaction():
        store.conn.execute("UPDATE main.semantic_facts SET status = 'REJECTED', conflict_flag = 0, conflict_group = NULL WHERE fact_id = ? AND status = 'CANDIDATE'", (int(pc["fact_id"]),))
    store.invalidate_graph_cache()


def _discard_pending_if_other(session: ChatSession, triple: tuple[str, str, str], pol: int) -> None:
    pc = session.pending_conflict
    if pc is not None and (pc.get("triple") != triple or int(pc.get("polarity", 1)) != pol):
        _discard_pending_candidate(session.store, pc)


def _commit_definitional_override(session: ChatSession, src_id: str, rel_type: str, dst_id: str, pol: int, emb_blob: bytes | None) -> tuple[int, list[int], bool, str]:
    """Promote/write a ``DEFINITIONAL`` fact as ``VERIFIED``, expire main competitors, sync ontology & keep RO-pack flags."""
    store = session.store
    main_before, _ = _find_competing_definitional(store, src_id, rel_type, dst_id, pol)
    res = store.add_semantic_fact(src_id, rel_type, dst_id, fact_kind="DEFINITIONAL", polarity=pol, valid_from_tick=session.tick, source="teach", status="VERIFIED", embed=emb_blob)
    cids = sorted({
        *(int(x) for x in res.conflict_ids),
        *(int(r["fact_id"]) for r in main_before if r.get("source_table") != "concept_relations" and r.get("fact_id") is not None and int(r["fact_id"]) != int(res.fact_id)),
    })
    group = res.conflict_group or (f"{src_id}|{rel_type}" if rel_type not in MULTI_VALUED_REL_TYPES else f"{src_id}|{rel_type}|{dst_id}")
    cid_set = set(cids)
    with store.transaction():
        if cids:
            store.conn.execute(f"UPDATE main.semantic_facts SET valid_to_tick = ?, conflict_flag = 0 WHERE fact_id IN ({', '.join('?' for _ in cids)}) AND valid_to_tick IS NULL", [session.tick, *cids])
    _sync_ontology_relation(
        store, src_id, rel_type, dst_id, pol,
        [r for r in main_before if r.get("source_table") == "concept_relations" or (r.get("fact_id") is not None and int(r["fact_id"]) in cid_set)],
    )
    with store.transaction():
        rem_main, rem_pack = _find_competing_definitional(store, src_id, rel_type, dst_id, pol, exclude_main_id=res.fact_id)
        has_pack = bool(rem_pack)
        store.conn.execute("UPDATE main.semantic_facts SET conflict_flag = ?, conflict_group = ? WHERE fact_id = ?", (1, group, int(res.fact_id)) if (has_pack or rem_main) else (0, None, int(res.fact_id)))
    store.invalidate_graph_cache()
    clear_store_cache(store)
    return int(res.fact_id), cids, has_pack, res.action


def _teach_concept(session: ChatSession, body: str) -> None:
    kv: dict[str, str] = {}
    pv: list[str] = []
    for part in (normalize_nfc(p).strip() for p in body.split("|")):
        if not part:
            continue
        if "=" in part and " " not in part.split("=", 1)[0].strip():
            k, v = part.split("=", 1)
            kv[k.strip().lower()] = v.strip()
        else:
            pv.append(part)
    en_w, vi_w = kv.get("en") or (pv[0] if len(pv) >= 1 else ""), kv.get("vi") or (pv[1] if len(pv) >= 2 else "")
    parent_r = kv.get("parent") or (pv[2] if len(pv) >= 3 else "")
    onto_r = kv.get("onto") or kv.get("onto_type") or (pv[3] if len(pv) >= 4 else "")
    clf_r = kv.get("clf") or kv.get("classifier") or (pv[4] if len(pv) >= 5 else "")
    pos = kv.get("pos", "NOUN").strip().upper()
    if pos not in _VALID_POS:
        session.console.print(Text(f"Invalid POS {pos!r}; expected {sorted(_VALID_POS)}.", style="red"))
        return
    if not (en_w and vi_w):
        _print_teach_usage(session.console)
        return
    store = session.store
    cid = kv.get("id") or f"CONCEPT:{_slugify(en_w)}"
    cid = cid if ":" in cid else f"CONCEPT:{_slugify(cid)}"
    parent_id = _resolve_concept_id(store, parent_r) if parent_r else "CONCEPT:entity"
    prow = store.get_concept(parent_id)
    onto = onto_r.upper() if onto_r else (str(prow["onto_type"]) if prow else "ENTITY")
    vi_clf = clf_r or (str(prow["vi_classifier"]) if (prow and prow.get("vi_classifier")) else None)
    props = tuple(_resolve_concept_id(store, p) for p in kv.get("props", "").split(",") if p.strip())
    session.tick += 1
    payload = {
        "concept": {"concept_id": cid, "onto_type": onto, "parent_id": parent_id, "gloss_en": en_w, "gloss_vi": vi_w, "vi_classifier": vi_clf, "default_props": list(props), "embed": store.pack_embed(np.zeros((int(store.concept_vec_dim),), dtype=np.float32)), "status": "VERIFIED", "created_tick": session.tick},
        "relations": [{"src_id": cid, "rel_type": "IS_A", "dst_id": parent_id}, *({"src_id": cid, "rel_type": "HAS_PROP", "dst_id": p} for p in props)],
        "lexicon_en": [{"surface": en_w.lower(), "lemma": en_w.lower(), "pos": pos, "concept_id": cid, "status": "VERIFIED"}],
        "lexicon_vi": [{"surface": vi_w.lower(), "pos": pos, "concept_id": cid, "classifier": vi_clf, "status": "VERIFIED"}],
    }
    with torch.no_grad():
        session.brain.feedback(Feedback(reward=float(session.cfg.rewards.correct_answer), accepted=True, tick=session.tick, teach_payload=payload))
        clear_store_cache(store)
        try:
            pnorm = float(np.linalg.norm(session.brain.model.concept_encoder.concept_prototype_d_c(store, cid)))
        except ValueError:
            pnorm = 0.0
    session.console.print(Text(f"Taught concept `{cid}` (EN=`{en_w}`, VI=`{vi_w}`, IS_A=`{parent_id}`, onto={onto}, clf={vi_clf or '-'}, v_c=0, ||proto||={pnorm:.3f}, 0 backward).", style="green"))


def _teach_fact(session: ChatSession, body: str) -> None:
    force, pol, kv, pa = False, 1, {}, []
    for tok in ([p.strip() for p in body.split("|") if p.strip()] if "|" in body else _split_shell(body)):
        low = tok.strip().lower()
        if low in {"--force", "-f"}:
            force = True
        elif low in {"--neg", "--not"}:
            pol = -1
        elif "=" in tok and not tok.startswith(("CONCEPT:", "ENTITY:")):
            k, v = tok.split("=", 1)
            kv[k.strip().lower()] = v.strip()
        else:
            pa.append(tok.strip())
    subj = kv.get("subj") or kv.get("src") or (pa[0] if len(pa) >= 1 else "")
    rel_r = kv.get("rel") or kv.get("relation") or (pa[1] if len(pa) >= 2 else "")
    obj = kv.get("obj") or kv.get("dst") or (pa[2] if len(pa) >= 3 else "")
    kind = (kv.get("kind") or kv.get("fact_kind") or (pa[3] if len(pa) >= 4 else "TRANSIENT")).upper()
    if "polarity" in kv:
        if (pv := _parse_int(kv["polarity"])) not in (-1, 1):
            session.console.print("[red]polarity must be 1 or -1.[/red]")
            return
        pol = pv
    if not (subj and rel_r and obj):
        _print_teach_usage(session.console)
        return
    if kind not in VALID_FACT_KINDS:
        session.console.print(Text(f"Invalid fact_kind {kind!r}; expected TRANSIENT or DEFINITIONAL.", style="red"))
        return
    try:
        rel_type, src_id, dst_id = _resolve_rel_type(rel_r), _resolve_concept_id(session.store, subj), _resolve_concept_id(session.store, obj)
    except ValueError as exc:
        session.console.print(Text(str(exc), style="red"))
        return
    session.tick += 1
    pt = "NOT " if pol < 0 else ""
    with torch.no_grad():
        emb = _proto_blob(session, src_id, dst_id)
        if kind == "TRANSIENT":
            res = session.store.add_semantic_fact(src_id, rel_type, dst_id, fact_kind=kind, polarity=pol, valid_from_tick=session.tick, source="teach", status="VERIFIED", embed=emb)
            if res.action == "superseded" or res.superseded_ids:
                session.console.print(Text(f"Updated TRANSIENT fact #{res.fact_id}: {pt}({src_id}, {rel_type}, {dst_id}) — superseded {list(res.superseded_ids)} with valid_to_tick={session.tick} (0 backward).", style="green"))
            else:
                session.console.print(Text(f"Fact #{res.fact_id} ({res.action}, {kind}): {pt}({src_id}, {rel_type}, {dst_id}) tick={session.tick} (0 backward).", style="green"))
            return
        ident = session.store.conn.execute("SELECT fact_id FROM main.semantic_facts WHERE src_id = ? AND rel_type = ? AND dst_id = ? AND polarity = ? AND fact_kind = 'DEFINITIONAL' AND valid_to_tick IS NULL AND status IN ('SEED', 'VERIFIED') LIMIT 1", (src_id, rel_type, dst_id, pol)).fetchone()
        if ident is not None:
            res = session.store.add_semantic_fact(src_id, rel_type, dst_id, fact_kind=kind, polarity=pol, valid_from_tick=session.tick, source="teach", status="VERIFIED", embed=emb)
            _sync_ontology_relation(session.store, src_id, rel_type, dst_id, pol, ())
            session.console.print(Text(f"Fact #{res.fact_id} ({res.action}, {kind}): {pt}({src_id}, {rel_type}, {dst_id}) tick={session.tick} (0 backward).", style="green"))
            return
        main_c, pack_c = _find_competing_definitional(session.store, src_id, rel_type, dst_id, pol)
        if (main_c or pack_c) and not force:
            _discard_pending_if_other(session, (src_id, rel_type, dst_id), pol)
            res = session.store.add_semantic_fact(src_id, rel_type, dst_id, fact_kind=kind, polarity=pol, valid_from_tick=session.tick, source="teach", status="CANDIDATE", embed=emb)
            is_excl = rel_type not in MULTI_VALUED_REL_TYPES
            group = f"{src_id}|{rel_type}" if is_excl else f"{src_id}|{rel_type}|{dst_id}"
            session.pending_conflict = {"fact_id": int(res.fact_id), "conflict_ids": [int(r["fact_id"]) for r in main_c if r.get("source_table") != "concept_relations" and r.get("fact_id") is not None], "conflict_group": group, "triple": (src_id, rel_type, dst_id), "polarity": pol, "embed": emb}
            lines = [
                *(f"  - {('#' + str(c['fact_id'])) if c.get('fact_id') is not None else 'ontology'} [{c['source_db']}/{c['status']}]: ({c['src_id']}, {c['rel_type']}, {c['dst_id']}) pol={c['polarity']}" for c in (*main_c, *pack_c)),
                f"  + #{res.fact_id} [pending CANDIDATE]: ({src_id}, {rel_type}, {dst_id}) pol={pol}",
            ]
            session.console.print(Panel(Text(f"DEFINITIONAL conflict ({'exclusive' if is_excl else 'multi-valued'}) in `{group}`:\n" + "\n".join(lines) + "\n\nConfirm: `/teach confirm` (or `--force`)  |  Cancel: `/teach cancel`"), title="Conflict Detected / Xung đột DEFINITIONAL", border_style="red"))
            return
        if force and (main_c or pack_c):
            _discard_pending_if_other(session, (src_id, rel_type, dst_id), pol)
            fid, cids, pconf, _ = _commit_definitional_override(session, src_id, rel_type, dst_id, pol, emb)
            session.pending_conflict = None
            session.console.print(Text(f"Forced DEFINITIONAL override #{fid}: {pt}({src_id}, {rel_type}, {dst_id}); expired {cids}{' (RO pack conflict remains)' if pconf else ''}.", style="green"))
            return
        fid, _, pconf, act = _commit_definitional_override(session, src_id, rel_type, dst_id, pol, emb)
        session.console.print(Text(f"Fact #{fid} ({act}, {kind}): {pt}({src_id}, {rel_type}, {dst_id}) tick={session.tick}{' (RO pack conflict remains)' if pconf else ''} (0 backward).", style="green"))


def handle_teach(session: ChatSession, arg: str) -> None:
    """Handle ``/teach`` strictly with 0 backward passes."""
    text = normalize_nfc(arg).strip()
    if not text:
        _print_teach_usage(session.console)
        return
    low = text.lower()
    if low in {"confirm", "yes", "cancel", "no"}:
        pc = session.pending_conflict
        if pc is None:
            session.console.print("[yellow]No pending DEFINITIONAL conflict.[/yellow]")
            return
        if low in {"confirm", "yes"}:
            session.tick += 1
            s_id, r_t, d_id = pc["triple"]
            fid, cids, pconf, _ = _commit_definitional_override(session, s_id, r_t, d_id, int(pc.get("polarity", 1)), pc.get("embed"))
            session.console.print(Text(f"Confirmed DEFINITIONAL fact #{fid}; expired {cids}{' (RO pack conflict remains)' if pconf else ''}.", style="green"))
        else:
            _discard_pending_candidate(session.store, pc)
            session.console.print(Text(f"Cancelled pending conflicting fact #{pc['fact_id']}.", style="yellow"))
        session.pending_conflict = None
        return
    head, _, rest = text.partition(" ")
    if head.lower() == "concept":
        _teach_concept(session, rest.strip())
    elif head.lower() == "fact":
        _teach_fact(session, rest.strip())
    else:
        (_teach_concept if "|" in text else _teach_fact)(session, text)


def handle_fix(session: ChatSession, arg: str) -> None:
    """Record ``/fix`` preference pair into ``corrections`` & ``replay_buffer`` (0 backward)."""
    text = normalize_nfc(arg).strip()
    if not text:
        session.console.print("[yellow]Usage / Cách dùng: /fix <corrected>  OR  /fix <bad> => <good>[/yellow]")
        return
    has_sep, bad_t, fix_t = False, "", ""
    for sep in ("=>", "->", "|"):
        if sep in text:
            has_sep = True
            bad_t, fix_t = (s.strip() for s in text.split(sep, 1))
            break
    if has_sep:
        if not (bad_t and fix_t):
            session.console.print("[yellow]Both bad and fixed sentences must be non-empty. Usage / Cách dùng: /fix <bad> => <good> (Cả câu sai và câu sửa phải khác rỗng).[/yellow]")
            return
        pl: dict[str, Any] = {"input_text": bad_t, "source": "chat_fix"}
        ep_id, t_logits, pk, pc_v, der = None, None, 0.0, 0.0, 0.0
    else:
        if session.last_assistant_text is None:
            session.console.print("[yellow]No prior reply yet. Use `/fix <bad> => <good>`.[/yellow]")
            return
        bad_t, fix_t = session.last_assistant_text, text
        if not (bad_t and fix_t):
            session.console.print("[yellow]Both bad and fixed sentences must be non-empty.[/yellow]")
            return
        lt = session.last_trace or {}
        pl = {"input_text": session.last_user_text or bad_t, "source": "chat_fix"}
        if isinstance(lt.get("graph"), Mapping):
            pl["pred_graph"] = dict(lt["graph"])
        ep_id, t_logits = session.last_episode_id, session.last_teacher_logits
        pk = float(lt["p_known"]) if lt.get("p_known") is not None else 0.0
        pc_v = float(lt["p_consistent"]) if lt.get("p_consistent") is not None else 0.0
        der = float(lt["surprise_delta"]) if lt.get("surprise_delta") is not None else 0.0
    lang = detect_lang_text(fix_t, default=Lang.EN)
    session.tick += 1
    with torch.no_grad():
        cid, rec = session.replay.record_correction(
            lang=lang.name, bad_text=bad_t, fixed_text=fix_t, payload=pl, session_id=session.session_id,
            episode_id=ep_id, tick=session.tick, p_known=pk, p_consistent=pc_v, delta_error_ratio=der,
            teacher_logits=t_logits,
            simpo_metadata={"algorithm": session.cfg.training.preference_algorithm, "beta": float(session.cfg.training.simpo_beta), "margin": float(session.cfg.training.simpo_margin)},
        )
        session.brain.feedback(Feedback(reward=float(session.cfg.rewards.wrong_or_contradiction), accepted=False, correct=False, correction_text=fix_t, tick=session.tick))
    session.console.print(Text(f"Recorded correction #{cid} (replay #{rec.row_id}, lang={lang.name}, surprise={rec.surprise_score:.3f}, priority={rec.priority:.3f} [x{float(session.cfg.memory.correction_priority_boost):.1f}], 0 backward).", style="green"))


# -- /world (seeded MiniWorld sandbox) --------------------------------------


def _resolve_world_ent(world: MiniWorld, raw: str) -> str:
    tok = normalize_nfc(raw).strip()
    if world.get_entity(tok) is not None:
        return tok
    ents: Mapping[str, Any] = world.snapshot().get("entities", {})
    low = tok.lower()
    for eid in sorted(ents):
        if eid.lower() in (low, f"entity:{low}"):
            return eid
    return next((eid for eid in sorted(ents) if low in eid.lower()), tok)


def _render_world(console: Console, world: MiniWorld) -> None:
    snap = world.snapshot()
    ents: Mapping[str, Any] = snap.get("entities", {})
    tbl = Table(title=f"MiniWorld Sandbox (seed={escape(str(snap['seed']))}, tick={escape(str(snap['tick']))}, active={escape(str(snap['active_agent_id']))})")
    for c, st in (("Entity ID", "bold cyan"), ("Kind", ""), ("Concept", ""), ("Location", ""), ("Props", "")):
        tbl.add_column(c, style=st)
    for eid in sorted(ents)[:24]:
        info = ents[eid]
        loc = f"held:{info['held_by']}" if info.get("held_by") else (info.get("location_id") or "-")
        props = list(dict.fromkeys([*(info.get("properties") or ()), *(str(info[f]) for f in ("color", "size") if info.get(f))]))
        tbl.add_row(Text(str(eid)), Text(str(info.get("kind", ""))), Text(str(info.get("concept_id", ""))), Text(str(loc)), Text(", ".join(str(p).removeprefix("CONCEPT:") for p in props[:4]) or "-"))
    console.print(tbl)
    console.print(f"[dim]Active world facts: {len(snap.get('facts', ()))}{f' (showing 24/{len(ents)})' if len(ents) > 24 else ''}.[/dim]")


def _parse_world_args(world: MiniWorld, cmd: str, raw_args: list[str]) -> dict[str, Any]:
    kv, pos = {}, []
    for tok in raw_args:
        if "=" in tok and not tok.startswith(("ENTITY:", "CONCEPT:")):
            k, v = tok.split("=", 1)
            key, iv = k.strip().lower(), _parse_int(v)
            kv[key] = iv if (iv is not None and key == "quantity") else (v.strip().upper() if key == "rel" else _resolve_world_ent(world, v))
        else:
            pos.append(tok)
    schema = {"move": ("destination",), "open": ("container_id",), "close": ("container_id",), "lock": ("container_id", "key_id"), "unlock": ("container_id", "key_id"), "take": ("item_id", "quantity"), "eat": ("item_id", "quantity"), "put": ("item_id", "destination", "rel"), "give": ("item_id", "recipient_id", "quantity"), "count": ("location_id",)}
    for key, val in zip(schema.get(cmd, ()), pos, strict=False):
        if key == "quantity":
            if (q := _parse_int(val)) is not None:
                kv.setdefault(key, q)
        elif key == "rel":
            kv.setdefault(key, val.upper())
        else:
            kv.setdefault(key, _resolve_world_ent(world, val))
    return kv


def handle_world(session: ChatSession, arg: str) -> None:
    """Inspect or interact with the seeded ``MiniWorld`` sandbox."""
    world, toks = session.ensure_world(), _split_shell(arg)
    sub = toks[0].lower() if toks else "status"
    if sub == "status":
        _render_world(session.console, world)
    elif sub == "reset":
        ns = session.seed if len(toks) < 2 else _parse_int(toks[1])
        if ns is None:
            session.console.print("[yellow]Usage: /world reset [integer_seed][/yellow]")
            return
        world.reset(seed=ns)
        session.console.print(f"[green]MiniWorld reset with seed={ns}.[/green]")
        _render_world(session.console, world)
    elif sub == "sync":
        synced = world.sync_to_store(session.store, include_embeds=True, embed_dim=int(session.store.concept_vec_dim))
        session.console.print(Text(f"Synced {len(synced)} MiniWorld facts into MemoryStore (0 backward).", style="green"))
        session.console.print("[yellow]Warning: wrote ENTITY:* sandbox concepts/facts into base_knowledge.db (packaged by default in .binpkg exports).[/yellow]")
    elif sub == "step":
        if len(toks) < 2:
            session.console.print(Text(f"Usage: /world step <action> [args...]. Actions: {', '.join(AVAILABLE_ACTIONS)}", style="yellow"))
            return
        cmd = toks[1].lower()
        _, fb = world.step(Action(domain=Domain.NL, action_cmd=cmd, args=_parse_world_args(world, cmd, toks[2:])))
        if fb.accepted:
            session.console.print(Text(f"MiniWorld `{cmd}` accepted (tick={fb.tick}, reward={fb.reward:.2f}): {dict(fb.info)}", style="green"))
        else:
            session.console.print(Text(f"MiniWorld `{cmd}` rejected ({f'{fb.rejection.code.value}: {fb.rejection.message}' if fb.rejection else 'rejected'}).", style="yellow"))
    elif sub == "ask":
        if len(toks) < 2:
            session.console.print("[yellow]Usage: /world ask <entity_id> [rel_type=AT_IN] [target_entity][/yellow]")
            return
        eid = _resolve_world_ent(world, toks[1])
        rel, tgt = (toks[2].upper() if len(toks) >= 3 else "AT_IN"), (_resolve_world_ent(world, toks[3]) if len(toks) >= 4 else None)
        ch = world.query(eid, rel, target_entity=tgt)
        hops = " -> ".join(f"({h.src_id} -[{h.rel_type}]-> {h.dst_id})" for h in ch.hops) or "-"
        ans = ch.answer_value if ch.answer_value is not None else ch.answer_id
        session.console.print(Panel(Text(f"query: ({eid}, {rel}, target={tgt or '-'})\nknown: {ch.known} | answer: {ans} | depth: {ch.depth}\nhops: {hops}"), title="MiniWorld Ground-Truth Query", border_style="green" if ch.known else "yellow"))
    else:
        session.console.print("[yellow]Usage: /world [status | reset [seed] | step <action ...> | ask <entity> [rel] | sync][/yellow]")


# -- /import (.binpkg | .db | .json) ----------------------------------------


def _insert_json_table(store: MemoryStore, table: str, rows: Sequence[Mapping[str, Any]]) -> int:
    for it in rows:
        if not isinstance(it, Mapping):
            raise ValueError(f"Expected JSON object inside {table!r}, got {type(it).__name__}")
        if table == "concepts":
            cid, pid = str(it["concept_id"]), (str(it["parent_id"]) if it.get("parent_id") is not None else None)
            props = tuple(str(p) for p in (it.get("default_props") or ()))
            store.upsert_concept(cid, str(it.get("onto_type", "ENTITY")), parent_id=pid, gloss_en=str(it.get("gloss_en", "")), gloss_vi=str(it.get("gloss_vi", "")), vi_classifier=it.get("vi_classifier"), default_props=props, embed=it.get("embed"), status=str(it.get("status", "VERIFIED")), created_tick=int(it.get("created_tick", 0)))
            if pid is not None:
                store.add_concept_relation(cid, "IS_A", pid, status="VERIFIED")
            for p in props:
                store.add_concept_relation(cid, "HAS_PROP", p, status="VERIFIED")
        elif table in {"concept_relations", "relations"}:
            store.add_concept_relation(str(it["src_id"]), str(it["rel_type"]), str(it["dst_id"]), weight=float(it.get("weight", 1.0)), status=str(it.get("status", "VERIFIED")))
        elif table == "lexicon_en":
            sf = str(it["surface"])
            store.upsert_lexicon_en(sf, str(it.get("lemma", sf)), str(it.get("pos", "NOUN")), str(it["concept_id"]), sense_rank=int(it.get("sense_rank", 1)), prior_prob=float(it.get("prior_prob", 1.0)), morph_features=it.get("morph_features"), status=str(it.get("status", "VERIFIED")))
        elif table == "lexicon_vi":
            store.upsert_lexicon_vi(str(it["surface"]), str(it.get("pos", "NOUN")), str(it["concept_id"]), classifier=it.get("classifier"), sense_rank=int(it.get("sense_rank", 1)), prior_prob=float(it.get("prior_prob", 1.0)), features=it.get("features"), status=str(it.get("status", "VERIFIED")))
        elif table == "morphology_irregular":
            store.upsert_morphology_irregular(str(it["lemma"]), str(it["pos"]), str(it["form_tag"]), str(it["inflected"]), lang=str(it.get("lang", "EN")))
        elif table in {"semantic_facts", "facts"}:
            store.add_semantic_fact(str(it["src_id"]), str(it["rel_type"]), str(it["dst_id"]), fact_kind=str(it.get("fact_kind", "TRANSIENT")), polarity=int(it.get("polarity", 1)), confidence=float(it.get("confidence", 1.0)), valid_from_tick=int(it.get("valid_from_tick", 0)), source=str(it.get("source", "import_json")), status=str(it.get("status", "VERIFIED")), embed=it.get("embed"), metadata=it.get("metadata"))
        elif table == "constructions":
            store.upsert_construction(str(it["construction_id"]), str(it["lang"]), str(it["intent"]), str(it.get("name", it["construction_id"])), it["pattern"], it.get("frame_template", {}), priority=float(it.get("priority", 1.0)), status=str(it.get("status", "VERIFIED")), mdl_gain=float(it.get("mdl_gain", 0.0)), usage_count=int(it.get("usage_count", 0)))
        elif table == "pragmatic_wrappers":
            store.upsert_pragmatic_wrapper(str(it["wrapper_id"]), str(it["lang"]), str(it["position"]), str(it["nuance_tag"]), prefix_text=str(it.get("prefix_text", "")), suffix_text=str(it.get("suffix_text", "")), nuance_vec_ref=int(it.get("nuance_vec_ref", 0)), allowed_intents=tuple(it.get("allowed_intents") or ()), priority=float(it.get("priority", 1.0)), status=str(it.get("status", "VERIFIED")))
        elif table == "collocations":
            store.upsert_collocation(str(it["lang"]), str(it["head_id"]), str(it["dep_id"]), rel_type=str(it.get("rel_type", "COLLOC")), surface_hint=str(it.get("surface_hint", "")), score=float(it.get("score", 1.0)), status=str(it.get("status", "VERIFIED")))
        else:
            raise ValueError(f"Unsupported JSON import section: {table!r}")
    return len(rows)


def import_json_into_store(store: MemoryStore, path: pathlib.Path) -> dict[str, int]:
    """Import a seed/facts JSON file (top-level dict or array) inside one transaction."""
    data = json_loads(path.read_text(encoding="utf-8"))
    summary: dict[str, int] = {}
    with store.transaction():
        if isinstance(data, Mapping):
            for sec, rows in data.items():
                if not isinstance(rows, Sequence) or isinstance(rows, (str, bytes)):
                    raise ValueError(f"Section {sec!r} must be a JSON array")
                summary[str(sec)] = _insert_json_table(store, str(sec), rows)
        elif isinstance(data, list) and data:
            if not isinstance(data[0], Mapping):
                raise ValueError("Top-level JSON array entries must be objects")
            ks = set(data[0].keys())
            tbl = next((t for req, t in _JSON_ARRAY_SIGNATURES if req <= ks), None)
            if tbl is None and {"src_id", "rel_type", "dst_id"} <= ks:
                tbl = "concept_relations" if ("weight" in ks and "fact_kind" not in ks and "polarity" not in ks) else "semantic_facts"
            if tbl is None:
                raise ValueError(f"Cannot infer seed/fact table from JSON keys: {sorted(ks)}")
            summary[tbl] = _insert_json_table(store, tbl, data)
        elif not isinstance(data, list):
            raise ValueError(f"Expected JSON object or array, got {type(data).__name__}")
    clear_store_cache(store)
    return summary


def handle_import(session: ChatSession, arg: str) -> None:
    """Import ``.binpkg`` bundle, attach read-only ``.db`` pack, or load ``.json`` seeds/facts."""
    raw = arg.strip()
    if not raw:
        session.console.print("[yellow]Usage / Cách dùng: /import <path.(binpkg|db|json)>[/yellow]")
        return
    if len(raw) >= 2 and raw[0] == raw[-1] and raw[0] in {"'", '"'}:
        raw = raw[1:-1].strip()
    path = pathlib.Path(raw).expanduser()
    if not path.is_file():
        session.console.print(Text(f"File not found / Không tìm thấy tệp: {path}", style="red"))
        return
    ext = path.suffix.lower()
    if ext == ".db":
        try:
            alias = session.store.attach_pack(path)
            clear_store_cache(session.store)
            session.console.print(Text(f"Attached read-only Knowledge Pack `{alias}` from {path.name}.", style="green"))
        except (ValueError, FileNotFoundError, sqlite3.Error, OSError) as exc:
            session.console.print(Text(f"Failed to attach .db pack: {exc}", style="red"))
    elif ext == ".json":
        try:
            cnt = import_json_into_store(session.store, path)
            session.console.print(Text(f"Imported JSON `{path.name}` ({', '.join(f'{k}={v}' for k, v in cnt.items()) or '0 rows'}).", style="green"))
        except (ValueError, KeyError, TypeError, sqlite3.Error, OSError) as exc:
            session.console.print(Text(f"Failed to import JSON `{path.name}`: {exc}", style="red"))
    elif ext == ".binpkg":
        session.import_binpkg(path)
    else:
        session.console.print(Text(f"Unsupported extension {ext!r}. Expected .binpkg, .db, or .json.", style="red"))


# -- /sleep [quick|standard|deep] [steps_override] --------------------------


def _pad_texts(collator: SurfaceBatchCollator, texts: Sequence[str], device: torch.device) -> dict[str, torch.Tensor]:
    with scoped_store_cache(collator.store), torch.no_grad():
        ans = [collator.analyze_text(t, detect_lang_text(t)) for t in texts]
        surf = collator._pad_surfaces(ans, {})
    return move_batch_to_device(surf, device)


def _pad_texts_with_facts(collator: SurfaceBatchCollator, texts: Sequence[str], device: torch.device) -> dict[str, torch.Tensor]:
    pcache: dict[str, np.ndarray] = {}
    with scoped_store_cache(collator.store), torch.no_grad():
        ans = [collator.analyze_text(t, detect_lang_text(t)) for t in texts]
        surf = collator._pad_surfaces(ans, pcache)
        flists = [collator._retrieve_facts(an, pcache, min(collator.initial_topk, collator.max_facts_default), include_ontology=True) for an in ans]
        facts = collator.pack_facts(flists, pcache, max_facts=collator.max_facts_default)
    return move_batch_to_device({**surf, **facts}, device)


def _row_text_overlap(row: Mapping[str, Any], text: str) -> float:
    toks = set(normalize_nfc(text).lower().split())
    if not toks:
        return 0.0
    pat = row.get("pattern") or ()
    lits = {str(s.get("text", "")).strip().lower() for s in pat if isinstance(s, Mapping) and str(s.get("kind", "")).lower() == "literal" and str(s.get("text", "")).strip()}
    if not lits:
        return 0.0
    return float(len(toks & lits)) / float(len(lits))


def _sleep_correction_simpo(
    model: Any,
    prefs: Sequence[ReplayRecord],
    collator: SurfaceBatchCollator,
    device: torch.device,
    eff: Any,
    fwd_kw: Mapping[str, Any],
) -> tuple[torch.Tensor | None, list[int]]:
    """Rank chosen vs hard-negative candidate construction via ``ConstructionScorer`` + ``simpo_loss``."""
    scorer = getattr(model, "construction_scorer", None)
    if scorer is None or not prefs:
        return None, []
    ms, md = int(eff.structure.max_entity_slots), int(eff.structure.max_frame_depth)
    chosen_lps: list[torch.Tensor] = []
    rej_lps: list[torch.Tensor] = []
    used_cids: list[int] = []
    for rec in prefs:
        y_w, y_l = str(rec.payload["y_w"]).strip(), str(rec.payload["y_l"]).strip()
        if not (y_w and y_l):
            continue
        prompt = str(rec.payload.get("input_text") or y_w)
        lg = detect_lang_text(y_w, default=Lang.EN)
        rows = list(collator.store.get_constructions(lang=lg.name, status=("SEED", "VERIFIED")))
        if len(rows) < 2:
            continue
        pb = _pad_texts_with_facts(collator, [prompt], device)
        me, em = encode_batch_facts(model, pb, device=device) if "fact_src_vecs" in pb else (None, None)
        po = model(
            pb["surf_bytes"], pb["surf_mask"], pb["cand_closed_ids"], pb["cand_concept_vecs"],
            cand_mask=pb["cand_mask"], m_ext=me, ext_mask=em, **dict(fwd_kw),
        )
        turn_vec = masked_mean_pool(po.y_final, po.node_mask)
        intent_obj: Intent | None = None
        f_roles: set[str] | None = None
        f_pred: str | None = None
        f_neg = False
        chosen_idx: int | None = None
        if isinstance((pg_raw := rec.payload.get("pred_graph")), Mapping):
            try:
                bg = BinGraph.from_dict(pg_raw)
                intent_obj = bg.intent
                fr = SemanticFrame.from_bin_graph(bg, max_frame_depth=md, max_entity_slots=ms)
                f_roles = {a.role.name for a in fr.arguments}
                f_pred = fr.predicate
                f_neg = bool(int(fr.predicate_modifiers) & int(ModifierFlag.NEG))
                pcx = select_construction_parsed(collator.store, fr, lg)
                chosen_idx = next((idx for idx, r in enumerate(rows) if str(r.get("construction_id")) == pcx.construction_id), None)
            except (ValueError, KeyError, TypeError, LookupError):
                pass
        if chosen_idx is None:
            chosen_idx = max(range(len(rows)), key=lambda idx: _row_text_overlap(rows[idx], y_w))
        scores, _ = scorer.score_rows(
            turn_vec, rows, intent_id=intent_obj, target_lang=lg, target_intent=intent_obj,
            frame_roles=f_roles, frame_predicate=f_pred, frame_has_neg=f_neg,
        )
        sf = scores.float().reshape(-1)
        fin = torch.isfinite(sf)
        if not bool(fin[chosen_idx].item()):
            continue
        masked = torch.where(fin, sf, torch.full_like(sf, float("-inf")))
        neg = masked.detach().clone()
        neg[chosen_idx] = float("-inf")
        if not bool(torch.isfinite(neg).any().item()):
            continue
        yl_scores = [(_row_text_overlap(rows[idx], y_l), float(neg[idx].item()), idx) for idx in range(len(rows)) if idx != chosen_idx and math.isfinite(float(neg[idx].item()))]
        best_yl = max(yl_scores, key=lambda t: (t[0], t[1]))
        rej_idx = best_yl[2] if best_yl[0] > 0.0 else int(neg.argmax().item())
        lp = F.log_softmax(masked, dim=-1)
        chosen_lps.append(lp[chosen_idx])
        rej_lps.append(lp[rej_idx])
        if isinstance((cid := rec.payload.get("correction_id")), int) and not isinstance(cid, bool):
            used_cids.append(cid)
    if not chosen_lps:
        return None, []
    loss_t = simpo_loss(torch.stack(chosen_lps), torch.stack(rej_lps), cfg=eff).loss
    return loss_t, used_cids


def _resolve_der_targets(items: Sequence[ReplayRecord], teacher_logits: torch.Tensor) -> torch.Tensor:
    num_cls = int(teacher_logits.shape[-1])
    fallback = teacher_logits.detach().argmax(dim=-1).tolist()
    tgts: list[int] = []
    for i, rec in enumerate(items):
        tid = int(fallback[i])
        pg = rec.payload.get("pred_graph") if isinstance(rec.payload, Mapping) else None
        raw_it = pg.get("intent") if isinstance(pg, Mapping) else None
        if isinstance(raw_it, int) and not isinstance(raw_it, bool) and 0 <= raw_it < num_cls:
            tid = int(raw_it)
        elif isinstance(raw_it, str) and raw_it.upper() in Intent.__members__:
            cand = int(Intent[raw_it.upper()])
            if 0 <= cand < num_cls:
                tid = cand
        tgts.append(tid)
    return torch.tensor(tgts, device=teacher_logits.device, dtype=torch.long)


def _collect_induction_utts(session: ChatSession, pool: Sequence[CurriculumExample]) -> list[ObservedUtterance]:
    out: list[ObservedUtterance] = []
    ms, md = int(session.cfg.structure.max_entity_slots), int(session.cfg.structure.max_frame_depth)
    for rec in session.store.get_replay_items(include_archived=False, limit=64):
        pl = rec.get("payload")
        if not isinstance(pl, Mapping):
            continue
        txt, gr = pl.get("fixed_text") or pl.get("input_text"), pl.get("pred_graph")
        if isinstance(txt, str) and txt.strip() and isinstance(gr, Mapping):
            try:
                fr = SemanticFrame.from_bin_graph(BinGraph.from_dict(gr), max_frame_depth=md, max_entity_slots=ms)
                validate_frame(fr, max_entity_slots=ms, max_frame_depth=md)
                out.append(ObservedUtterance(txt, detect_lang_text(txt, default=Lang[str(pl.get("lang", "EN")).upper()]), fr))
            except (ValueError, KeyError, TypeError):
                continue
    out.extend(ObservedUtterance(e.input_text, e.input_lang, e.input_frame) for e in pool[:12] if e.input_lang in (Lang.EN, Lang.VI) and e.input_text.strip())
    return out


def handle_sleep(session: ChatSession, arg: str) -> SleepCycleResult | None:
    """Run Wake-Sleep consolidation via ``SleepTrainer`` (DER++, SimPO, CBP, EMA, gate)."""
    toks, schedules = _split_shell(arg), session.model_config.sleep_schedules
    sched_name, steps_ov, i = session.cfg.sleep_schedule_name, None, 0
    while i < len(toks):
        low = toks[i].lower()
        if low in schedules:
            sched_name = low
        elif low == "--steps" and i + 1 < len(toks):
            if (v := _parse_int(toks[i + 1])) is None or v < 1:
                session.console.print("[red]steps_override must be a positive integer.[/red]")
                return None
            steps_ov, i = v, i + 1
        else:
            if (v := _parse_int(toks[i])) is None or v < 1:
                session.console.print(Text(f"Usage: /sleep [{'|'.join(schedules)}] [steps_override]", style="yellow"))
                return None
            steps_ov = v
        i += 1

    gen = make_curriculum_generator(session.store, session.cfg, model_config=session.model_config, seed=session.seed + session.sleep_cycles_run)
    n_pairs = max(2, min(6, int(session.cfg.hardware.batch_size) // 2))
    eval_pairs = max(2, min(4, n_pairs))
    train_pool: list[CurriculumExample] = []
    eval_pool: list[CurriculumExample] = []
    try:
        reserved: set[str] = set()
        l0_tr, reserved = gen.generate_level_0(n_pairs, split="train", reserved_signatures=reserved)
        l1_tr, reserved = gen.generate_level_1(n_pairs, split="train", reserved_signatures=reserved)
        train_pool = [*l0_tr, *l1_tr]
        try:
            l0_ev, reserved = gen.generate_level_0(eval_pairs, split="eval_id", reserved_signatures=reserved)
            l1_ev, reserved = gen.generate_level_1(eval_pairs, split="eval_id", reserved_signatures=reserved)
            eval_pool = [*l0_ev, *l1_ev]
        except Exception:
            eval_pool = []
    except Exception:
        train_pool = []
        eval_pool = []
    if train_pool and not eval_pool and len(train_pool) >= 2:
        cut = max(1, len(train_pool) - max(1, len(train_pool) // 3))
        train_pool, eval_pool = train_pool[:cut], train_pool[cut:]
    tr_sigs = {e.signature for e in train_pool}
    eval_pool = [e for e in eval_pool if e.signature not in tr_sigs]

    collator = SurfaceBatchCollator(session.store, session.cfg, model=session.brain.model)
    micro_bsz = min(4, len(train_pool)) if train_pool else 2
    fallback_texts = ("The cat is in the box.", "Con mèo ở trong hộp.")
    fallback_intent = torch.full((2,), int(Intent.ASSERT), device=session.device, dtype=torch.long)
    ind_utts = _collect_induction_utts(session, train_pool)
    step_used_cids: list[tuple[int, ...]] = []
    fwd_kw = {"fixed_steps": None, "tbptt_steps_override": int(session.cfg.reasoning.tbptt_steps), "enable_halting": False, "enable_delta_update": True}
    trainer_box: list[SleepTrainer | None] = [None]

    def _batch_fn(step_idx: int, recs: list[ReplayRecord] | None) -> dict[str, Any]:
        if train_pool:
            st_i = ((step_idx - 1) * micro_bsz) % len(train_pool)
            batch = collator.collate_curriculum([train_pool[(st_i + j) % len(train_pool)] for j in range(micro_bsz)], retrieve_facts=True, include_constructions=True, device=session.device)
        else:
            batch = {**_pad_texts_with_facts(collator, fallback_texts, session.device), "intent_targets": fallback_intent}
        batch["replay_records"] = list(recs or ())
        return batch

    def _loss_fn(model: torch.nn.Module, batch: Mapping[str, Any], weights: Any) -> tuple[torch.Tensor, dict[str, Any]]:
        if "dec_input_ids" in batch:
            active_tr = trainer_box[0]
            comp_map, info = compute_batch_loss(
                model, batch, weights, store=session.store, eff=session.cfg,  # type: ignore[arg-type]
                forward_kwargs=fwd_kw, ema=(active_tr.ema if active_tr is not None else None),
            )
            total, staged_m = compute_staged_loss(comp_map, weights)
            out = info["out"]
            comps: dict[str, Any] = {k: v for k, v in staged_m.items()}
        else:
            m_ext, ext_mask = encode_batch_facts(model, batch, device=session.device) if "fact_src_vecs" in batch else (None, None)
            out = model(batch["surf_bytes"], batch["surf_mask"], batch["cand_closed_ids"], batch["cand_concept_vecs"], cand_mask=batch["cand_mask"], m_ext=m_ext, ext_mask=ext_mask, **fwd_kw)
            pl = parse_loss(intent_logits=out.intent_logits, intent_targets=batch["intent_targets"], cfg=session.cfg)
            total, comps = pl.loss, {"parse": pl.loss.detach()}
        recs: Sequence[ReplayRecord] = batch.get("replay_records", ())
        if is_der_pp_enabled(session.cfg):
            der_items = [r for r in recs if r.teacher_logits_heads and "intent" in r.teacher_logits_heads][:2]
            if der_items:
                db = _pad_texts_with_facts(collator, [str(r.payload.get("input_text", "hi")) for r in der_items], session.device)
                d_me, d_em = encode_batch_facts(model, db, device=session.device) if "fact_src_vecs" in db else (None, None)
                do = model(db["surf_bytes"], db["surf_mask"], db["cand_closed_ids"], db["cand_concept_vecs"], cand_mask=db["cand_mask"], m_ext=d_me, ext_mask=d_em, **fwd_kw)
                tt = torch.stack([torch.as_tensor(r.teacher_logits_heads["intent"], dtype=torch.float32) for r in der_items], dim=0).to(session.device)  # type: ignore[index]
                if tt.shape == do.intent_logits.shape:
                    d_tgts = _resolve_der_targets(der_items, tt)
                    dl = der_pp_loss(do.intent_logits, tt, targets=d_tgts, cfg=session.cfg)
                    total, comps["der_pp"] = total + dl.loss, dl.loss.detach()
        step_cids: tuple[int, ...] = ()
        prefs = [r for r in recs if r.bucket == "correction" and isinstance(r.payload.get("y_w"), str) and isinstance(r.payload.get("y_l"), str)][:2]
        if prefs:
            sl_loss, used_cids = _sleep_correction_simpo(model, prefs, collator, session.device, session.cfg, fwd_kw)
            if sl_loss is not None:
                total, comps["simpo"] = total + 0.3 * sl_loss, sl_loss.detach()
                step_cids = tuple(used_cids)
        step_used_cids.append(step_cids)
        return total, {"out": out, "components": comps}

    reg_eval_fn = (
        (lambda m: eval_composite_metrics(m, collator, eval_pool, micro_bsz, session.device, strip_hops=True, compute_graph_iso=False, enable_delta_update=True)["composite"])  # type: ignore[arg-type]
        if eval_pool
        else None
    )

    model = session.brain.model
    live_backup = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    prev_raw, prev_ema, prev_wsrc = session.raw_model_state, session.ema_state_dict, session.weights_source
    prev_q, prev_iq, prev_vt, prev_stale = session.conformal_q_hat, getattr(session, "intent_q_hat", None), session.verifier_temperature, bool(getattr(session, "calibration_stale", False))
    cal_note = "uncalibrated"
    completed = False
    try:
        if prev_raw is not None:
            model.load_state_dict(prev_raw, strict=True)
        for p in model.parameters():
            p.requires_grad_(True)
        with SleepTrainer(model, cfg=session.cfg, model_config=session.model_config, device=session.device, total_steps=steps_ov or schedules[sched_name].steps, configure_runtime=False) as trainer:
            trainer_box[0] = trainer
            if trainer.ema is not None and prev_ema is not None:
                trainer.ema.load_state_dict(prev_ema)
            result = trainer.run_sleep_cycle(
                sched_name, batch_iter=_batch_fn, loss_fn=_loss_fn, replay_manager=session.replay,
                replay_batch_size=micro_bsz, replay_seed=session.seed + session.sleep_cycles_run,
                formula_inducer=session.inducer, induction_examples=ind_utts, induction_persist=True,
                regression_eval_fn=reg_eval_fn, loss_stage="stage_3_interactive",
                steps_override=steps_ov, save_checkpoints=False, log_metrics=False,
            )
            use_ema = bool(session.cfg.training.ema.eval_use_ema)
            if not result.rolled_back:
                session.raw_model_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                if trainer.ema is not None:
                    session.ema_state_dict = trainer.ema.clone_state(cpu=True)
                    if use_ema:
                        trainer.ema.copy_to(model)
                    session.weights_source = "ema" if use_ema else "model"
                else:
                    session.ema_state_dict, session.weights_source = None, "model"
                if result.end_global_step > result.start_global_step and step_used_cids and result.step_metrics:
                    committed_cids = sorted({
                        cid
                        for cids_t, sm in zip(step_used_cids, result.step_metrics, strict=False)
                        if not sm.skipped_non_finite
                        for cid in cids_t
                    })
                    if committed_cids:
                        session.replay.mark_corrections_applied(committed_cids, applied=True)
                if any(v is not None for v in (prev_q, prev_iq, prev_vt)):
                    session.conformal_q_hat = session.brain.conformal_q_hat = None
                    session.intent_q_hat = None
                    session.verifier_temperature = session.brain.verifier_temperature = None
                    session.calibration_stale = True
                    session.save_session_state()
                    cal_note = "cleared (stale after weight update; re-calibrate)"
                    session.console.print("[yellow]Warning: weights updated by /sleep; cleared stale calibration (conformal_q_hat, intent_q_hat, verifier_temperature). Re-calibrate before relying on Split Conformal thresholds.[/yellow]")
                ema_s = f"enabled (decay={trainer.ema.decay}, applied={use_ema})" if trainer.ema else "disabled"
            elif prev_ema is not None and trainer.ema is not None and use_ema:
                trainer.ema.load_state_dict(prev_ema)
                trainer.ema.copy_to(model)
                cal_note = "preserved (rolled back)" if any(v is not None for v in (prev_q, prev_iq, prev_vt)) else "uncalibrated"
                ema_s = f"enabled (decay={trainer.ema.decay}, rolled back — restored prior EMA)"
            else:
                model.load_state_dict(live_backup, strict=True)
                model.to(session.device)
                cal_note = "preserved (rolled back)" if any(v is not None for v in (prev_q, prev_iq, prev_vt)) else "uncalibrated"
                ema_s = f"enabled (decay={trainer.ema.decay}, rolled back)" if trainer.ema else "disabled"
            completed = True
    except BaseException:
        with torch.no_grad():
            model.load_state_dict(live_backup, strict=True)
            model.to(session.device)
        session.raw_model_state, session.ema_state_dict, session.weights_source = prev_raw, prev_ema, prev_wsrc
        session.conformal_q_hat = session.brain.conformal_q_hat = prev_q
        session.intent_q_hat = prev_iq
        session.verifier_temperature = session.brain.verifier_temperature = prev_vt
        session.calibration_stale = prev_stale
        raise
    finally:
        trainer_box[0] = None
        model.eval()
        if completed:
            session.sleep_cycles_run += 1

    ind, gate = result.induction_result, result.regression_gate
    gate_s = f"skipped ({escape(str(gate.reason))})" if not gate.ran else (f"[red]ROLLED BACK[/red] ({gate.baseline_score:.4f} -> {gate.post_score:.4f}, drop={gate.drop:.4f} > {gate.max_allowed_drop:.4f})" if gate.rolled_back else f"[green]PASSED[/green] ({gate.baseline_score:.4f} -> {gate.post_score:.4f}, drop={gate.drop:.4f} <= {gate.max_allowed_drop:.4f})")
    tbl = Table(title=f"Sleep Consolidation Complete (`{escape(str(result.schedule_name))}`)")
    tbl.add_column("Field", style="bold cyan")
    tbl.add_column("Value")
    tbl.add_row("Steps", Text(f"{result.steps_completed} / {result.steps_requested} (lr_scale={result.lr_scale}, {result.lr_schedule})"))
    tbl.add_row("Mean / Final Loss", f"{result.mean_loss:.4f} / {result.final_loss:.4f}")
    tbl.add_row("EMA Status", Text(ema_s))
    tbl.add_row("Calibration", Text(cal_note))
    tbl.add_row("Plasticity", f"shrink_perturb={result.shrink_perturb_applied} | cbp_replaced={result.total_cbp_replaced}")
    tbl.add_row("Replay Batches", str(result.replay_batches_sampled))
    tbl.add_row("Induced Candidates", f"admitted={len(getattr(ind, 'admitted', ())) if ind else 0}, rejected={len(getattr(ind, 'rejected', ())) if ind else 0}")
    tbl.add_row("Regression Gate", Text.from_markup(gate_s))
    session.console.print(tbl)
    return result
