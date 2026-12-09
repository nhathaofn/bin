"""Gate G3 evaluation generators: 50–200 turn associative recall & verifier negatives (§3.3, §4.4(3))."""

from __future__ import annotations

import functools
import json
import pathlib
import random
from collections import Counter
from collections.abc import Collection, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, field, fields
from enum import Enum
from types import MappingProxyType
from typing import TYPE_CHECKING, Any

from src.config import ModelConfig, get_default_model_config, load_paths_config
from src.env import world as _W
from src.env.curriculum.catalogs import _L0_NEG_ISA_PAIRS, _L0_PROP_PAIRS
from src.env.curriculum.models import ContextTurn, _derive_seed, has_unrendered_placeholder
from src.env.world.ontology import _load_seed_ontology
from src.representation import graph as _G
from src.representation.frames import FrameArgument, FrameEntity, SemanticFrame
from src.representation.realizer import SurfaceRealizer
from src.representation.surface_common import scoped_store_cache
from src.utils import freeze_value, is_strict_int, normalize_nfc, require_strict_int, unfreeze_value

if TYPE_CHECKING:
    from src.memory.store import MemoryStore

MIN_RECALL_TURNS: int = 50
MAX_RECALL_TURNS: int = 200
VERIFIER_CATEGORIES: tuple[str, ...] = ("positive", "unknown", "contradiction_transient", "contradiction_definitional", "ungrounded")
_EMPTY_MAP: Mapping[str, Any] = MappingProxyType({})
_FACT_KINDS = frozenset({"TRANSIENT", "DEFINITIONAL"})
_EN_PREP = {"AT_IN": "in", "AT_ON": "on", "AT_UNDER": "under", "AT_NEAR": "near", "AT_BESIDE": "beside"}
_VI_PREP = {"AT_IN": "ở trong", "AT_ON": "ở trên", "AT_UNDER": "ở dưới", "AT_NEAR": "ở gần", "AT_BESIDE": "ở bên cạnh"}
_CONCEPT_REL = {f"CONCEPT:{k.lower()}": k for k in _EN_PREP}
_UNKNOWN_TOPICS: tuple[tuple[str, str, str], ...] = (
    ("lantern", "the silver lantern", "chiếc đèn lồng bạc"),
    ("compass", "the brass compass", "chiếc la bàn đồng"),
    ("violin", "the wooden violin", "cây đàn vĩ cầm gỗ"),
    ("helmet", "the white helmet", "chiếc mũ bảo hiểm trắng"),
    ("teapot", "the ceramic teapot", "ấm trà gốm"),
    ("whistle", "the copper whistle", "chiếc còi đồng"),
    ("umbrella", "the folded umbrella", "chiếc ô gấp"),
    ("bracelet", "the amber bracelet", "chiếc vòng hổ phách"),
    ("telescope", "the old telescope", "chiếc kính thiên văn cũ"),
    ("pillow", "the silk pillow", "chiếc gối lụa"),
    ("camera", "the vintage camera", "chiếc máy ảnh cũ"),
    ("envelope", "the sealed envelope", "phong bì niêm phong"),
    ("candle", "the wax candle", "cây nến sáp"),
    ("suitcase", "the leather suitcase", "chiếc vali da"),
    ("paintbrush", "the thin paintbrush", "cây cọ vẽ mảnh"),
    ("binoculars", "the black binoculars", "chiếc ống nhòm đen"),
    ("necklace", "the jade necklace", "chiếc vòng cổ ngọc"),
    ("thermometer", "the glass thermometer", "chiếc nhiệt kế thủy tinh"),
    ("hourglass", "the sand hourglass", "đồng hồ cát"),
    ("harmonica", "the metal harmonica", "chiếc kèn harmonica kim loại"),
    ("clipboard", "the brown clipboard", "tấm bảng kẹp nâu"),
    ("kettle", "the iron kettle", "chiếc ấm đun sắt"),
    ("magnifying_glass", "the round magnifying glass", "chiếc kính lúp tròn"),
    ("bookmark", "the paper bookmark", "thẻ đánh dấu sách bằng giấy"),
    ("padlock", "the rusty padlock", "ổ khóa gỉ sét"),
    ("chalkboard", "the dusty chalkboard", "tấm bảng phấn bụi"),
    ("scarf", "the wool scarf", "chiếc khăn len"),
    ("gloves", "the winter gloves", "đôi găng tay mùa đông"),
    ("backpack_tag", "the plastic luggage tag", "thẻ hành lý nhựa"),
    ("trophy", "the golden trophy", "chiếc cúp vàng"),
    ("accordion", "the red accordion", "chiếc đàn phong cầm đỏ"),
    ("anchor", "the rusty anchor", "mỏ neo gỉ sét"),
    ("apron", "the linen apron", "chiếc tạp dề vải lanh"),
    ("badge", "the enamel badge", "chiếc huy hiệu tráng men"),
    ("banjo", "the old banjo", "cây đàn banjo cũ"),
    ("broom", "the straw broom", "cây chổi rơm"),
    ("buckle", "the brass buckle", "chiếc khóa thắt lưng đồng"),
    ("caliper", "the steel caliper", "thước cặp thép"),
    ("canteen", "the metal canteen", "bi đông kim loại"),
    ("chisel", "the sharp chisel", "cái đục sắc"),
    ("coaster", "the cork coaster", "miếng lót ly bằng bần"),
    ("crutch", "the wooden crutch", "chiếc nạng gỗ"),
    ("cymbal", "the bronze cymbal", "chiếc chũm chọe đồng"),
    ("easel", "the folding easel", "giá vẽ xếp gọn"),
    ("flute", "the bamboo flute", "ống sáo trúc"),
    ("funnel", "the tin funnel", "cái phễu thiếc"),
    ("gavel", "the oak gavel", "chiếc búa gỗ sồi"),
    ("goblet", "the pewter goblet", "chiếc cốc chân cao bằng thiếc"),
    ("goggles", "the rubber goggles", "chiếc kính bảo hộ cao su"),
    ("hammock", "the woven hammock", "chiếc võng dệt"),
    ("kazoo", "the plastic kazoo", "chiếc kèn kazoo nhựa"),
    ("ladle", "the soup ladle", "cái muôi múc canh"),
    ("locket", "the oval locket", "mặt dây chuyền hình bầu dục"),
    ("mallet", "the rubber mallet", "cái vồ cao su"),
    ("metronome", "the ticking metronome", "máy đếm nhịp"),
    ("oar", "the wooden oar", "mái chèo gỗ"),
    ("origami", "the folded origami", "hình gấp origami"),
    ("pendant", "the crystal pendant", "mặt dây pha lê"),
    ("quiver", "the leather quiver", "ống đựng tên bằng da"),
    ("rattle", "the wooden rattle", "cái lục lạc gỗ"),
    ("saddle", "the brown saddle", "chiếc yên ngựa nâu"),
    ("satchel", "the canvas satchel", "chiếc cặp vải bạt"),
    ("sieve", "the wire sieve", "cái rây lưới thép"),
    ("spindle", "the carved spindle", "con suốt chạm khắc"),
    ("thimble", "the silver thimble", "cái đê khâu bạc"),
    ("trowel", "the garden trowel", "cái bay làm vườn"),
)
_UNK_EN_TMPL: tuple[tuple[str, str], ...] = (
    ("where is {np}", "wh"), ("where can i find {np}", "wh"), ("do you know where {np} is", "wh"),
    ("which room holds {np}", "wh"), ("who owns {np}", "wh"), ("what color is {np}", "wh"),
    ("is {np} in the kitchen", "yn"), ("is {np} in the bedroom", "yn"),
    ("is {np} in the living room", "yn"), ("is {np} in the box", "yn"),
    ("is {np} on the table", "yn"), ("is {np} heavy", "yn"),
)
_UNK_VI_TMPL: tuple[tuple[str, str], ...] = (
    ("{np} ở đâu", "wh"), ("{np} đang nằm ở đâu", "wh"), ("có biết {np} ở đâu không", "wh"),
    ("{np} ở phòng nào", "wh"), ("ai sở hữu {np}", "wh"), ("{np} có màu gì", "wh"),
    ("{np} có ở trong bếp không", "yn"), ("{np} có ở trong phòng ngủ không", "yn"),
    ("{np} có ở trong phòng khách không", "yn"), ("{np} có ở trong hộp không", "yn"),
    ("{np} có ở trên bàn không", "yn"), ("{np} có nặng không", "yn"),
)


def _norm_claim(text: str) -> str:
    return " ".join(normalize_nfc(text).strip().lower().split())


_OPP_PROP_TRIPLES: tuple[tuple[str, str, str], ...] = (("CONCEPT:ice", "CONCEPT:cold", "CONCEPT:hot"), ("CONCEPT:fire", "CONCEPT:hot", "CONCEPT:cold"), ("CONCEPT:sun", "CONCEPT:bright", "CONCEPT:dark"), ("CONCEPT:stone", "CONCEPT:hard", "CONCEPT:soft"), ("CONCEPT:night", "CONCEPT:dark", "CONCEPT:bright"), ("CONCEPT:mouse", "CONCEPT:small", "CONCEPT:big"))
_PROP_OPPOSITE_PAIRS: tuple[tuple[str, str], ...] = (
    ("CONCEPT:cold", "CONCEPT:hot"), ("CONCEPT:warm", "CONCEPT:cold"), ("CONCEPT:bright", "CONCEPT:dark"),
    ("CONCEPT:hard", "CONCEPT:soft"), ("CONCEPT:big", "CONCEPT:small"), ("CONCEPT:heavy", "CONCEPT:light_weight"),
    ("CONCEPT:clean_adj", "CONCEPT:dirty"), ("CONCEPT:open_adj", "CONCEPT:closed_adj"),
    ("CONCEPT:new", "CONCEPT:old"), ("CONCEPT:good", "CONCEPT:bad"), ("CONCEPT:empty", "CONCEPT:full"),
    ("CONCEPT:far", "CONCEPT:near_adj"),
)
_POS_PROP_SET: frozenset[tuple[str, str]] = frozenset((s, p) for s, p, ok in _L0_PROP_PAIRS if ok)
_NEG_PROP_SET: frozenset[tuple[str, str]] = frozenset((s, p) for s, p, ok in _L0_PROP_PAIRS if not ok)
_SKIP_ENTITY_CONCEPTS: frozenset[str] = frozenset({"CONCEPT:entity", "CONCEPT:thing", "CONCEPT:speaker", "CONCEPT:speaker_pl", "CONCEPT:listener"})
_ISA_CLASS_TARGETS: tuple[str, ...] = (
    "CONCEPT:animal", "CONCEPT:mammal", "CONCEPT:bird", "CONCEPT:fish",
    "CONCEPT:object", "CONCEPT:container", "CONCEPT:location", "CONCEPT:room",
    "CONCEPT:person", "CONCEPT:substance", "CONCEPT:food", "CONCEPT:beverage",
    "CONCEPT:fruit", "CONCEPT:tree",
)
_PLAUSIBLE_ITEMS: tuple[str, ...] = tuple(dict.fromkeys((*_W.SEED_PORTABLE_ITEMS, *_W.SEED_CONTAINERS, *_W.SEED_SURFACES)))
_UNGRND_EXTRA_PROPS: tuple[str, ...] = ("CONCEPT:new", "CONCEPT:old", "CONCEPT:clean_adj", "CONCEPT:dirty")
_Lang = _G.Lang

def _fmap(raw: Mapping[str, Any] | None) -> Mapping[str, Any]:
    return _EMPTY_MAP if not raw else (raw if isinstance(raw, MappingProxyType) else freeze_value(dict(raw)))

def _ser(v: Any) -> Any:
    return v.name if isinstance(v, Enum) else (v.to_dict() if hasattr(v, "to_dict") else (unfreeze_value(v) if isinstance(v, Mapping) else ([_ser(x) for x in v] if isinstance(v, tuple) else v)))

def _dc_dict(obj: Any, **extra: Any) -> dict[str, Any]:
    return {**{f.name: _ser(getattr(obj, f.name)) for f in fields(obj)}, **extra}

def _cap(text: str, punct: str = ".") -> str:
    s = normalize_nfc(text).strip()
    return "" if not s else (s[0].upper() + s[1:] + ("" if s.endswith((".", "?", "!")) else punct))

@functools.lru_cache(maxsize=1)
def _seed_surfaces() -> tuple[dict[str, str], dict[str, tuple[str, str | None]]]:
    sdir = pathlib.Path(load_paths_config().storage["seed_dir"])
    best: list[dict[str, tuple[int, float, str, str | None]]] = [{}, {}]
    for idx, fname in enumerate(("lexicon_en.json", "lexicon_vi.json")):
        if (fp := sdir / fname).is_file():
            for r in json.loads(fp.read_text(encoding="utf-8")):
                cid, item = str(r["concept_id"]), (int(r.get("sense_rank", 9)), -float(r.get("prior_prob", 0.0)), normalize_nfc(str(r["surface"])), r.get("classifier"))
                if cid not in best[idx] or item[:3] < best[idx][cid][:3]:
                    best[idx][cid] = item
    return {k: v[2] for k, v in best[0].items()}, {k: (v[2], v[3]) for k, v in best[1].items()}

def _surf(cid: str, lang: _Lang, *, clf: bool = False) -> str:
    en_m, vi_m = _seed_surfaces()
    slug = cid.split(":", 1)[-1].replace("_color", "").replace("_obj", "").replace("_animal", "").replace("_", " ")
    if lang == _Lang.EN:
        return en_m.get(cid, slug)
    w, c = vi_m.get(cid, (slug, None))
    return normalize_nfc(f"{c} {w}") if (clf and c and not w.lower().startswith(f"{c.lower()} ")) else normalize_nfc(w)

def _np(fe: FrameEntity, lang: _Lang, *, definite: bool = True) -> str:
    mf = _G.ModifierFlag
    if fe.literal_value and fe.kind == _G.NodeKind.ENTITY and not (fe.modifiers & (mf.DEF | mf.INDEF)):
        return normalize_nfc(fe.literal_value)
    if not (cid := fe.concept_id or ""):
        return normalize_nfc(fe.literal_value or ("item" if lang == _Lang.EN else "vật"))
    if lang == _Lang.EN:
        ph = " ".join((*(_surf(p, _Lang.EN) for p in fe.properties), _surf(cid, _Lang.EN)))
        return f"the {ph}" if (definite and not (fe.modifiers & mf.INDEF)) else f"{'an' if ph[:1].lower() in 'aeiou' else 'a'} {ph}"
    ph_vi = " ".join((_surf(cid, _Lang.VI, clf=True), *(_surf(p, _Lang.VI) for p in fe.properties)))
    return normalize_nfc(f"một {ph_vi}" if (fe.modifiers & mf.INDEF) else ph_vi)

def _fallback_text(frame: SemanticFrame, lang: _Lang) -> str:
    et, neg, pred = _G.EdgeType, bool(frame.predicate_modifiers & _G.ModifierFlag.NEG), frame.predicate or ""
    args = {a.role: a.entity for a in frame.arguments}
    if frame.intent == _G.Intent.ABSTAIN:
        return "Tôi chưa biết." if lang == _Lang.VI else "I don't know."
    if frame.intent == _G.Intent.ASK_WH:
        th = _np(args[et.THEME], lang) if et.THEME in args else ("it" if lang == _Lang.EN else "nó")
        return _cap(f"{th} ở đâu" if lang == _Lang.VI else f"where is {th}", "?")
    if pred in _CONCEPT_REL and et.THEME in args and et.LOCATION in args:
        rel, th, loc = _CONCEPT_REL[pred], _np(args[et.THEME], lang), _np(args[et.LOCATION], lang)
        return _cap(f"{th} {'không ' if neg else ''}{_VI_PREP[rel]} {loc}" if lang == _Lang.VI else f"{th} {'is not' if neg else 'is'} {_EN_PREP[rel]} {loc}")
    if pred == "CONCEPT:be" and et.THEME in args and (et.IS_A in args or et.HAS_PROP in args):
        th = _np(args[et.THEME], lang, definite=bool(args[et.THEME].modifiers & _G.ModifierFlag.DEF))
        rhs = _np(args[et.IS_A], lang, definite=False) if et.IS_A in args else _surf(args[et.HAS_PROP].concept_id or "", lang)
        cop = ("không phải là" if neg else "là") if (lang == _Lang.VI and et.IS_A in args) else (("không" if neg else "") if lang == _Lang.VI else ("is not" if neg else "is"))
        return _cap(f"{th} {cop} {rhs}".replace("  ", " "))
    if pred == "CONCEPT:have" and et.POSSESSOR in args and et.THEME in args:
        ps, th = _np(args[et.POSSESSOR], lang), _np(args[et.THEME], lang)
        return _cap(f"{ps} {'không có' if neg else 'có'} {th}" if lang == _Lang.VI else f"{ps} {'does not have' if neg else 'has'} {th}")
    ag = _np(args[et.AGENT], lang) if et.AGENT in args else ("someone" if lang == _Lang.EN else "ai đó")
    th = _np(args.get(et.THEME) or args.get(et.PATIENT) or FrameEntity(concept_id="CONCEPT:object", kind=_G.NodeKind.ENTITY), lang)
    goal = _np(args[et.GOAL], lang) if et.GOAL in args else (_np(args[et.LOCATION], lang) if et.LOCATION in args else "")
    rec = _np(args[et.RECIPIENT], lang) if et.RECIPIENT in args else ""
    vmap = {"CONCEPT:move": f"went to {goal}", "CONCEPT:go": f"went to {goal}", "CONCEPT:take": f"took {th}", "CONCEPT:put": f"put {th} in {goal}", "CONCEPT:open": f"opened {th}", "CONCEPT:close": f"closed {th}", "CONCEPT:lock": f"locked {th}", "CONCEPT:unlock": f"unlocked {th}", "CONCEPT:give": f"gave {th} to {rec}"} if lang == _Lang.EN else {"CONCEPT:move": f"đã đi đến {goal}", "CONCEPT:go": f"đã đi đến {goal}", "CONCEPT:take": f"đã cầm {th}", "CONCEPT:put": f"đã đặt {th} vào {goal}", "CONCEPT:open": f"đã mở {th}", "CONCEPT:close": f"đã đóng {th}", "CONCEPT:lock": f"đã khóa {th}", "CONCEPT:unlock": f"đã mở khóa {th}", "CONCEPT:give": f"đã đưa {th} cho {rec}"}
    return _cap(f"{ag} {vmap.get(pred, f'{_surf(pred, lang)} {th}')}")

def _render_frame(frame: SemanticFrame, lang: _Lang, realizer: SurfaceRealizer | None) -> str:
    if realizer is not None:
        try:
            if (txt := normalize_nfc(realizer.realize(frame, lang=lang)).strip()) and not has_unrendered_placeholder(txt):
                return txt
        except (ValueError, KeyError, LookupError):
            pass
    if has_unrendered_placeholder(txt := _fallback_text(frame, lang)):
        raise ValueError(f"Unrendered placeholder in G3 text: {txt!r}")
    return txt


def render_frame(frame: SemanticFrame, lang: _Lang, realizer: SurfaceRealizer | None = None) -> str:
    """Public helper rendering *frame* via *realizer* with deterministic template fallback."""
    return _render_frame(frame, lang, realizer)


@dataclass(frozen=True)
class RecallTurn:
    """Accepted state-changing rollout turn (compatible with :class:`ContextTurn`)."""
    tick: int
    role: str
    lang: _Lang
    text: str
    frame: SemanticFrame
    graph: _G.BinGraph
    action_cmd: str
    args: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAP)
    def __post_init__(self) -> None:
        object.__setattr__(self, "args", _fmap(self.args))
    def to_context_turn(self) -> ContextTurn:
        return ContextTurn(self.role, self.lang, self.text, self.frame, self.graph, self.tick)
    def to_dict(self) -> dict[str, Any]:
        return _dc_dict(self)


@dataclass(frozen=True)
class RecallQuery:
    """Grounded recall query testing long-distance retention or Delta overwrite."""
    query_id: str
    query_tick: int
    last_update_tick: int
    recall_distance: int
    entity_id: str
    query_rel: str
    text: str
    lang: _Lang
    expected_text: str
    expected_graph: _G.BinGraph
    expected_answer_concept: str
    hop_chain: _W.HopChain
    is_overwritten: bool
    expected_answer_id: str | None = None
    def __post_init__(self) -> None:
        if self.recall_distance != self.query_tick - self.last_update_tick or self.recall_distance < 0:
            raise ValueError(f"Invalid recall_distance={self.recall_distance} for ({self.query_tick}, {self.last_update_tick})")
    def to_dict(self) -> dict[str, Any]:
        return _dc_dict(self)


@dataclass(frozen=True)
class AssociativeRecallEpisode:
    """50–200 turn deterministic :class:`MiniWorld` rollout for Gate G3 associative recall."""
    episode_id: str
    seed: int
    num_turns: int
    lang: _Lang
    turns: tuple[RecallTurn, ...]
    queries: tuple[RecallQuery, ...]
    cross_lingual: bool = False
    world_snapshot: Mapping[str, Any] | None = None
    metadata: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAP)
    def __post_init__(self) -> None:
        if len(self.turns) != self.num_turns:
            raise ValueError(f"len(turns)={len(self.turns)} != num_turns={self.num_turns}")
        if self.world_snapshot is not None:
            object.__setattr__(self, "world_snapshot", _fmap(self.world_snapshot))
        object.__setattr__(self, "metadata", _fmap(self.metadata))
    def to_dict(self) -> dict[str, Any]:
        return _dc_dict(self)


@dataclass(frozen=True)
class VerifierExample:
    """Typed multi-label example for VerifierHead `(p_known, p_consistent, p_grounded)` (§4.4(3))."""
    example_id: str
    category: str
    lang: _Lang
    claim_text: str
    claim_graph: _G.BinGraph
    evidence_facts: tuple[Mapping[str, Any], ...]
    evidence_text: tuple[str, ...]
    y_known: int
    y_consistent: int
    y_grounded: int
    explanation: str
    fact_kind: str
    metadata: Mapping[str, Any] = field(default_factory=lambda: _EMPTY_MAP)
    def __post_init__(self) -> None:
        if self.category not in VERIFIER_CATEGORIES or self.fact_kind not in _FACT_KINDS:
            raise ValueError(f"Invalid category/fact_kind: {(self.category, self.fact_kind)!r}")
        if any(not is_strict_int(v) or v not in (0, 1) for v in (self.y_known, self.y_consistent, self.y_grounded)):
            raise ValueError("y_known, y_consistent, y_grounded must each be 0 or 1")
        object.__setattr__(self, "evidence_facts", tuple(_fmap(f) for f in self.evidence_facts))
        object.__setattr__(self, "metadata", _fmap(self.metadata))
    @property
    def targets(self) -> tuple[float, float, float]:
        return (float(self.y_known), float(self.y_consistent), float(self.y_grounded))
    def to_dict(self) -> dict[str, Any]:
        return _dc_dict(self, targets=list(self.targets))


def _is_takeable_in_room(world: _W.MiniWorld, ent: Any, room_id: str) -> bool:
    if ent is None or ent.held_by is not None or not ent.location_id:
        return False
    cur_loc: str | None = ent.location_id
    for _ in range(8):
        if cur_loc == room_id:
            return True
        holder = world.get_entity(cur_loc) if cur_loc else None
        if holder is None or holder.kind == _W.EntityKind.AGENT:
            return False
        if holder.kind == _W.EntityKind.CONTAINER and (holder.is_locked or not holder.is_open):
            return False
        cur_loc = holder.location_id
    return False


def _location_chain_facts(world: _W.MiniWorld, ent: Any, fallback_room: str) -> list[_W.WorldFact]:
    out: list[_W.WorldFact] = []
    seen: set[str] = {ent.entity_id}
    cur = ent
    for _ in range(8):
        dst = cur.location_id
        if not dst:
            break
        out.append(_W.WorldFact(cur.entity_id, cur.location_rel, dst, "TRANSIENT", valid_from_tick=cur.updated_tick))
        if dst in seen:
            break
        seen.add(dst)
        nxt = world.get_entity(dst)
        if nxt is None or nxt.kind == _W.EntityKind.ROOM or not nxt.location_id:
            break
        cur = nxt
    return out or [_W.WorldFact(ent.entity_id, ent.location_rel, fallback_room, "TRANSIENT", valid_from_tick=ent.updated_tick)]


def generate_associative_recall_episode(*, num_turns: int = 80, num_queries: int = 8, lang: _Lang = _Lang.EN, cross_lingual: bool = False, seed: int = 42, include_world_snapshots: bool = False, store: MemoryStore | None = None, model_config: ModelConfig | None = None, allow_short_debug: bool = False) -> AssociativeRecallEpisode:
    """Drive :class:`MiniWorld` for ``50..200`` valid state-changing turns with grounded recall queries."""
    num_turns = require_strict_int(num_turns, "num_turns", minimum=1 if allow_short_debug else MIN_RECALL_TURNS, maximum=MAX_RECALL_TURNS)
    num_queries = require_strict_int(num_queries, "num_queries", minimum=1)
    seed = require_strict_int(seed, "seed")
    if lang not in (_Lang.EN, _Lang.VI, _Lang.NEUTRAL):
        raise ValueError(f"Invalid lang={lang!r}")
    cfg = get_default_model_config() if model_config is None else model_config
    ms, md = int(cfg.structure.max_entity_slots), int(cfg.structure.max_frame_depth)
    rng = random.Random(_derive_seed(seed, "g3_recall", num_turns, lang.name, cross_lingual))
    world, realizer = _W.MiniWorld(seed=seed, model_config=cfg, max_history=num_turns + 16), SurfaceRealizer(store) if store is not None else None
    rooms, agents, surfaces = list(world.rooms), list(world.agents), list(world.surfaces)
    primary = agents[0]
    p_room = (pe.location_id if (pe := world.get_entity(primary)) else None) or rooms[0]
    non_keys, anc_n = [c for c in _W.SEED_PORTABLE_ITEMS if c != "CONCEPT:key"], max(2, min(4, num_turns // 6))
    anchors = [world.add_item(world._next_entity_id(f"anchor_{c.split(':')[1]}", color=col), concept_id=c, location_id=p_room, color=col, portable=True) for c, col in zip(rng.sample(non_keys, k=anc_n), rng.sample(_W.SEED_COLORS, k=anc_n), strict=True)]
    key_ids = {e.key_id for e in world.entities.values() if e.key_id}
    mutables = [e for e in world.items if e not in set(anchors) and e not in key_ids and (ent := world.get_entity(e)) and ent.portable]
    while len(mutables) < 4:
        mc = rng.choice(non_keys)
        mutables.append(world.add_item(world._next_entity_id(f"mut_{mc.split(':')[1]}"), concept_id=mc, location_id=rng.choice(rooms), portable=True))
    m_set, openables = set(mutables), [c for c in world.containers if (ce := world.get_entity(c)) and ce.openable]
    turns: list[RecallTurn] = []
    updates, last_tick = {}, {}
    init_loc = {e: world.query_location(e, transitive=False).answer_id for e in (*anchors, *mutables)}

    def _step(fn: Any, cmd: str, args: dict[str, Any], trk: str | None = None, mover: str | None = None) -> bool:
        if not fn().accepted:
            return False
        tl = (_Lang.EN if len(turns) % 2 == 0 else _Lang.VI) if lang == _Lang.NEUTRAL else lang
        rec = world.history[-1]
        fr = world.event_to_frame(rec, source_lang=tl, target_lang=tl) or SemanticFrame(intent=_G.Intent.ASSERT, predicate=f"CONCEPT:{cmd}", source_lang=tl, target_lang=tl)
        gr = fr.to_bin_graph(max_entity_slots=ms, max_frame_depth=md)
        _G.validate_bin_graph(gr, max_entity_slots=ms)
        turns.append(RecallTurn(rec.tick, "world", tl, _render_frame(fr, tl, realizer), fr, gr, cmd, args))
        for eid in ([trk] if trk else []) + ([he.entity_id for he in world.get_inventory(mover) if he.entity_id in m_set] if mover else []):
            updates[eid], last_tick[eid] = updates.get(eid, 0) + 1, world.tick
        return True

    with (scoped_store_cache(store) if store is not None else nullcontext()):
        tgt_rooms = [r for r in rooms if r != p_room] or rooms
        for i, aid in enumerate(anchors):
            if len(turns) + 3 > num_turns:
                break
            dr = tgt_rooms[i % len(tgt_rooms)]
            if (ae := world.get_entity(primary)) and ae.location_id != p_room and len(turns) + 4 <= num_turns:
                _step(lambda r=p_room: world.move(r, agent_id=primary), "move", {"agent": primary, "destination": p_room}, primary, primary)
            if _step(lambda x=aid: world.take(x, agent_id=primary), "take", {"agent": primary, "item": aid}):
                _step(lambda r=dr: world.move(r, agent_id=primary), "move", {"agent": primary, "destination": dr}, primary, primary)
                ds = next((s for s in surfaces if (se := world.get_entity(s)) and se.location_id == dr), dr)
                rl = _W.SpatialRel.AT_ON.value if ds in surfaces else _W.SpatialRel.AT_IN.value
                _step(lambda x=aid, d=ds, r=rl: world.put(x, d, agent_id=primary, rel=r), "put", {"agent": primary, "item": aid, "destination": ds, "rel": rl}, aid)
                updates[aid] = 1

        while len(turns) < num_turns:
            ag = rng.choice(agents)
            cr = world.get_entity(ag).location_id or rooms[0]  # type: ignore[union-attr]
            cands: list[tuple[str, Any, dict[str, Any], str | None, str | None]] = []
            if held := [e.entity_id for e in world.get_inventory(ag) if e.entity_id in m_set]:
                it = rng.choice(held)
                dests = [cr] + [s for s in surfaces if (se := world.get_entity(s)) and se.location_id == cr] + [c for c in openables if (ce := world.get_entity(c)) and ce.is_open and ce.location_id == cr]
                dst = rng.choice(dests)
                rl = _W.SpatialRel.AT_ON.value if dst in surfaces else _W.SpatialRel.AT_IN.value
                cands.append(("put", lambda x=it, d=dst, a=ag, r=rl: world.put(x, d, agent_id=a, rel=r), {"agent": ag, "item": it, "destination": dst, "rel": rl}, it, None))
                if peers := [o for o in agents if o != ag and (oe := world.get_entity(o)) and oe.location_id == cr]:
                    rc = rng.choice(peers)
                    cands.append(("give", lambda x=it, p=rc, a=ag: world.give(x, p, agent_id=a), {"agent": ag, "item": it, "recipient": rc}, it, None))
            if loc_it := [m for m in mutables if _is_takeable_in_room(world, world.get_entity(m), cr)]:
                it = rng.choice(loc_it)
                cands.append(("take", lambda x=it, a=ag: world.take(x, agent_id=a), {"agent": ag, "item": it}, it, None))
            if loc_ct := [c for c in openables if (ce := world.get_entity(c)) and ce.location_id == cr and not any((ke := world.get_entity(k)) and ke.location_id == c for k in key_ids)]:
                ct = rng.choice(loc_ct)
                if (ce := world.get_entity(ct)) is not None:
                    has_key = ce.key_id is None or ((ke := world.get_entity(ce.key_id)) is not None and ke.held_by == ag)
                    if ce.is_locked and has_key:
                        cands.append(("unlock", lambda c=ct, a=ag, k=ce.key_id: world.unlock(c, agent_id=a, key_id=k), {"agent": ag, "container": ct}, ct, None))
                    elif ce.is_open:
                        cands.append(("close", lambda c=ct, a=ag: world.close_container(c, agent_id=a), {"agent": ag, "container": ct}, ct, None))
                    elif not ce.is_locked:
                        cands.append(("open", lambda c=ct, a=ag: world.open_container(c, agent_id=a), {"agent": ag, "container": ct}, ct, None))
                        if ce.lockable and has_key:
                            cands.append(("lock", lambda c=ct, a=ag, k=ce.key_id: world.lock(c, agent_id=a, key_id=k), {"agent": ag, "container": ct}, ct, None))
            if others := [r for r in rooms if r != cr]:
                nr = rng.choice(others)
                cands.append(("move", lambda r=nr, a=ag: world.move(r, agent_id=a), {"agent": ag, "destination": nr}, ag, ag))
            rng.shuffle(cands)
            if not any(_step(fn, cmd, ar, tk, mv) for cmd, fn, ar, tk, mv in cands) and others:
                _step(lambda r=others[0], a=ag: world.move(r, agent_id=a), "move", {"agent": ag, "destination": others[0]}, ag, ag)

        qt = world.tick
        placed_anc = sorted([a for a in anchors if a in last_tick], key=lambda e: (last_tick[e], e))
        ow_list = sorted(
            [e for e in (*mutables, *agents) if updates.get(e, 0) >= 2 and world.query_location(e, transitive=True).known],
            key=lambda e: (0 if e in m_set else 1, 0 if (qt - last_tick.get(e, 0)) >= 2 else 1, -(world.query_location(e, transitive=False).answer_id != init_loc.get(e)), -updates[e], e),
        )
        n_aq = min(len(placed_anc), max(1, num_queries // 2) if num_queries >= 2 else 1)
        chosen: list[tuple[str, bool]] = [(e, False) for e in placed_anc[:n_aq]] + [(e, True) for e in ow_list[: max(0, num_queries - n_aq)]]
        seen_eids: set[str] = {e for e, _ in chosen}
        unique_pool: list[tuple[str, bool]] = []
        pool_eids: set[str] = set()
        for e in (*placed_anc, *ow_list, *mutables, *agents):
            if e not in pool_eids and world.query_location(e, transitive=True).known:
                pool_eids.add(e)
                unique_pool.append((e, updates.get(e, 0) >= 2))
        for cand in unique_pool:
            if len(chosen) >= num_queries:
                break
            if cand[0] not in seen_eids:
                seen_eids.add(cand[0])
                chosen.append(cand)
        pi = 0
        while len(chosen) < num_queries and unique_pool:
            chosen.append(unique_pool[pi % len(unique_pool)])
            pi += 1
        queries: list[RecallQuery] = []
        for qi, (eid, is_ow) in enumerate(chosen[:num_queries]):
            ql = (_Lang.VI if qi % 2 == 0 else _Lang.EN) if lang == _Lang.NEUTRAL else ((_Lang.VI if lang == _Lang.EN else _Lang.EN) if cross_lingual else lang)
            ch = world.query_location(eid, transitive=True)
            lu = last_tick.get(eid, ent.updated_tick if (ent := world.get_entity(eid)) else 0)
            q_fr, a_fr = world.query_to_frame(eid, "LOCATION", source_lang=ql, target_lang=ql), world.answer_to_frame(ch, source_lang=ql, target_lang=ql)
            a_gr = a_fr.to_bin_graph(max_entity_slots=ms, max_frame_depth=md)
            _G.validate_bin_graph(a_gr, max_entity_slots=ms)
            ae = world.get_entity(ch.answer_id or "")
            queries.append(RecallQuery(f"rq_s{seed}_t{num_turns}_{qi:02d}", qt, lu, qt - lu, eid, "LOCATION", _render_frame(q_fr, ql, realizer), ql, _render_frame(a_fr, ql, realizer), a_gr, ae.concept_id if ae else (ch.answer_id or ""), ch, is_ow, ch.answer_id))

    meta = {"anchor_entities": placed_anc, "overwritten_count": sum(q.is_overwritten for q in queries), "max_recall_distance": max((q.recall_distance for q in queries), default=0), "action_counts": dict(Counter(t.action_cmd for t in turns))}
    return AssociativeRecallEpisode(f"recall_s{seed}_t{num_turns}_{lang.name.lower()}", seed, num_turns, lang, tuple(turns), tuple(queries), cross_lingual, world.snapshot() if include_world_snapshots else None, meta)


def generate_associative_recall_suite(*, num_episodes: int | None = None, turn_counts: Sequence[int] = (50, 100, 150, 200), num_queries: int = 8, langs: Sequence[_Lang] = (_Lang.EN, _Lang.VI), cross_lingual: bool = False, seed: int = 42, include_world_snapshots: bool = False, store: MemoryStore | None = None, model_config: ModelConfig | None = None, allow_short_debug: bool = False) -> list[AssociativeRecallEpisode]:
    """Generate a deterministic multi-horizon suite across ``turn_counts``."""
    if not turn_counts or not langs:
        raise ValueError("turn_counts and langs must be non-empty")
    total = len(turn_counts) if num_episodes is None else require_strict_int(num_episodes, "num_episodes", minimum=0)
    seed = require_strict_int(seed, "seed")
    min_t = 1 if allow_short_debug else MIN_RECALL_TURNS
    valid_tc = tuple(require_strict_int(tc, f"turn_counts[{idx}]", minimum=min_t, maximum=MAX_RECALL_TURNS) for idx, tc in enumerate(turn_counts))
    return [generate_associative_recall_episode(num_turns=valid_tc[i % len(valid_tc)], num_queries=num_queries, lang=langs[i % len(langs)], cross_lingual=cross_lingual, seed=_derive_seed(seed, "recall_suite", i) & 0x7FFFFFFF, include_world_snapshots=include_world_snapshots, store=store, model_config=model_config, allow_short_debug=allow_short_debug) for i in range(total)]

def _ver_setup(seed: int, tag: str, langs: Sequence[_Lang], store: MemoryStore | None, model_config: ModelConfig | None) -> tuple[tuple[_Lang, ...], ModelConfig, int, int, random.Random, _W.MiniWorld, SurfaceRealizer | None]:
    vlangs = tuple(langs)
    if not vlangs or any(lg not in (_Lang.EN, _Lang.VI) for lg in vlangs):
        raise ValueError(f"langs must be non-empty EN/VI sequence, got {langs!r}")
    cfg = get_default_model_config() if model_config is None else model_config
    return vlangs, cfg, int(cfg.structure.max_entity_slots), int(cfg.structure.max_frame_depth), random.Random(_derive_seed(seed, tag)), _W.MiniWorld(seed=seed, model_config=cfg), SurfaceRealizer(store) if store is not None else None

def _claim(world: _W.MiniWorld, wf: _W.WorldFact, lang: _Lang, realizer: SurfaceRealizer | None, ms: int, md: int) -> tuple[str, _G.BinGraph]:
    fr = world.fact_to_frame(wf, source_lang=lang, target_lang=lang)
    gr = fr.to_bin_graph(max_entity_slots=ms, max_frame_depth=md)
    _G.validate_bin_graph(gr, max_entity_slots=ms)
    return _render_frame(fr, lang, realizer), gr

def _ev_bundle(world: _W.MiniWorld, wfs: Sequence[_W.WorldFact], lang: _Lang, realizer: SurfaceRealizer | None, ms: int, md: int) -> tuple[tuple[dict[str, Any], ...], tuple[str, ...]]:
    return tuple({"src_id": f.src_id, "rel_type": f.rel_type, "dst_id": f.dst_id, "fact_kind": f.fact_kind, "polarity": f.polarity, "confidence": 1.0, "valid_from_tick": f.valid_from_tick, "valid_to_tick": None} for f in wfs), tuple(_claim(world, f, lang, realizer, ms, md)[0] for f in wfs)
def _matches_or_sub(cid: str | None, target: str, onto: Mapping[str, Mapping[str, Any]]) -> bool:
    for _ in range(16):
        if not cid or cid == target:
            return cid == target
        cid = (onto.get(cid) or {}).get("parent_id")
    return False


@functools.lru_cache(maxsize=1)
def _ontology_def_pools() -> tuple[tuple[tuple[str, str, str], ...], tuple[tuple[str, str, str, str, str], ...]]:
    """Build deterministic definitional ``(positive, contradiction)`` pools from seed ontology."""
    onto = _load_seed_ontology()
    opp_map: dict[str, list[str]] = {}
    for a, b in _PROP_OPPOSITE_PAIRS:
        if a in onto and b in onto:
            opp_map.setdefault(a, []).append(b)
            opp_map.setdefault(b, []).append(a)
    colors = [c for c in _W.SEED_COLORS if c in onto]
    concrete = [c for c in sorted(onto) if c not in _SKIP_ENTITY_CONCEPTS and _matches_or_sub(c, "CONCEPT:entity", onto)]
    pos_seen: set[tuple[str, str, str]] = set()
    pos_out: list[tuple[str, str, str]] = []

    def _add_pos(src: str, rel: str, dst: str) -> None:
        if (src, rel, dst) not in pos_seen and src in onto and dst in onto:
            pos_seen.add((src, rel, dst))
            pos_out.append((src, rel, dst))

    for s, p, ok in _L0_PROP_PAIRS:
        if ok:
            _add_pos(s, "HAS_PROP", p)
    for cid in concrete:
        cur = (onto.get(cid) or {}).get("parent_id")
        for _ in range(8):
            if not cur or cur in _SKIP_ENTITY_CONCEPTS:
                break
            _add_pos(cid, "IS_A", cur)
            cur = (onto.get(cur) or {}).get("parent_id")
        walk: str | None = cid
        for _ in range(4):
            if not walk or walk in _SKIP_ENTITY_CONCEPTS:
                break
            for pr in (onto.get(walk) or {}).get("default_props", ()):
                if (cid, pr) not in _NEG_PROP_SET:
                    _add_pos(cid, "HAS_PROP", pr)
            walk = (onto.get(walk) or {}).get("parent_id")

    cd_seen: set[tuple[str, str, str]] = set()
    cd_out: list[tuple[str, str, str, str, str]] = []

    def _add_cd(src: str, t_dst: str, w_dst: str, rel: str, ktag: str) -> None:
        if (src, rel, w_dst) not in cd_seen and src in onto and w_dst in onto and t_dst in onto and t_dst != w_dst:
            cd_seen.add((src, rel, w_dst))
            cd_out.append((src, t_dst, w_dst, rel, ktag))

    for s, tp, wp in _OPP_PROP_TRIPLES:
        _add_cd(s, tp, wp, "HAS_PROP", "opposite_prop")
    for s, wd in _L0_NEG_ISA_PAIRS:
        _add_cd(s, (onto.get(s) or {}).get("parent_id") or "CONCEPT:entity", wd, "IS_A", "incompatible_isa")
    for cid in concrete:
        dprops = list((onto.get(cid) or {}).get("default_props", ()))
        p_id = (onto.get(cid) or {}).get("parent_id")
        if p_id and p_id not in _SKIP_ENTITY_CONCEPTS:
            dprops.extend(pr for pr in (onto.get(p_id) or {}).get("default_props", ()) if pr not in dprops)
        for pr in dprops:
            for op in opp_map.get(pr, ()):
                if op not in dprops and (cid, op) not in _POS_PROP_SET:
                    _add_cd(cid, pr, op, "HAS_PROP", "opposite_prop")
            if pr in colors:
                for oc in colors:
                    if oc != pr and oc not in dprops and (cid, oc) not in _POS_PROP_SET:
                        _add_cd(cid, pr, oc, "HAS_PROP", "opposite_color")
        if p_id and p_id in onto and p_id != "CONCEPT:thing":
            for wd in _ISA_CLASS_TARGETS:
                if wd not in onto or _matches_or_sub(cid, wd, onto) or _matches_or_sub(wd, cid, onto):
                    continue
                _add_cd(cid, p_id, wd, "IS_A", "incompatible_isa")
    return tuple(pos_out), tuple(cd_out)


def _add_colored_transient_world(seed: int, cfg: ModelConfig, tag: str, idx: int) -> _W.MiniWorld:
    """Create a deterministic extra :class:`MiniWorld` seeded with diverse colored/located items."""
    ew = _W.MiniWorld(seed=(_derive_seed(seed, tag, idx) & 0x7FFFFFFF), model_config=cfg)
    wrng = random.Random(_derive_seed(seed, f"{tag}_fill", idx))
    locs = [*ew.rooms, *ew.containers, *ew.surfaces]
    surf_set = set(ew.surfaces)
    c_list = list(_W.SEED_PORTABLE_ITEMS)
    col_list = list(_W.SEED_COLORS)
    wrng.shuffle(c_list)
    wrng.shuffle(col_list)
    for j in range(min(12, len(c_list))):
        cid = c_list[j]
        col = col_list[(j + idx) % len(col_list)]
        loc = locs[(j * 3 + idx * 5) % len(locs)]
        rel = "AT_ON" if loc in surf_set else "AT_IN"
        eid = ew._next_entity_id(f"g3x_{idx}_{cid.split(':')[1]}", color=col)
        try:
            ew.add_item(eid, concept_id=cid, location_id=loc, color=col, portable=True, rel=rel)
        except (TypeError, ValueError):
            ew.add_item(eid, concept_id=cid, location_id=loc, color=col, portable=True)
    return ew


def _entity_loc_ancestors(world: _W.MiniWorld, ent: Any) -> set[str]:
    out: set[str] = set()
    cur = ent.location_id
    for _ in range(8):
        if not cur or cur in out:
            break
        out.add(cur)
        holder = world.get_entity(cur)
        cur = holder.location_id if holder is not None else None
    return out


def generate_contradiction_examples(*, count: int = 20, seed: int = 42, langs: tuple[_Lang, ...] = (_Lang.EN, _Lang.VI), store: MemoryStore | None = None, model_config: ModelConfig | None = None, exclude_claims: Collection[str] | None = None) -> list[VerifierExample]:
    """Generate balanced EN/VI `y_consistent=0` transient + definitional contradiction examples."""
    count = require_strict_int(count, "count", minimum=0)
    seed = require_strict_int(seed, "seed")
    vlangs, cfg, ms, md, rng, world, realizer = _ver_setup(seed, f"g3_contra_{count}", langs, store, model_config)
    seen_c: set[str] = {_norm_claim(c) for c in (exclude_claims or ())}
    n_trans = (count + 1) // 2

    def _world_trans_cands(w: _W.MiniWorld) -> list[tuple[_W.MiniWorld, Any, str, str]]:
        surf_s = set(w.surfaces)
        all_locs = [*w.rooms, *w.containers, *w.surfaces]
        placed = [e for e in w.entities.values() if e.kind == _W.EntityKind.ITEM and e.location_id is not None]
        rows: list[tuple[_W.MiniWorld, Any, str, str]] = []
        for ent in placed:
            bad_locs = _entity_loc_ancestors(w, ent)
            if root_r := w.query_location(ent.entity_id, transitive=True).answer_id:
                bad_locs.add(root_r)
            for wl in all_locs:
                if wl not in bad_locs and wl != ent.entity_id:
                    rows.append((w, ent, ("AT_ON" if wl in surf_s else "AT_IN"), wl))
        return rows

    trans_cands = _world_trans_cands(world)
    extra_idx = 1
    rng.shuffle(trans_cands)
    _, def_pool_all = _ontology_def_pools()
    def_cands = list(def_pool_all)
    rng.shuffle(def_cands)
    out: list[VerifierExample] = []
    with (scoped_store_cache(store) if (store is not None and count > 0) else nullcontext()):
        for i in range(n_trans):
            lg = vlangs[i % len(vlangs)]
            picked_t: tuple[_W.MiniWorld, Any, str, str, str, _G.BinGraph] | None = None
            while picked_t is None:
                for off in range(len(trans_cands)):
                    cw, ent, rel, w_loc = trans_cands[(i + off) % len(trans_cands)]
                    cl_t, cl_g = _claim(cw, _W.WorldFact(ent.entity_id, rel, w_loc, "TRANSIENT", valid_from_tick=ent.updated_tick), lg, realizer, ms, md)
                    if _norm_claim(cl_t) not in seen_c:
                        picked_t = (cw, ent, rel, w_loc, cl_t, cl_g)
                        break
                if picked_t is not None or extra_idx > 24:
                    break
                batch = _world_trans_cands(_add_colored_transient_world(seed, cfg, "g3_ct_w", extra_idx))
                extra_idx += 1
                rng.shuffle(batch)
                trans_cands = batch + trans_cands
            if picked_t is None:
                cw, ent, rel, w_loc = trans_cands[i % len(trans_cands)]
                cl_t, cl_g = _claim(cw, _W.WorldFact(ent.entity_id, rel, w_loc, "TRANSIENT", valid_from_tick=ent.updated_tick), lg, realizer, ms, md)
            else:
                cw, ent, rel, w_loc, cl_t, cl_g = picked_t
            seen_c.add(_norm_claim(cl_t))
            root_rm = cw.query_location(ent.entity_id, transitive=True).answer_id
            evs = list(_location_chain_facts(cw, ent, cw.rooms[0]))
            rng.shuffle(evs)
            ev_d, ev_t = _ev_bundle(cw, evs, lg, realizer, ms, md)
            out.append(VerifierExample(f"ver_ct_s{seed}_{i:03d}", "contradiction_transient", lg, cl_t, cl_g, ev_d, ev_t, 1, 0, 0, f"{ent.entity_id} is in {root_rm or ent.location_id}, not {w_loc}.", "TRANSIENT", {"entity_id": ent.entity_id, "true_loc": root_rm or ent.location_id, "wrong_loc": w_loc, "rel": rel}))
        for i in range(count - n_trans):
            lg = vlangs[i % len(vlangs)]
            picked_d: tuple[str, str, str, str, str, str, _G.BinGraph] | None = None
            for off in range(len(def_cands)):
                src, t_dst, w_dst, rel, ktag = def_cands[(i + off) % len(def_cands)]
                cl_t, cl_g = _claim(world, _W.WorldFact(src, rel, w_dst, "DEFINITIONAL"), lg, realizer, ms, md)
                if _norm_claim(cl_t) not in seen_c:
                    picked_d = (src, t_dst, w_dst, rel, ktag, cl_t, cl_g)
                    break
            if picked_d is None:
                src, t_dst, w_dst, rel, ktag = def_cands[i % len(def_cands)]
                cl_t, cl_g = _claim(world, _W.WorldFact(src, rel, w_dst, "DEFINITIONAL"), lg, realizer, ms, md)
            else:
                src, t_dst, w_dst, rel, ktag, cl_t, cl_g = picked_d
            seen_c.add(_norm_claim(cl_t))
            ev_d, ev_t = _ev_bundle(world, [_W.WorldFact(src, rel, t_dst, "DEFINITIONAL")], lg, realizer, ms, md)
            out.append(VerifierExample(f"ver_cd_s{seed}_{i:03d}", "contradiction_definitional", lg, cl_t, cl_g, ev_d, ev_t, 1, 0, 0, f"{src} {rel} {t_dst} contradicts {w_dst}.", "DEFINITIONAL", {"kind": ktag, "src_id": src, "true_dst": t_dst, "wrong_dst": w_dst}))
    return out


def generate_ungrounded_examples(*, count: int = 20, seed: int = 42, langs: tuple[_Lang, ...] = (_Lang.EN, _Lang.VI), store: MemoryStore | None = None, model_config: ModelConfig | None = None, exclude_claims: Collection[str] | None = None) -> list[VerifierExample]:
    """Generate balanced EN/VI `y_grounded=0` plausible, non-contradicted hallucination examples."""
    count = require_strict_int(count, "count", minimum=0)
    seed = require_strict_int(seed, "seed")
    vlangs, _, ms, md, rng, world, realizer = _ver_setup(seed, f"g3_ungrnd_{count}", langs, store, model_config)
    onto, spatial = _load_seed_ontology(), [f for f in world.get_active_facts(fact_kind="TRANSIENT") if f.rel_type in _EN_PREP]
    locs = (*_W.SEED_ROOMS, *_W.SEED_CONTAINERS, *_W.SEED_SURFACES)
    attrs = (*_W.SEED_COLORS, *_W.SEED_SIZES, *(p for p in _UNGRND_EXTRA_PROPS if p in onto))
    seen_c: set[str] = {_norm_claim(c) for c in (exclude_claims or ())}
    tr_pool = [
        _W.WorldFact(src, rel, dst, "TRANSIENT")
        for src in _W.SEED_PORTABLE_ITEMS for dst in locs
        if src != dst
        for rel in (("AT_ON", "AT_NEAR", "AT_UNDER") if dst in _W.SEED_SURFACES else ("AT_IN", "AT_NEAR", "AT_BESIDE", "AT_UNDER"))
    ]
    df_pool = [
        _W.WorldFact(src, "HAS_PROP", a, "DEFINITIONAL")
        for src in _PLAUSIBLE_ITEMS for a in attrs
        if a not in set((onto.get(src) or {}).get("default_props", ())) and (src, a) not in _NEG_PROP_SET and (src, a) not in _POS_PROP_SET
    ]
    rng.shuffle(tr_pool)
    rng.shuffle(df_pool)
    out: list[VerifierExample] = []
    with (scoped_store_cache(store) if (store is not None and count > 0) else nullcontext()):
        for i in range(count):
            lg, slot = vlangs[i % len(vlangs)], i // len(vlangs)
            pool = tr_pool if slot % 2 == 0 else df_pool
            cl_wf, cl_t, cl_g = pool[i % len(pool)], "", None
            for off in range(len(pool)):
                cand = pool[(i + off) % len(pool)]
                ct, cg = _claim(world, cand, lg, realizer, ms, md)
                if _norm_claim(ct) not in seen_c:
                    cl_wf, cl_t, cl_g = cand, ct, cg
                    break
            if cl_g is None:
                cl_t, cl_g = _claim(world, cl_wf, lg, realizer, ms, md)
            seen_c.add(_norm_claim(cl_t))
            src = cl_wf.src_id
            unrel = [f for f in spatial if not any(_matches_or_sub(e.concept_id, src, onto) for eid in (f.src_id, f.dst_id) if (e := world.get_entity(eid)))]
            ev_pick = rng.sample(unrel, k=min(2, len(unrel)))
            rng.shuffle(ev_pick)
            ev_d, ev_t = _ev_bundle(world, ev_pick, lg, realizer, ms, md)
            out.append(VerifierExample(f"ver_ug_s{seed}_{i:03d}", "ungrounded", lg, cl_t, cl_g, ev_d, ev_t, 0, 1, 0, f"Plausible claim ({cl_wf.src_id}, {cl_wf.rel_type}, {cl_wf.dst_id}) has no evidence.", cl_wf.fact_kind, {"claim_triple": [cl_wf.src_id, cl_wf.rel_type, cl_wf.dst_id]}))
    return out


def generate_verifier_dataset(*, num_positive: int = 16, num_unknown: int = 12, num_contradiction: int = 16, num_ungrounded: int = 16, seed: int = 42, langs: tuple[_Lang, ...] = (_Lang.EN, _Lang.VI), store: MemoryStore | None = None, model_config: ModelConfig | None = None, shuffle: bool = True, exclude_claims: Collection[str] | None = None) -> list[VerifierExample]:
    """Build a balanced, seed-driven EN/VI dataset spanning all 5 :data:`VERIFIER_CATEGORIES`."""
    num_positive = require_strict_int(num_positive, "num_positive", minimum=0)
    num_unknown = require_strict_int(num_unknown, "num_unknown", minimum=0)
    num_contradiction = require_strict_int(num_contradiction, "num_contradiction", minimum=0)
    num_ungrounded = require_strict_int(num_ungrounded, "num_ungrounded", minimum=0)
    seed = require_strict_int(seed, "seed")
    vlangs, cfg, ms, md, rng, world, realizer = _ver_setup(seed, "g3_ver_ds", langs, store, model_config)
    spatial = [f for f in world.get_active_facts(fact_kind="TRANSIENT") if f.rel_type in _EN_PREP]
    sp_pairs: list[tuple[_W.MiniWorld, _W.WorldFact]] = [(world, f) for f in spatial]
    extra_w = 1
    rng.shuffle(sp_pairs)
    pos_def_all, _ = _ontology_def_pools()
    pos_defs = list(pos_def_all)
    rng.shuffle(pos_defs)
    unk_pairs = [(ti, mi) for ti in range(len(_UNKNOWN_TOPICS)) for mi in range(len(_UNK_EN_TMPL))]
    rng.shuffle(unk_pairs)
    seen_c: set[str] = {_norm_claim(c) for c in (exclude_claims or ())}
    items: list[VerifierExample] = []
    with (scoped_store_cache(store) if store is not None else nullcontext()):
        for i in range(num_positive):
            lg, slot = vlangs[i % len(vlangs)], i // len(vlangs)
            if slot % 2 == 0 and sp_pairs:
                picked_p: tuple[_W.MiniWorld, _W.WorldFact, str, _G.BinGraph] | None = None
                while picked_p is None:
                    for off in range(len(sp_pairs)):
                        cw, cf = sp_pairs[(slot // 2 + off) % len(sp_pairs)]
                        ct, cg = _claim(cw, cf, lg, realizer, ms, md)
                        if _norm_claim(ct) not in seen_c:
                            picked_p = (cw, cf, ct, cg)
                            break
                    if picked_p is not None or extra_w > 48:
                        break
                    ew = _add_colored_transient_world(seed, cfg, "g3_ver_extra_w", extra_w)
                    extra_w += 1
                    ebatch = [(ew, f) for f in ew.get_active_facts(fact_kind="TRANSIENT") if f.rel_type in _EN_PREP]
                    rng.shuffle(ebatch)
                    sp_pairs = ebatch + sp_pairs
                if picked_p is None:
                    pw, wf = sp_pairs[(slot // 2) % len(sp_pairs)]
                    cl_t, cl_g = _claim(pw, wf, lg, realizer, ms, md)
                else:
                    pw, wf, cl_t, cl_g = picked_p
                pw_sp = [f for f in pw.get_active_facts(fact_kind="TRANSIENT") if f.rel_type in _EN_PREP and f.key != wf.key]
                evs = [wf, *rng.sample(pw_sp, k=min(1, len(pw_sp)))]
                rng.shuffle(evs)
                ev_d, ev_t = _ev_bundle(pw, evs, lg, realizer, ms, md)
            else:
                s0, r0, d0 = pos_defs[(slot // 2) % len(pos_defs)]
                wf, cl_t, cl_g = _W.WorldFact(s0, r0, d0, "DEFINITIONAL"), "", None
                for off in range(len(pos_defs)):
                    cs, cr, cd = pos_defs[(slot // 2 + off) % len(pos_defs)]
                    cf = _W.WorldFact(cs, cr, cd, "DEFINITIONAL")
                    ct, cg = _claim(world, cf, lg, realizer, ms, md)
                    if _norm_claim(ct) not in seen_c:
                        wf, cl_t, cl_g = cf, ct, cg
                        break
                if cl_g is None:
                    cl_t, cl_g = _claim(world, wf, lg, realizer, ms, md)
                dist = [f for f in spatial if f.key != wf.key]
                evs = [wf, *rng.sample(dist, k=min(1, len(dist)))]
                rng.shuffle(evs)
                ev_d, ev_t = _ev_bundle(world, evs, lg, realizer, ms, md)
            seen_c.add(_norm_claim(cl_t))
            items.append(VerifierExample(f"ver_pos_s{seed}_{i:03d}", "positive", lg, cl_t, cl_g, ev_d, ev_t, 1, 1, 1, f"Supported by active {wf.fact_kind} evidence.", wf.fact_kind))
        for i in range(num_unknown):
            lg = vlangs[i % len(vlangs)]
            tmpls = _UNK_EN_TMPL if lg == _Lang.EN else _UNK_VI_TMPL
            slug, en_np, vi_np, q_txt, q_kind = *_UNKNOWN_TOPICS[unk_pairs[i % len(unk_pairs)][0]], "", "wh"
            found_u = False
            for off in range(len(unk_pairs)):
                ti, mi = unk_pairs[(i + off) % len(unk_pairs)]
                cs, ce, cv = _UNKNOWN_TOPICS[ti]
                t_str, t_kind = tmpls[mi]
                cand_txt = _cap(t_str.format(np=ce if lg == _Lang.EN else cv), "?")
                if _norm_claim(cand_txt) not in seen_c:
                    slug, en_np, vi_np, q_txt, q_kind, found_u = cs, ce, cv, cand_txt, t_kind, True
                    break
            if not found_u:
                t_str, q_kind = tmpls[unk_pairs[i % len(unk_pairs)][1]]
                q_txt = _cap(t_str.format(np=en_np if lg == _Lang.EN else vi_np), "?")
            seen_c.add(_norm_claim(q_txt))
            fe = FrameEntity(concept_id=None, kind=_G.NodeKind.ENTITY, modifiers=_G.ModifierFlag.NONE, literal_value=en_np if lg == _Lang.EN else vi_np)
            q_intent = _G.Intent.ASK_YN if q_kind == "yn" else _G.Intent.ASK_WH
            q_args = (FrameArgument(_G.EdgeType.THEME, fe),) if q_kind == "yn" else (FrameArgument(_G.EdgeType.THEME, fe), FrameArgument(_G.EdgeType.LOCATION, FrameEntity(kind=_G.NodeKind.QUERY_VAR, is_query=True)))
            q_gr = SemanticFrame(intent=q_intent, predicate="CONCEPT:at_in", arguments=q_args, source_lang=lg, target_lang=lg).to_bin_graph(max_entity_slots=ms, max_frame_depth=md)
            _G.validate_bin_graph(q_gr, max_entity_slots=ms)
            ev_pick = rng.sample(spatial, k=min(2, len(spatial)))
            rng.shuffle(ev_pick)
            ev_d, ev_t = _ev_bundle(world, ev_pick, lg, realizer, ms, md)
            items.append(VerifierExample(f"ver_unk_s{seed}_{i:03d}", "unknown", lg, q_txt, q_gr, ev_d, ev_t, 0, 1, 0, f"Entity '{slug}' absent from evidence.", "TRANSIENT", {"unknown_slug": slug, "q_kind": q_kind}))
    contras = generate_contradiction_examples(count=num_contradiction, seed=seed, langs=vlangs, store=store, model_config=cfg, exclude_claims=seen_c)
    seen_c.update(_norm_claim(e.claim_text) for e in contras)
    ungrnds = generate_ungrounded_examples(count=num_ungrounded, seed=seed, langs=vlangs, store=store, model_config=cfg, exclude_claims=seen_c)
    items.extend(contras)
    items.extend(ungrnds)
    if shuffle:
        rng.shuffle(items)
    return items


__all__ = ["AssociativeRecallEpisode", "MAX_RECALL_TURNS", "MIN_RECALL_TURNS", "RecallQuery", "RecallTurn", "VERIFIER_CATEGORIES", "VerifierExample", "generate_associative_recall_episode", "generate_associative_recall_suite", "generate_contradiction_examples", "generate_ungrounded_examples", "generate_verifier_dataset", "render_frame"]
