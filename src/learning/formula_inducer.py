"""3-tier Construction Grammar (CxG) & Top-Down MDL/Stitch Formula Inducer (§3.5)."""

from __future__ import annotations

import inspect
import random
import re
from collections import Counter, defaultdict
from collections.abc import Callable, Mapping, Sequence
from contextlib import nullcontext
from dataclasses import dataclass, replace
from typing import TYPE_CHECKING, Any, NamedTuple

from src.config import EffectiveConfig, MemoryConfig, ModelConfig, get_default_model_config
from src.representation import frames as _F
from src.representation import graph as _G
from src.representation import surface_common as _SC
from src.representation import vi_surface as _VS
from src.representation.en_surface import EnglishSurfaceFrontend, expand_contractions
from src.representation.oov import ExtractedWrapper, SurfaceAnalysis, normalize_nfc
from src.representation.realizer import SurfaceRealizer
from src.utils import parse_bool, require_finite_float, require_strict_int

if TYPE_CHECKING:
    from src.memory.store import MemoryStore

_EN_DETS = frozenset("the a an this that these those my your his her its our their".split())
_EN_BE = frozenset("be am is are was were been being".split())
_EN_DO = frozenset("do does did".split())
_EN_MODALS = frozenset("can could will would must should may might".split())
_EN_WH = frozenset({"where", "what", "who", "whom", "whose", "why", "how", "which", "when", "how many"})
_EN_PREPS = frozenset("in on under near beside into from to at inside outside with of by for about".split())
_EN_CONN = {"because": _G.EdgeType.BECAUSE, "if": _G.EdgeType.IF_THEN, "and": _G.EdgeType.AND, "or": _G.EdgeType.OR, "but": _G.EdgeType.BUT, "then": _G.EdgeType.THEN}
_VI_DETS = frozenset({"một", "các", "những", "mọi", "tất cả", "vài", "nhiều"})
_VI_DEMOS = frozenset("này kia đó ấy nọ".split())
_VI_TENSE = frozenset("đã đang sẽ vừa mới sắp".split())
_VI_NEG = frozenset("không chưa chẳng".split())
_VI_NEG_IMP = frozenset("đừng chớ".split())
_VI_MODALS = frozenset({"có thể", "phải", "muốn", "nên", "cần"})
_VI_WH = frozenset({"đâu", "gì", "cái gì", "ai", "tại sao", "vì sao", "như thế nào", "thế nào", "bao nhiêu", "mấy"})
_VI_CLFS = frozenset("con cái chiếc quả trái quyển cuốn căn ngôi khu cây người đứa viên tấm ly cánh tờ bức bông bộ ngọn hòn".split())
_VI_FUNC = frozenset("ở trong trên dưới gần cạnh vào từ đến tới cho với tại ngoài sau trước giữa có là thì rồi được bị rằng nhớ".split())
_VI_CONN = {"vì": _G.EdgeType.BECAUSE, "bởi vì": _G.EdgeType.BECAUSE, "nếu": _G.EdgeType.IF_THEN, "và": _G.EdgeType.AND, "hoặc": _G.EdgeType.OR, "nhưng": _G.EdgeType.BUT, "rồi": _G.EdgeType.THEN}
_SPATIAL = frozenset({"CONCEPT:at_in", "CONCEPT:at_on", "CONCEPT:at_under", "CONCEPT:at_near", "CONCEPT:at_beside"})
_REL = frozenset({"CONCEPT:be", "CONCEPT:exist", "CONCEPT:have"})
_SUBJ = ("AGENT", "THEME", "POSSESSOR", "EXPERIENCER")
_COORD = frozenset({_G.EdgeType.AND, _G.EdgeType.OR, _G.EdgeType.BUT, _G.EdgeType.THEN})
_WORD_RE = re.compile(r"[^\W\d_]+(?:'[^\W\d_]+)?|\d+", flags=re.UNICODE)
_BAD_TEXT_TOKENS = ("CONCEPT:", "FUNC:", "<UNK>", "{", "}")
_SKIP_CIDS = frozenset({"CONCEPT:thing", "CONCEPT:entity", "CONCEPT:event", "CONCEPT:relation", "CONCEPT:property", "CONCEPT:abstract", "CONCEPT:be_born"})
_ROLE_ONTO = {
    "AGENT": ("AGENT", "ANIMAL"), "POSSESSOR": ("AGENT", "ANIMAL"), "RECIPIENT": ("AGENT", "ANIMAL"), "EXPERIENCER": ("AGENT", "ANIMAL"),
    "THEME": ("ANIMAL", "OBJECT", "FOOD", "DEVICE", "CONTAINER", "PLANT"), "PATIENT": ("OBJECT", "FOOD", "DEVICE", "CONTAINER", "ANIMAL", "PLANT"),
    "TOPIC": ("ANIMAL", "OBJECT", "CONTAINER", "FOOD", "DEVICE"), "LOCATION": ("CONTAINER", "LOCATION", "FURNITURE"), "SOURCE": ("CONTAINER", "LOCATION", "FURNITURE"), "GOAL": ("CONTAINER", "LOCATION", "FURNITURE"),
    "HAS_PROP": ("COLOR", "SIZE", "STATE", "PROPERTY"), "IS_A": ("ANIMAL", "OBJECT", "CONTAINER", "LOCATION", "FOOD", "AGENT", "PLANT"), "VALUE": ("OBJECT", "ANIMAL", "FOOD", "COLOR", "SIZE", "QUANTITY"),
    "QUANTITY": ("QUANTITY",), "TRANSLATION_OF": ("ANIMAL", "OBJECT", "FOOD", "CONTAINER"), "INSTRUMENT": ("OBJECT", "DEVICE"), "PART_OF": ("OBJECT", "LOCATION", "ANIMAL"),
}
_PREFIX_ORDER = {("slot", "TOPIC"): 0, ("lit", "TOPIC"): 1, ("aux", "tense_vi"): 3, ("neg", None): 4, ("aux", "modal"): 5}

def _lang(v: _G.Lang | str) -> _G.Lang:
    out = v if isinstance(v, _G.Lang) else _G.Lang[str(v).strip().upper()]
    if out not in {_G.Lang.EN, _G.Lang.VI}:
        raise ValueError(f"FormulaInducer supports Lang.EN or Lang.VI, got {v!r}")
    return out
def _intent(v: _G.Intent | str) -> _G.Intent:
    return v if isinstance(v, _G.Intent) else _G.Intent[str(v).strip().upper()]
def _mem_cfg(store: MemoryStore, cfg: EffectiveConfig | ModelConfig | MemoryConfig | None) -> MemoryConfig:
    sc = getattr(store, "memory_config", None)
    return cfg if isinstance(cfg, MemoryConfig) else (cfg.memory if isinstance(cfg, (EffectiveConfig, ModelConfig)) else (sc if isinstance(sc, MemoryConfig) else get_default_model_config().memory))
def _pred_fam(pred: str | None) -> str:
    return "NONE" if not pred else ("SPATIAL" if pred in _SPATIAL else (pred if pred in _REL else "ACTION"))
def _eval_reg(fn: Callable[..., float], store: MemoryStore) -> float:
    takes = any(p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD, inspect.Parameter.VAR_POSITIONAL) for p in inspect.signature(fn).parameters.values())
    return require_finite_float(fn(store) if takes else fn(), "regression_eval_fn score")
def _text_clean(text: str) -> bool:
    return bool(text and text.strip()) and text == normalize_nfc(text) and not any(b in text for b in _BAD_TEXT_TOKENS)
def _as_slots(pattern: Sequence[CorePatternSlot | Mapping[str, Any]]) -> tuple[CorePatternSlot, ...]:
    return tuple(s if isinstance(s, CorePatternSlot) else CorePatternSlot.from_realizer_dict(s) for s in pattern)
def _row_pat_tmpl(row: Mapping[str, Any]) -> tuple[tuple[CorePatternSlot, ...], dict[str, Any]]:
    rp = row["pattern"] if isinstance(row.get("pattern"), Sequence) and not isinstance(row.get("pattern"), str) else _SC.decode_json_field(row, "pattern", "pattern_json", ())
    rt = row["frame_template"] if isinstance(row.get("frame_template"), Mapping) else (_SC.decode_json_field(row, "frame_template", "frame_template_json", {}) or {})
    return _as_slots(rp), dict(rt)

@dataclass(frozen=True)
class ObservedUtterance:
    """Observed surface sentence paired with its ``SemanticFrame`` or ``BinGraph``."""
    text: str
    lang: _G.Lang
    frame: _F.SemanticFrame | _G.BinGraph
    episode_id: str | None = None

    def __post_init__(self) -> None:
        object.__setattr__(self, "text", normalize_nfc(str(self.text)))
        object.__setattr__(self, "lang", _lang(self.lang))

    def as_frame(self) -> _F.SemanticFrame:
        return _F.SemanticFrame.from_bin_graph(self.frame) if isinstance(self.frame, _G.BinGraph) else self.frame

@dataclass(frozen=True)
class CorePatternSlot:
    """Element of a CxG core pattern compatible with ``SurfaceRealizer`` JSON schema."""
    kind: str
    optional: bool = False
    role: str | None = None
    pos: str | None = None
    text: str | None = None
    classifier: str | None = None
    aux_type: str | None = None
    style: str | None = None
    agree_role: str | None = None
    form: str | None = None
    requires_role: str | None = None
    requires_mod: str | None = None
    connector: str | None = None
    requires_connector: str | None = None
    marker_group: str | None = None
    morph_agreement: str | None = None

    def to_realizer_dict(self) -> dict[str, Any]:
        """Serialize to ``data/seed/constructions_*.json`` pattern element schema."""
        k = self.kind.lower()
        body = {"slot": {"role": self.role, "pos": self.pos or "NP", "optional": self.optional, "classifier": self.classifier or "none"}, "pred": {"pos": self.pos or "VERB", "agree_role": self.agree_role, "form": self.form or "bare", "optional": self.optional}, "aux": {"aux_type": self.aux_type or "tense_vi", "agree_role": self.agree_role, "optional": self.optional}, "neg": {"style": self.style or "vi_khong", "optional": self.optional, **({"agree_role": self.agree_role} if self.agree_role else {})}, "wh": {"role": self.role, "default_text": self.text or "", "optional": self.optional}, "literal": {"text": self.text or "", "optional": self.optional, **{n: v for n, v in (("requires_role", self.requires_role), ("requires_mod", self.requires_mod), ("requires_connector", self.requires_connector)) if v}}, "clause": {"connector": self.connector, "optional": self.optional}}.get(k, {"optional": self.optional})
        return {"kind": k, **body, **{n: v for n, v in (("marker_group", self.marker_group), ("morph_agreement", self.morph_agreement)) if v}}

    @classmethod
    def from_realizer_dict(cls, data: Mapping[str, Any]) -> CorePatternSlot:
        k = str(data.get("kind", "literal")).lower()
        rt = data.get("default_text") if k == "wh" else (data.get("text") if k == "literal" else None)
        u = {n: (str(data[n]).upper() if data.get(n) else None) for n in ("role", "pos", "agree_role", "requires_role", "requires_mod", "connector", "requires_connector")}
        s = {n: (str(data[n]) if data.get(n) is not None else None) for n in ("classifier", "aux_type", "style", "form", "marker_group", "morph_agreement")}
        return cls(kind=k, optional=bool(data.get("optional", False)), text=normalize_nfc(str(rt)).strip() if rt is not None else None, **u, **s)

    def align_key(self) -> tuple[Any, ...]:
        k = self.kind.lower()
        return {"slot": (k, self.role, self.pos or "NP"), "pred": (k, self.pos or "VERB"), "aux": (k, self.aux_type), "neg": (k, self.style), "wh": (k, self.role, (self.text or "").lower()), "literal": (k, (self.text or "").lower()), "clause": (k, self.connector)}.get(k, (k,))

    def notation(self) -> str:
        """Compact §3.5 CxG notation (``[SLOT]?`` optional, ``{SLOT}`` required)."""
        k = self.kind.lower()
        if k == "literal":
            return f'"{self.text}"?' if self.optional else f'"{self.text}"'
        b = {"slot": f"{self.role}:{self.pos or 'NP'}" + (f", cls={self.classifier}" if self.classifier == "auto" else (f", {self.morph_agreement}" if self.morph_agreement else "")), "pred": f"PRED:{self.pos or 'VERB'}" + (f", {self.morph_agreement}" if self.morph_agreement else ""), "aux": f"{self.marker_group or 'AUX'}:{self.aux_type}", "neg": f"NEG:{self.style}", "wh": f"WH:{self.role}={self.text!r}", "clause": f"CLAUSE:{self.connector}"}.get(k, k.upper())
        return f"[{b}]?" if self.optional else f"{{{b}}}"

@dataclass(frozen=True)
class MdlScore:
    """Top-down Stitch MDL score: ``delta_l = savings_bits - rule_cost_bits - λ·conflicts``."""
    raw_bits: float
    encoded_bits: float
    savings_bits: float
    rule_cost_bits: float
    conflict_count: int
    delta_l: float

@dataclass(frozen=True)
class InducedCandidate:
    """Admitted CxG construction candidate queued as ``status='CANDIDATE'``."""
    candidate_id: int | None
    lang: _G.Lang
    intent: _G.Intent
    pattern: tuple[CorePatternSlot, ...]
    frame_template: dict[str, Any]
    match_count: int
    mdl_score: MdlScore
    stripped_wrappers: tuple[str, ...]
    source_examples: tuple[str, ...]
    status: str = "CANDIDATE"

    def pattern_dicts(self) -> list[dict[str, Any]]:
        return [s.to_realizer_dict() for s in self.pattern]

    def pattern_notation(self) -> str:
        return " ".join(s.notation() for s in self.pattern)

@dataclass(frozen=True)
class RejectedCandidate:
    lang: _G.Lang
    intent: _G.Intent
    pattern: tuple[CorePatternSlot, ...]
    frame_template: dict[str, Any]
    match_count: int
    mdl_score: MdlScore
    reason: str
    source_examples: tuple[str, ...]
    stripped_wrappers: tuple[str, ...]

@dataclass(frozen=True)
class InductionResult:
    admitted: tuple[InducedCandidate, ...]
    rejected: tuple[RejectedCandidate, ...]
    total_examples: int

@dataclass(frozen=True)
class VerificationReport:
    candidate_id: int
    promoted: bool
    roundtrip_acc: float
    samples_tested: int
    passed_samples: int
    regression_drop: float | None
    reason: str
    construction_id: str | None = None

@dataclass(frozen=True)
class DreamedExample:
    text: str
    lang: _G.Lang
    frame: _F.SemanticFrame
    graph: _G.BinGraph
    construction_id: str
    pragmatic_wrapper_ids: tuple[str, ...] = ()

class _Aligned(NamedTuple):
    utt: ObservedUtterance
    frame: _F.SemanticFrame
    core_text: str
    punct: str
    wrappers: tuple[ExtractedWrapper, ...]
    slots: tuple[CorePatternSlot, ...]
    core_n: int
    resid: int

def strip_pragmatic_wrapper(store: MemoryStore, text: str, lang: _G.Lang | str) -> tuple[str, tuple[ExtractedWrapper, ...]]:
    """Strip outer EN/VI ``Pragmatic Wrapper`` layers inside ``scoped_store_cache(store)``."""
    with _SC.scoped_store_cache(store):
        if _lang(lang) == _G.Lang.VI:
            return _SC.extract_pragmatic_wrappers(_VS.normalize_vi(text), store, _G.Lang.VI, comma_preferred_prefixes=frozenset({"này"}), blocked_prefix_bigrams=_VS._VI_PREFIX_COMPOUND_BLOCK, blocked_suffix_preceders=_VS._VI_SUFFIX_PRECEDER_BLOCK, check_lexicon_prefix_compound=True)
        return _SC.extract_pragmatic_wrappers(expand_contractions(text), store, _G.Lang.EN, comma_preferred_prefixes=frozenset({"well", "hey"}), comma_preferred_suffixes=frozenset({"right"}))

def _slot_skel_tok(s: CorePatternSlot) -> str:
    k, txt = s.kind.lower(), (s.text or "").lower().strip()
    return f"{k.upper()}:{s.pos or ('NP' if k == 'slot' else 'VERB')}" if k in {"slot", "pred"} else (f"LIT:{txt}" if k == "literal" and txt else (f"WH:{txt}" if k == "wh" else (f"AUX:{s.aux_type}" if k == "aux" and s.aux_type in {"be", "do"} else (f"CLAUSE:{s.connector or ''}" if k == "clause" else ""))))

def surface_skeleton(pattern: Sequence[CorePatternSlot | Mapping[str, Any]], *, include_optional: bool = False) -> tuple[str, ...]:
    """Coarse role-blind surface skeleton for detecting incompatible surface collisions."""
    return tuple(tok for s in _as_slots(pattern) if include_optional or not s.optional if (tok := _slot_skel_tok(s)))

def _realizable_skeletons(pattern: Sequence[CorePatternSlot | Mapping[str, Any]], *, max_full_optional: int = 6) -> dict[tuple[str, ...], set[tuple[str, ...]]]:
    """Map each realizable optional-expanded surface skeleton to its realized role signatures."""
    slots = _as_slots(pattern)
    toks = [_slot_skel_tok(s) for s in slots]
    req_idx = {i for i, (s, t) in enumerate(zip(slots, toks, strict=True)) if t and not s.optional}
    bound = {i: (("role", s.requires_role) if s.requires_role else ("conn", s.requires_connector or "")) for i, (s, t) in enumerate(zip(slots, toks, strict=True)) if t and s.optional and s.kind == "literal" and not s.requires_mod and (s.requires_role or s.requires_connector)}
    free_opt = [i for i, (s, t) in enumerate(zip(slots, toks, strict=True)) if t and s.optional and i not in bound]
    k = len(free_opt)
    subsets = [frozenset(free_opt[b] for b in range(k) if mask & (1 << b)) for mask in range(1 << k)] if k <= max_full_optional else list({frozenset(), frozenset(free_opt), *(frozenset((idx,)) for idx in free_opt), *(frozenset(free_opt[:r]) for r in range(1, k))})
    out: dict[tuple[str, ...], set[tuple[str, ...]]] = defaultdict(set)
    for chosen in subsets:
        active = set(req_idx) | set(chosen)
        roles = {slots[i].role for i in active if slots[i].kind in {"slot", "wh"} and slots[i].role}
        conns = {slots[i].connector for i in active if slots[i].kind == "clause" and slots[i].connector}
        if any(slots[i].kind == "literal" and ((slots[i].requires_role and slots[i].requires_role not in roles) or (slots[i].requires_connector and slots[i].requires_connector not in conns)) for i in chosen):
            continue
        ordered = sorted(active | {bi for bi, (bk, bv) in bound.items() if (bk == "role" and bv in roles) or (bk == "conn" and bv in conns)})
        if sk := tuple(toks[i] for i in ordered):
            out[sk].add(tuple(f"{slots[i].kind}:{slots[i].role if slots[i].kind in {'slot', 'wh'} else slots[i].connector}" for i in ordered if (slots[i].kind in {"slot", "wh"} and slots[i].role) or (slots[i].kind == "clause" and slots[i].connector)))
    return out

def _role_sig(pattern: Sequence[CorePatternSlot | Mapping[str, Any]]) -> tuple[str, ...]:
    return tuple(f"{s.kind.lower()}:{s.role if s.kind.lower() in {'slot', 'wh'} else s.connector}" for s in _as_slots(pattern) if not s.optional and ((s.kind.lower() in {"slot", "wh"} and s.role) or (s.kind.lower() == "clause" and s.connector)))
def _canon_key(intent_name: str, pattern: Sequence[CorePatternSlot | Mapping[str, Any]]) -> tuple[Any, ...]:
    return (intent_name.upper(), tuple((s.align_key(), bool(s.optional), s.requires_role, s.requires_mod, s.requires_connector) for s in _as_slots(pattern)))
def _lcs(a: Sequence[tuple[Any, ...]], b: Sequence[tuple[Any, ...]]) -> list[tuple[int, int]]:
    m, n = len(a), len(b)
    dp = [[0] * (n + 1) for _ in range(m + 1)]
    for i in range(m - 1, -1, -1):
        for j in range(n - 1, -1, -1):
            dp[i][j] = dp[i + 1][j + 1] + 1 if a[i] == b[j] else max(dp[i + 1][j], dp[i][j + 1])
    pairs, i, j = [], 0, 0
    while i < m and j < n:
        if a[i] == b[j]:
            pairs.append((i, j))
        i, j = (i + 1, j + 1) if a[i] == b[j] else ((i + 1, j) if dp[i + 1][j] >= dp[i][j + 1] else (i, j + 1))
    return pairs
def _prefix_rank(s: CorePatternSlot) -> int | None:
    if not s.optional:
        return None
    return 2 if (s.kind == "slot" and s.role in _SUBJ) else (_PREFIX_ORDER[("lit", "TOPIC")] if (s.kind == "literal" and s.requires_role == "TOPIC") else _PREFIX_ORDER.get((s.kind, s.role if s.kind == "slot" else (s.aux_type if s.kind == "aux" else None))))

def merge_slot_sequences(sequences: Sequence[Sequence[CorePatternSlot]]) -> tuple[CorePatternSlot, ...]:
    """Top-down Stitch anti-unification merging aligned sequences with optional ``?`` slots."""
    if not sequences:
        return ()
    total = len(sequences)
    merged: list[tuple[CorePatternSlot, set[int]]] = [(s, {0}) for s in sequences[0]]
    for si in range(1, total):
        seq, nxt, pi, pj = list(sequences[si]), [], 0, 0
        for mi, sj in _lcs([x[0].align_key() for x in merged], [x.align_key() for x in seq]):
            bs, idxs = merged[mi]
            os = seq[sj]
            merged_slot = replace(bs, optional=bs.optional or os.optional, agree_role=bs.agree_role or os.agree_role, requires_role=bs.requires_role or os.requires_role, requires_mod=bs.requires_mod or os.requires_mod, requires_connector=bs.requires_connector or os.requires_connector, marker_group=bs.marker_group or os.marker_group, morph_agreement=bs.morph_agreement or os.morph_agreement)
            nxt.extend((*merged[pi:mi], *((seq[k], {si}) for k in range(pj, sj)), (merged_slot, idxs | {si})))
            pi, pj = mi + 1, sj + 1
        merged = [*nxt, *merged[pi:], *((seq[k], {si}) for k in range(pj, len(seq)))]
    out: list[CorePatternSlot] = []
    for i, (sl, idxs) in enumerate(merged):
        is_opt, rr = sl.optional or (len(idxs) < total), sl.requires_role
        if sl.kind == "literal" and is_opt and rr is None:
            rr = merged[i + 1][0].role if (i + 1 < len(merged) and merged[i + 1][0].kind == "slot" and merged[i + 1][1] == idxs) else (merged[i - 1][0].role if (i > 0 and merged[i - 1][0].kind == "slot" and (sl.text or "").lower() == "thì" and merged[i - 1][1] == idxs) else None)
        out.append(replace(sl, optional=is_opt, requires_role=rr))
    le = next((k for k, sl in enumerate(out) if _prefix_rank(sl) is None), len(out))
    if le > 1:
        out[:le] = sorted(out[:le], key=lambda s: _prefix_rank(s) or 0)
    return tuple(out)

def compute_mdl_gain(
    matched_examples: Sequence[Any], pattern: Sequence[CorePatternSlot | Mapping[str, Any]], *,
    conflict_count: int = 0, lambda_amb: float = 10.0, token_bits: float = 8.0, role_bits: float = 4.0,
    rule_base_bits: float = 6.0, slot_def_bits: float = 10.0, literal_def_bits: float = 10.0, opt_bit: float = 1.0, rule_ref_bits: float = 2.0,
    store: MemoryStore | None = None,
) -> MdlScore:
    """Compute Stitch MDL gain ``ΔL(c) = Σ(cost(s) - cost(s|c)) - cost(c) - λ·conflicts``. Pass ``store`` to strip wrappers on ``ObservedUtterance``."""
    cc = require_strict_int(conflict_count, "conflict_count", minimum=0)
    lam, tb, rb, rbb, sdb, ldb, ob, rrb = (require_finite_float(v, n, minimum=0.0) for n, v in (("lambda_amb", lambda_amb), ("token_bits", token_bits), ("role_bits", role_bits), ("rule_base_bits", rule_base_bits), ("slot_def_bits", slot_def_bits), ("literal_def_bits", literal_def_bits), ("opt_bit", opt_bit), ("rule_ref_bits", rule_ref_bits)))
    slots, per_tok = _as_slots(pattern), tb + 2.0
    n_opt = sum(1 for s in slots if s.optional)
    def_open = sum(1 for s in slots if not s.optional and s.kind in {"slot", "pred", "wh", "clause"})
    raw = enc = 0.0
    with (_SC.scoped_store_cache(store) if store is not None else nullcontext()):
        for ex in matched_examples:
            if isinstance(ex, _Aligned):
                nt, fl, rs = ex.core_n, sum(1 for s in ex.slots if s.kind in {"slot", "pred", "wh", "clause"}), ex.resid
            elif isinstance(ex, ObservedUtterance):
                fr = ex.as_frame()
                txt = strip_pragmatic_wrapper(store, ex.text, ex.lang)[0] if store is not None else ex.text
                nt, fl, rs = len(_WORD_RE.findall(_SC.split_trailing_punct(txt)[0])), sum(1 for a in fr.arguments if not (a.entity.modifiers & int(_G.ModifierFlag.PRO_DROP))) + int(bool(fr.predicate) and any(s.kind == "pred" for s in slots)) + len(fr.sub_clauses), 0
            elif isinstance(ex, int) and not isinstance(ex, bool):
                nt, fl, rs = max(0, int(ex)), def_open, 0
            elif isinstance(ex, str):
                nt, fl, rs = len(_WORD_RE.findall(_SC.split_trailing_punct(normalize_nfc(ex))[0])), def_open, 0
            elif isinstance(ex, Mapping):
                nt, fl, rs = require_strict_int(ex.get("core_token_count", ex.get("token_count", 0)), "core_token_count", minimum=0), require_strict_int(ex.get("filled_open", def_open), "filled_open", minimum=0), require_strict_int(ex.get("residual_tokens", 0), "residual_tokens", minimum=0)
            else:
                raise TypeError(f"Unsupported example type in compute_mdl_gain: {type(ex).__name__}")
            raw += nt * per_tok
            enc += rrb + fl * rb + n_opt * ob + rs * per_tok
    rc = (rbb if slots else 0.0) + sum((ldb * max(1, len((s.text or "").split())) + (ob if s.optional else 0.0)) if s.kind == "literal" else ((4.0 + (ob if s.optional else 0.0)) if s.kind in {"aux", "neg"} else (sdb + (1.5 * ob if s.optional else 0.0))) for s in slots)
    return MdlScore(round(raw, 6), round(enc, 6), round(raw - enc, 6), round(rc, 6), cc, round(raw - enc - rc - lam * cc, 6))

def detect_conflicts(
    pattern: Sequence[CorePatternSlot | Mapping[str, Any]], intent: _G.Intent | str,
    predicate_signature: str | None, all_examples: Sequence[Any], existing_constructions: Sequence[Mapping[str, Any]],
) -> int:
    """Count surface-skeleton collisions (across optional ``?`` instantiations) with incompatible semantics."""
    iname, cmap = _intent(intent).name, _realizable_skeletons(pattern)
    if not cmap:
        return 0
    cpred, n_conf = predicate_signature or "", 0

    def _collides(oi: str, omap: Mapping[tuple[str, ...], set[tuple[str, ...]]], op: str) -> bool:
        return any((cr := cmap.get(sk)) is not None and (oi != iname or bool(cpred and op and cpred != op) or not (cr & oroles)) for sk, oroles in omap.items())

    for ex in all_examples:
        if isinstance(ex, _Aligned):
            n_conf += int(_collides(ex.frame.intent.name, _realizable_skeletons(ex.slots), _pred_fam(ex.frame.predicate)))
        elif isinstance(ex, InducedCandidate):
            n_conf += int(_collides(ex.intent.name, _realizable_skeletons(ex.pattern), _pred_fam(str(ex.frame_template["predicates"][0])) if ex.frame_template.get("predicates") else ""))
        elif isinstance(ex, Mapping):
            opat, oi = _SC.decode_json_field(ex, "pattern", "pattern_json", ()), str(ex.get("intent", "")).upper()
            n_conf += int(bool(oi) and _collides(oi, {tuple(ex["skeleton"]): {tuple(ex["role_signature"]) if "role_signature" in ex else _role_sig(opat)}} if "skeleton" in ex else _realizable_skeletons(opat), str(ex.get("predicate_signature", ""))))
        else:
            raise TypeError(f"Unsupported example type in detect_conflicts: {type(ex).__name__}")
    for cx in existing_constructions:
        if str(cx.get("status", "SEED")).upper() != "REJECTED" and (pt := _row_pat_tmpl(cx))[0]:
            preds = pt[1].get("predicates") or ()
            n_conf += int(_collides(str(cx.get("intent", "")).upper(), _realizable_skeletons(pt[0]), _pred_fam(str(preds[0])) if len(preds) == 1 else ("SPATIAL" if preds and all(p in _SPATIAL for p in preds) else "")))
    return n_conf

class FormulaInducer:
    """Wake–Sleep 3-tier CxG Formula Inducer with Stitch MDL, verification & Dreaming."""

    def __init__(self, store: MemoryStore, cfg: EffectiveConfig | ModelConfig | MemoryConfig | None = None) -> None:
        self.store = store
        self.memory_config = _mem_cfg(store, cfg)
        self._mcfg = cfg if isinstance(cfg, ModelConfig) else getattr(store, "model_config", None) or get_default_model_config()
        self.en_frontend = EnglishSurfaceFrontend(store, model_config=self._mcfg)
        self.vi_frontend = _VS.VietnameseSurfaceFrontend(store, model_config=self._mcfg)
        self.realizer = SurfaceRealizer(store)

    def strip_wrapper(self, text: str, lang: _G.Lang | str) -> tuple[str, tuple[ExtractedWrapper, ...]]:
        """Strip outer pragmatic wrapper particles (Tier 1)."""
        return strip_pragmatic_wrapper(self.store, text, lang)

    def _find_span(self, an: SurfaceAnalysis, toks: list[str], cid: str | None, lit: str | None, used: set[int], lang: _G.Lang, pref: set[_G.PosTag]) -> tuple[int, int] | None:
        hits = [((sp.end - sp.start, int(c.pos in pref), int(c.match_kind == "exact"), -sp.start), (sp.start, sp.end)) for sp in (an.spans if cid else ()) if not any(k in used for k in range(sp.start, sp.end)) for c in sp.candidates if c.concept_id == cid]
        if hits:
            return max(hits, key=lambda x: x[0])[1]
        for fb in (_SC.lookup_surface_generic(self.store, cid, lang, None) if cid else None, lit):
            ps = normalize_nfc(fb).lower().split() if fb else []
            hit = next(((i, i + len(ps)) for i in range(len(toks) - len(ps) + 1) if ps and toks[i : i + len(ps)] == ps and not any(k in used for k in range(i, i + len(ps)))), None)
            if hit is not None:
                return hit
        return None

    def _expand_np(self, s: int, e: int, ent: _F.FrameEntity, an: SurfaceAnalysis, toks: list[str], used: set[int], lang: _G.Lang) -> tuple[int, int]:
        props, dets, mod_demo = set(ent.properties), (_EN_DETS if lang == _G.Lang.EN else _VI_DETS), bool(ent.modifiers & int(_G.ModifierFlag.PROXIMAL | _G.ModifierFlag.DISTAL | _G.ModifierFlag.DEF))
        while s > 0 and (s - 1) not in used:
            lt, to = toks[s - 1], an.tokens[s - 1]
            lc = {c.concept_id for c in to.candidates}
            if not (lt in dets or to.pos_hint == _G.PosTag.DET or (lang == _G.Lang.VI and (lt in _VI_CLFS or to.pos_hint == _G.PosTag.CLF or to.particle_id == int(_SC.ParticleHint.CLASSIFIER))) or (lang == _G.Lang.EN and bool(props & lc)) or bool(ent.quantity and ent.quantity in lc)):
                break
            s -= 1
        while lang == _G.Lang.VI and e < len(toks) and e not in used and (bool(props & {c.concept_id for c in an.tokens[e].candidates}) or (toks[e] in _VI_DEMOS and mod_demo)):
            e += 1
        return s, e

    @staticmethod
    def _classify_marker(i: int, toks: list[str], used: set[int], an: SurfaceAnalysis, placed: list[tuple[int, int, CorePatternSlot]], frame: _F.SemanticFrame, lang: _G.Lang, subj: str | None) -> tuple[CorePatternSlot, int, int]:
        w, n_tok = toks[i], len(toks)
        w2 = f"{w} {toks[i + 1]}" if (i + 1 < n_tok and (i + 1) not in used) else ""
        if lang == _G.Lang.VI:
            if w2 in {"có thể", "nghĩa là"}:
                return (CorePatternSlot("aux", True, aux_type="modal", marker_group="MODAL") if w2 == "có thể" else CorePatternSlot("literal", text=w2)), 2, 0
            if w in _VI_TENSE or w in _VI_NEG_IMP:
                return (CorePatternSlot("aux", True, aux_type="tense_vi", marker_group="TENSE") if w in _VI_TENSE else CorePatternSlot("neg", True, style="vi_dung", marker_group="NEG")), 1, 0
            if w in _VI_NEG:
                return (CorePatternSlot("literal", text="không") if (frame.intent == _G.Intent.ASK_YN and w == "không" and all(_SC.is_punct_token(toks[k]) for k in range(i + 1, n_tok))) else CorePatternSlot("neg", True, style="vi_khong", marker_group="NEG")), 1, 0
            if w == "phải" and i + 1 < n_tok and toks[i + 1] == "là" and (frame.predicate_modifiers & int(_G.ModifierFlag.NEG)):
                return CorePatternSlot("literal", text="phải", requires_role="IS_A", requires_mod="NEG", marker_group="COPULA"), 1, 0
            if w in _VI_MODALS:
                return CorePatternSlot("aux", True, aux_type="modal", marker_group="MODAL"), 1, 0
            if (w == "là" and any(a.role == _G.EdgeType.IS_A for a in frame.arguments)) or (w == "thì" and any(ei == i and s.role == "TOPIC" for _, ei, s in placed)):
                return (CorePatternSlot("literal", text="là", marker_group="COPULA") if w == "là" else CorePatternSlot("literal", text="thì", requires_role="TOPIC", marker_group="TOPIC")), 1, 0
            return CorePatternSlot("literal", text=w), 1, int(an.tokens[i].pos_hint not in _SC.FUNCTION_POS and w not in _VI_FUNC and an.tokens[i].is_oov)
        if w in _EN_BE or w in _EN_MODALS or w in _EN_DO:
            sl = CorePatternSlot("aux", aux_type="be", agree_role=subj, morph_agreement=f"num=agree,agr={subj}" if subj else "num=agree") if w in _EN_BE else (CorePatternSlot("aux", True, aux_type="modal", agree_role=subj) if w in _EN_MODALS else CorePatternSlot("aux", frame.intent == _G.Intent.ASSERT, aux_type="do", agree_role=subj))
            return sl, 1, 0
        if w == "not":
            return CorePatternSlot("neg", True, style="en_not" if any(ei == i and s.kind == "aux" for _, ei, s in placed) else "en_do_not"), 1, 0
        return CorePatternSlot("literal", text=w), 1, int(an.tokens[i].pos_hint not in _SC.FUNCTION_POS and w not in _EN_PREPS and an.tokens[i].is_oov)

    def abstract_utterance(self, utterance: ObservedUtterance) -> tuple[tuple[CorePatternSlot, ...], tuple[ExtractedWrapper, ...], str, int]:
        """Strip wrappers and align one utterance to ``(slots, wrappers, punct, core_tok_count)``."""
        al = self._align(utterance)
        return al.slots, al.wrappers, al.punct, al.core_n

    def _align(self, utt: ObservedUtterance) -> _Aligned:
        frame, lang = utt.as_frame(), utt.lang
        with _SC.scoped_store_cache(self.store):
            core_text, wrappers = strip_pragmatic_wrapper(self.store, utt.text, lang)
            body, punct = _SC.split_trailing_punct(core_text)
            punct = punct or ("?" if frame.intent in {_G.Intent.ASK_WH, _G.Intent.ASK_YN, _G.Intent.CLARIFY} else ("!" if frame.intent == _G.Intent.COMMAND else "."))
            an = (self.vi_frontend if lang == _G.Lang.VI else self.en_frontend).analyze(body)
            toks, used, placed = [t.normalized for t in an.tokens], set(), []
            n_tok, core_n = len(toks), sum(1 for t in an.tokens if not _SC.is_punct_token(t.text))
            subj, cmap, wh_set = next((r for r in _SUBJ if any(a.role.name == r for a in frame.arguments)), None), (_VI_CONN if lang == _G.Lang.VI else _EN_CONN), (_VI_WH if lang == _G.Lang.VI else _EN_WH)
            for sc in frame.sub_clauses:
                for i in range(n_tok):
                    if i in used or _SC.is_punct_token(toks[i]):
                        continue
                    w2 = f"{toks[i]} {toks[i + 1]}" if i + 1 < n_tok else ""
                    hl = 2 if cmap.get(w2) == sc.connector else (1 if cmap.get(toks[i]) == sc.connector else 0)
                    ec = next((j for j in range(i + hl, n_tok) if sc.connector == _G.EdgeType.IF_THEN and toks[j] == ("thì" if lang == _G.Lang.VI else "then")), n_tok) if hl else 0
                    if hl and ec > i + hl:
                        placed += [(i, i + hl, CorePatternSlot("literal", text=w2 if hl == 2 else toks[i], requires_connector=sc.connector.name if sc.connector in _COORD else None)), (i + hl, ec, CorePatternSlot("clause", connector=sc.connector.name))]
                        used.update(range(i, ec))
                        break
            for is_q_pass in (True, False):
                for arg in frame.arguments:
                    ent = arg.entity
                    is_q = ent.is_query or ent.kind == _G.NodeKind.QUERY_VAR
                    if (ent.modifiers & int(_G.ModifierFlag.PRO_DROP)) or is_q != is_q_pass:
                        continue
                    if is_q:
                        hw = next(((i, i + sl, " ".join(toks[i : i + sl])) for i in range(n_tok) for sl in (3, 2, 1) if i + sl <= n_tok and not any(k in used for k in range(i, i + sl)) and " ".join(toks[i : i + sl]) in wh_set), None)
                        if hw:
                            placed.append((hw[0], hw[1], CorePatternSlot("wh", role=arg.role.name, text=hw[2])))
                            used.update(range(hw[0], hw[1]))
                    else:
                        is_adj, is_cl = arg.role == _G.EdgeType.HAS_PROP or ent.kind == _G.NodeKind.PROPERTY, frame.intent == _G.Intent.TEACH_WORD and arg.role in {_G.EdgeType.THEME, _G.EdgeType.TRANSLATION_OF}
                        sp = self._find_span(an, toks, ent.concept_id, ent.literal_value, used, lang, {_G.PosTag.ADJ} if is_adj else {_G.PosTag.NOUN, _G.PosTag.PROPN, _G.PosTag.PRON, _G.PosTag.NUM})
                        if sp:
                            si, ei = sp if (is_adj or is_cl) else self._expand_np(sp[0], sp[1], ent, an, toks, used, lang)
                            ps = "CONCEPT" if is_cl else ("ADJ" if is_adj else "NP")
                            placed.append((si, ei, CorePatternSlot("slot", role=arg.role.name, pos=ps, classifier="auto" if (lang == _G.Lang.VI and ps == "NP") else "none", morph_agreement="num=agree" if (lang == _G.Lang.EN and ps == "NP" and arg.role.name == subj) else None)))
                            used.update(range(si, ei))
            if frame.predicate and frame.predicate not in {"CONCEPT:be", "CONCEPT:exist"}:
                is_sp = frame.predicate in _SPATIAL
                psp = self._find_span(an, toks, frame.predicate, None, used, lang, {_G.PosTag.ADP} if is_sp else {_G.PosTag.VERB, _G.PosTag.ADJ})
                if psp:
                    ps, pe = psp
                    if lang == _G.Lang.VI and is_sp and pe - ps >= 2 and toks[ps] == "ở":
                        placed.append((ps, ps + 1, CorePatternSlot("literal", text="ở")))
                        ps += 1
                    bf = lang == _G.Lang.EN and (frame.intent == _G.Intent.COMMAND or any(toks[k] in (_EN_DO | _EN_MODALS) for k in range(ps) if k not in used))
                    agr = None if (is_sp or lang == _G.Lang.VI or bf) else subj
                    placed.append((ps, pe, CorePatternSlot("pred", pos="PREP" if is_sp else "VERB", agree_role=agr, form="bare" if (is_sp or lang == _G.Lang.VI) else ("base" if bf else "finite"), morph_agreement=(f"tense=T,agr={agr}" if agr else "form=base") if (not is_sp and lang == _G.Lang.EN) else None)))
                    used.update(range(psp[0], pe))
            i = resid = 0
            while i < n_tok:
                if i in used or _SC.is_punct_token(toks[i]):
                    i += 1
                    continue
                sl, step, dr = self._classify_marker(i, toks, used, an, placed, frame, lang, subj)
                placed.append((i, i + step, sl))
                i, resid = i + step, resid + dr
            clean: list[CorePatternSlot] = []
            for _, _, sl in sorted(placed, key=lambda x: (x[0], x[1])):
                if sl.kind == "aux" and sl.aux_type == "tense_vi" and clean and clean[-1].kind == "aux" and clean[-1].aux_type == "tense_vi":
                    continue
                if lang == _G.Lang.EN and frame.intent in {_G.Intent.ASSERT, _G.Intent.COMMAND} and sl.kind == "neg" and clean and clean[-1].kind == "aux" and clean[-1].aux_type == "do":
                    clean[-1] = CorePatternSlot("neg", True, style="en_do_not", agree_role=subj)
                    continue
                clean.append(sl)
        return _Aligned(utt, frame, core_text, punct, wrappers, tuple(clean), core_n, resid)

    @staticmethod
    def _group_key(al: _Aligned) -> tuple[Any, ...]:
        core: list[tuple[Any, ...]] = []
        for s in al.slots:
            if (s.kind == "aux" and s.aux_type in {"tense_vi", "modal"}) or s.kind == "neg" or (s.kind == "slot" and s.role == "TOPIC") or (s.kind == "literal" and (s.requires_role == "TOPIC" or ((s.text or "").lower() == "phải" and s.requires_mod == "NEG"))):
                continue
            if s.kind == "slot" and s.role in _SUBJ:
                if any(it[0] in {"pred", "wh", "slot"} for it in core):
                    core.append(("slot", s.role))
                continue
            core.append(s.align_key())
        return (al.utt.lang.name, al.frame.intent.name, _pred_fam(al.frame.predicate), tuple(core))

    @staticmethod
    def _build_template(lang: _G.Lang, intent: _G.Intent, pat: tuple[CorePatternSlot, ...], grp: Sequence[_Aligned], *, store_raw_examples: bool = False) -> dict[str, Any]:
        req = list(dict.fromkeys(s.role for s in pat if s.kind in {"slot", "wh"} and s.role and not s.optional))
        opt = list(dict.fromkeys(s.role for s in pat if s.kind in {"slot", "wh"} and s.role and s.optional and s.role not in req))
        preds = sorted({a.frame.predicate for a in grp if a.frame.predicate})
        punct = Counter(a.punct for a in grp if a.punct).most_common(1)[0][0] if grp else ("?" if intent in {_G.Intent.ASK_WH, _G.Intent.ASK_YN} else ".")
        return {"required_roles": req, "optional_roles": opt, "predicates": [] if (preds and _pred_fam(preds[0]) == "ACTION" and len(preds) >= 2) else preds, "connectors": sorted({s.connector for s in pat if s.kind == "clause" and s.connector}), "punctuation": punct, ("example_vi" if lang == _G.Lang.VI else "example_en"): (grp[0].core_text if (store_raw_examples and grp) else "")}

    def induce_candidates(self, examples: Sequence[ObservedUtterance], *, persist: bool = True, lambda_amb: float = 10.0, skip_duplicates: bool = True, created_tick: int = 0, store_raw_examples: bool = False) -> InductionResult:
        """Induce 3-tier CxG candidates with Stitch MDL scoring (STRICTLY ``status='CANDIDATE'``)."""
        keep_raw = parse_bool(store_raw_examples, "store_raw_examples")
        min_c = int(self.memory_config.formula_induction_min_count)
        lam = require_finite_float(lambda_amb, "lambda_amb", minimum=0.0)
        tick = require_strict_int(created_tick, "created_tick")
        groups: dict[tuple[Any, ...], list[_Aligned]] = defaultdict(list)
        by_lang: dict[str, list[_Aligned]] = defaultdict(list)
        for ex in examples:
            al = self._align(ex)
            groups[self._group_key(al)].append(al)
            by_lang[al.utt.lang.name].append(al)
        admitted, rejected = [], []
        with _SC.scoped_store_cache(self.store):
            exist = {ln: self.store.get_constructions(lang=ln, status=("SEED", "VERIFIED")) for ln in ("EN", "VI")}
            ekeys = {(ln, _canon_key(str(r["intent"]), _row_pat_tmpl(r)[0])) for ln, rows in exist.items() for r in rows}
            if skip_duplicates:
                ekeys |= {(str(r["lang"]).upper(), _canon_key(str(r["intent"]), _row_pat_tmpl(r)[0])) for r in self.store.list_induction_candidates(status=("CANDIDATE", "VERIFIED"))}
            with (self.store.transaction() if persist else nullcontext()):
                for gkey, grp in sorted(groups.items(), key=lambda kv: (-len(kv[1]), str(kv[0]))):
                    lang, intent = grp[0].utt.lang, grp[0].frame.intent
                    pat = merge_slot_sequences([a.slots for a in grp])
                    tmpl = self._build_template(lang, intent, pat, grp, store_raw_examples=keep_raw)
                    wraps = tuple(sorted({w.wrapper_id for a in grp for w in a.wrappers}))
                    sents = tuple(a.utt.text for a in grp) if keep_raw else ()
                    confs = detect_conflicts(pat, intent, gkey[2], by_lang[lang.name], exist[lang.name])
                    mdl, pk = compute_mdl_gain(grp, pat, conflict_count=confs, lambda_amb=lam), (lang.name, _canon_key(intent.name, pat))
                    why = "empty_pattern" if not pat else ("below_min_count" if len(grp) < min_c else ("surface_conflict" if confs > 0 else ("duplicate_existing" if (skip_duplicates and pk in ekeys) else ("non_positive_mdl" if mdl.delta_l <= 0.0 else None))))
                    if why is not None:
                        rejected.append(RejectedCandidate(lang, intent, pat, tmpl, len(grp), mdl, why, sents, wraps))
                        continue
                    ekeys.add(pk)
                    cid = self.store.add_induction_candidate(lang.name, intent.name, [s.to_realizer_dict() for s in pat], frame_template=tmpl, match_count=len(grp), conflicts=0, mdl_gain=mdl.delta_l, sample_sentences=(sents[:10] if keep_raw else []), status="CANDIDATE", created_tick=tick) if persist else None
                    admitted.append(InducedCandidate(cid, lang, intent, pat, tmpl, len(grp), mdl, wraps, sents, status="CANDIDATE"))
        return InductionResult(tuple(admitted), tuple(rejected), len(examples))

    def _pools(self, lang: _G.Lang) -> tuple[dict[str, list[str]], dict[str, str | None], list[str]]:
        by_onto: dict[str, list[str]] = defaultdict(list)
        parents: dict[str, str | None] = {}
        for r in self.store.list_concepts(status=("SEED", "VERIFIED")):
            cid, onto = str(r["concept_id"]), str(r["onto_type"]).upper()
            if cid not in _SKIP_CIDS and not cid.startswith("FUNC:"):
                parents[cid] = str(r["parent_id"]) if r.get("parent_id") else None
                if _SC.lookup_surface_generic(self.store, cid, lang, "VERB" if onto == "EVENT" else ("ADJ" if onto in {"COLOR", "SIZE", "STATE", "PROPERTY"} else "NOUN")) is not None:
                    by_onto[onto].append(cid)
        return {k: sorted(v) for k, v in by_onto.items()}, parents, sorted(by_onto.get("EVENT", ()))

    @staticmethod
    def _pick(role: str, by_onto: Mapping[str, list[str]], rng: random.Random, excl: set[str]) -> str | None:
        ontos = _ROLE_ONTO.get(role, ("OBJECT", "ANIMAL", "FOOD", "CONTAINER", "LOCATION"))
        pool = [c for o in ontos for c in by_onto.get(o, ()) if c not in excl] or [c for o in ontos for c in by_onto.get(o, ())] or [c for o, cs in sorted(by_onto.items()) if o not in {"EVENT", "RELATION", "FUNCTION", "ROOT"} for c in cs]
        return rng.choice(pool) if pool else None

    def _synth_frame(self, lang: _G.Lang, intent: _G.Intent, pat: tuple[CorePatternSlot, ...], tmpl: Mapping[str, Any], by_onto: Mapping[str, list[str]], parents: Mapping[str, str | None], verbs: Sequence[str], rng: random.Random) -> _F.SemanticFrame | None:
        pl = [str(p) for p in (tmpl.get("predicates") or ()) if p]
        hp, hv = any(s.kind == "pred" and (s.pos or "").upper() == "PREP" for s in pat), any(s.kind == "pred" and (s.pos or "VERB").upper() == "VERB" for s in pat)
        pred = rng.choice([p for p in pl if p in _REL or _SC.lookup_surface_generic(self.store, p, lang, "ADP" if p in _SPATIAL else "VERB")] or pl) if pl else (rng.choice(sorted(_SPATIAL)) if hp else (rng.choice(verbs) if (hv and verbs) else ("CONCEPT:be" if any(s.kind == "slot" and s.role in {"IS_A", "HAS_PROP", "VALUE"} for s in pat) else None)))
        pm = int(_G.ModifierFlag.IMPERATIVE) if intent == _G.Intent.COMMAND else int(rng.choice((_G.ModifierFlag.PRES, _G.ModifierFlag.PAST, _G.ModifierFlag.FUT, _G.ModifierFlag.PROG)) if any(s.kind == "aux" and s.aux_type == "tense_vi" for s in pat) else (rng.choice((_G.ModifierFlag.PRES, _G.ModifierFlag.PAST)) if (lang == _G.Lang.EN and hv and intent == _G.Intent.ASSERT) else _G.ModifierFlag.PRES))
        pm |= int(_G.ModifierFlag.NEG) if any(s.kind == "neg" for s in pat) and rng.random() < 0.25 else 0
        used, seen, args, theme, wh_r = set(), set(), [], None, {s.role for s in pat if s.kind == "wh" and s.role}
        for s in pat:
            if s.kind not in {"slot", "wh"} or not s.role or s.role in seen or (s.optional and s.role not in wh_r and rng.random() < 0.5):
                continue
            if s.role not in _G.EdgeType.__members__:
                return None
            seen.add(s.role)
            if s.kind == "wh":
                args.append(_F.FrameArgument(_G.EdgeType[s.role], _F.FrameEntity(None, _G.NodeKind.QUERY_VAR, is_query=True)))
                continue
            par = parents.get(theme) if (s.role == "IS_A" and theme) else None
            cid = par if (par and par not in _SKIP_CIDS and _SC.lookup_surface_generic(self.store, par, lang, "NOUN")) else self._pick(s.role, by_onto, rng, used)
            if cid is None:
                return None
            used.add(cid)
            theme, pu = (cid if s.role == "THEME" else theme), (s.pos or "NP").upper()
            args.append(_F.FrameArgument(_G.EdgeType[s.role], _F.FrameEntity(cid, _G.NodeKind.PROPERTY if pu == "ADJ" else (_G.NodeKind.QUANTITY if s.role == "QUANTITY" else _G.NodeKind.ENTITY), 0 if pu in {"ADJ", "CONCEPT"} else int(rng.choice((_G.ModifierFlag.DEF, _G.ModifierFlag.INDEF))))))
        subs = [_F.SubClause(_G.EdgeType[s.connector], _F.SemanticFrame(_G.Intent.ASSERT, "CONCEPT:be", int(_G.ModifierFlag.PRES), arguments=(_F.FrameArgument(_G.EdgeType.THEME, _F.FrameEntity(st, _G.NodeKind.ENTITY, int(_G.ModifierFlag.DEF))), _F.FrameArgument(_G.EdgeType.HAS_PROP, _F.FrameEntity(sp, _G.NodeKind.PROPERTY, 0))), target_lang=lang)) for s in pat if s.kind == "clause" and s.connector in _G.EdgeType.__members__ and (not s.optional or rng.random() < 0.5) and (st := self._pick("THEME", by_onto, rng, used)) and (sp := self._pick("HAS_PROP", by_onto, rng, used))]
        return None if (not args and not pred and not any(s.kind == "literal" for s in pat)) else _F.SemanticFrame(intent, pred, pm, arguments=tuple(args), sub_clauses=tuple(subs), target_lang=lang)

    @staticmethod
    def _tok_seq_at(toks: Sequence[str], sub: Sequence[str], start: int) -> tuple[int, int] | None:
        m, sl = len(sub), list(sub)
        return next(((i, i + m) for i in range(start, len(toks) - m + 1) if list(toks[i : i + m]) == sl), None) if m else None

    def _cid_span_at(self, an: SurfaceAnalysis, toks: Sequence[str], cid: str, lang: _G.Lang, pos_pref: str | None, start: int) -> tuple[int, int] | None:
        if hits := [(sp.start, -sp.end, sp.end) for sp in an.spans if sp.start >= start and any(c.concept_id == cid for c in sp.candidates)]:
            b = min(hits)
            return b[0], b[2]
        if (th := next(((k, k + 1) for k in range(start, len(an.tokens)) if any(c.concept_id == cid for c in an.tokens[k].candidates)), None)) is not None:
            return th
        sf = _SC.lookup_surface_generic(self.store, cid, lang, pos_pref)
        return self._tok_seq_at(toks, _WORD_RE.findall(normalize_nfc(sf).lower()) or normalize_nfc(sf).lower().split(), start) if sf else None

    def _check_en_agr(self, frame: _F.SemanticFrame, toks: Sequence[str], role_ent: Mapping[str, _F.FrameEntity], role_spans: Mapping[str, tuple[int, int]], pred_hit: tuple[CorePatternSlot, tuple[int, int]] | None, be_hits: Sequence[tuple[CorePatternSlot, int]]) -> bool:
        pm = frame.predicate_modifiers
        if frame.intent not in {_G.Intent.ASSERT, _G.Intent.ASK_WH, _G.Intent.ASK_YN} or (pm & int(_G.ModifierFlag.PAST | _G.ModifierFlag.FUT | _G.ModifierFlag.IMPERATIVE)):
            return True
        def _cat(s: CorePatternSlot) -> str | None:
            m = re.search(r"agr=([A-Z_]+)", s.morph_agreement or "")
            role = s.agree_role or (m.group(1) if m else (next((r for r in _SUBJ if r in role_ent), None) if "num=agree" in (s.morph_agreement or "") else None))
            ent = role_ent.get(role or "")
            if ent is None:
                return None
            sp = role_spans.get(role or "")
            st = set(toks[sp[0] : sp[1]]) if sp else set()
            return "1sg" if "i" in st else ("pl" if (st & {"you", "we", "they"} or bool(ent.modifiers & int(_G.ModifierFlag.PLURAL)) or (bool(ent.quantity) and _SC.is_plural_quantity(ent.quantity))) else "3sg")
        be_exp = {"1sg": "am", "pl": "are", "3sg": "is"}
        if any((cat := _cat(bs)) and toks[bi] != be_exp[cat] for bs, bi in be_hits if not any(toks[k] in _EN_MODALS for k in range(bi))):
            return False
        if pred_hit is not None and not (pm & int(_G.ModifierFlag.NEG | _G.ModifierFlag.PROG | _G.ModifierFlag.PERF | _G.ModifierFlag.PASSIVE | _G.ModifierFlag.CAN | _G.ModifierFlag.MUST | _G.ModifierFlag.SHOULD)):
            ps, (vs, _) = pred_hit
            if (ps.pos or "VERB").upper() == "VERB" and ps.form == "finite" and not any(toks[k] in (_EN_MODALS | _EN_DO) for k in range(vs)):
                sf = _SC.lookup_surface_generic(self.store, frame.predicate or "", _G.Lang.EN, "VERB") if frame.predicate else None
                base = (_WORD_RE.findall(normalize_nfc(sf).lower()) or [""])[0] if sf else ""
                if (cat := _cat(ps)) and base:
                    vt = toks[vs]
                    return (vt == be_exp[cat]) if base == "be" else ((vt == ("has" if cat == "3sg" else "have")) if base == "have" else ((vt != base) if cat == "3sg" else (vt == base)))
        return True

    def _check_rt(self, frame: _F.SemanticFrame, text: str, lang: _G.Lang, pat: tuple[CorePatternSlot, ...], tmpl: Mapping[str, Any]) -> bool:
        punct = str(tmpl.get("punctuation") or "").strip()
        if not _text_clean(text) or (punct and not text.rstrip().endswith(punct)):
            return False
        an = (self.vi_frontend if lang == _G.Lang.VI else self.en_frontend).analyze(_SC.split_trailing_punct(text)[0])
        toks = [t.normalized for t in an.tokens]
        arg_q: dict[str, list[_F.FrameEntity]] = defaultdict(list)
        for a in frame.arguments:
            if not (a.entity.modifiers & int(_G.ModifierFlag.PRO_DROP)):
                arg_q[a.role.name].append(a.entity)
        role_ent, fr, fc, wh_set = {r: es[0] for r, es in arg_q.items()}, set(arg_q), {sc.connector.name for sc in frame.sub_clauses}, (_VI_WH if lang == _G.Lang.VI else _EN_WH)
        cur, role_spans, pred_hit, be_hits = 0, {}, None, []
        pm = int(frame.predicate_modifiers)
        want_neg = bool(pm & int(_G.ModifierFlag.NEG))
        neg_set = (_VI_NEG | _VI_NEG_IMP) if lang == _G.Lang.VI else frozenset({"not", "cannot", "never"})
        modal_groups: tuple[tuple[_G.ModifierFlag, frozenset[str]], ...] = (
            (_G.ModifierFlag.CAN, frozenset({"có thể"}) if lang == _G.Lang.VI else frozenset({"can", "could", "cannot", "can't", "couldn't"})),
            (_G.ModifierFlag.MUST, frozenset({"phải", "cần"}) if lang == _G.Lang.VI else frozenset({"must", "mustn't"})),
            (_G.ModifierFlag.SHOULD, frozenset({"nên"}) if lang == _G.Lang.VI else frozenset({"should", "shouldn't"})),
        )
        vi_tense_groups: tuple[tuple[_G.ModifierFlag, frozenset[str]], ...] = (
            (_G.ModifierFlag.PAST, frozenset({"đã", "vừa", "mới", "chưa"}) if want_neg else frozenset({"đã", "vừa", "mới"})),
            (_G.ModifierFlag.PERF, frozenset({"đã", "chưa"}) if want_neg else frozenset({"đã"})),
            (_G.ModifierFlag.PROG, frozenset({"đang"})),
            (_G.ModifierFlag.FUT, frozenset({"sẽ", "sắp"})),
        )
        main_end = len(toks)
        for s in pat:
            k = s.kind.lower()
            if k == "literal" and (s.text or "").strip() and not ((s.requires_role and s.requires_role not in fr) or (s.requires_connector and s.requires_connector not in fc) or (s.requires_mod and s.requires_mod in _G.ModifierFlag.__members__ and not (pm & int(_G.ModifierFlag[s.requires_mod])))):
                hit = self._tok_seq_at(toks, _WORD_RE.findall(normalize_nfc(s.text).lower()) or normalize_nfc(s.text).lower().split(), cur)
                if hit is None and not s.optional:
                    return False
                cur = hit[1] if (hit is not None and (not s.optional or (s.requires_role and s.requires_role in fr))) else cur
            elif k == "slot" and s.role:
                if not (q := arg_q.get(s.role)):
                    if not s.optional:
                        return False
                elif (ent := q.pop(0)).concept_id and not ent.is_query and ent.kind != _G.NodeKind.QUERY_VAR:
                    if (hit := self._cid_span_at(an, toks, ent.concept_id, lang, "ADJ" if (s.pos or "").upper() == "ADJ" else None, cur)) is None:
                        return False
                    role_spans[s.role], cur = hit, hit[1]
            elif k == "pred" and frame.predicate and frame.predicate not in {"CONCEPT:be", "CONCEPT:exist"}:
                if (hit := self._cid_span_at(an, toks, frame.predicate, lang, "ADP" if frame.predicate in _SPATIAL else "VERB", cur)) is None:
                    if not s.optional:
                        return False
                else:
                    pred_hit, cur = (s, hit), hit[1]
            elif k == "neg":
                if want_neg:
                    ni = next((i for i in range(cur, len(toks)) if toks[i] in neg_set or (lang == _G.Lang.EN and toks[i].endswith("n't"))), None)
                    if ni is None:
                        return False
                    cur = ni + 1
            elif k == "aux" and lang == _G.Lang.EN and s.aux_type == "be":
                if (bi := next((i for i in range(cur, len(toks)) if toks[i] in _EN_BE), None)) is None:
                    if not s.optional:
                        return False
                else:
                    be_hits.append((s, bi))
                    cur = bi + 1
            elif k == "aux" and lang == _G.Lang.EN and s.aux_type == "do":
                di = next((i for i in range(cur, len(toks)) if toks[i] in _EN_DO or toks[i] in {"don't", "doesn't", "didn't"}), None)
                if di is None:
                    if not s.optional:
                        return False
                else:
                    cur = di + 1
            elif k == "aux" and s.aux_type == "modal":
                req_m = [words for flg, words in modal_groups if pm & int(flg)]
                if req_m:
                    mh = next(
                        ((i, i + sl) for i in range(cur, len(toks)) for sl in (2, 1) if i + sl <= len(toks) and " ".join(toks[i : i + sl]) in req_m[0]),
                        None,
                    )
                    if mh is None:
                        return False
                    cur = mh[1]
                elif not s.optional:
                    return False
            elif k == "aux" and lang == _G.Lang.VI and s.aux_type == "tense_vi":
                req_t = [words for flg, words in vi_tense_groups if pm & int(flg)]
                if req_t:
                    ti = next((i for i in range(cur, len(toks)) if toks[i] in req_t[0]), None)
                    if ti is None:
                        return False
                    cur = ti + 1
                elif not s.optional:
                    return False
            elif k == "wh" and s.role and arg_q.get(s.role):
                arg_q[s.role].pop(0)
                aw = wh_set | ({normalize_nfc(s.text).lower()} if (s.text or "").strip() else set())
                if (hw := next(((i, i + sl) for i in range(cur, len(toks)) for sl in (3, 2, 1) if i + sl <= len(toks) and " ".join(toks[i : i + sl]) in aw), None)) is None:
                    if not s.optional:
                        return False
                else:
                    cur = hw[1]
            elif k == "clause" and s.connector and s.connector in fc:
                if cur >= len(toks):
                    return False
                main_end = min(main_end, cur)
        lit_toks = {w for s in pat if s.kind.lower() == "literal" and not s.requires_mod for w in _WORD_RE.findall(normalize_nfc(s.text or "").lower())}
        def _in_role(idx: int) -> bool:
            return any(a <= idx < b for a, b in role_spans.values())
        has_neg = any(
            (toks[i] in neg_set or (lang == _G.Lang.EN and toks[i].endswith("n't")))
            and toks[i] not in lit_toks
            and not (lang == _G.Lang.VI and frame.intent == _G.Intent.ASK_YN and i == main_end - 1 and toks[i] in {"không", "chưa"})
            for i in range(main_end)
            if not _in_role(i)
        )
        if has_neg != want_neg:
            return False
        def _has_phrase(words: frozenset[str], *, skip_vi_phai_la: bool = False) -> bool:
            for i in range(main_end):
                if _in_role(i):
                    continue
                for sl in (2, 1):
                    if i + sl > main_end:
                        continue
                    if any(_in_role(j) for j in range(i, i + sl)):
                        continue
                    ph = " ".join(toks[i : i + sl])
                    if ph not in words or (sl == 1 and ph in lit_toks):
                        continue
                    if skip_vi_phai_la and want_neg and ph == "phải" and i + 1 < main_end and toks[i + 1] == "là":
                        continue
                    return True
            return False
        for flg, words in modal_groups:
            want_m = bool(pm & int(flg))
            if _has_phrase(words, skip_vi_phai_la=(lang == _G.Lang.VI and flg == _G.ModifierFlag.MUST)) != want_m:
                return False
        fut_words = frozenset({"sẽ", "sắp"}) if lang == _G.Lang.VI else frozenset({"will", "would", "won't", "wouldn't"})
        if bool(pm & int(_G.ModifierFlag.FUT)) != _has_phrase(fut_words):
            return False
        if lang == _G.Lang.VI:
            has_tense_slot = any(s.kind.lower() == "aux" and s.aux_type == "tense_vi" for s in pat)
            if has_tense_slot:
                for flg, words in vi_tense_groups:
                    if flg == _G.ModifierFlag.FUT:
                        continue
                    if (pm & int(flg)) and not _has_phrase(words):
                        return False
                if not (pm & int(_G.ModifierFlag.PAST | _G.ModifierFlag.PERF | _G.ModifierFlag.PROG | _G.ModifierFlag.FUT)):
                    if _has_phrase(_VI_TENSE):
                        return False
        return True if lang != _G.Lang.EN else self._check_en_agr(frame, toks, role_ent, role_spans, pred_hit, be_hits)

    def _rollback_cx(self, ci: int, cx_id: str, prev_st: str, tick: int) -> None:
        with self.store.transaction():
            self.store.conn.execute("DELETE FROM main.constructions WHERE construction_id = ?", (cx_id,))
            self.store.conn.execute("UPDATE main.induction_candidates SET status = ?, promoted_construction_id = NULL, updated_tick = ? WHERE candidate_id = ?", (prev_st, tick, ci))
        _SC.clear_store_cache(self.store)

    def _realize_valid(self, fr: _F.SemanticFrame, lang: _G.Lang, cx: Mapping[str, Any], wids: tuple[str, ...] = ()) -> tuple[_G.BinGraph, str] | None:
        try:
            gr = fr.to_bin_graph()
            _G.validate_bin_graph(gr, max_entity_slots=self._mcfg.structure.max_entity_slots)
            return gr, self.realizer.realize(fr, lang=lang, construction=cx, wrapper_ids=wids or None, attach_wrappers=bool(wids))
        except (ValueError, LookupError, KeyError):
            return None

    def verify_candidate(self, candidate_id: int, *, num_samples: int | None = None, min_accuracy: float | None = None, seed: int = 42, promote_on_pass: bool = False, force: bool = False, regression_eval_fn: Callable[..., float] | None = None, baseline_score: float | None = None, construction_id: str | None = None, name: str | None = None, updated_tick: int = 0) -> VerificationReport:
        """Run round-trip verification + optional opt-in promotion & regression gate (auto-rollback if drop > max_drop)."""
        if not isinstance(promote_on_pass, bool):
            raise TypeError(f"promote_on_pass must be a bool, got {type(promote_on_pass).__name__}")
        if not isinstance(force, bool):
            raise TypeError(f"force must be a bool, got {type(force).__name__}")
        ci, tick = require_strict_int(candidate_id, "candidate_id"), require_strict_int(updated_tick, "updated_tick")
        if baseline_score is not None:
            require_finite_float(baseline_score, "baseline_score")
        row = next((r for r in self.store.list_induction_candidates(status=("CANDIDATE", "VERIFIED", "REJECTED")) if int(r["candidate_id"]) == ci), None)
        if row is None:
            raise KeyError(f"Induction candidate {candidate_id} not found")
        prev = str(row["status"]).upper()
        if prev in {"VERIFIED", "REJECTED"}:
            ra = (1.0 if row.get("roundtrip_acc") is None else float(row["roundtrip_acc"])) if prev == "VERIFIED" else 0.0
            rs = (0 if row.get("roundtrip_samples") is None else int(row["roundtrip_samples"])) if prev == "VERIFIED" else 0
            return VerificationReport(ci, prev == "VERIFIED", ra, rs, round(ra * rs), None, "already_verified" if prev == "VERIFIED" else "candidate_rejected", row.get("promoted_construction_id") if prev == "VERIFIED" else None)
        tn = require_strict_int(self.memory_config.formula_auto_verify_samples if num_samples is None else num_samples, "num_samples", minimum=1)
        req = require_finite_float(self.memory_config.formula_auto_verify_accuracy if min_accuracy is None else min_accuracy, "min_accuracy", minimum=0.0, maximum=1.0)
        lang, intent = _lang(str(row["lang"])), _intent(str(row["intent"]))
        pat, tmpl = _row_pat_tmpl(row)
        cand_cx = {"construction_id": f"CAND_{ci}", "lang": lang.name, "intent": intent.name, "pattern": [s.to_realizer_dict() for s in pat], "frame_template": tmpl, "status": "CANDIDATE", "priority": 1.0}
        rng, tested, passed = random.Random(seed), 0, 0
        with _SC.scoped_store_cache(self.store):
            pools = self._pools(lang) if pat else None
            for _ in range(tn if pools else 0):
                fr = self._synth_frame(lang, intent, pat, tmpl, *pools, rng)
                if fr is not None:
                    tested += 1
                    rz = self._realize_valid(fr, lang, cand_cx)
                    passed += int(rz is not None and self._check_rt(fr, rz[1], lang, pat, tmpl))
        acc = (passed / tested) if tested > 0 else 0.0
        with self.store.transaction():
            self.store.conn.execute("UPDATE main.induction_candidates SET roundtrip_acc = ?, roundtrip_samples = ?, updated_tick = ? WHERE candidate_id = ?", (acc, tested, tick, ci))
        fail = "below_min_count" if int(row["match_count"]) < int(self.memory_config.formula_induction_min_count) else ("non_positive_mdl" if float(row["mdl_gain"]) <= 0.0 else ("surface_conflict" if int(row["conflicts"]) != 0 else ("below_roundtrip_accuracy" if (tested < tn or acc < req) else ("passed_not_promoted" if not promote_on_pass else None))))
        if fail is not None:
            return VerificationReport(ci, False, acc, tested, passed, None, fail)
        base_sc = require_finite_float(baseline_score, "baseline_score") if baseline_score is not None else (_eval_reg(regression_eval_fn, self.store) if regression_eval_fn is not None else None)
        cx_id = self.store.verify_induction_candidate(ci, construction_id=construction_id, name=name, force=force, updated_tick=tick)
        _SC.clear_store_cache(self.store)
        drop: float | None = None
        if regression_eval_fn is not None and base_sc is not None:
            try:
                drop = base_sc - _eval_reg(regression_eval_fn, self.store)
            except BaseException:
                self._rollback_cx(ci, cx_id, prev, tick)
                raise
            md = float(self.memory_config.regression_max_drop)
            if drop > md + 1e-12:
                self._rollback_cx(ci, cx_id, prev, tick)
                return VerificationReport(ci, False, acc, tested, passed, drop, f"regression_rollback({drop:.4f}>{md:.4f})")
        return VerificationReport(ci, True, acc, tested, passed, drop, "promoted", cx_id)

    def approve_candidate(self, candidate_id: int, *, construction_id: str | None = None, name: str | None = None, force: bool = True, updated_tick: int = 0) -> str:
        """Manually approve a candidate (``/approve <id>``) atomically into ``constructions``."""
        with self.store.transaction():
            cid = self.store.verify_induction_candidate(require_strict_int(candidate_id, "candidate_id"), construction_id=construction_id, name=name, force=force, updated_tick=require_strict_int(updated_tick, "updated_tick"))
        _SC.clear_store_cache(self.store)
        return cid

    def reject_candidate(self, candidate_id: int, *, updated_tick: int = 0) -> None:
        """Mark an unverified candidate as ``REJECTED`` (``/reject <id>``)."""
        with self.store.transaction():
            self.store.reject_induction_candidate(require_strict_int(candidate_id, "candidate_id"), updated_tick=require_strict_int(updated_tick, "updated_tick"))

    def list_candidates(self, *, status: str | Sequence[str] | None = None, lang: _G.Lang | str | None = None, intent: _G.Intent | str | None = None) -> list[dict[str, Any]]:
        """List candidate rows from SQLite ordered by ``mdl_gain DESC, candidate_id ASC``."""
        return self.store.list_induction_candidates(status=status, lang=_lang(lang).name if lang is not None else None, intent=_intent(intent).name if intent is not None else None)

    def dream_examples(self, lang: _G.Lang | str | None = None, *, count: int = 16, statuses: str | Sequence[str] = ("VERIFIED",), include_seed_fallback: bool = False, seed: int = 42, attach_wrappers: bool = False, track_usage: bool = True) -> list[DreamedExample]:
        """DreamCoder synthetic generation from verified constructions in ``store``."""
        cnt = require_strict_int(count, "count", minimum=0)
        st, lf, rng, out, usage = ((statuses,) if isinstance(statuses, str) else tuple(statuses)), (_lang(lang).name if lang is not None else None), random.Random(seed), [], Counter()
        with _SC.scoped_store_cache(self.store):
            rows = (self.store.get_constructions(lang=lf, status=st) or (self.store.get_constructions(lang=lf, status=tuple(dict.fromkeys((*st, "SEED")))) if include_seed_fallback else [])) if cnt else []
            pools, wraps = {}, {}
            for att in range(max(cnt * 6, len(rows) * 4) if rows else 0):
                if len(out) >= cnt:
                    break
                cx = rows[att] if att < len(rows) else rng.choice(rows)
                cx_id, cx_lang, iname = str(cx["construction_id"]), _lang(str(cx["lang"])), str(cx["intent"]).upper()
                pat, tmpl = _row_pat_tmpl(cx)
                if not pat or iname not in _G.Intent.__members__:
                    continue
                if cx_lang not in pools:
                    pools[cx_lang] = self._pools(cx_lang)
                fr = self._synth_frame(cx_lang, _G.Intent[iname], pat, tmpl, *pools[cx_lang], rng)
                if fr is None:
                    continue
                if attach_wrappers and cx_lang.name not in wraps:
                    wraps[cx_lang.name] = [w for w in self.store.get_pragmatic_wrappers(lang=cx_lang.name) if str(w.get("status", "SEED")).upper() != "REJECTED"]
                compat = [str(w["wrapper_id"]) for w in wraps.get(cx_lang.name, ()) if not (al := _SC.decode_json_field(w, "allowed_intents", "allowed_intents_json", ())) or iname in al] if attach_wrappers else ()
                wids = (rng.choice(compat),) if compat else ()
                rz = self._realize_valid(fr, cx_lang, cx, wids)
                if rz is not None and _text_clean(rz[1]):
                    out.append(DreamedExample(rz[1], cx_lang, fr, rz[0], cx_id, wids))
                    usage[cx_id] += 1
        if track_usage and usage:
            with self.store.transaction():
                for cx_id, d in usage.items():
                    self.store.increment_construction_usage(cx_id, delta=d)
        return out

__all__ = [
    "CorePatternSlot", "DreamedExample", "FormulaInducer", "InducedCandidate", "InductionResult",
    "MdlScore", "ObservedUtterance", "RejectedCandidate", "VerificationReport",
    "compute_mdl_gain", "detect_conflicts", "merge_slot_sequences", "strip_pragmatic_wrapper", "surface_skeleton",
]
