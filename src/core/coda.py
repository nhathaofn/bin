"""Coda output modules: unified closed output vocab, XGrammar-style schema mask,
VerifierHead, causal Pointer-Generator decoder, and procedural ConstructionScorer.

Implements `docs/AI_RESEARCH_FOUNDATIONS.md` §4.2, §4.3(9), §4.4(8), and §4.6.
All closed-class vocabulary sizes are derived dynamically from `closed_vocab_sizes()`.
"""

from __future__ import annotations

import hashlib
import json
import math
from collections.abc import Collection, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import EffectiveConfig, ModelConfig, VerifierThresholds
from src.core.layers import (
    MupScaleBufferMixin,
    QKNorm,
    SwiGLU,
    apply_rope_1d,
    as_bool_mask,
    build_norm,
    ensure_effective_config,
    linear_f32,
    mark_hidden_linear,
    mark_input_proj,
    mark_readout_head,
    mark_residual_proj,
    masked_mean_pool,
    mup_dot_scale,
    zero_masked,
)
from src.representation.graph import (
    CLAUSE_CONNECTOR_EDGES,
    MODIFIER_FLAG_BITS,
    BinGraph,
    Domain,
    EdgeType,
    Intent,
    Lang,
    ModifierFlag,
    NodeKind,
    PosTag,
    closed_vocab_sizes,
)
from src.utils import require_strict_int

__all__ = [
    "ClosedOutputVocab", "CodaDecoderLayer", "CodaOutput", "ConstructionScorer",
    "PointerGeneratorCoda", "VerifierDecision", "VerifierHead", "VerifierOutput",
    "build_grammar_mask", "default_graph_phases",
]

_SPECIAL_TOKENS: tuple[str, ...] = ("PAD", "BOS", "EOS", "SEP", "COPY_SLOT_MARKER")
_DEFAULT_CX_FEAT_DIM = 24
_CX_HASH_DIM = 8


def _safe_cx_float(val: Any, default: float = 0.0) -> float:
    if val is None or isinstance(val, bool):
        return default
    try:
        fv = float(val)
    except (TypeError, ValueError):
        return default
    return fv if math.isfinite(fv) else default


def _cx_str_seq(val: Any) -> Sequence[Any]:
    return val if isinstance(val, Sequence) and not isinstance(val, (str, bytes)) else ()


def _decode_cx_json(row: Mapping[str, Any], key: str, json_key: str, default: Any) -> Any:
    val = row.get(key)
    if val is None:
        val = row.get(json_key)
    if val is None:
        return default
    if isinstance(val, str):
        s = val.strip()
        if not s:
            return default
        try:
            return json.loads(s)
        except ValueError:
            return default
    return val


def _cx_id_hash_features(construction_id: str, dim: int = _CX_HASH_DIM) -> list[float]:
    if dim <= 0:
        return []
    if not construction_id:
        return [0.0] * dim
    raw = construction_id.encode("utf-8")
    out: list[float] = []
    chunk_idx = 0
    while len(out) < dim:
        need = min(32, dim - len(out))
        payload = raw if chunk_idx == 0 else raw + b"\x00" + chunk_idx.to_bytes(2, "little")
        digest = hashlib.blake2b(payload, digest_size=need * 2).digest()
        for j in range(need):
            u16 = int.from_bytes(digest[2 * j : 2 * j + 2], "little", signed=False)
            out.append((u16 / 32767.5) - 1.0)
        chunk_idx += 1
    return out


def _safe_softmax_f32(logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    finite = torch.isfinite(logits)
    has_valid = finite.any(dim=-1, keepdim=True)
    return F.softmax(torch.where(has_valid, logits, torch.zeros_like(logits)), dim=-1) * finite.float(), has_valid


def _apply_grammar_mask(logits: torch.Tensor, mask: torch.Tensor, name: str) -> torch.Tensor:
    """Apply a ``torch.bool`` allow-mask or floating additive ``{0.0, -inf}`` mask; reject int masks."""
    if mask.dtype == torch.bool:
        return logits.masked_fill(~mask.to(device=logits.device), float("-inf"))
    if mask.dtype.is_floating_point:
        return logits + mask.to(device=logits.device, dtype=logits.dtype)
    raise ValueError(f"{name} must be torch.bool or floating-point additive mask, got dtype {mask.dtype}")


class ClosedOutputVocab:
    """Deterministic unified closed-class output vocabulary derived from ``closed_vocab_sizes()``."""

    def __init__(self) -> None:
        sizes = closed_vocab_sizes()
        self.source_sizes: dict[str, int] = dict(sizes)
        tokens: list[str] = list(_SPECIAL_TOKENS)
        self.pad_id, self.bos_id, self.eos_id, self.sep_id, self.copy_slot_marker_id = 0, 1, 2, 3, 4
        self.special_slice = slice(0, len(_SPECIAL_TOKENS))

        def _add(prefix: str, names: Sequence[str], expected: int) -> slice:
            start = len(tokens)
            if len(names) != expected:
                raise RuntimeError(f"{prefix} count {len(names)} != closed_vocab_sizes {expected}")
            tokens.extend(f"{prefix}:{n}" for n in names)
            return slice(start, len(tokens))

        self.domain_slice = _add("DOMAIN", [m.name for m in Domain], sizes["Domain"])
        self.lang_slice = _add("LANG", [m.name for m in Lang], sizes["Lang"])
        self.intent_slice = _add("INTENT", [m.name for m in Intent], sizes["Intent"])
        self.node_kind_slice = _add("NODE_KIND", [m.name for m in NodeKind], sizes["NodeKind"])
        self.edge_type_slice = _add("EDGE_TYPE", [m.name for m in EdgeType], sizes["EdgeType"])
        self.modifier_slice = _add("MOD", [m.name or f"BIT_{i}" for i, m in enumerate(MODIFIER_FLAG_BITS)], sizes["ModifierFlag"])
        self.pos_slice = _add("POS", [m.name for m in PosTag], sizes["PosTag"])
        self.id_to_token: tuple[str, ...] = tuple(tokens)
        self.token_to_id: dict[str, int] = {tok: idx for idx, tok in enumerate(self.id_to_token)}
        self.vocab_size: int = len(self.id_to_token)

    def encode_token(self, token: str) -> int:
        if token not in self.token_to_id:
            raise KeyError(f"Unknown closed output token: {token!r}")
        return self.token_to_id[token]

    def decode_token(self, token_id: int) -> str:
        if not (0 <= token_id < self.vocab_size):
            raise IndexError(f"token_id {token_id} out of range [0, {self.vocab_size})")
        return self.id_to_token[token_id]

    def encode_enum(self, value: Domain | Lang | Intent | NodeKind | EdgeType | PosTag) -> int:
        for enum_cls, sl in (
            (Domain, self.domain_slice), (Lang, self.lang_slice), (Intent, self.intent_slice),
            (NodeKind, self.node_kind_slice), (EdgeType, self.edge_type_slice), (PosTag, self.pos_slice),
        ):
            if isinstance(value, enum_cls):
                return sl.start + int(value)
        raise TypeError(f"Unsupported closed-vocab enum type: {type(value).__name__}")

    def encode_modifier_bit(self, bit_index: int) -> int:
        n_bits = self.source_sizes["ModifierFlag"]
        if not (0 <= bit_index < n_bits):
            raise IndexError(f"Modifier bit index {bit_index} out of range [0, {n_bits})")
        return self.modifier_slice.start + int(bit_index)

    def decode_enum(self, token_id: int) -> tuple[str, Any]:
        if not (0 <= token_id < self.vocab_size):
            raise IndexError(f"token_id {token_id} out of range [0, {self.vocab_size})")
        if token_id < self.special_slice.stop:
            return ("SPECIAL", self.id_to_token[token_id])
        for label, sl, enum_cls in (
            ("DOMAIN", self.domain_slice, Domain), ("LANG", self.lang_slice, Lang),
            ("INTENT", self.intent_slice, Intent), ("NODE_KIND", self.node_kind_slice, NodeKind),
            ("EDGE_TYPE", self.edge_type_slice, EdgeType),
        ):
            if token_id < sl.stop:
                return (label, enum_cls(token_id - sl.start))
        if token_id < self.modifier_slice.stop:
            return ("MOD", MODIFIER_FLAG_BITS[token_id - self.modifier_slice.start])
        return ("POS", PosTag(token_id - self.pos_slice.start))

    def encode_graph_sequence(self, graph: BinGraph, *, add_bos: bool = True, add_eos: bool = True) -> tuple[list[int], list[str]]:
        ids: list[int] = [self.bos_id] if add_bos else []
        phases: list[str] = ["BOS"] if add_bos else []
        ids.extend([self.encode_enum(graph.intent), self.encode_enum(graph.target_lang or Lang.UNKNOWN)])
        phases.extend(["INTENT", "TARGET_LANG"])
        for node in graph.nodes:
            ids.extend([self.encode_enum(node.kind), self.copy_slot_marker_id])
            phases.extend(["NODE_KIND_OR_EOS", "PTR_SLOT"])
        ids.append(self.sep_id)
        phases.append("NODE_KIND_OR_EOS")
        for edge in graph.edges:
            ids.extend([self.encode_enum(edge.edge_type), self.copy_slot_marker_id, self.copy_slot_marker_id])
            phases.extend(["EDGE_TYPE_OR_EOS", "PTR_SRC", "PTR_DST"])
        if add_eos:
            ids.append(self.eos_id)
            phases.append("EDGE_TYPE_OR_EOS")
        return ids, phases


def default_graph_phases(seq_len: int) -> list[str]:
    if seq_len < 0:
        raise ValueError(f"seq_len must be >= 0, got {seq_len}")
    head = ("INTENT", "TARGET_LANG", "NODE_KIND_OR_EOS", "PTR_SLOT")
    tail = ("EDGE_TYPE_OR_EOS", "PTR_SRC", "PTR_DST")
    return [head[i] if i < len(head) else tail[(i - len(head)) % len(tail)] for i in range(seq_len)]


def _allow_phase(vocab: ClosedOutputVocab, phase: str, v_row: torch.Tensor, p_row: torch.Tensor, num_slots: int, num_ext: int, num_ep: int = 0) -> None:
    key, total_ptr = phase.strip().upper(), num_slots + num_ext
    simple = {"BOS": vocab.bos_id, "EOS": vocab.eos_id, "SEP": vocab.sep_id}
    slices = {"DOMAIN": vocab.domain_slice, "INTENT": vocab.intent_slice, "TARGET_LANG": vocab.lang_slice, "LANG": vocab.lang_slice, "POS": vocab.pos_slice}
    if key in simple:
        v_row[simple[key]] = 0.0
    elif key in slices:
        v_row[slices[key]] = 0.0
    elif key in {"NODE_KIND", "NODE_KIND_OR_EOS", "NODE_KIND/EOS"}:
        v_row[vocab.node_kind_slice] = 0.0
        v_row[vocab.node_kind_slice.start + int(NodeKind.PAD)] = float("-inf")
        if key != "NODE_KIND":
            v_row[vocab.eos_id] = v_row[vocab.sep_id] = 0.0
    elif key in {"MODIFIER", "MODIFIER_OR_SEP", "MODIFIER/EOS"}:
        v_row[vocab.modifier_slice] = 0.0
        if key != "MODIFIER":
            v_row[vocab.sep_id] = v_row[vocab.eos_id] = 0.0
    elif key in {"EDGE_TYPE", "EDGE_TYPE_OR_EOS", "EDGE_TYPE/EOS"}:
        v_row[vocab.edge_type_slice] = 0.0
        v_row[vocab.edge_type_slice.start + int(EdgeType.NO_EDGE)] = float("-inf")
        if key != "EDGE_TYPE":
            v_row[vocab.eos_id] = v_row[vocab.sep_id] = 0.0
    elif key in {"PTR_SLOT", "PTR_ANY", "PTR_NODE", "PTR_SRC", "PTR_DST", "PTR_EXT"}:
        v_row[vocab.copy_slot_marker_id] = 0.0
        if key in {"PTR_SLOT", "PTR_ANY"} and total_ptr > 0:
            p_row[:total_ptr] = 0.0
        if key == "PTR_SLOT" and num_ep > 0:
            p_row[total_ptr : total_ptr + num_ep] = 0.0
        elif key in {"PTR_NODE", "PTR_SRC", "PTR_DST"} and num_slots > 0:
            p_row[:num_slots] = 0.0
        elif key == "PTR_EXT" and num_ext > 0:
            p_row[num_slots:total_ptr] = 0.0
    elif key in {"FREE", "ANY"}:
        v_row[:] = 0.0
        v_row[vocab.pad_id] = float("-inf")
        if total_ptr > 0:
            p_row[:total_ptr] = 0.0
    else:
        raise ValueError(f"Unknown Coda grammar phase: {phase!r}")


def build_grammar_mask(
    vocab: ClosedOutputVocab, phases: Sequence[str] | Sequence[Sequence[str]], num_slots: int, *,
    num_ext: int = 0, node_mask: torch.Tensor | None = None, ext_mask: torch.Tensor | None = None,
    batch_size: int | None = None, device: torch.device | str | None = None, dtype: torch.dtype = torch.float32,
    extra_vocab_mask: torch.Tensor | None = None, extra_ptr_mask: torch.Tensor | None = None,
    num_ep: int = 0, ep_mask: torch.Tensor | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Build XGrammar-style ``(vocab_mask [B, T, V], ptr_mask [B, T, M+K+U])`` in ``{0.0, -inf}``."""
    if num_slots < 0 or num_ext < 0 or num_ep < 0:
        raise ValueError(f"num_slots, num_ext, and num_ep must be >= 0, got {(num_slots, num_ext, num_ep)}")
    if len(phases) > 0 and not isinstance(phases[0], str):
        batched: list[list[str]] = [list(s) for s in phases]  # type: ignore[arg-type]
        bsz, t_out = len(batched), len(batched[0])
        if any(len(s) != t_out for s in batched):
            raise ValueError("All batched phase sequences must have equal length T_out")
    else:
        single = list(phases)  # type: ignore[arg-type]
        t_out = len(single)
        bsz = int(batch_size if batch_size is not None else (node_mask.shape[0] if node_mask is not None else (ext_mask.shape[0] if ext_mask is not None else 1)))
        batched = [single for _ in range(bsz)]
    if batch_size is not None and int(batch_size) != bsz:
        raise ValueError(f"batch_size={batch_size} mismatches inferred batch {bsz}")

    dev = torch.device(device) if device is not None else (node_mask.device if node_mask is not None else (ext_mask.device if ext_mask is not None else torch.device("cpu")))
    base_ptr = int(num_slots) + int(num_ext)
    total_ptr = base_ptr + int(num_ep)
    v_mask = torch.full((bsz, t_out, vocab.vocab_size), float("-inf"), device=dev, dtype=dtype)
    p_mask = torch.full((bsz, t_out, total_ptr), float("-inf"), device=dev, dtype=dtype)
    for b in range(bsz):
        for t, phase in enumerate(batched[b]):
            _allow_phase(vocab, phase, v_mask[b, t], p_mask[b, t], num_slots, num_ext, num_ep=int(num_ep))
    if node_mask is not None and num_slots > 0:
        nm_b = as_bool_mask(node_mask, (bsz, num_slots), dev, "node_mask")
        p_mask[:, :, :num_slots] = p_mask[:, :, :num_slots].masked_fill(~nm_b.unsqueeze(1), float("-inf"))
    if ext_mask is not None and num_ext > 0:
        em_b = as_bool_mask(ext_mask, (bsz, num_ext), dev, "ext_mask")
        p_mask[:, :, num_slots:base_ptr] = p_mask[:, :, num_slots:base_ptr].masked_fill(~em_b.unsqueeze(1), float("-inf"))
    if ep_mask is not None and num_ep > 0:
        ep_b = as_bool_mask(ep_mask, (bsz, int(num_ep)), dev, "ep_mask")
        p_mask[:, :, base_ptr:total_ptr] = p_mask[:, :, base_ptr:total_ptr].masked_fill(~ep_b.unsqueeze(1), float("-inf"))
    if extra_vocab_mask is not None:
        v_mask = _apply_grammar_mask(v_mask, extra_vocab_mask, "extra_vocab_mask")
    if extra_ptr_mask is not None:
        if total_ptr > 0:
            p_mask = _apply_grammar_mask(p_mask, extra_ptr_mask, "extra_ptr_mask")
        elif extra_ptr_mask.dtype != torch.bool and not extra_ptr_mask.dtype.is_floating_point:
            raise ValueError(f"extra_ptr_mask must be torch.bool or floating-point additive mask, got dtype {extra_ptr_mask.dtype}")
    if t_out > 0:
        empty_v = ~torch.isfinite(v_mask).any(dim=-1)
        empty_p = ~torch.isfinite(p_mask).any(dim=-1) if total_ptr > 0 else torch.ones((bsz, t_out), device=dev, dtype=torch.bool)
        empty_both = empty_v & empty_p
        if bool(empty_both.any().item()):
            v_mask[:, :, vocab.eos_id] = torch.where(empty_both, torch.zeros((bsz, t_out), device=dev, dtype=dtype), v_mask[:, :, vocab.eos_id])
    return v_mask, p_mask


class VerifierDecision(NamedTuple):
    action: str  # "answer" | "abstain" | "clarify"
    conformal_set_size: int


@dataclass(frozen=True)
class VerifierOutput:
    probs: torch.Tensor  # [B, 3] float32 (p_known, p_consistent, p_grounded)
    logits: torch.Tensor  # [B, 3] float32
    p_known: torch.Tensor  # [B]
    p_consistent: torch.Tensor  # [B]
    p_grounded: torch.Tensor  # [B]

    @property
    def logits_ver(self) -> torch.Tensor:
        """Alias for ``logits`` (raw ``[B, 3]`` float32 pre-sigmoid verifier logits)."""
        return self.logits


class VerifierHead(MupScaleBufferMixin, nn.Module):
    """Compact 2-layer MLP (``2d -> d//2 -> 3``) predicting ``(p_known, p_consistent, p_grounded)``."""

    def __init__(self, d_model: int, *, hidden_dim: int | None = None) -> None:
        super().__init__()
        if d_model < 2:
            raise ValueError(f"d_model must be >= 2, got {d_model}")
        self.d_model = int(d_model)
        self.hidden_dim = max(1, self.d_model // 2) if hidden_dim is None else int(hidden_dim)
        self._init_mup_logit_scale(1.0)
        self.fc1 = mark_hidden_linear(nn.Linear(2 * self.d_model, self.hidden_dim, bias=True))
        self.fc2 = mark_readout_head(nn.Linear(self.hidden_dim, 3, bias=True))

    def forward(self, z_r: torch.Tensor, y_r: torch.Tensor, node_mask: torch.Tensor | None = None) -> VerifierOutput:
        with torch.amp.autocast(device_type=z_r.device.type, enabled=False):
            if z_r.ndim == 3:
                nm = as_bool_mask(node_mask, (z_r.shape[0], z_r.shape[1]), z_r.device, "node_mask")
                z_p, y_p = masked_mean_pool(z_r.float(), nm), masked_mean_pool(y_r.float(), nm)
            elif z_r.ndim == 2 and y_r.ndim == 2:
                z_p, y_p = z_r.float(), y_r.float()
            else:
                raise ValueError(f"Expected [B, M, d] or [B, d], got {tuple(z_r.shape)} and {tuple(y_r.shape)}")
            logits = linear_f32(self.fc2, F.silu(linear_f32(self.fc1, torch.cat([z_p, y_p], dim=-1))), scale=self.mup_logit_scale)
            probs = torch.sigmoid(logits)
        return VerifierOutput(probs, logits, probs[:, 0], probs[:, 1], probs[:, 2])

    @staticmethod
    def decide_action(
        p_ver: torch.Tensor | Sequence[float], thresholds: VerifierThresholds,
        conformal_q_hat: float | None = None, *, candidate_probs: torch.Tensor | Sequence[float] | None = None,
    ) -> VerifierDecision:
        """Select ``answer`` / ``clarify`` / ``abstain``; fail-CLOSED to ``abstain`` on any non-finite input."""
        vals = p_ver.detach().float().reshape(-1).tolist() if isinstance(p_ver, torch.Tensor) else [float(v) for v in p_ver]
        if len(vals) != 3:
            raise ValueError(f"Expected 3 verifier probabilities, got {len(vals)}")
        p_known, p_consistent, p_grounded = vals
        if not (math.isfinite(p_known) and math.isfinite(p_consistent) and math.isfinite(p_grounded)):
            return VerifierDecision("abstain", 0)
        if conformal_q_hat is not None:
            if isinstance(conformal_q_hat, bool):
                return VerifierDecision("abstain", 0)
            q_hat = float(conformal_q_hat)
            if not math.isfinite(q_hat):
                return VerifierDecision("abstain", 0)
            if candidate_probs is not None:
                cp = candidate_probs.detach().float().reshape(-1).tolist() if isinstance(candidate_probs, torch.Tensor) else [float(x) for x in candidate_probs]
                if not all(math.isfinite(x) for x in cp):
                    return VerifierDecision("abstain", 0)
                set_size = sum(1 for p in cp if (1.0 - p) <= q_hat)
            else:
                in_k, in_u = (1.0 - p_known) <= q_hat, p_known <= q_hat
                set_size = 2 if (in_k and in_u) else (1 if in_k else 0)
            if set_size == 0:
                return VerifierDecision("abstain", 0)
            if set_size > 1:
                return VerifierDecision("clarify", set_size)
        elif p_known < thresholds.p_known_min:
            return VerifierDecision("abstain", 0)
        if p_consistent < thresholds.p_consistent_min:
            return VerifierDecision("clarify", 2)
        if p_grounded < thresholds.p_grounded_min:
            return VerifierDecision("abstain", 0)
        return VerifierDecision("answer", 1)


class _CodaAttention(nn.Module):
    attn_scale: torch.Tensor

    def __init__(
        self, d_model: int, n_heads: int, *, qk_norm: bool = True,
        norm_type: str = "rmsnorm", norm_eps: float = 1e-6, dropout: float = 0.0,
        use_mup: bool = False, d_head_base: float = 32.0,
    ) -> None:
        super().__init__()
        self.d_model, self.n_heads, self.d_head = int(d_model), int(n_heads), int(d_model) // int(n_heads)
        init_sc = mup_dot_scale(self.d_head, d_head_base, use_mup)
        self.register_buffer("attn_scale", torch.tensor(init_sc, dtype=torch.float32), persistent=True)
        self.dropout = float(dropout)
        self.w_q = mark_hidden_linear(nn.Linear(self.d_model, self.d_model, bias=False))
        self.w_k = mark_hidden_linear(nn.Linear(self.d_model, self.d_model, bias=False))
        self.w_v = mark_hidden_linear(nn.Linear(self.d_model, self.d_model, bias=False))
        self.w_o = mark_residual_proj(nn.Linear(self.d_model, self.d_model, bias=False))
        self.qk_norm = QKNorm(self.d_head, eps=norm_eps, norm_type=norm_type) if qk_norm else None

    @property
    def scale(self) -> float:
        return float(self.attn_scale.item())

    def set_mup_attention_scale(self, use_mup: bool, *, d_base: float = 128.0, d_head_base: float = 32.0) -> None:
        _ = d_base
        with torch.no_grad():
            self.attn_scale.fill_(mup_dot_scale(self.d_head, d_head_base, use_mup))

    def forward(
        self, q_in: torch.Tensor, kv_in: torch.Tensor, *, key_mask: torch.Tensor | None = None,
        causal: bool = False, rope_cos: torch.Tensor | None = None, rope_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        bsz, t_q, _ = q_in.shape
        t_k = kv_in.shape[1]
        if t_q == 0 or t_k == 0:
            return q_in * 0.0 if q_in.requires_grad else torch.zeros_like(q_in)
        kv_s = zero_masked(kv_in, key_mask)
        q = self.w_q(q_in).view(bsz, t_q, self.n_heads, self.d_head).transpose(1, 2)
        k = self.w_k(kv_s).view(bsz, t_k, self.n_heads, self.d_head).transpose(1, 2)
        v = self.w_v(kv_s).view(bsz, t_k, self.n_heads, self.d_head).transpose(1, 2)
        if self.qk_norm is not None:
            q, k = self.qk_norm(q, k)
        if rope_cos is not None and rope_sin is not None:
            q, k = apply_rope_1d(q, rope_cos, rope_sin), apply_rope_1d(k, rope_cos, rope_sin)
        with torch.amp.autocast(device_type=q_in.device.type, enabled=False):
            scores = torch.matmul(q.float(), k.float().transpose(-2, -1)) * self.attn_scale.to(device=q_in.device, dtype=torch.float32)
            if causal:
                future = torch.triu(torch.ones((t_q, t_k), device=q_in.device, dtype=torch.bool), diagonal=1)
                scores = scores.masked_fill(future[None, None, :, :], float("-inf"))
            if key_mask is not None:
                scores = scores.masked_fill(~key_mask[:, None, None, :], float("-inf"))
            weights, _ = _safe_softmax_f32(scores)
            if self.dropout > 0.0 and self.training:
                weights = F.dropout(weights, p=self.dropout, training=True)
            ctx = torch.matmul(weights, v.float())
        return self.w_o(ctx.transpose(1, 2).contiguous().view(bsz, t_q, self.d_model).to(dtype=q_in.dtype))


class CodaDecoderLayer(nn.Module):
    """Causal Pre-Norm decoder layer cross-attending over ``C = [Y_R ; M_ext]``."""

    def __init__(
        self, d_model: int, n_heads: int, d_ff: int, *, d_ff_override: int | None = None,
        qk_norm: bool = True, norm_type: str = "rmsnorm", norm_eps: float = 1e-6, dropout: float = 0.0, use_mup: bool = False,
    ) -> None:
        super().__init__()
        eff_ff = int(d_ff if d_ff_override is None else d_ff_override)
        self.norm_self = build_norm(norm_type, d_model, eps=norm_eps)
        self.self_attn = _CodaAttention(d_model, n_heads, qk_norm=qk_norm, norm_type=norm_type, norm_eps=norm_eps, dropout=dropout, use_mup=use_mup)
        self.norm_cross = build_norm(norm_type, d_model, eps=norm_eps)
        self.cross_attn = _CodaAttention(d_model, n_heads, qk_norm=qk_norm, norm_type=norm_type, norm_eps=norm_eps, dropout=dropout, use_mup=use_mup)
        self.norm_ffn = build_norm(norm_type, d_model, eps=norm_eps)
        self.ffn = SwiGLU(d_model, eff_ff, dropout=dropout)

    def forward(
        self, x: torch.Tensor, context: torch.Tensor, *, tgt_mask: torch.Tensor | None = None,
        context_mask: torch.Tensor | None = None, rope_cos: torch.Tensor | None = None,
        rope_sin: torch.Tensor | None = None,
    ) -> torch.Tensor:
        x = zero_masked(x, tgt_mask)
        hs = self.norm_self(x)
        x = x + self.self_attn(hs, hs, key_mask=tgt_mask, causal=True, rope_cos=rope_cos, rope_sin=rope_sin)
        x = x + self.cross_attn(self.norm_cross(x), context, key_mask=context_mask, causal=False)
        return zero_masked(x + self.ffn(self.norm_ffn(x)), tgt_mask)


@dataclass(frozen=True)
class CodaOutput:
    """Outputs of :class:`PointerGeneratorCoda` in ``float32`` (§4.2 & §4.3(9))."""

    logits_vocab: torch.Tensor  # [B, T_out, V_closed] float32
    logits_ptr: torch.Tensor  # [B, T_out, M+K] float32
    g_copy: torch.Tensor  # [B, T_out, 1] float32 in (0, 1)
    probs_combined: torch.Tensor  # [B, T_out, V_closed + M + K] float32
    decoder_hidden: torch.Tensor  # [B, T_out, d]
    intent_logits: torch.Tensor  # [B, len(Intent)] float32
    node_kind_logits: torch.Tensor  # [B, M, len(NodeKind)] float32
    node_mod_logits: torch.Tensor  # [B, M, NUM_MODIFIER_BITS] float32
    query_slot_logits: torch.Tensor  # [B, M] float32
    edge_logits: torch.Tensor  # [B, M, M, len(EdgeType)] float32
    copy_logits: torch.Tensor | None = None  # [B, T_out, 1] float32 pre-sigmoid gate logits


class PointerGeneratorCoda(MupScaleBufferMixin, nn.Module):
    """Grammar-constrained Pointer-Generator decoder + direct ``BinGraph`` readout heads (§4.3(9))."""

    ptr_scale: torch.Tensor

    def __init__(
        self, cfg: EffectiveConfig | ModelConfig | None = None, *, vocab: ClosedOutputVocab | None = None,
        num_layers: int | None = None, d_ff_override: int | None = None, edge_hidden_dim: int = 64,
        use_mup: bool = False, d_base: float = 128.0,
    ) -> None:
        super().__init__()
        eff = ensure_effective_config(cfg)
        d, n_heads = eff.preset.d_model, eff.preset.n_heads
        d_ff = eff.preset.d_ff if d_ff_override is None else int(d_ff_override)
        n_layers = max(2, eff.preset.reason_sublayers) if num_layers is None else require_strict_int(num_layers, "num_layers", minimum=1)
        self.d_model, self.vocab = d, ClosedOutputVocab() if vocab is None else vocab
        self._init_mup_logit_scale(1.0)
        ptr_init = mup_dot_scale(d, d_base, use_mup)
        self.register_buffer("ptr_scale", torch.tensor(ptr_init, dtype=torch.float32), persistent=True)

        self.token_embed = nn.Embedding(self.vocab.vocab_size, d, padding_idx=self.vocab.pad_id)
        self.layers = nn.ModuleList([
            CodaDecoderLayer(d, n_heads, d_ff, qk_norm=eff.reasoning.qk_norm, norm_type=eff.reasoning.norm_type,
                             norm_eps=eff.reasoning.norm_eps, dropout=eff.preset.reasoning_dropout, use_mup=use_mup)
            for _ in range(n_layers)
        ])
        self.norm_out = build_norm(eff.reasoning.norm_type, d, eps=eff.reasoning.norm_eps)
        self.w_vocab = mark_readout_head(nn.Linear(d, self.vocab.vocab_size, bias=False))
        self.w_ptr = mark_hidden_linear(nn.Linear(d, d, bias=False))
        self.w_copy = mark_readout_head(nn.Linear(2 * d, 1, bias=True))

        sizes, eh = closed_vocab_sizes(), int(edge_hidden_dim)
        self.edge_hidden_dim = eh
        self.intent_head = mark_readout_head(nn.Linear(d, sizes["Intent"], bias=False))
        self.node_kind_head = mark_readout_head(nn.Linear(d, sizes["NodeKind"], bias=False))
        self.node_mod_head = mark_readout_head(nn.Linear(d, sizes["ModifierFlag"], bias=True))
        self.query_slot_head = mark_readout_head(nn.Linear(d, 1, bias=True))
        self.edge_src_proj = mark_hidden_linear(nn.Linear(d, eh, bias=False))
        self.edge_dst_proj = mark_hidden_linear(nn.Linear(d, eh, bias=False))
        self.edge_cls = mark_readout_head(nn.Linear(eh, sizes["EdgeType"], bias=False))

    def set_mup_attention_scale(self, use_mup: bool, *, d_base: float = 128.0, d_head_base: float = 32.0) -> None:
        _ = d_head_base
        with torch.no_grad():
            self.ptr_scale.fill_(mup_dot_scale(self.d_model, d_base, use_mup))

    @classmethod
    def from_config(
        cls, cfg: EffectiveConfig | ModelConfig | None = None, *, vocab: ClosedOutputVocab | None = None,
        num_layers: int | None = None, d_ff_override: int | None = None, edge_hidden_dim: int = 64,
        use_mup: bool = False, d_base: float = 128.0,
    ) -> PointerGeneratorCoda:
        """Construct Coda from config (defaults ``num_layers = max(2, preset.reason_sublayers)`` per §4.6)."""
        return cls(cfg, vocab=vocab, num_layers=num_layers, d_ff_override=d_ff_override, edge_hidden_dim=edge_hidden_dim, use_mup=use_mup, d_base=d_base)

    def _build_context(
        self, y_s: torch.Tensor, nm: torch.Tensor | None, m_ext: torch.Tensor | None, ext_mask: torch.Tensor | None
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        if m_ext is None or m_ext.shape[1] == 0:
            return y_s, nm
        bsz, m_nodes, _ = y_s.shape
        k_ext = m_ext.shape[1]
        em = as_bool_mask(ext_mask, (bsz, k_ext), y_s.device, "ext_mask")
        ctx = torch.cat([y_s, zero_masked(m_ext.to(device=y_s.device, dtype=y_s.dtype), em)], dim=1)
        if nm is None and em is None:
            return ctx, None
        nm_f = torch.ones((bsz, m_nodes), device=y_s.device, dtype=torch.bool) if nm is None else nm
        em_f = torch.ones((bsz, k_ext), device=y_s.device, dtype=torch.bool) if em is None else em
        return ctx, torch.cat([nm_f, em_f], dim=1)

    def forward(
        self, y_r: torch.Tensor, *, node_mask: torch.Tensor | None = None,
        m_ext: torch.Tensor | None = None, ext_mask: torch.Tensor | None = None,
        dec_input_ids: torch.Tensor | None = None, tgt_mask: torch.Tensor | None = None,
        grammar_vocab_mask: torch.Tensor | None = None, grammar_ptr_mask: torch.Tensor | None = None,
        ep_context: torch.Tensor | None = None, ep_mask: torch.Tensor | None = None,
    ) -> CodaOutput:
        if y_r.ndim != 3 or y_r.shape[-1] != self.d_model:
            raise ValueError(f"y_r expected [B, M, {self.d_model}], got {tuple(y_r.shape)}")
        bsz, m_nodes, _ = y_r.shape
        dev = y_r.device
        nm = as_bool_mask(node_mask, (bsz, m_nodes), dev, "node_mask")
        y_s = zero_masked(y_r, nm)
        dec_ids = torch.full((bsz, 1), self.vocab.bos_id, device=dev, dtype=torch.long) if dec_input_ids is None else dec_input_ids.to(device=dev, dtype=torch.long)
        t_out = dec_ids.shape[1]
        tm = as_bool_mask(tgt_mask, (bsz, t_out), dev, "tgt_mask")
        context, ctx_mask = self._build_context(y_s, nm, m_ext, ext_mask)

        dec_h = self.token_embed(dec_ids).to(dtype=y_r.dtype)
        # Parameter-free, buffer-free 1D RoPE on causal decoder self-attention so repeated
        # NODE_KIND / COPY_SLOT_MARKER tokens at distinct slot steps are distinguishable.
        rope_cos = rope_sin = None
        if t_out > 0 and len(self.layers) > 0:
            dh = int(self.layers[0].self_attn.d_head)
            if dh >= 2 and dh % 2 == 0:
                inv_f = 1.0 / (10000.0 ** (torch.arange(0, dh, 2, device=dev, dtype=torch.float32) / float(dh)))
                freqs = torch.outer(torch.arange(t_out, device=dev, dtype=torch.float32), inv_f)
                rope_cos, rope_sin = freqs.cos()[None, None, :, :], freqs.sin()[None, None, :, :]
        for layer in self.layers:
            dec_h = layer(dec_h, context, tgt_mask=tm, context_mask=ctx_mask, rope_cos=rope_cos, rope_sin=rope_sin)
        dec_h = zero_masked(self.norm_out(dec_h), tm)

        with torch.amp.autocast(device_type=dev.type, enabled=False):
            scale = self.mup_logit_scale
            d_f, c_f, y_f = dec_h.float(), context.float(), y_s.float()
            logits_vocab = linear_f32(self.w_vocab, d_f, scale=scale)
            if grammar_vocab_mask is not None:
                logits_vocab = _apply_grammar_mask(logits_vocab, grammar_vocab_mask, "grammar_vocab_mask")

            u_ep = 0
            ep_b: torch.Tensor | None = None
            if ep_context is not None:
                if ep_context.ndim != 3 or ep_context.shape[0] != bsz or ep_context.shape[-1] != self.d_model:
                    raise ValueError(f"ep_context expected [{bsz}, U, {self.d_model}], got {tuple(ep_context.shape)}")
                u_ep = int(ep_context.shape[1])
                ep_b = as_bool_mask(ep_mask, (bsz, u_ep), dev, "ep_mask")

            base_k = int(context.shape[1])
            if ep_context is None or u_ep == 0:
                if base_k > 0:
                    logits_ptr = torch.bmm(linear_f32(self.w_ptr, d_f), c_f.transpose(1, 2)) * self.ptr_scale.to(device=dev, dtype=torch.float32)
                    if ctx_mask is not None:
                        logits_ptr = logits_ptr.masked_fill(~ctx_mask.unsqueeze(1), float("-inf"))
                    if grammar_ptr_mask is not None:
                        logits_ptr = _apply_grammar_mask(logits_ptr, grammar_ptr_mask, "grammar_ptr_mask")
                    attn_ptr, has_ptr = _safe_softmax_f32(logits_ptr)
                    c_t = torch.bmm(attn_ptr, c_f)
                else:
                    if grammar_ptr_mask is not None and grammar_ptr_mask.dtype != torch.bool and not grammar_ptr_mask.dtype.is_floating_point:
                        raise ValueError(f"grammar_ptr_mask must be torch.bool or floating-point additive mask, got dtype {grammar_ptr_mask.dtype}")
                    logits_ptr = torch.empty((bsz, t_out, 0), device=dev, dtype=torch.float32)
                    attn_ptr, has_ptr = logits_ptr.clone(), torch.zeros((bsz, t_out, 1), device=dev, dtype=torch.bool)
                    c_t = torch.zeros_like(d_f)
            else:
                q_ptr = linear_f32(self.w_ptr, d_f)
                ptr_sc = self.ptr_scale.to(device=dev, dtype=torch.float32)
                ep_f = zero_masked(ep_context.to(device=dev, dtype=torch.float32), ep_b)
                if base_k > 0:
                    base_logits = torch.bmm(q_ptr, c_f.transpose(1, 2)) * ptr_sc
                    if ctx_mask is not None:
                        base_logits = base_logits.masked_fill(~ctx_mask.unsqueeze(1), float("-inf"))
                else:
                    base_logits = torch.empty((bsz, t_out, 0), device=dev, dtype=torch.float32)
                ep_logits = torch.bmm(q_ptr, ep_f.transpose(1, 2)) * ptr_sc
                if ep_b is not None:
                    ep_logits = ep_logits.masked_fill(~ep_b.unsqueeze(1), float("-inf"))
                if grammar_ptr_mask is not None and grammar_ptr_mask.shape[-1] == base_k:
                    base_logits = _apply_grammar_mask(base_logits, grammar_ptr_mask, "grammar_ptr_mask") if base_k > 0 else base_logits
                    if base_k == 0 and grammar_ptr_mask.dtype != torch.bool and not grammar_ptr_mask.dtype.is_floating_point:
                        raise ValueError(f"grammar_ptr_mask must be torch.bool or floating-point additive mask, got dtype {grammar_ptr_mask.dtype}")
                    ep_logits = torch.full_like(ep_logits, float("-inf"))
                    logits_ptr = torch.cat([base_logits, ep_logits], dim=-1)
                else:
                    logits_ptr = torch.cat([base_logits, ep_logits], dim=-1)
                    if grammar_ptr_mask is not None:
                        logits_ptr = _apply_grammar_mask(logits_ptr, grammar_ptr_mask, "grammar_ptr_mask")
                ptr_keys = torch.cat([c_f, ep_f], dim=1)
                attn_ptr, has_ptr = _safe_softmax_f32(logits_ptr)
                c_t = torch.bmm(attn_ptr, ptr_keys)

            copy_logits = linear_f32(self.w_copy, torch.cat([d_f, c_t], dim=-1), scale=scale)
            g_copy = torch.sigmoid(copy_logits)
            p_vocab, has_vocab = _safe_softmax_f32(logits_vocab)
            g_eff = torch.where(has_vocab & has_ptr, g_copy, torch.where(has_ptr, torch.ones_like(g_copy), torch.zeros_like(g_copy)))
            probs_combined = torch.cat([(1.0 - g_eff) * p_vocab, g_eff * attn_ptr], dim=-1)

            intent_logits = linear_f32(self.intent_head, masked_mean_pool(y_f, nm), scale=scale)
            node_kind_logits = linear_f32(self.node_kind_head, y_f, scale=scale)
            node_mod_logits = linear_f32(self.node_mod_head, y_f, scale=scale)
            query_slot_logits = linear_f32(self.query_slot_head, y_f, scale=scale).squeeze(-1)
            pair = F.silu(linear_f32(self.edge_src_proj, y_f).unsqueeze(2) + linear_f32(self.edge_dst_proj, y_f).unsqueeze(1))
            edge_logits = linear_f32(self.edge_cls, pair)

        return CodaOutput(
            logits_vocab, logits_ptr, g_copy, probs_combined, dec_h,
            intent_logits, node_kind_logits, node_mod_logits, query_slot_logits, edge_logits,
            copy_logits=copy_logits,
        )


class ConstructionScorer(MupScaleBufferMixin, nn.Module):
    """Lightweight neural scorer ranking SQLite procedural constructions & collocations."""

    DEFAULT_FEAT_DIM: int = _DEFAULT_CX_FEAT_DIM

    def __init__(self, d_model: int, *, feat_dim: int = _DEFAULT_CX_FEAT_DIM, hidden_dim: int | None = None) -> None:
        super().__init__()
        if d_model < 1 or feat_dim < 1:
            raise ValueError(f"Invalid d_model={d_model}, feat_dim={feat_dim}")
        self.d_model, self.feat_dim = int(d_model), int(feat_dim)
        self.hidden_dim = max(16, self.d_model // 4) if hidden_dim is None else int(hidden_dim)
        self._init_mup_logit_scale(1.0)
        self.ctx_proj = mark_hidden_linear(nn.Linear(self.d_model, self.hidden_dim, bias=False))
        self.intent_embed = nn.Embedding(closed_vocab_sizes()["Intent"], self.hidden_dim)
        self.feat_proj = mark_input_proj(nn.Linear(self.feat_dim, self.hidden_dim, bias=True))
        self.score_head = mark_readout_head(nn.Linear(self.hidden_dim, 1, bias=True))

    def forward(
        self, pooled_y: torch.Tensor, cand_features: torch.Tensor, *,
        intent_ids: torch.Tensor | None = None, intent_emb: torch.Tensor | None = None,
        cand_mask: torch.Tensor | None = None, node_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if pooled_y.ndim == 3:
            nm = as_bool_mask(node_mask, (pooled_y.shape[0], pooled_y.shape[1]), pooled_y.device, "node_mask")
            y_vec = masked_mean_pool(pooled_y.float(), nm)
        elif pooled_y.ndim == 2:
            y_vec = pooled_y.float()
        else:
            raise ValueError(f"pooled_y expected [B, d] or [B, M, d], got {tuple(pooled_y.shape)}")
        if cand_features.ndim != 3 or cand_features.shape[-1] != self.feat_dim:
            raise ValueError(f"cand_features expected [B, N_cx, {self.feat_dim}], got {tuple(cand_features.shape)}")
        bsz, n_cx, _ = cand_features.shape
        dev = pooled_y.device
        cm = as_bool_mask(cand_mask, (bsz, n_cx), dev, "cand_mask")
        if n_cx == 0:
            return torch.empty((bsz, 0), device=dev, dtype=torch.float32)
        with torch.amp.autocast(device_type=dev.type, enabled=False):
            ctx = linear_f32(self.ctx_proj, y_vec)
            if intent_emb is not None:
                ie = intent_emb.to(device=dev, dtype=torch.float32)
                ctx = ctx + (linear_f32(self.ctx_proj, ie) if ie.shape[-1] == self.d_model else ie)
            elif intent_ids is not None:
                ctx = ctx + self.intent_embed(intent_ids.to(device=dev, dtype=torch.long)).float()
            cf_safe = zero_masked(cand_features.to(device=dev, dtype=torch.float32), cm)
            feat_h = linear_f32(self.feat_proj, cf_safe)
            ctx_u = ctx.unsqueeze(1)
            scale_t = self.mup_logit_scale.to(device=dev, dtype=torch.float32)
            dot_scale = torch.sqrt(scale_t.clamp_min(0.0) / float(self.hidden_dim))
            h = F.silu(feat_h + ctx_u)
            scores = (
                linear_f32(self.score_head, h, scale=scale_t).squeeze(-1)
                + (feat_h * ctx_u).sum(dim=-1) * dot_scale
            )
            if cm is not None:
                scores = scores.masked_fill(~cm, float("-inf"))
        return scores

    @staticmethod
    def graph_structural_hints(graph: BinGraph) -> tuple[set[str], str | None, bool]:
        """Extract root ``(roles, predicate, has_neg)`` directly from any ``BinGraph``."""
        by_sid = {int(n.slot_id): n for n in graph.nodes if n.kind != NodeKind.PAD}
        if not by_sid:
            return set(), None, False
        sub_targets = {int(e.dst) for e in graph.edges if e.edge_type in CLAUSE_CONNECTOR_EDGES}
        pred_sids = sorted(sid for sid, n in by_sid.items() if n.kind == NodeKind.EVENT_PRED)
        root_cands = [sid for sid in pred_sids if sid not in sub_targets] or pred_sids or sorted(by_sid)
        root_sid = root_cands[0]
        root = by_sid[root_sid]
        roles = {
            e.edge_type.name
            for e in graph.edges
            if int(e.src) == root_sid
            and e.edge_type != EdgeType.NO_EDGE
            and e.edge_type not in CLAUSE_CONNECTOR_EDGES
        }
        has_neg = bool(int(root.modifiers) & int(ModifierFlag.NEG))
        return roles, root.concept_id, has_neg

    @staticmethod
    def extract_row_features(
        rows: Sequence[Mapping[str, Any]], *, target_lang: str | Lang | None = None,
        target_intent: str | Intent | None = None, collocation_scores: Sequence[float] | None = None,
        frame_roles: Collection[str] | None = None, frame_predicate: str | None = None,
        frame_has_neg: bool = False, feat_dim: int = _DEFAULT_CX_FEAT_DIM,
        device: torch.device | str | None = None,
    ) -> torch.Tensor:
        dim_i = require_strict_int(feat_dim, "feat_dim", minimum=1)
        ln = target_lang.name if isinstance(target_lang, Lang) else (target_lang.upper() if isinstance(target_lang, str) else None)
        it = target_intent.name if isinstance(target_intent, Intent) else (target_intent.upper() if isinstance(target_intent, str) else None)
        if not rows:
            return torch.empty((1, 0, dim_i), device=device, dtype=torch.float32)
        f_roles = frozenset(str(x).upper() for x in frame_roles) if frame_roles is not None else None
        feats: list[list[float]] = []
        for i, r in enumerate(rows):
            status = str(r.get("status", "SEED")).upper()
            prio = max(_safe_cx_float(r.get("priority", 1.0), 0.0), 0.0)
            mdl = _safe_cx_float(r.get("mdl_gain", 0.0), 0.0)
            usage = max(_safe_cx_float(r.get("usage_count", 0.0), 0.0), 0.0)
            colloc = (
                _safe_cx_float(collocation_scores[i], 0.0)
                if (collocation_scores is not None and i < len(collocation_scores))
                else 0.0
            )
            base = [
                math.log1p(prio),
                math.tanh(mdl / 10.0),
                math.log1p(usage) / 10.0,
                1.0 if status in {"SEED", "VERIFIED"} else 0.0,
                1.0 if status == "CANDIDATE" else 0.0,
                1.0 if (ln is not None and str(r.get("lang", "")).upper() == ln) else 0.0,
                1.0 if (it is not None and str(r.get("intent", "")).upper() == it) else 0.0,
                math.tanh(colloc),
            ]
            if dim_i <= 8:
                feats.append(base[:dim_i])
                continue
            tmpl_raw = _decode_cx_json(r, "frame_template", "frame_template_json", {})
            tmpl: Mapping[str, Any] = tmpl_raw if isinstance(tmpl_raw, Mapping) else {}
            pat = _cx_str_seq(_decode_cx_json(r, "pattern", "pattern_json", ()))
            req_roles = {str(x).upper() for x in _cx_str_seq(tmpl.get("required_roles"))}
            opt_roles = {str(x).upper() for x in _cx_str_seq(tmpl.get("optional_roles"))}
            all_roles = req_roles | opt_roles
            pred_set = {str(p) for p in _cx_str_seq(tmpl.get("predicates"))}
            if f_roles is not None:
                req_cov = (len(req_roles & f_roles) / len(req_roles)) if req_roles else 1.0
                miss_req = (len(req_roles - f_roles) / len(req_roles)) if req_roles else 0.0
                union_sz = len(all_roles | f_roles)
                role_jacc = (len(all_roles & f_roles) / union_sz) if union_sz else 1.0
                extra_unm = (len(f_roles - all_roles) / len(f_roles)) if f_roles else 0.0
            else:
                req_cov = miss_req = role_jacc = extra_unm = 0.0
            if frame_predicate is not None:
                pred_match = (1.0 if frame_predicate in pred_set else 0.0) if pred_set else 0.5
            else:
                pred_match = 0.0
            pat_has_neg = any(isinstance(e, Mapping) and str(e.get("kind", "")).lower() == "neg" for e in pat)
            has_neg_elem = (1.0 if pat_has_neg else -1.0) if frame_has_neg else (1.0 if pat_has_neg else 0.0)
            has_prep_elem = (
                1.0
                if any(
                    isinstance(e, Mapping)
                    and str(e.get("kind", "")).lower() == "pred"
                    and str(e.get("pos", "")).upper() == "PREP"
                    for e in pat
                )
                else 0.0
            )
            pat_len_norm = math.tanh(len(pat) / 10.0)
            struct = [req_cov, miss_req, role_jacc, extra_unm, pred_match, has_neg_elem, has_prep_elem, pat_len_norm]
            if dim_i <= 16:
                feats.append((base + struct)[:dim_i])
                continue
            cid = str(r.get("construction_id", "") or "")
            feats.append(base + struct + _cx_id_hash_features(cid, dim=dim_i - 16))
        return torch.tensor([feats], device=device, dtype=torch.float32)

    def score_rows(
        self, pooled_y: torch.Tensor, rows: Sequence[Mapping[str, Any]], *, intent_id: int | Intent | None = None,
        target_lang: str | Lang | None = None, target_intent: str | Intent | None = None,
        collocation_scores: Sequence[float] | None = None,
        frame_roles: Collection[str] | None = None, frame_predicate: str | None = None,
        frame_has_neg: bool = False,
    ) -> tuple[torch.Tensor, int | None]:
        y_in = pooled_y.unsqueeze(0) if pooled_y.ndim == 1 else pooled_y[:1]
        feats = self.extract_row_features(
            rows,
            target_lang=target_lang,
            target_intent=target_intent,
            collocation_scores=collocation_scores,
            frame_roles=frame_roles,
            frame_predicate=frame_predicate,
            frame_has_neg=frame_has_neg,
            feat_dim=self.feat_dim,
            device=y_in.device,
        )
        if feats.shape[1] == 0:
            return torch.empty((0,), device=y_in.device, dtype=torch.float32), None
        ids = torch.tensor([int(intent_id)], device=y_in.device, dtype=torch.long) if intent_id is not None else None
        scores = self.forward(y_in, feats, intent_ids=ids).squeeze(0)
        return scores, int(torch.argmax(scores).item())
