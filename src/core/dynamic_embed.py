"""Closed-class, Dynamic Concept Prototype & UTF-8 byte OOV encoders plus muP init (§4.2–§4.6)."""

from __future__ import annotations

import hashlib
import math
import weakref
from collections import deque
from collections.abc import Sequence
from typing import Any

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from src.config import EffectiveConfig
from src.core import layers as _L
from src.memory.store import unpack_embed
from src.representation import graph as _G
from src.representation.oov import BYTE_VOCAB_SIZE, PAD_ID
from src.representation.surface_common import ParticleHint, cached_get_concept, scoped_store_cache

_NORM_EPS_ZERO = 1e-12
_COMP_CACHE: weakref.WeakKeyDictionary[Any, tuple[Any, dict[tuple[str, int, int], dict[str, Any]]]] = weakref.WeakKeyDictionary()


def stable_onto_bucket(key: str, num_buckets: int) -> int:
    """Deterministically map an ontology/property key into `[0, num_buckets)` via `blake2b`."""
    if num_buckets < 1:
        raise ValueError(f"num_buckets must be >= 1, got {num_buckets}")
    return int.from_bytes(hashlib.blake2b(key.encode("utf-8"), digest_size=8).digest(), "little") % num_buckets


def _is_rej(row: dict[str, Any] | None) -> bool:
    return row is not None and str(row.get("status", "SEED")).upper() == "REJECTED"


def _is_inactive(row: dict[str, Any] | None) -> bool:
    return row is not None and str(row.get("status", "SEED")).upper() not in {"SEED", "VERIFIED"}


def _get_concept_status_aware(
    store: Any,
    concept_id: str,
    cache: dict[str, dict[str, Any] | None],
) -> dict[str, Any] | None:
    """Resolve `concept_id` honoring `main` `REJECTED` tombstones without shadowing packs via `CANDIDATE`."""
    if concept_id in cache:
        return cache[concept_id]
    try:
        # Active or REJECTED in main-first order (so main REJECTED overrides RO packs,
        # while main CANDIDATE does not shadow an active RO-pack entry).
        row = store.get_concept(concept_id, include_candidates=False, include_rejected=True)
        if row is None:
            # Distinguish CANDIDATE-only concepts (blocked from inheriting edges) from absent IDs.
            row = store.get_concept(concept_id, include_candidates=True, include_rejected=False)
    except TypeError:
        row = cached_get_concept(store, concept_id)
    cache[concept_id] = row
    return row


def _unpack_embed_ro(blob: Any, store: Any, dim: int) -> tuple[np.ndarray, bool] | None:
    if blob is None:
        vec = np.zeros((dim,), dtype=np.float32)
        vec.flags.writeable = False
        return vec, False
    if int(getattr(store, "concept_vec_dim", dim)) != dim:
        return None
    try:
        vec = unpack_embed(blob, dim=dim, dtype=getattr(store, "embed_storage_dtype", None))
    except ValueError:
        return None
    nz = bool(np.linalg.norm(vec) > _NORM_EPS_ZERO)
    vec.flags.writeable = False
    return vec, nz


def _open_comp_cache(store: Any) -> dict[tuple[str, int, int], dict[str, Any]] | None:
    k_ep, g_ver, conn = getattr(store, "knowledge_epoch", None), getattr(store, "_graph_version", None), getattr(store, "conn", None)
    if k_ep is None:
        return None
    try:
        if g_ver is None or conn is None:
            stamp: Any = (k_ep,)
        else:
            row = conn.execute("SELECT graph_epoch FROM temp._bin_epoch_state WHERE id = 1").fetchone()
            stamp = (k_ep, int(g_ver), int(row[0]) if row is not None else 0)
        entry = _COMP_CACHE.get(store)
        if entry is not None and entry[0] == stamp:
            return entry[1]
        cmap: dict[tuple[str, int, int], dict[str, Any]] = {}
        _COMP_CACHE[store] = (stamp, cmap)
        return cmap
    except Exception:
        return None


def _rel_dsts(store: Any, src_id: str, rel_type: str, *, include_rels: bool = True, sign: int = 1) -> set[str]:
    out = {str(r["dst_id"]) for r in store.get_concept_relations(src_id=src_id, rel_type=rel_type) if r.get("dst_id")} if (include_rels and hasattr(store, "get_concept_relations")) else set()
    if hasattr(store, "get_active_facts"):
        out.update(str(f["dst_id"]) for f in store.get_active_facts(src_id=src_id, rel_type=rel_type) if f.get("dst_id") and ((int(f.get("polarity", 1)) > 0) if sign > 0 else (int(f.get("polarity", 1)) < 0)))
    return out


def _stored_embeds(store: Any, ids: Sequence[str], dim: int) -> dict[str, np.ndarray]:
    out: dict[str, np.ndarray] = {}
    for cid in ids:
        row = cached_get_concept(store, cid)
        if row and row.get("embed") is not None:
            unpacked = _unpack_embed_ro(row["embed"], store, dim)
            if unpacked is not None and unpacked[1]:
                out[cid] = unpacked[0]
    return out


def _match_weight(x: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    x = x.to(device=w.device) if x.device != w.device else x
    return x.to(dtype=w.dtype) if (x.dtype != w.dtype and not torch.is_autocast_enabled(w.device.type)) else x


class ClosedClassEmbeddings(nn.Module):
    """Embeddings for all closed-class Enum vocabularies, surface hints, slots & modifiers."""

    def __init__(self, d_model: int, max_entity_slots: int, *, include_surface_hints: bool = True, include_unused_embeds: bool = False) -> None:
        super().__init__()
        if d_model < 1 or max_entity_slots < 1:
            raise ValueError(f"d_model and max_entity_slots must be >= 1, got ({d_model}, {max_entity_slots})")
        self.d_model, self.max_entity_slots = int(d_model), int(max_entity_slots)
        self.include_surface_hints = bool(include_surface_hints)
        self.include_unused_embeds = bool(include_unused_embeds)
        self.vocab_sizes: dict[str, int] = {**_G.closed_vocab_sizes(), "ParticleHint": len(ParticleHint), "OovFlag": 2, "EntitySlot": self.max_entity_slots}
        v = self.vocab_sizes
        self.domain_embed: nn.Embedding | None = nn.Embedding(v["Domain"], self.d_model) if self.include_unused_embeds else None
        self.lang_embed = nn.Embedding(v["Lang"], self.d_model)
        self.intent_embed: nn.Embedding | None = nn.Embedding(v["Intent"], self.d_model) if self.include_unused_embeds else None
        self.node_kind_embed: nn.Embedding | None = nn.Embedding(v["NodeKind"], self.d_model, padding_idx=int(_G.NodeKind.PAD)) if self.include_unused_embeds else None
        self.edge_type_embed = nn.Embedding(v["EdgeType"], self.d_model, padding_idx=int(_G.EdgeType.NO_EDGE))
        self.pos_embed = nn.Embedding(v["PosTag"], self.d_model, padding_idx=int(_G.PosTag.PAD)) if include_surface_hints else None
        self.particle_embed = nn.Embedding(v["ParticleHint"], self.d_model, padding_idx=int(ParticleHint.NONE)) if include_surface_hints else None
        self.oov_embed = nn.Embedding(v["OovFlag"], self.d_model) if include_surface_hints else None
        self.slot_embed = nn.Embedding(self.max_entity_slots, self.d_model)
        self.modifier_proj = _L.mark_input_proj(nn.Linear(_G.NUM_MODIFIER_BITS, self.d_model, bias=False))

    def embed_surface_hints(self, cand_closed_ids: torch.Tensor, *, surf_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Sum `(lang_id, pos_hint, particle_id, oov_flag)` embeddings for `[B, L, 4]`."""
        if self.pos_embed is None or self.particle_embed is None or self.oov_embed is None:
            raise RuntimeError("embed_surface_hints requires include_surface_hints=True")
        if cand_closed_ids.shape[-1] != 4:
            raise ValueError(f"Expected cand_closed_ids trailing dim 4, got {tuple(cand_closed_ids.shape)}")
        dev = self.lang_embed.weight.device
        sm = _L.as_bool_mask(surf_mask, tuple(cand_closed_ids.shape[:-1]), dev, "surf_mask")
        ids = cand_closed_ids.to(device=dev, dtype=torch.long)
        if sm is not None:
            ids = torch.where(sm.unsqueeze(-1), ids, torch.zeros_like(ids))
        out = self.lang_embed(ids[..., 0]) + self.pos_embed(ids[..., 1]) + self.particle_embed(ids[..., 2]) + self.oov_embed(ids[..., 3])
        return _L.zero_masked(out, sm)

    def embed_node_modifiers(self, node_modifiers: torch.Tensor) -> torch.Tensor:
        """Project binary/float modifier flags `[..., NUM_MODIFIER_BITS]` -> `[..., d_model]`."""
        if node_modifiers.shape[-1] != _G.NUM_MODIFIER_BITS:
            raise ValueError(f"Expected trailing dim {_G.NUM_MODIFIER_BITS}, got {tuple(node_modifiers.shape)}")
        return self.modifier_proj(_match_weight(node_modifiers, self.modifier_proj.weight))

    def embed_slots(self, num_slots: int, device: torch.device | str | None = None, dtype: torch.dtype | None = None) -> torch.Tensor:
        """Return slot binding embeddings `[num_slots, d_model]` for `0 .. num_slots - 1`."""
        if not (0 <= num_slots <= self.max_entity_slots):
            raise ValueError(f"num_slots must be in [0, {self.max_entity_slots}], got {num_slots}")
        w_dev = self.slot_embed.weight.device
        out = self.slot_embed(torch.arange(num_slots, device=w_dev, dtype=torch.long))
        t_dev, t_dt = (w_dev if device is None else torch.device(device)), (out.dtype if dtype is None else dtype)
        return out.to(device=t_dev, dtype=t_dt) if (out.device != t_dev or out.dtype != t_dt) else out


class DynamicConceptEncoder(nn.Module):
    """Compositional prototype encoder `Norm(W_onto * A(c) + W_prop * P(c) + W_id * v_c)` (§4.3(1))."""

    def __init__(self, d_model: int, concept_vec_dim: int, max_entity_slots: int, *, norm_type: str = "rmsnorm", norm_eps: float = 1e-6, num_onto_buckets: int = 128, slot_embed: nn.Embedding | None = None, modifier_proj: nn.Linear | None = None) -> None:
        super().__init__()
        if min(d_model, concept_vec_dim, max_entity_slots, num_onto_buckets) < 1:
            raise ValueError("Dimensions and num_onto_buckets must all be >= 1")
        self.d_model, self.concept_vec_dim = int(d_model), int(concept_vec_dim)
        self.max_entity_slots, self.num_onto_buckets = int(max_entity_slots), int(num_onto_buckets)
        self.w_onto = _L.mark_input_proj(nn.Linear(self.concept_vec_dim, self.d_model, bias=False))
        self.w_prop = _L.mark_input_proj(nn.Linear(self.concept_vec_dim, self.d_model, bias=False))
        self.w_id = _L.mark_input_proj(nn.Linear(self.concept_vec_dim, self.d_model, bias=False))
        self.onto_embed = nn.Embedding(self.num_onto_buckets, self.concept_vec_dim)
        self.norm = _L.build_norm(norm_type, self.d_model, eps=norm_eps)
        if slot_embed is not None and (slot_embed.embedding_dim != self.d_model or slot_embed.num_embeddings < self.max_entity_slots):
            raise ValueError(f"Incompatible slot_embed ({slot_embed.num_embeddings}, {slot_embed.embedding_dim})")
        self.slot_embed = slot_embed if slot_embed is not None else nn.Embedding(self.max_entity_slots, self.d_model)
        if modifier_proj is not None and (modifier_proj.in_features != _G.NUM_MODIFIER_BITS or modifier_proj.out_features != self.d_model):
            raise ValueError(f"Incompatible modifier_proj ({modifier_proj.in_features} -> {modifier_proj.out_features})")
        self.modifier_proj = modifier_proj if modifier_proj is not None else _L.mark_input_proj(nn.Linear(_G.NUM_MODIFIER_BITS, self.d_model, bias=False))

    def _pool_component(self, vecs: torch.Tensor | None, mask: torch.Tensor | None, bshape: tuple[int, ...], name: str) -> torch.Tensor | None:
        if vecs is None:
            return None
        if vecs.shape[-1] != self.concept_vec_dim:
            raise ValueError(f"{name} trailing dim {vecs.shape[-1]} != {self.concept_vec_dim}")
        if mask is None and tuple(vecs.shape[:-1]) == bshape:
            return vecs
        if vecs.ndim >= 2 and tuple(vecs.shape[:-2]) == bshape:
            return _L.masked_mean_pool(vecs, mask)
        raise ValueError(f"{name} shape {tuple(vecs.shape)} incompatible with batch {bshape}")

    def encode_prototype(self, onto_vecs: torch.Tensor | None, prop_vecs: torch.Tensor | None, id_vecs: torch.Tensor | None, *, onto_mask: torch.Tensor | None = None, prop_mask: torch.Tensor | None = None, pool_axes: bool | None = None) -> torch.Tensor:
        """Compute `e(c) = Norm(W_onto * mean(onto) + W_prop * mean(prop) + W_id * v_c)`."""
        ref = next((t for t in (id_vecs, onto_mask, prop_mask) if t is not None), None)
        if ref is not None:
            bshape = tuple(ref.shape[:-1])
        elif onto_vecs is None and prop_vecs is None:
            raise ValueError("At least one of onto_vecs, prop_vecs, or id_vecs must be provided")
        elif pool_axes is not None:
            lead_t = onto_vecs if onto_vecs is not None else prop_vecs
            assert lead_t is not None
            if pool_axes and lead_t.ndim < 2:
                raise ValueError(f"pool_axes=True requires ndim >= 2, got {tuple(lead_t.shape)}")
            bshape = tuple(lead_t.shape[:-2] if pool_axes else lead_t.shape[:-1])
        elif onto_vecs is not None and prop_vecs is not None:
            ol, pl = tuple(onto_vecs.shape[:-1]), tuple(prop_vecs.shape[:-1])
            if len(pl) == len(ol) + 1 and pl[:-1] == ol:
                bshape = ol
            elif len(ol) == len(pl) + 1 and ol[:-1] == pl:
                bshape = pl
            elif len(ol) == len(pl) >= 2 and ol[:-1] == pl[:-1]:
                bshape = ol[:-1]  # consistently pool dim=-2 for 3D+ [..., K, d_c]
            elif ol == pl:
                bshape = ol  # preserve 1D [d_c] -> [d] and 2D [B, d_c] -> [B, d]
            elif len(ol) == len(pl) == 1:
                bshape = ()  # unbatched [K_o, d_c] + [K_p, d_c] with K_o != K_p
            else:
                raise ValueError(f"Incompatible onto_vecs {tuple(onto_vecs.shape)} and prop_vecs {tuple(prop_vecs.shape)}")
        else:
            single = onto_vecs if onto_vecs is not None else prop_vecs
            assert single is not None
            bshape = tuple(single.shape[:-2] if single.ndim >= 3 else single.shape[:-1])
        o_p = self._pool_component(onto_vecs, onto_mask, bshape, "onto_vecs")
        p_p = self._pool_component(prop_vecs, prop_mask, bshape, "prop_vecs")
        if id_vecs is not None and id_vecs.shape[-1] != self.concept_vec_dim:
            raise ValueError(f"id_vecs trailing dim {id_vecs.shape[-1]} != {self.concept_vec_dim}")
        terms = [proj(_match_weight(v, proj.weight)) for v, proj in ((o_p, self.w_onto), (p_p, self.w_prop), (id_vecs, self.w_id)) if v is not None]
        return self.norm(sum(terms[1:], terms[0]))

    forward = encode_prototype

    def bind_slots(self, concept_embeds: torch.Tensor, slot_ids: torch.Tensor, modifiers: torch.Tensor | None = None) -> torch.Tensor:
        """TPR-style slot binding: `e(c_i) + e_slot(i) + W_mod m_i`."""
        if concept_embeds.shape[-1] != self.d_model:
            raise ValueError(f"Expected trailing dim {self.d_model}, got {concept_embeds.shape[-1]}")
        s_vecs = self.slot_embed(slot_ids.to(device=self.slot_embed.weight.device, dtype=torch.long))
        if concept_embeds.ndim == 3 and s_vecs.ndim == 2 and s_vecs.shape[0] == concept_embeds.shape[1]:
            s_vecs = s_vecs.unsqueeze(0)
        elif s_vecs.shape[:-1] != concept_embeds.shape[:-1]:
            raise ValueError(f"slot_ids {tuple(slot_ids.shape)} incompatible with {tuple(concept_embeds.shape)}")
        out = concept_embeds + s_vecs.to(device=concept_embeds.device, dtype=concept_embeds.dtype)
        if modifiers is not None:
            if modifiers.shape[-1] != _G.NUM_MODIFIER_BITS or modifiers.shape[:-1] != concept_embeds.shape[:-1]:
                raise ValueError(f"modifiers shape {tuple(modifiers.shape)} incompatible with {tuple(concept_embeds.shape)}")
            out = out + self.modifier_proj(_match_weight(modifiers, self.modifier_proj.weight)).to(device=concept_embeds.device, dtype=concept_embeds.dtype)
        return out

    def resolve_concept_components(self, store: Any, concept_id: str, *, max_depth: int = 4) -> dict[str, Any]:
        """Cycle-safe BFS over `IS_A` ancestors & `HAS_PROP` properties from relations + active facts."""
        if max_depth < 0:
            raise ValueError(f"max_depth must be >= 0, got {max_depth}")
        with scoped_store_cache(store):
            ckey, cmap = (concept_id, max_depth, self.concept_vec_dim), _open_comp_cache(store)
            if cmap is not None and ckey in cmap:
                h = cmap[ckey]
                return {**h, "onto_stored_vecs": dict(h["onto_stored_vecs"]), "prop_stored_vecs": dict(h["prop_stored_vecs"])}
            row_cache: dict[str, dict[str, Any] | None] = {}
            root = _get_concept_status_aware(store, concept_id, row_cache)
            root_inactive = _is_inactive(root)
            root_ok = root is not None and not root_inactive
            onto_type = str(root["onto_type"]).strip().upper() if (root_ok and root and root.get("onto_type")) else None
            unpacked = _unpack_embed_ro(root.get("embed") if (root_ok and root) else None, store, self.concept_vec_dim)
            if unpacked is None:
                id_vec, has_id = np.zeros((self.concept_vec_dim,), dtype=np.float32), False
                id_vec.flags.writeable = False
            else:
                id_vec, has_id = unpacked
            ancestors, properties, props_seen = [], [], set()
            if not root_inactive:
                neg_props: set[str] = set()
                neg_ancestors: set[str] = set()
                visited, queue = {concept_id}, deque([(concept_id, 0)])
                while queue:
                    cur, depth = queue.popleft()
                    row = root if cur == concept_id else _get_concept_status_aware(store, cur, row_cache)
                    ok = row is not None and not _is_inactive(row)
                    neg_props.update(_rel_dsts(store, cur, _G.EdgeType.HAS_PROP.name, include_rels=False, sign=-1))
                    c_props = _rel_dsts(store, cur, _G.EdgeType.HAS_PROP.name, sign=1)
                    if ok and row:
                        c_props.update(p for p in (row.get("default_props") or ()) if isinstance(p, str) and p)
                    for p in sorted(c_props - neg_props - props_seen):
                        if not _is_inactive(_get_concept_status_aware(store, p, row_cache)):
                            props_seen.add(p)
                            properties.append(p)
                    if depth < max_depth:
                        neg_ancestors.update(_rel_dsts(store, cur, _G.EdgeType.IS_A.name, include_rels=False, sign=-1))
                        parents = _rel_dsts(store, cur, _G.EdgeType.IS_A.name, sign=1)
                        if ok and row and row.get("parent_id"):
                            parents.add(str(row["parent_id"]))
                        for nxt in sorted(parents - neg_ancestors - visited):
                            if not _is_inactive(_get_concept_status_aware(store, nxt, row_cache)):
                                visited.add(nxt)
                                ancestors.append(nxt)
                                queue.append((nxt, depth + 1))
            res: dict[str, Any] = {
                "concept_id": concept_id, "exists": root_ok, "onto_type": onto_type, "ancestors": tuple(ancestors),
                "onto_keys": tuple(ancestors) if ancestors else ((f"ONTO:{onto_type}",) if onto_type else ()),
                "properties": tuple(properties), "id_vec": id_vec, "has_id_embed": has_id,
                "onto_stored_vecs": _stored_embeds(store, ancestors, self.concept_vec_dim),
                "prop_stored_vecs": _stored_embeds(store, properties, self.concept_vec_dim),
            }
            if cmap is not None:
                cmap[ckey] = res
            return {**res, "onto_stored_vecs": dict(res["onto_stored_vecs"]), "prop_stored_vecs": dict(res["prop_stored_vecs"])}

    def _mean_keys_tensor(self, keys: tuple[str, ...], stored: dict[str, np.ndarray], dev: torch.device, dt: torch.dtype, zero: torch.Tensor) -> torch.Tensor:
        if not keys:
            return zero
        return torch.stack([torch.from_numpy(np.array(stored[k], copy=True)).to(device=dev, dtype=dt) if k in stored else self.onto_embed(torch.tensor(stable_onto_bucket(k, self.num_onto_buckets), device=dev)).to(dtype=dt) for k in keys]).mean(dim=0)

    def encode_concept_from_store(self, store: Any, concept_id: str, *, device: torch.device | str | None = None, dtype: torch.dtype | None = None, max_depth: int = 4) -> torch.Tensor:
        """Encode one SQLite concept ID (including Wake `v_c = 0`) -> `[d_model]`."""
        return self.encode_concepts_from_store(store, [concept_id], device=device, dtype=dtype, max_depth=max_depth)[0]

    def encode_concepts_from_store(self, store: Any, concept_ids: Sequence[str], *, device: torch.device | str | None = None, dtype: torch.dtype | None = None, max_depth: int = 4) -> torch.Tensor:
        """Batch-encode SQLite concept IDs under a single `scoped_store_cache` -> `[N, d_model]`."""
        w_dev, w_dt = self.w_id.weight.device, self.w_id.weight.dtype
        o_dev, o_dt = (w_dev if device is None else torch.device(device)), (w_dt if dtype is None else dtype)
        if not concept_ids:
            return torch.empty((0, self.d_model), device=o_dev, dtype=o_dt)
        with scoped_store_cache(store):
            comps = [self.resolve_concept_components(store, cid, max_depth=max_depth) for cid in concept_ids]
        zero = torch.zeros((self.concept_vec_dim,), device=w_dev, dtype=w_dt)
        onto_b = torch.stack([self._mean_keys_tensor(c["onto_keys"], c["onto_stored_vecs"], w_dev, w_dt, zero) for c in comps])
        prop_b = torch.stack([self._mean_keys_tensor(c["properties"], c["prop_stored_vecs"], w_dev, w_dt, zero) for c in comps])
        id_b = torch.from_numpy(np.stack([c["id_vec"] for c in comps])).to(device=w_dev, dtype=w_dt)
        out = self.encode_prototype(onto_b, prop_b, id_b)
        return out.to(device=o_dev, dtype=o_dt) if (out.device != o_dev or out.dtype != o_dt) else out

    @torch.no_grad()
    def concept_prototype_d_c(self, store: Any, concept_id: str, *, max_depth: int = 4) -> np.ndarray:
        """Return `[d_c]` float32 prototype for `SurfaceAnalysis.build_cand_concept_vecs`."""
        comp = self.resolve_concept_components(store, concept_id, max_depth=max_depth)
        table = self.onto_embed.weight.detach().to(device="cpu", dtype=torch.float32).numpy()
        parts: list[np.ndarray] = []
        for keys, stored in ((comp["onto_keys"], comp["onto_stored_vecs"]), (comp["properties"], comp["prop_stored_vecs"])):
            if keys:
                parts.append(np.mean(np.stack([stored[k] if k in stored else table[stable_onto_bucket(k, self.num_onto_buckets)] for k in keys]), axis=0, dtype=np.float32))
        if comp["has_id_embed"]:
            parts.append(np.asarray(comp["id_vec"], dtype=np.float32))
        return np.zeros((self.concept_vec_dim,), dtype=np.float32) if not parts else np.mean(np.stack(parts), axis=0).astype(np.float32, copy=False)


class ByteOOVEncoder(nn.Module):
    """UTF-8 byte Conv1d + masked attention pooling encoder (`164,736` params on `bin-base`)."""

    def __init__(self, d_model: int, oov_byte_dim: int, *, norm_type: str = "rmsnorm", norm_eps: float = 1e-6) -> None:
        super().__init__()
        if d_model < 1 or oov_byte_dim < 1:
            raise ValueError(f"d_model and oov_byte_dim must be >= 1, got ({d_model}, {oov_byte_dim})")
        self.d_model, self.oov_byte_dim = int(d_model), int(oov_byte_dim)
        db = self.oov_byte_dim
        self.byte_embed = nn.Embedding(BYTE_VOCAB_SIZE, db, padding_idx=PAD_ID)
        self.conv1 = _L.mark_input_proj(nn.Conv1d(db, db, 3, padding=1, bias=False))
        self.conv2 = _L.mark_hidden_linear(nn.Conv1d(db, db, 3, padding=1, bias=False))
        self.byte_norm = _L.build_norm(norm_type, db, eps=norm_eps)
        self.pool_attn = _L.mark_hidden_linear(nn.Linear(db, 1, bias=False))
        self.proj = _L.mark_input_proj(nn.Linear(db, self.d_model, bias=False))
        self.out_norm = _L.build_norm(norm_type, self.d_model, eps=norm_eps)

    def forward(self, surf_bytes: torch.Tensor, surf_mask: torch.Tensor | None = None) -> torch.Tensor:
        if surf_bytes.ndim != 3:
            raise ValueError(f"surf_bytes must be 3D [B, L, C_byte], got {tuple(surf_bytes.shape)}")
        bsz, seq_len, c_byte = surf_bytes.shape
        w_dev, w_dt = self.byte_embed.weight.device, self.byte_embed.weight.dtype
        sm = _L.as_bool_mask(surf_mask, (bsz, seq_len), w_dev, "surf_mask")
        if min(bsz, seq_len, c_byte) == 0:
            return torch.zeros((bsz, seq_len, self.d_model), device=w_dev, dtype=_L.active_compute_dtype(w_dt, w_dev))
        ids = surf_bytes.to(device=w_dev, dtype=torch.long)
        if sm is not None:
            ids = torch.where(sm.unsqueeze(-1), ids, torch.full_like(ids, PAD_ID))
        valid = ids.ne(PAD_ID).reshape(bsz * seq_len, c_byte)
        has_byte = valid.any(dim=-1, keepdim=True)
        hc = self.byte_embed(ids).reshape(bsz * seq_len, c_byte, self.oov_byte_dim).transpose(1, 2)
        vm = valid.unsqueeze(1).to(dtype=hc.dtype)
        hc = F.silu(self.conv1(hc)) * vm
        h = self.byte_norm((F.silu(self.conv2(hc)) * vm).transpose(1, 2))
        scores = self.pool_attn(h).squeeze(-1).to(torch.float32)
        safe = torch.where(has_byte, valid, torch.ones_like(valid))
        attn = torch.softmax(scores.masked_fill(~safe, float("-inf")), dim=-1) * valid.to(torch.float32)
        pooled = torch.bmm(attn.unsqueeze(1), h.to(torch.float32)).squeeze(1).to(dtype=h.dtype)
        out = self.out_norm(self.proj(pooled)).reshape(bsz, seq_len, self.d_model)
        tok_mask = has_byte.reshape(bsz, seq_len) if sm is None else (has_byte.reshape(bsz, seq_len) & sm)
        return _L.zero_masked(out, tok_mask)


def compute_effective_depth(encoder_layers: int, reason_sublayers: int, mean_recurrence: float) -> float:
    """Effective residual depth `N_eff = L_enc + r_bar * L_core`."""
    if encoder_layers < 0 or reason_sublayers < 0 or not math.isfinite(mean_recurrence) or mean_recurrence < 0.0:
        raise ValueError(f"Invalid depth args: ({encoder_layers}, {reason_sublayers}, {mean_recurrence})")
    return float(encoder_layers) + float(mean_recurrence) * float(reason_sublayers)


def mup_width_mult(d_model: int, d_base: int = 128) -> float:
    """Return muP width multiplier `m = d_model / d_base`."""
    if d_model < 1 or d_base < 1:
        raise ValueError(f"d_model and d_base must be >= 1, got ({d_model}, {d_base})")
    return float(d_model) / float(d_base)


@torch.no_grad()
def init_weights(module: nn.Module, cfg: EffectiveConfig, *, use_mup: bool = False, d_base: int = 128, sigma_0: float = 0.02, mean_recurrence: float | None = None, zero_init_readout: bool = False) -> dict[str, float]:
    """Initialize weights with Residual Projection Scaling, optional muP & Delta gate biases."""
    if not math.isfinite(sigma_0) or sigma_0 <= 0.0:
        raise ValueError(f"sigma_0 must be finite and > 0, got {sigma_0}")
    r_bar = (4.0 if cfg.variant.use_adaptive_recurrence else 1.0) if mean_recurrence is None else float(mean_recurrence)
    n_eff = compute_effective_depth(cfg.preset.encoder_layers, cfg.preset.reason_sublayers, r_bar)
    resid_scale, width_mult = 1.0 / math.sqrt(2.0 * max(n_eff, 1.0)), mup_width_mult(cfg.preset.d_model, d_base=d_base)
    counts = dict.fromkeys(("num_linears", "num_embeddings", "num_residual_projs", "num_readout_heads", "num_delta_alpha", "num_delta_beta"), 0.0)
    seen: set[int] = set()
    delta_vals = {"alpha": cfg.memory.delta_alpha_init_bias, "beta": cfg.memory.delta_beta_init_bias}

    def _claim(p: torch.Tensor) -> bool:
        return False if id(p) in seen else (seen.add(id(p)) is None)

    def _set_bias(b: torch.Tensor, dk: str | None) -> None:
        if dk in delta_vals:
            nn.init.constant_(b, delta_vals[dk])
            counts[f"num_delta_{dk}"] += 1.0
        else:
            nn.init.zeros_(b)

    for m in module.modules():
        if _L.should_skip_init(m):
            for p in m.parameters(recurse=True):
                _claim(p)
            continue
        role, dkind = _L.get_init_role(m), _L.get_delta_bias_kind(m)
        if hasattr(m, "mup_logit_scale"):
            sc = (1.0 / width_mult) if use_mup else 1.0
            m.mup_logit_scale.fill_(sc) if isinstance(m.mup_logit_scale, torch.Tensor) else setattr(m, "mup_logit_scale", float(sc))
        set_attn = getattr(m, "set_mup_attention_scale", None)
        if callable(set_attn):
            set_attn(bool(use_mup), d_base=float(d_base))
        if isinstance(m, (_L.RMSNorm, nn.LayerNorm)):
            if m.weight is not None and _claim(m.weight):
                nn.init.ones_(m.weight)
            if isinstance(getattr(m, "bias", None), torch.Tensor) and _claim(m.bias):
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding) and _claim(m.weight):
            nn.init.normal_(m.weight, 0.0, sigma_0)
            if m.padding_idx is not None:
                m.weight[m.padding_idx].zero_()
            counts["num_embeddings"] += 1.0
        elif isinstance(m, (nn.Linear, nn.Conv1d)):
            if _claim(m.weight):
                is_lin = isinstance(m, nn.Linear)
                counts["num_linears"] += 1.0 if is_lin else 0.0
                fan_in = max(1, m.in_features if is_lin else (m.in_channels // m.groups) * m.kernel_size[0])
                base = (1.0 / math.sqrt(fan_in)) if use_mup else sigma_0
                if role == "readout_head":
                    counts["num_readout_heads"] += 1.0
                    nn.init.zeros_(m.weight) if zero_init_readout else nn.init.normal_(m.weight, 0.0, base)
                elif role == "residual_proj":
                    counts["num_residual_projs"] += 1.0
                    nn.init.normal_(m.weight, 0.0, base * resid_scale)
                else:
                    nn.init.normal_(m.weight, 0.0, sigma_0 if role == "input_proj" else base)
            if m.bias is not None and _claim(m.bias):
                _set_bias(m.bias, dkind if isinstance(m, nn.Linear) else None)
        elif isinstance(m, (nn.GRU, nn.GRUCell)):
            for pn, p in m.named_parameters(recurse=False):
                if _claim(p):
                    nn.init.zeros_(p) if "bias" in pn else nn.init.normal_(p, 0.0, (1.0 / math.sqrt(max(1, p.shape[-1]))) if use_mup else sigma_0)
        elif dkind in delta_vals and isinstance(getattr(m, "bias", None), nn.Parameter) and _claim(m.bias):
            _set_bias(m.bias, dkind)
    resid_proj_std = (resid_scale / math.sqrt(cfg.preset.d_model)) if use_mup else (sigma_0 * resid_scale)
    return {"n_eff": n_eff, "mean_recurrence": r_bar, "resid_scale": resid_scale, "width_mult": width_mult, "sigma_0": float(sigma_0), "residual_proj_std": float(resid_proj_std), "use_mup": 1.0 if use_mup else 0.0, **counts}


def build_mup_lr_multipliers(module: nn.Module, d_model: int, *, d_base: int = 128, use_mup: bool = True) -> dict[str, float]:
    """Map parameter name -> LR multiplier (`1.0` for input/embed/readout/1D with `1/m` logit scale, `1/m` for 2D+ hidden)."""
    m_scale = 1.0 / mup_width_mult(d_model, d_base=d_base)
    if not use_mup:
        return {name: 1.0 for name, _ in module.named_parameters()}
    by_name = dict(module.named_modules())
    def _is_base(fn: str, p: torch.Tensor) -> bool:
        own = by_name.get(fn.rsplit(".", 1)[0] if "." in fn else "", module)
        return (
            p.ndim < 2
            or fn == "slot_init"
            or fn.endswith(".slot_init")
            or isinstance(own, (nn.Embedding, _L.RMSNorm, nn.LayerNorm))
            or _L.get_init_role(own) in {"input_proj", "readout_head"}
        )
    return {fn: (1.0 if _is_base(fn, p) else m_scale) for fn, p in module.named_parameters()}


__all__ = ["ByteOOVEncoder", "ClosedClassEmbeddings", "DynamicConceptEncoder", "build_mup_lr_multipliers", "compute_effective_depth", "init_weights", "mup_width_mult", "stable_onto_bucket"]
