"""M3-A math, tensor contract (§4.2), Delta 10k/parity, TBPTT, G0 overfit & grad coverage tests."""

from __future__ import annotations

import dataclasses
import json
import math
import pathlib
import time
from types import SimpleNamespace

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

from src import core as C
from src.config import (
    AblationVariant,
    EffectiveConfig,
    get_default_model_config,
    resolve_effective_config,
)
from src.core.brain import _pad_ptr_mask
from src.env.interface import Feedback, Observation
from src.memory.store import MemoryStore, pack_embed
from src.representation.graph import (
    NUM_MODIFIER_BITS,
    BinGraph,
    Domain,
    EdgeType,
    GraphEdge,
    GraphNode,
    Intent,
    Lang,
    NodeKind,
    PosTag,
    closed_vocab_sizes,
)
from src.representation.oov import BOS_ID, EOS_ID, PAD_ID
from src.representation.surface_common import ParticleHint


def _cpu_cfg(preset: str = "bin-nano", variant: str = "M1") -> EffectiveConfig:
    return resolve_effective_config(
        get_default_model_config(),
        cuda_available=False,
        preset_override=preset,
        variant_override=variant,
        profile_override="cpu-debug",
    )


def _make_batch(
    cfg: EffectiveConfig, bsz: int = 2, seq_len: int = 8, num_cands: int = 2,
    *, seed: int = 42, device: torch.device | str = "cpu", pad_last: int = 2,
) -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    c_byte, d_c, d_m, w = cfg.structure.max_oov_bytes, cfg.preset.concept_vec_dim, cfg.preset.d_model, cfg.memory.local_window_turns
    surf_bytes = torch.zeros((bsz, seq_len, c_byte), dtype=torch.int16)
    surf_mask = torch.ones((bsz, seq_len), dtype=torch.bool)
    for b in range(bsz):
        vlen = max(1, seq_len - (pad_last if b % 2 == 0 else 0))
        surf_mask[b, vlen:] = False
        surf_bytes[b, :vlen, 0] = BOS_ID
        surf_bytes[b, :vlen, 1:5] = torch.randint(65, 122, (vlen, 4), generator=g, dtype=torch.int16)
        surf_bytes[b, :vlen, 5] = EOS_ID
    cc = torch.zeros((bsz, seq_len, 4), dtype=torch.int32)
    cc[..., 0] = torch.randint(0, closed_vocab_sizes()["Lang"], (bsz, seq_len), generator=g, dtype=torch.int32)
    cc[..., 1] = torch.randint(1, len(PosTag), (bsz, seq_len), generator=g, dtype=torch.int32)
    cc[..., 2] = torch.randint(1, len(ParticleHint), (bsz, seq_len), generator=g, dtype=torch.int32)
    cc[..., 3] = torch.randint(0, 2, (bsz, seq_len), generator=g, dtype=torch.int32)
    cc[~surf_mask] = 0
    cv = torch.randn((bsz, seq_len, num_cands, d_c), generator=g) * 0.5
    cm = surf_mask.unsqueeze(-1).expand(bsz, seq_len, num_cands).clone()
    ml = torch.randn((bsz, w, d_m), generator=g) * 0.2
    lm = torch.ones((bsz, w), dtype=torch.bool)
    lm[:, -2:] = False
    me = torch.randn((bsz, 6, d_m), generator=g) * 0.2
    em = torch.ones((bsz, 6), dtype=torch.bool)
    em[:, -1:] = False
    return {k: v.to(device) for k, v in dict(
        surf_bytes=surf_bytes, surf_mask=surf_mask, cand_closed_ids=cc, cand_concept_vecs=cv,
        cand_mask=cm, m_local=ml, local_mask=lm, m_ext=me, ext_mask=em,
    ).items()}


def _fwd(model: C.BinCoreModel, batch: dict[str, torch.Tensor], **overrides) -> C.BinForwardOutput:
    kw = {
        "cand_mask": batch["cand_mask"], "m_local": batch["m_local"], "local_mask": batch["local_mask"],
        "m_ext": batch["m_ext"], "ext_mask": batch["ext_mask"],
    }
    kw.update(overrides)
    return model(batch["surf_bytes"], batch["surf_mask"], batch["cand_closed_ids"], batch["cand_concept_vecs"], **kw)


# 1. Tensor Contract §4.2, enum derivation & empty/all-False mask safety


def test_closed_vocab_sizes_derived_from_enums() -> None:
    sizes = closed_vocab_sizes()
    assert sizes["EdgeType"] == len(EdgeType) == 62
    assert int(EdgeType.LOCKED_BY) == 61
    vocab = C.ClosedOutputVocab()
    assert vocab.edge_type_slice.stop - vocab.edge_type_slice.start == 62
    assert vocab.intent_slice.stop - vocab.intent_slice.start == sizes["Intent"]
    assert vocab.node_kind_slice.stop - vocab.node_kind_slice.start == sizes["NodeKind"]
    assert vocab.modifier_slice.stop - vocab.modifier_slice.start == NUM_MODIFIER_BITS
    assert vocab.lang_slice.stop - vocab.lang_slice.start == sizes["Lang"]
    assert vocab.domain_slice.stop - vocab.domain_slice.start == sizes["Domain"]
    assert vocab.pos_slice.stop - vocab.pos_slice.start == sizes["PosTag"]
    assert C.ActiveRetrievalHead(128).rel_proj.out_features == 62
    ga = C.EdgeBiasedGraphAttention(128, 4)
    assert ga.edge_bias.num_embeddings == ga.edge_val_embed.num_embeddings == 62


@pytest.mark.parametrize("variant", ("B0", "B1", "B2", "M1"))
def test_tensor_contract_all_variants_nano(variant: str) -> None:
    torch.manual_seed(101)
    cfg = _cpu_cfg("bin-nano", variant)
    model = C.build_variant_model(cfg, preset="bin-nano", variant=variant, profile="cpu-debug").eval()
    bsz, seq_len, t_out, m_slots = 2, 10, 3, cfg.structure.max_entity_slots
    d_m, n_h, d_h = cfg.preset.d_model, cfg.preset.n_heads, cfg.preset.d_head
    batch = _make_batch(cfg, bsz, seq_len, seed=11)
    k_ext, v_closed = batch["m_ext"].shape[1], model.coda.vocab.vocab_size
    dec_ids = torch.full((bsz, t_out), model.coda.vocab.bos_id, dtype=torch.long)

    with torch.no_grad():
        out = _fwd(model, batch, dec_input_ids=dec_ids, fixed_steps=3 if model.use_adaptive_recurrence else None, enable_halting=False)

    assert out.h_surf.shape == (bsz, seq_len, d_m) and (out.h_surf[~batch["surf_mask"]] == 0.0).all()
    assert out.x_node.shape == out.z_final.shape == out.y_final.shape == (bsz, m_slots, d_m)
    assert out.node_mask.shape == (bsz, m_slots) and out.node_mask.dtype == torch.bool
    assert out.e_type.shape == (bsz, m_slots, m_slots) and out.e_type.dtype == torch.int16
    assert out.slot_attn.shape == (bsz, seq_len, m_slots) and out.slot_attn.dtype == torch.float32
    if cfg.variant.use_delta_state:
        assert out.delta_state is not None and out.delta_state.shape == (bsz, n_h, d_h, d_h) and out.delta_state.dtype == torch.float32
        assert out.surprise_delta is not None and out.surprise_delta.shape == (bsz,) and out.surprise_delta.dtype == torch.float32
    else:
        assert out.delta_state is None and out.surprise_delta is None
    if cfg.variant.use_adaptive_recurrence:
        assert out.steps_run == 3 and len(out.active_ret_outputs) == 3
        ar0 = out.active_ret_outputs[0]
        assert ar0.g_ret.shape == (bsz, 1) and ar0.g_ret.dtype == torch.float32
        assert ar0.pi_slot.shape == (bsz, m_slots) and ar0.pi_slot.dtype == torch.float32
        assert ar0.pi_rel.shape == (bsz, 62) and ar0.pi_rel.dtype == torch.float32
    else:
        assert out.steps_run == 1 and out.active_ret_outputs == ()
    if cfg.variant.use_verifier_head:
        assert out.p_ver is not None and out.p_ver.shape == (bsz, 3) and out.p_ver.dtype == torch.float32
        assert ((out.p_ver > 0.0) & (out.p_ver < 1.0)).all()
    else:
        assert out.p_ver is None
    assert out.p_halt.shape == (bsz, 1) and out.p_halt.dtype == torch.float32
    assert out.logits_vocab.shape == (bsz, t_out, v_closed) and out.logits_vocab.dtype == torch.float32
    assert out.logits_ptr.shape == (bsz, t_out, m_slots + k_ext) and out.logits_ptr.dtype == torch.float32
    assert out.g_copy.shape == (bsz, t_out, 1) and out.g_copy.dtype == torch.float32
    assert out.edge_logits.shape == (bsz, m_slots, m_slots, 62) and out.edge_logits.dtype == torch.float32
    assert out.probs_combined.shape == (bsz, t_out, v_closed + m_slots + k_ext)
    assert torch.allclose(out.probs_combined.sum(dim=-1), torch.ones((bsz, t_out)), atol=1e-5)


def test_tensor_contract_bin_base_smoke() -> None:
    torch.manual_seed(7)
    cfg = _cpu_cfg("bin-base", "M1")
    model = C.BinCoreModel(cfg).eval()
    with torch.no_grad():
        out = _fwd(model, _make_batch(cfg, 1, 6, seed=7), fixed_steps=2, enable_halting=False)
    assert out.h_surf.shape == (1, 6, 256) and out.x_node.shape == (1, 32, 256)
    assert out.delta_state is not None and out.delta_state.shape == (1, 4, 64, 64) and out.delta_state.dtype == torch.float32
    assert torch.isfinite(out.y_final).all() and torch.isfinite(out.probs_combined).all()


def test_all_false_masks_and_empty_ext_safe() -> None:
    torch.manual_seed(13)
    cfg = _cpu_cfg("bin-nano", "M1")
    model = C.BinCoreModel(cfg).train()
    batch = _make_batch(cfg, 2, 6, seed=13)
    batch["surf_mask"][1] = False
    batch["cand_mask"][1] = False
    batch["cand_concept_vecs"][1] = float("nan")
    batch["local_mask"][1] = False
    batch["m_local"][1] = float("nan")
    nm = torch.ones((2, cfg.structure.max_entity_slots), dtype=torch.bool)
    nm[1] = False
    nm[0, 8:] = False
    out = _fwd(
        model, batch, node_mask=nm,
        m_ext=torch.empty((2, 0, cfg.preset.d_model)), ext_mask=torch.empty((2, 0), dtype=torch.bool),
        fixed_steps=2, enable_halting=False,
    )
    for t in (out.h_surf, out.x_node, out.z_final, out.y_final):
        assert torch.isfinite(t).all() and (t[1] == 0.0).all()
    assert out.delta_state is not None and torch.isfinite(out.delta_state).all() and (out.delta_state[1] == 0.0).all()
    assert out.surprise_delta is not None and out.surprise_delta[1].item() == 0.0
    assert torch.isfinite(out.probs_combined).all()
    (out.y_final.sum() + out.intent_logits.sum() + out.logits_vocab.sum()).backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters() if p.grad is not None)


# 2. AMP fp32 / bfloat16 without NaN (CPU & CUDA)


def _run_amp_check(device_type: str, amp_dtype: torch.dtype | None) -> None:
    torch.manual_seed(21)
    dev = torch.device(device_type)
    cfg = _cpu_cfg("bin-nano", "M1")
    model = C.BinCoreModel(cfg).to(dev).train()
    batch = _make_batch(cfg, 2, 8, seed=21, device=dev)
    action = torch.randn((2, cfg.preset.d_model), device=dev)
    with torch.amp.autocast(device_type=device_type, dtype=amp_dtype or torch.float32, enabled=amp_dtype is not None):
        out = _fwd(model, batch, fixed_steps=3, tbptt_steps_override=2, enable_halting=False, world_action_vec=action)
        loss = (
            out.intent_logits.sum() + out.logits_vocab.sum() + out.logits_ptr.sum() + out.g_copy.sum()
            + (out.verifier_logits.sum() if out.verifier_logits is not None else 0.0)
            + (out.z_next_pred.float().sum() if out.z_next_pred is not None else 0.0)
        )
    assert out.delta_state is not None and out.delta_state.dtype == torch.float32
    assert out.surprise_delta is not None and out.surprise_delta.dtype == torch.float32
    assert out.p_ver is not None and out.p_ver.dtype == torch.float32 and out.p_halt.dtype == torch.float32
    assert out.logits_vocab.dtype == out.logits_ptr.dtype == torch.float32
    if amp_dtype is not None:
        assert out.h_surf.dtype == out.y_final.dtype == amp_dtype
    for name in ("h_surf", "x_node", "z_final", "y_final", "delta_state", "p_ver", "p_halt", "probs_combined"):
        assert torch.isfinite(getattr(out, name)).all(), f"Non-finite {name} on {device_type} {amp_dtype}"
    loss.backward()
    for name, p in model.named_parameters():
        if p.grad is not None:
            assert torch.isfinite(p.grad).all(), f"Non-finite grad {name} on {device_type} {amp_dtype}"


def test_amp_fp32_and_bf16_cpu() -> None:
    _run_amp_check("cpu", None)
    _run_amp_check("cpu", torch.bfloat16)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA not available")
def test_amp_fp32_and_bf16_cuda() -> None:
    _run_amp_check("cuda", None)
    if torch.cuda.is_bf16_supported():
        _run_amp_check("cuda", torch.bfloat16)


# 3. Competitive SlotAttentionExtractor


def test_slot_attention_competitive_softmax_and_non_collapse() -> None:
    torch.manual_seed(33)
    cfg = _cpu_cfg("bin-nano", "M1")
    ext = C.SlotAttentionExtractor.from_config(cfg).eval()
    h_surf = torch.randn((3, 12, cfg.preset.d_model))
    sm = torch.ones((3, 12), dtype=torch.bool)
    sm[0, 7:] = False
    sm[1, :] = False
    sm[2, 10:] = False
    with torch.no_grad():
        so = ext(h_surf, sm)
        with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
            so_bf = ext(h_surf, sm)
    for res in (so, so_bf):
        assert res.attn.dtype == torch.float32
        sums = res.attn.sum(dim=-1)
        assert torch.allclose(sums[sm], torch.ones_like(sums[sm]), atol=1e-5)
        assert (res.attn[~sm] == 0.0).all() and (res.slots[1] == 0.0).all() and torch.isfinite(res.slots).all()
    s0 = F.normalize(so.slots[0], dim=-1)
    off = (s0 @ s0.T)[~torch.eye(s0.shape[0], dtype=torch.bool)]
    assert off.abs().mean().item() < 0.85


# 4. Permutation equivariance (NO RoPE in core) vs. RoPE order sensitivity


def test_graph_attention_permutation_equivariance_and_r0_zero() -> None:
    torch.manual_seed(44)
    attn = C.EdgeBiasedGraphAttention(128, 4).eval()
    u = torch.randn((2, 10, 128))
    et = torch.randint(0, 62, (2, 10, 10), dtype=torch.int16)
    nm = torch.tensor([[True] * 7 + [False] * 3, [True] * 5 + [False] * 5])
    with torch.no_grad():
        base = attn(u, et, nm)
        for sd in (1, 2, 3):
            pi = torch.randperm(10, generator=torch.Generator().manual_seed(sd))
            assert torch.allclose(attn(u[:, pi], et[:, pi][:, :, pi], nm[:, pi]), base[:, pi], atol=1e-5)
    e_lk = torch.zeros((1, 4, 4), dtype=torch.int16)
    e_lk[0, 0, 1] = int(EdgeType.LOCKED_BY)
    us = torch.randn((1, 4, 128))
    ref = attn(us, e_lk).detach()
    with torch.no_grad():
        attn.edge_val_embed.weight[int(EdgeType.NO_EDGE)].fill_(1e4)
    attn.zero_grad()
    out = attn(us, e_lk)
    assert torch.allclose(out, ref, atol=1e-6)
    out.sum().backward()
    assert attn.edge_val_embed.weight.grad is not None
    assert (attn.edge_val_embed.weight.grad[0] == 0.0).all()
    assert attn.edge_val_embed.weight.grad[int(EdgeType.LOCKED_BY)].abs().sum().item() > 0.0


def test_dual_state_core_permutation_equivariance_and_ext_invariance() -> None:
    torch.manual_seed(45)
    cfg = _cpu_cfg("bin-nano", "M1")
    core, lw = C.RecurrentReasoningCore(cfg).eval(), C.LocalWindowCrossAttention.from_config(cfg).eval()
    dm, ea = C.GatedDeltaMemory.from_config(cfg).eval(), C.ExternalFactCrossAttention.from_config(cfg).eval()
    d_m = cfg.preset.d_model
    x = torch.randn((2, 8, d_m))
    et = torch.randint(0, 62, (2, 8, 8), dtype=torch.int16)
    nm = torch.tensor([[True] * 6 + [False] * 2, [True] * 8])
    me, em = torch.randn((2, 9, d_m)), torch.tensor([[True] * 5 + [False] * 4, [True] * 9])
    ml, lm = torch.randn((2, 4, d_m)), torch.tensor([[True, True, False, False], [True, True, True, False]])
    ds = torch.randn((2, cfg.preset.n_heads, cfg.preset.d_head, cfg.preset.d_head))
    pn, pk = torch.randperm(8), torch.randperm(9)
    with torch.no_grad():
        rb = core(x, et, node_mask=nm, m_ext=me, ext_mask=em, fixed_steps=3, enable_halting=False, local_window_attn=lw, m_local=ml, local_mask=lm, delta_memory=dm, delta_state=ds)
        rp = core(x[:, pn], et[:, pn][:, :, pn], node_mask=nm[:, pn], m_ext=me[:, pk], ext_mask=em[:, pk], fixed_steps=3, enable_halting=False, local_window_attn=lw, m_local=ml, local_mask=lm, delta_memory=dm, delta_state=ds)
        assert torch.allclose(rp.z_final, rb.z_final[:, pn], atol=1e-5)
        assert torch.allclose(rp.y_final, rb.y_final[:, pn], atol=1e-5)
        assert torch.allclose(ea(x[:, pn], me[:, pk], em[:, pk], query_mask=nm[:, pn]), ea(x, me, em, query_mask=nm)[:, pn], atol=1e-5)


def test_surface_encoder_rope_is_order_sensitive() -> None:
    torch.manual_seed(46)
    cfg = _cpu_cfg("bin-nano", "M1")
    enc = C.SurfaceComprehensionEncoder.from_config(cfg).eval()
    x, mask = torch.randn((1, 8, cfg.preset.d_model)), torch.ones((1, 8), dtype=torch.bool)
    pi = torch.tensor([7, 3, 0, 5, 2, 6, 1, 4])
    with torch.no_grad():
        assert (enc(x[:, pi], mask) - enc(x, mask)[:, pi]).abs().max().item() > 1e-2


# 5. 10,000-step GatedDeltaMemory stability, negative eigenvalues, parity & snapshots


def test_delta_memory_10000_step_stability_and_spectrum() -> None:
    torch.manual_seed(55)
    n_h, d_h, steps = 4, 32, 10_000
    state = torch.zeros((1, n_h, d_h, d_h), dtype=torch.float32)
    keys, vals = torch.randn((steps, 1, n_h, d_h)), torch.randn((steps, 1, n_h, d_h))
    alphas = 0.5 + 0.499 * torch.rand((steps, 1, n_h))
    betas = 0.05 + 1.93 * torch.rand((steps, 1, n_h))  # (0.05, 1.98), exercises negative eigenvalues
    max_frob, saw_neg = 0.0, False
    with torch.no_grad():
        for t in range(steps):
            k_t, v_t, a_t, b_t = keys[t], vals[t], alphas[t], betas[t]
            nxt, _ = C.symmetric_delta_update(state, k_t, v_t, a_t, b_t, eps=1e-6)
            if t % 1000 == 0 or (not saw_neg and (b_t > 1.2).any()):
                m_t = C.transition_matrix(k_t, a_t, b_t, eps=1e-6)
                assert torch.allclose(m_t, m_t.transpose(-1, -2), atol=1e-7)
                k_hat = k_t / (k_t.norm(dim=-1, keepdim=True) + 1e-6)
                assert torch.allclose(nxt, state @ m_t + b_t[..., None, None] * (v_t.unsqueeze(-1) * k_hat.unsqueeze(-2)), atol=1e-4)
                sv = torch.linalg.svdvals(m_t)
                assert torch.allclose(sv.max(dim=-1).values, a_t, atol=1e-5) and (sv < 1.0).all()
                saw_neg = saw_neg or bool((torch.linalg.eigvalsh(m_t) < 0.0).any())
            state = nxt
            if t % 200 == 0 or t == steps - 1:
                assert torch.isfinite(state).all()
                max_frob = max(max_frob, float(state.norm().item()))
    assert saw_neg and math.isfinite(max_frob) and max_frob < 500.0
    print(f"[delta-10k] max_frob={max_frob:.4f}")

    cfg = _cpu_cfg("bin-nano", "M1")
    dm_pos, dm_neg = C.GatedDeltaMemory.from_config(cfg, beta_scale=1.0).eval(), C.GatedDeltaMemory.from_config(cfg, beta_scale=2.0).eval()
    with torch.no_grad():
        op = dm_pos.step(torch.randn((4, cfg.preset.d_model)) * 3.0)
        assert ((op.beta > 0.0) & (op.beta < 1.0)).all()
        assert (torch.linalg.eigvalsh(C.transition_matrix(torch.randn((4, cfg.preset.n_heads, cfg.preset.d_head)), op.alpha, op.beta)) > 0.0).all()
        sm = dm_neg.init_state(2)
        for _ in range(500):
            sm = dm_neg.step(torch.randn((2, cfg.preset.d_model)) * 2.0, sm).state
        assert torch.isfinite(sm).all() and sm.norm().item() < 1e3


def test_delta_memory_parity_constructive_and_learned() -> None:
    torch.manual_seed(56)
    for length in (16, 32, 64):
        bits = torch.randint(0, 2, (32, length))
        st = torch.eye(4).view(1, 1, 4, 4).expand(32, 1, 4, 4).clone()
        key, zv = torch.zeros((32, 1, 4)), torch.zeros((32, 1, 4))
        key[..., 0] = 1.0
        for t in range(length):
            st, _ = C.symmetric_delta_update(st, key, zv, 1.0, (2.0 * bits[:, t].float()).view(32, 1), normalize_key=False)
        assert torch.equal((st[:, 0, 0, 0] < 0.0).long(), bits.sum(dim=-1) % 2)

    bits_tr = torch.randint(0, 2, (48, 8))
    tgt = (bits_tr.sum(dim=-1) % 2).float()
    toks = torch.cat([torch.full((48, 1), 2, dtype=torch.long), bits_tr], dim=1)

    class _TinyParity(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(3, 8)
            self.mem = C.GatedDeltaMemory(8, 2, d_head=4, beta_scale=2.0, alpha_init_bias=4.0, beta_init_bias=0.0)
            self.head = nn.Linear(8, 1)

        def forward(self, seq: torch.Tensor) -> torch.Tensor:
            return self.head(self.mem(self.emb(seq)).readout[:, -1]).squeeze(-1)

    net = _TinyParity()
    opt = torch.optim.Adam(net.parameters(), lr=0.05)
    acc = 0.0
    for _ in range(250):
        opt.zero_grad(set_to_none=True)
        logits = net(toks)
        loss = F.binary_cross_entropy_with_logits(logits, tgt)
        loss.backward()
        opt.step()
        acc = ((logits.detach() > 0.0).float() == tgt).float().mean().item()
        if acc == 1.0 and loss.item() < 0.02:
            break
    assert acc == 1.0, f"Learned parity failed: acc={acc:.3f}"


def test_delta_memory_snapshot_exact_bytes_and_init_biases() -> None:
    torch.manual_seed(57)
    cfg_base, cfg_nano = _cpu_cfg("bin-base", "M1"), _cpu_cfg("bin-nano", "M1")
    sb = torch.randn((4, 64, 64), dtype=torch.float32)
    bb = C.pack_state_snapshot(sb, dtype="bfloat16")
    assert len(bb) == 32_768 and len(C.pack_state_snapshot(sb, dtype="float32")) == 65_536
    rb = C.unpack_state_snapshot(bb, 4, 64, dtype="bfloat16", state_dtype="float32")
    assert rb.shape == (4, 64, 64) and rb.dtype == torch.float32 and torch.equal(rb, sb.bfloat16().float())
    assert len(C.pack_state_snapshot(torch.randn((4, 32, 32)), dtype="bfloat16")) == 8_192

    buf = C.WorkingMemoryBuffer.from_config(cfg_base)
    assert len(buf.to_snapshot_bytes()) == 32_768
    for i in range(10):
        buf.push_turn(torch.full((256,), float(i)), surprise=0.8)
    ml, mm = buf.get_local_window()
    assert len(buf) == 8 and mm.all() and ml[0, 0, 0].item() == 2.0 and ml[0, 7, 0].item() == 9.0
    assert math.isclose(buf.surprise_ema, 0.8 * (1.0 - 0.5**10), rel_tol=1e-6)
    buf.set_delta_state(sb)
    snap = buf.to_snapshot_bytes()
    assert len(snap) == 32_768
    buf.reset()
    assert torch.equal(buf.load_snapshot_bytes(snap).squeeze(0), sb.bfloat16().float())

    dm = C.GatedDeltaMemory.from_config(cfg_nano)
    C.init_weights(dm, cfg_nano)
    assert C.get_delta_bias_kind(dm.w_alpha) == "alpha" and C.get_delta_bias_kind(dm.w_beta) == "beta"
    assert math.isclose(dm.w_alpha.bias[0].item(), 2.2, rel_tol=1e-6)
    assert math.isclose(dm.w_beta.bias[0].item(), -1.9459, rel_tol=1e-6)
    assert math.isclose(torch.sigmoid(dm.w_alpha.bias[0]).item(), 0.9002495, rel_tol=1e-4)
    assert math.isclose(2.0 * torch.sigmoid(dm.w_beta.bias[0]).item(), 0.25, rel_tol=1e-3)


# 6. TBPTT detach() gradient check & Log-Normal Poisson depth sampling


def test_tbptt_detach_matches_manual_reference() -> None:
    torch.manual_seed(66)
    cfg = _cpu_cfg("bin-nano", "M1")
    core = C.RecurrentReasoningCore(cfg, use_active_retrieval=False, use_world_model=False).train()
    x, e, nm = torch.randn((2, 6, cfg.preset.d_model)), torch.randint(0, 62, (2, 6, 6), dtype=torch.int16), torch.ones((2, 6), dtype=torch.bool)
    core.zero_grad()
    out = core(x, e, node_mask=nm, fixed_steps=6, tbptt_steps_override=2, enable_halting=False)
    assert (out.steps_run, out.no_grad_steps, out.grad_steps) == (6, 4, 2)
    (out.y_final.pow(2).mean() + out.z_final.pow(2).mean()).backward()
    sg = core.shared_block.step_embed.weight.grad
    assert sg is not None and (sg[:4] == 0.0).all() and sg[4].abs().sum() > 0 and sg[5].abs().sum() > 0
    auto = {n: p.grad.clone() for n, p in core.shared_block.named_parameters() if p.grad is not None}

    core.zero_grad()
    with torch.no_grad():
        z, y = core.shared_block.init_states(x, nm)
        for r in range(1, 5):
            z, y = core.shared_block(x, z, y, r, e, node_mask=nm)
    z, y = z.detach(), y.detach()
    for r in (5, 6):
        z, y = core.shared_block(x, z, y, r, e, node_mask=nm)
    (y.pow(2).mean() + z.pow(2).mean()).backward()
    for n, p in core.shared_block.named_parameters():
        if n in auto:
            assert p.grad is not None and torch.allclose(auto[n], p.grad, atol=1e-5), n


def test_lognormal_poisson_depth_sampling() -> None:
    g1, g2 = torch.Generator().manual_seed(99), torch.Generator().manual_seed(99)
    s1 = [C.sample_recurrent_depth(3.0, 0.5, r_max=8, r_min=1, generator=g1) for _ in range(100)]
    s2 = [C.sample_recurrent_depth(3.0, 0.5, r_max=8, r_min=1, generator=g2) for _ in range(100)]
    assert s1 == s2 and all(1 <= v <= 8 for v in s1)
    gm = torch.Generator().manual_seed(1234)
    wide = [C.sample_recurrent_depth(3.0, 0.5, r_max=64, r_min=1, generator=gm) for _ in range(2000)]
    assert 3.7 < sum(wide) / len(wide) < 4.3


# 7. JEPA WM, HaltingGate, ActiveRetrieval caps, Grammar Coda, Init/muP & Budgets


def test_jepa_world_model_stop_gradient_and_ema() -> None:
    torch.manual_seed(71)
    cfg = _cpu_cfg("bin-nano", "M1")
    wm = C.LatentWorldModel.from_config(cfg)
    zp = torch.randn((2, 4, cfg.preset.d_model), requires_grad=True)
    zt = torch.randn((2, 4, cfg.preset.d_model), requires_grad=True)
    mask = torch.tensor([[True, True, False, False], [True, False, False, False]])
    with torch.no_grad():
        zt.data[~mask] = float("nan")
    loss = wm.compute_jepa_loss(zp, zt, mask=mask)
    assert loss.dtype == torch.float32 and torch.isfinite(loss)
    loss.backward()
    assert zt.grad is None and zp.grad is not None and torch.isfinite(zp.grad).all()
    assert (zp.grad[~mask] == 0.0).all() and zp.grad[mask].abs().sum().item() > 0.0
    tgt = wm.ema_target_copy()
    assert all(not p.requires_grad for p in tgt.parameters())
    assert math.isclose(wm.update_ema_target(tgt, step=5, warmup=True), min(cfg.training.ema.decay, 6.0 / 15.0), rel_tol=1e-6)


def test_halting_gate_convergence_and_ponder_kl() -> None:
    cfg = _cpu_cfg("bin-nano", "M1")
    hc = C.HaltingGate(cfg.preset.d_model, cfg.reasoning.halting)
    halted, hat, stable = torch.zeros(2, dtype=torch.bool), torch.full((2,), 6), torch.zeros(2, dtype=torch.long)
    surv, cum = torch.ones(2), torch.zeros(2)
    q_ok, lam = torch.full((2, 1), 0.8), torch.full((2, 1), 0.25)
    for r, dr in ((1, [0.005, 0.005]), (2, [0.005, 0.005]), (3, [0.5, 0.005])):
        _, halted, hat, stable, surv, cum = hc.update_eval_halting(r, torch.tensor(dr), q_ok, lam, halted=halted, halted_at=hat, stable_counts=stable, surv_prob=surv, cum_halt_prob=cum)
        if r == 1:
            assert not halted.any() and (stable == 0).all()
        elif r == 2:
            assert not halted.any() and (stable == 1).all()
    assert (not halted[0]) and bool(halted[1]) and hat[1].item() == 3 and stable[0].item() == 0

    hp = C.HaltingGate(cfg.preset.d_model, dataclasses.replace(cfg.reasoning.halting, mode="ponder_kl", ponder_lambda_prior=0.25, ponder_halt_threshold=0.7))
    lp = torch.full((3, 5), 0.25)
    assert torch.allclose(hp.compute_ponder_distribution(lp).sum(dim=-1), torch.ones(3), atol=1e-6)
    assert hp.ponder_kl_loss(lp, 0.25).item() < 1e-6 and hp.ponder_kl_loss(torch.full((3, 5), 0.6), 0.25).item() > 0.05
    h1, ha1, s1, sv1, c1 = torch.zeros(1, dtype=torch.bool), torch.tensor([5]), torch.zeros(1, dtype=torch.long), torch.ones(1), torch.zeros(1)
    for r in (1, 2, 3):
        _, h1, ha1, s1, sv1, c1 = hp.update_eval_halting(r, torch.tensor([1.0]), torch.tensor([[0.1]]), torch.tensor([[0.5]]), halted=h1, halted_at=ha1, stable_counts=s1, surv_prob=sv1, cum_halt_prob=c1)
    assert bool(h1[0]) and ha1[0].item() == 2


def test_active_retrieval_head_masks_and_hard_caps() -> None:
    torch.manual_seed(73)
    cfg = _cpu_cfg("bin-nano", "M1")
    core = C.RecurrentReasoningCore(cfg).eval()
    assert core.active_retrieval_head is not None
    with torch.no_grad():
        core.active_retrieval_head.gate_proj.bias.fill_(10.0)
    bsz, d_m = 2, cfg.preset.d_model
    x = torch.randn((bsz, 8, d_m))
    nm = torch.tensor([[True] * 3 + [False] * 5, [False] * 8])
    calls: list[int] = []

    def _mk_cb(add_k: int):
        def _cb(step: int, ro, _z, cm, cmm):
            calls.append(step)
            assert ro.pi_rel.shape == (bsz, 62) and (ro.pi_slot[0, 3:] == 0.0).all() and (ro.pi_slot[1] == 0.0).all()
            assert math.isclose(ro.pi_slot[0].sum().item(), 1.0, abs_tol=1e-5)
            return torch.cat([cm, torch.randn((bsz, add_k, d_m))], dim=1), torch.cat([cmm, torch.ones((bsz, add_k), dtype=torch.bool)], dim=1), add_k, {"step": step}
        return _cb

    with torch.no_grad():
        o1 = core(x, node_mask=nm, m_ext=torch.randn((bsz, 12, d_m)), ext_mask=torch.ones((bsz, 12), dtype=torch.bool), fixed_steps=7, enable_halting=False, active_retrieval_fn=_mk_cb(10))
        assert o1.retrieval_hops <= 3 and o1.m_ext_final is not None and o1.m_ext_final.shape[1] == 24
        calls.clear()
        o2 = core(x, node_mask=nm, m_ext=torch.randn((bsz, 8, d_m)), ext_mask=torch.ones((bsz, 8), dtype=torch.bool), fixed_steps=7, enable_halting=False, active_retrieval_fn=_mk_cb(4))
        assert o2.retrieval_hops == 3 and calls == [1, 2, 3] and o2.m_ext_final is not None and o2.m_ext_final.shape[1] == 20


def test_grammar_constrained_pointer_generator_coda() -> None:
    torch.manual_seed(74)
    cfg = _cpu_cfg("bin-nano", "M1")
    coda = C.PointerGeneratorCoda(cfg).eval()
    bsz, m_slots, k_ext = 2, 8, 4
    phases = [*C.default_graph_phases(7), "PTR_EXT"]
    t_out = len(phases)
    nm = torch.tensor([[True] * 3 + [False] * 5, [True] * 8])
    em = torch.tensor([[True, False, False, False], [True, True, True, False]])
    vm, pm = C.build_grammar_mask(coda.vocab, phases, m_slots, num_ext=k_ext, node_mask=nm, ext_mask=em, batch_size=bsz)
    with torch.no_grad():
        co = coda(
            torch.randn((bsz, m_slots, cfg.preset.d_model)), node_mask=nm,
            m_ext=torch.randn((bsz, k_ext, cfg.preset.d_model)), ext_mask=em,
            dec_input_ids=torch.full((bsz, t_out), coda.vocab.bos_id, dtype=torch.long),
            grammar_vocab_mask=vm, grammar_ptr_mask=pm,
        )
    vs = coda.vocab.vocab_size
    assert torch.isfinite(co.probs_combined).all()
    assert torch.allclose(co.probs_combined.sum(dim=-1), torch.ones((bsz, t_out)), atol=1e-5)
    assert (co.probs_combined[..., :vs][torch.isneginf(vm)] == 0.0).all()
    assert (co.probs_combined[..., vs:][torch.isneginf(pm)] == 0.0).all()


def test_init_weights_residual_scaling_and_mup() -> None:
    torch.manual_seed(75)
    cfg_base = _cpu_cfg("bin-base", "M1")
    assert C.compute_effective_depth(2, 2, 4.0) == 10.0 and C.mup_width_mult(256, d_base=128) == 2.0
    m_std = C.BinCoreModel(cfg_base, use_mup=False, init_model_weights=False)
    stats = C.init_weights(m_std, cfg_base, use_mup=False, mean_recurrence=4.0, sigma_0=0.02)
    assert math.isclose(stats["n_eff"], 10.0) and math.isclose(stats["resid_scale"], 1.0 / math.sqrt(20.0), rel_tol=1e-6)
    l0 = m_std.prelude.surface_encoder.layers[0].attn
    assert C.get_init_role(l0.w_o) == "residual_proj" and l0.w_o.weight.std().item() < l0.w_q.weight.std().item() * 0.45
    assert (m_std.byte_encoder.byte_embed.weight[PAD_ID] == 0.0).all()

    m_mup = C.BinCoreModel(cfg_base, use_mup=True, d_base=128)
    assert math.isclose(float(m_mup.coda.mup_logit_scale), 0.5) and math.isclose(float(m_mup.verifier.mup_logit_scale), 0.5)  # type: ignore[union-attr]
    lrs = C.build_mup_lr_multipliers(m_mup, d_model=256, d_base=128, use_mup=True)
    assert lrs["byte_encoder.byte_embed.weight"] == lrs["concept_encoder.w_onto.weight"] == lrs["delta_memory.w_alpha.bias"] == 1.0
    assert math.isclose(lrs["delta_memory.w_q.weight"], 0.5) and math.isclose(lrs["delta_memory.w_o.weight"], 0.5)
    assert lrs["coda.w_vocab.weight"] == 1.0 and math.isclose(lrs["coda.w_ptr.weight"], 0.5)


def test_fair_parameter_budgets_nano_and_base() -> None:
    report = C.measure_variant_budgets(("bin-nano", "bin-base"), ("B0", "B1", "B2", "M1"))
    for preset in ("bin-nano", "bin-base"):
        for var in ("B0", "B1", "B2", "M1"):
            info = report[preset][var]
            assert info["within_3pct"], f"{preset}/{var}: {info['rel_diff']:.2%}"
            assert info["d_ff_used"] % 16 == 0 and info["d_ff_used"] > info["d_model"]
            assert info["breakdown"]["total"] == info["params"]
    assert 1_000_000 < report["bin-nano"]["M1"]["params"] < 2_200_000
    assert 7_500_000 < report["bin-base"]["M1"]["params"] < 9_200_000
    assert isinstance(C.build_variant_model(preset="bin-nano", variant="B0", profile="cpu-debug").reasoning_core, nn.ModuleList)
    assert isinstance(C.build_variant_model(preset="bin-nano", variant="M1", profile="cpu-debug").reasoning_core, C.RecurrentReasoningCore)


# 8. Gate G0 (Overfit-1-batch) & 100.0% Full-M1 parameter gradient coverage


def test_gate_g0_overfit_one_batch() -> None:
    """Gate G0 (§3.3): 16 samples, R=2 fixed, Delta & Halting off -> loss < 0.01 & 100% acc in <= 200 steps."""
    torch.manual_seed(2026)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _cpu_cfg("bin-nano", "M1")
    model = C.BinCoreModel(
        cfg, use_delta_state=False, use_adaptive_recurrence=True, use_verifier_head=False,
        use_active_retrieval=False, use_world_model=False,
    ).to(dev).train()
    bsz, batch = 16, _make_batch(cfg, 16, 8, seed=2026, device=dev, pad_last=0)
    nm = torch.zeros((bsz, cfg.structure.max_entity_slots), device=dev, dtype=torch.bool)
    nm[:, :4] = True
    et = torch.zeros((bsz, cfg.structure.max_entity_slots, cfg.structure.max_entity_slots), device=dev, dtype=torch.int16)
    et[:, 0, 1] = int(EdgeType.AT_IN)
    vocab = model.coda.vocab
    tgt_i = torch.arange(bsz, device=dev) % len(Intent)
    tgt_k = 1 + (torch.arange(bsz, device=dev) % (len(NodeKind) - 1))
    tgt_e = 1 + (torch.arange(bsz, device=dev) % 8)
    tgt_t0 = vocab.intent_slice.start + tgt_i
    tgt_p1 = vocab.vocab_size + (torch.arange(bsz, device=dev) % 4)
    dec_in = torch.stack([torch.full((bsz,), vocab.bos_id, device=dev, dtype=torch.long), tgt_t0], dim=1)

    opt = torch.optim.AdamW(model.parameters(), lr=2.0e-3, betas=cfg.training.betas, weight_decay=0.0)
    t0, final_loss, final_acc, stopped_step, checked = time.perf_counter(), 999.0, 0.0, 200, False
    for step_idx in range(1, 201):
        opt.zero_grad(set_to_none=True)
        out = _fwd(model, batch, e_type=et, node_mask=nm, dec_input_ids=dec_in, fixed_steps=2, tbptt_steps_override=2, enable_halting=False)
        lp = torch.log(out.probs_combined.clamp(min=1e-8))
        loss = (
            F.cross_entropy(out.intent_logits, tgt_i) + F.cross_entropy(out.node_kind_logits[:, 0], tgt_k)
            + F.cross_entropy(out.edge_logits[:, 0, 1], tgt_e) + F.nll_loss(lp[:, 0], tgt_t0) + F.nll_loss(lp[:, 1], tgt_p1)
        ) / 5.0
        loss.backward()
        if not checked:
            act = [p for p in model.parameters() if p.grad is not None]
            assert len(act) >= 80 and all(torch.isfinite(p.grad).all() and p.grad.abs().sum().item() > 0.0 for p in act)
            checked = True
        torch.nn.utils.clip_grad_norm_(model.parameters(), cfg.training.grad_clip_norm)
        opt.step()
        with torch.no_grad():
            ok = (
                (out.intent_logits.argmax(-1) == tgt_i) & (out.node_kind_logits[:, 0].argmax(-1) == tgt_k)
                & (out.edge_logits[:, 0, 1].argmax(-1) == tgt_e)
                & (out.probs_combined[:, 0].argmax(-1) == tgt_t0) & (out.probs_combined[:, 1].argmax(-1) == tgt_p1)
            )
            final_acc, final_loss, stopped_step = ok.float().mean().item(), float(loss.item()), step_idx
        if final_loss < 0.01 and final_acc == 1.0:
            break
    print(f"[G0] dev={dev.type} step={stopped_step} loss={final_loss:.5f} acc={final_acc:.2f} elapsed={time.perf_counter() - t0:.2f}s")
    assert final_loss < 0.01 and final_acc == 1.0


def test_full_m1_100pct_parameter_gradient_coverage() -> None:
    """Every single nn.Parameter in full M1 receives a finite, strictly non-zero gradient."""
    torch.manual_seed(303)
    cfg = _cpu_cfg("bin-nano", "M1")
    model = C.BinCoreModel(cfg, use_world_model=True, use_active_retrieval=True).train()
    bsz, k_ext, d_c, d_m = 2, 4, cfg.preset.concept_vec_dim, cfg.preset.d_model
    batch = _make_batch(cfg, bsz, 6, seed=303)
    em = torch.ones((bsz, k_ext), dtype=torch.bool)
    m_ext = model.fact_encoder(torch.randn((bsz, k_ext, d_c)), torch.randint(1, 62, (bsz, k_ext)), torch.randn((bsz, k_ext, d_c)), mask=em)
    nm = torch.ones((bsz, cfg.structure.max_entity_slots), dtype=torch.bool)
    et = torch.randint(1, 62, (bsz, cfg.structure.max_entity_slots, cfg.structure.max_entity_slots), dtype=torch.int16)
    ds0 = torch.randn((bsz, cfg.preset.n_heads, cfg.preset.d_head, cfg.preset.d_head))
    dec_ids = torch.tensor([[model.coda.vocab.bos_id, model.coda.vocab.intent_slice.start + 1]] * bsz, dtype=torch.long)

    model.zero_grad()
    out = _fwd(model, batch, e_type=et, node_mask=nm, m_ext=m_ext, ext_mask=em, delta_state=ds0, dec_input_ids=dec_ids, fixed_steps=2, tbptt_steps_override=2, enable_halting=False, world_action_vec=torch.randn((bsz, d_m)))
    cx = model.construction_scorer(out.y_final, torch.randn((bsz, 3, model.construction_scorer.feat_dim)), intent_ids=torch.tensor([0, 1]), node_mask=nm)
    proto = model.concept_encoder.encode_prototype(model.concept_encoder.onto_embed(torch.tensor([[0, 1], [2, 3]])), torch.randn((bsz, 2, d_c)), torch.randn((bsz, d_c)))
    bound = model.concept_encoder.bind_slots(proto.unsqueeze(1), torch.tensor([[0], [1]]), torch.ones((bsz, 1, NUM_MODIFIER_BITS)))
    assert model.closed_embed.domain_embed is None and model.closed_embed.intent_embed is None and model.closed_embed.node_kind_embed is None
    assert model.concept_encoder.w_id is not None
    aux_closed = (
        model.closed_embed.lang_embed(torch.tensor([0, 1])).pow(2).mean()
        + model.closed_embed.edge_type_embed(torch.tensor([1, 2])).pow(2).mean()
    )
    ar_loss = sum(a.gate_logits.pow(2).mean() + a.slot_logits.pow(2).mean() + a.rel_logits.pow(2).mean() for a in out.active_ret_outputs)
    terms = [
        out.logits_vocab, out.logits_ptr, out.g_copy, out.intent_logits, out.node_kind_logits,
        out.node_mod_logits, out.query_slot_logits, out.edge_logits, out.q_logits_seq, out.ponder_lambdas_seq,
        out.prelude_out.slot_presence_logits, cx, bound,
    ]
    for opt_t in (out.verifier_logits, out.z_next_pred, out.delta_state, out.prelude_out.edge_logits):
        if opt_t is not None:
            terms.append(opt_t)
    (sum(t.pow(2).mean() for t in terms) + ar_loss + aux_closed).backward()

    named = list(model.named_parameters())
    missing = [n for n, p in named if p.grad is None]
    non_fin = [n for n, p in named if p.grad is not None and not bool(torch.isfinite(p.grad).all())]
    zero = [n for n, p in named if p.grad is not None and p.grad.abs().sum().item() == 0.0]
    covered = len(named) - len(missing) - len(non_fin) - len(zero)
    print(f"[grad-coverage] {covered}/{len(named)} (100.0%)")
    assert not missing and not non_fin and not zero, f"missing={missing} non_fin={non_fin} zero={zero}"


def test_bool_grammar_masks_produce_neg_inf_logits() -> None:
    """P1 #7: bool grammar_vocab_mask / grammar_ptr_mask yield -inf logits and 0.0 probs."""
    cfg = _cpu_cfg("bin-nano", "M1")
    model = C.BinCoreModel(cfg, use_active_retrieval=False).eval()
    m_slots, k_ext, v = cfg.structure.max_entity_slots, 2, model.coda.vocab
    batch, dec_ids = _make_batch(cfg, 1, 4, seed=71), torch.tensor([[v.bos_id, v.copy_slot_marker_id]], dtype=torch.long)
    gv, gp = torch.zeros((1, 2, v.vocab_size), dtype=torch.bool), torch.zeros((1, 2, m_slots + k_ext), dtype=torch.bool)
    gv[0, 0, v.intent_slice.start] = gv[0, 1, v.eos_id] = gp[0, 1, 0] = gp[0, 1, m_slots] = True
    nm, em = torch.ones((1, m_slots), dtype=torch.bool), torch.ones((1, k_ext), dtype=torch.bool)
    with torch.no_grad():
        out = _fwd(model, batch, node_mask=nm, m_ext=torch.randn((1, k_ext, cfg.preset.d_model)), ext_mask=em, dec_input_ids=dec_ids, grammar_vocab_mask=gv, grammar_ptr_mask=gp, fixed_steps=1)
    assert torch.isfinite(out.logits_vocab[gv]).all() and torch.isneginf(out.logits_vocab[~gv]).all()
    assert torch.isfinite(out.logits_ptr[gp]).all() and torch.isneginf(out.logits_ptr[~gp]).all()
    assert float(out.probs_combined[..., : v.vocab_size][~gv].abs().max()) == 0.0 and float(out.probs_combined[..., v.vocab_size :][~gp].abs().max()) == 0.0
    with pytest.raises(ValueError, match="grammar_vocab_mask"):
        _fwd(model, batch, node_mask=nm, dec_input_ids=dec_ids, grammar_vocab_mask=gv.to(torch.int32), fixed_steps=1)

def test_pad_ptr_mask_k0_zero_and_all_padded_allows_tier2() -> None:
    """CR-02: _pad_ptr_mask exposes Tier-2 when K_0==0 or ext was allowed, never on slot-only masks (cur > M)."""
    m_slots, ext_b, pm_b = 4, torch.tensor([[True, True, False]]), torch.zeros((1, 2, 4), dtype=torch.bool)
    pm_b[0, 1, 0] = True
    out_b = _pad_ptr_mask(pm_b, m_slots, 7, ext_b)
    out_f = _pad_ptr_mask(torch.where(pm_b, 0.0, float("-inf")), m_slots, 7, ext_b)
    assert not out_b[0, 0].any() and out_b[0, 1, m_slots:].tolist() == [True, True, False]
    assert torch.isneginf(out_f[0, 0]).all() and torch.isfinite(out_f[0, 1, m_slots:]).tolist() == [True, True, False]
    pm_slot_only = torch.full((1, 2, 6), float("-inf"))
    pm_slot_only[0, 1, 1] = 0.0
    out_so = _pad_ptr_mask(pm_slot_only, m_slots, 8, torch.tensor([[False, False, True, False]]))
    assert torch.isneginf(out_so[0, 0]).all() and torch.isneginf(out_so[0, 1, 6:]).all()
    pm_ext = pm_slot_only.clone()
    pm_ext[0, 1, 4] = 0.0
    out_ext = _pad_ptr_mask(pm_ext, m_slots, 8, torch.tensor([[True, False, True, False]]))
    assert torch.isfinite(out_ext[0, 1, 6:]).tolist() == [True, False]

def test_decode_graph_ptr_copy_and_slot_mass_filter() -> None:
    """P1 #9: pointer copy >= M overrides top_sid concept_id; _map_slots filters low-mass slots."""
    brain = C.BinBrain(C.BinCoreModel(_cpu_cfg("bin-nano", "M1"), use_active_retrieval=False), force_no_abstain=True)
    obs = Observation(text="cat mat", domain=Domain.NL, lang=Lang.EN)
    brain.observe(obs)
    brain.think()
    out = brain._last_output
    assert out is not None
    m_slots, pres = int(out.node_mask.shape[1]), out.prelude_out.slot_presence_logits[0].detach().cpu().float().tolist()
    valid = [m for m, ok in enumerate(out.node_mask[0].tolist()) if ok]
    top_sid = max([m for m in valid if pres[m] > 0.0] or [max(valid, key=lambda m: pres[m])], key=lambda m: pres[m])
    g = brain._decode_graph(out, obs, Lang.EN, Lang.EN, {m: f"ENT:ORIG_{m}" for m in valid}, [{"dst_id": "ENT:COPIED_FACT"}], m_slots)
    assert {n.slot_id: n.concept_id for n in g.nodes}[top_sid] == "ENT:COPIED_FACT"
    nm = torch.tensor([[True, True, True, True, False]])
    mapped, seeds = brain._map_slots(torch.tensor([[[0.70, 0.0, 0.02, 0.02, 0.0], [0.0, 0.26, 0.0, 0.0, 0.0]]]), nm, SimpleNamespace(cand_concept_ids=[["ENT:A", None], ["ENT:B", None]]))  # type: ignore[arg-type]
    assert mapped[0] == "ENT:A" and mapped[1] == "ENT:B" and mapped[2] is None and mapped[3] is None and seeds[0] == "ENT:A"
    assert brain._map_slots(torch.tensor([[[0.25, 0.25, 0.25, 0.25, 0.0]]]), nm, SimpleNamespace(cand_concept_ids=[["ENT:TIE"]]))[0][0] == "ENT:TIE"  # type: ignore[arg-type]

def test_graph_only_observation_preserves_active_nodes() -> None:
    """P1 #11: graph-only Observation(text='', graph=g) keeps active slots non-zero end-to-end."""
    brain = C.BinBrain(C.BinCoreModel(_cpu_cfg("bin-nano", "M1")), force_no_abstain=True)
    g = BinGraph(Domain.NL, Intent.ASSERT, (GraphNode(0, NodeKind.ENTITY, "ENT:CAT"), GraphNode(1, NodeKind.ENTITY, "ENT:MAT")), (GraphEdge(0, 1, EdgeType.AT_IN),), source_lang=Lang.EN, target_lang=Lang.EN)
    brain.observe(Observation(text="", domain=Domain.NL, lang=Lang.EN, graph=g))
    brain.think()
    act = brain.act()
    assert brain._last_output is not None and int(brain._last_output.node_mask.sum().item()) == 2
    assert float(brain._last_output.x_node[0, :2].abs().sum().item()) > 0.0 and float(brain._last_output.x_node[0, 2:].abs().sum().item()) == 0.0
    assert act.graph is not None and len(act.graph.nodes) >= 1

def test_verifier_decide_action_fails_closed_on_nan_inf() -> None:
    """P1 #12: VerifierHead.decide_action returns abstain (set_size=0) on any NaN/Inf input."""
    th = _cpu_cfg("bin-nano", "M1").reasoning.verifier_thresholds
    for bad in (float("nan"), float("inf"), float("-inf")):
        for idx in range(3):
            pv = torch.tensor([0.99, 0.99, 0.99])
            pv[idx] = bad
            assert C.VerifierHead.decide_action(pv, th) == C.VerifierDecision("abstain", 0)
        assert C.VerifierHead.decide_action(torch.tensor([0.99, 0.99, 0.99]), th, conformal_q_hat=bad) == C.VerifierDecision("abstain", 0)

def test_concept_vec_dim_mismatch_store_no_crash(tmp_path: pathlib.Path) -> None:
    """P1 #13: bin-nano (d_c=32) Brain on a d_c=64 MemoryStore w/ non-NULL BLOB never crashes."""
    store = MemoryStore(tmp_path / "base.db", tmp_path / "user.db")
    try:
        store.upsert_concept("ENT:FLORB", "ENTITY", gloss_en="florb", embed=pack_embed(np.ones((store.concept_vec_dim,), dtype=np.float32)))
        store.upsert_lexicon_en("florb", "florb", "NOUN", "ENT:FLORB")
        brain = C.BinBrain(C.build_variant_model(preset="bin-nano", variant="M1", match_param_budget=False), store=store, force_no_abstain=True)
        assert brain.cfg.preset.concept_vec_dim != store.concept_vec_dim
        brain.observe(Observation(text="florb", domain=Domain.NL, lang=Lang.EN))
        brain.think()
        assert brain.act().graph is not None and brain._last_output is not None and bool(torch.isfinite(brain._last_output.x_node).all())
    finally:
        store.close()

def test_standalone_prelude_and_edge_logits_nan_pad_safe() -> None:
    """P1 #14: standalone SurfaceAttention, SurfaceEncoderLayer & predict_edge_logits block NaN pads."""
    cfg = _cpu_cfg("bin-nano", "M1")
    d_m, prelude = cfg.preset.d_model, C.BinCoreModel(cfg).prelude.train()
    layer, mask = prelude.surface_encoder.layers[0], torch.tensor([[True, True, False, False], [True, False, False, False]])
    for fn, chk_zero in ((layer.attn, True), (layer, True), (prelude.predict_edge_logits, False)):
        xp = torch.randn((2, 4, d_m)).masked_fill(~mask.unsqueeze(-1), float("nan")).detach().requires_grad_(True)
        out = fn(xp, mask)
        assert bool(torch.isfinite(out).all()) and (not chk_zero or float(out[~mask].detach().abs().max().item()) == 0.0)
        (out[mask] if chk_zero else out).pow(2).sum().backward()
        assert xp.grad is not None and bool(torch.isfinite(xp.grad[mask]).all())

def test_encode_prototype_consistent_3d_pooling() -> None:
    """P1 #15: DynamicConceptEncoder.encode_prototype pools 3D axes consistently when K_o==K_p."""
    cfg = _cpu_cfg("bin-nano", "M1")
    d_m, d_c = cfg.preset.d_model, cfg.preset.concept_vec_dim
    ce = C.DynamicConceptEncoder(d_m, d_c, cfg.structure.max_entity_slots)
    o3, p3, p4 = torch.randn(2, 3, d_c), torch.randn(2, 3, d_c), torch.randn(2, 4, d_c)
    y_eq, y_ne = ce.encode_prototype(o3, p3, None), ce.encode_prototype(o3, p4, None)
    assert y_eq.shape == (2, d_m) and y_ne.shape == (2, d_m) and bool(torch.isfinite(y_eq).all())
    assert ce.encode_prototype(o3, p3, None, pool_axes=False).shape == (2, 3, d_m)

def test_m1_ref_cache_atomic_feedback_wm_and_tier2_cb(tmp_path: pathlib.Path) -> None:
    """P1 #16 & P2: _M1_REF_CACHE isolation, atomic feedback/push_turn, Tier-2 FUNC skip & dedup."""
    cfg = _cpu_cfg("bin-nano", "M1")
    canon_n = C.BinCoreModel(cfg).parameter_breakdown()["total"]
    _ = C.build_variant_model(dataclasses.replace(cfg, variant=AblationVariant("mod", False, True, True)), variant="M1", match_param_budget=True)
    assert C.measure_variant_budgets(("bin-nano",), ("M1",))["bin-nano"]["M1"]["params"] == canon_n
    store = MemoryStore(tmp_path / "base.db", tmp_path / "user.db")
    try:
        store.upsert_concept("ENT:DOG", "ENTITY", gloss_en="dog")
        store.upsert_concept("ENT:PARK", "ENTITY", gloss_en="park")
        store.add_semantic_fact("ENT:DOG", "AT_IN", "ENT:PARK")
        brain = C.BinBrain(C.BinCoreModel(cfg), store=store)
        prev_ema = brain.working_memory.surprise_ema
        with pytest.raises(KeyError):
            brain.feedback(Feedback(tick=1, reward=-1.0, accepted=False, teach_payload={"concepts": [{"concept_id": "ENT:ROLLBACK_ME"}, {"onto_type": "ENTITY"}]}))
        assert store.get_concept("ENT:ROLLBACK_ME") is None and brain.working_memory.surprise_ema == prev_ema and not brain.feedback_log
        cb = brain._make_active_cb({0: "FUNC:THE", 1: "ENT:DOG"}, [], set(), {}, torch.float32)
        assert cb is not None
        pi_r = F.one_hot(torch.tensor([int(EdgeType.AT_IN)]), len(EdgeType)).float()
        ro = SimpleNamespace(g_ret=torch.tensor([[0.95]]), pi_slot=torch.tensor([[0.9, 0.1]]), pi_rel=pi_r)
        m1, em1, n1, info1 = cb(1, ro, torch.zeros(1, 2, cfg.preset.d_model), None, None)  # type: ignore[arg-type]
        _, _, n2, info2 = cb(2, ro, torch.zeros(1, 2, cfg.preset.d_model), m1, em1)  # type: ignore[arg-type]
        assert info1["bridge_concept"] == "ENT:DOG" and not info1["skipped"] and n1 == 1 and info2["skipped"] and n2 == 0
    finally:
        store.close()
    wm = C.WorkingMemoryBuffer.from_config(cfg, batch_size=1)
    wm.push_turn(torch.ones(1, cfg.preset.d_model), surprise=0.5)
    ema1 = wm.surprise_ema
    with pytest.raises(ValueError):
        wm.push_turn(torch.ones(1, cfg.preset.d_model), surprise=9.0, delta_state=torch.zeros(1, 1, 1, 1))
    assert len(wm) == 1 and wm.turn_count == 1 and wm.surprise_ema == ema1


def test_slot_alignment_loss_masks_inactive_slots() -> None:
    """NEW-P1-02: inactive slots outside active_slot_mask never compete in slot_alignment_loss."""
    from src.learning.losses import slot_alignment_loss

    # Slot 1 (active) & slot 2 (inactive) both target tok 1; only slot 1 should be supervised.
    logits = torch.tensor(
        [[[-20.0, -20.0], [-20.0, 20.0], [20.0, -20.0]]],
        dtype=torch.float32,
    )
    attn = F.softmax(logits, dim=1)
    targets = torch.tensor([[-100, 1, 1]], dtype=torch.long)
    surf_mask = torch.ones((1, 2), dtype=torch.bool)
    active_mask = torch.tensor([[True, True, False]], dtype=torch.bool)

    loss_logits = slot_alignment_loss(
        attn, targets, surf_mask, active_slot_mask=active_mask, slot_attn_logits=logits
    )
    loss_probs = slot_alignment_loss(attn, targets, surf_mask, active_slot_mask=active_mask)
    assert float(loss_logits.item()) < 1e-4
    assert float(loss_probs.item()) < 1e-4

    # Without active_slot_mask, even optimal split p[1,1]=p[2,1]=0.5 hits the exact ln(2) floor.
    eq_logits = torch.tensor(
        [[[-20.0, -20.0], [-20.0, 10.0], [-20.0, 10.0]]],
        dtype=torch.float32,
    )
    loss_unmasked = slot_alignment_loss(
        F.softmax(eq_logits, dim=1), targets, surf_mask, slot_attn_logits=eq_logits
    )
    assert float(loss_unmasked.item()) >= math.log(2.0) - 1e-4


def test_construction_scorer_distinct_seed_features_and_nan_safety() -> None:
    """CR-19: 40/40 EN and 39/39 VI seed constructions have distinct, finite features + NaN guard."""
    root = pathlib.Path(__file__).resolve().parent.parent
    for fname, lang, expected_n, pair in (
        ("constructions_en.json", Lang.EN, 40, ("en_assert_isa", "en_assert_possession")),
        ("constructions_vi.json", Lang.VI, 39, ("vi_assert_copula", "vi_assert_possession")),
    ):
        rows = json.loads((root / "data" / "seed" / fname).read_text(encoding="utf-8"))
        assert len(rows) == expected_n
        feats_plain = C.ConstructionScorer.extract_row_features(rows, target_lang=lang, target_intent=Intent.ASSERT)
        assert feats_plain.shape == (1, expected_n, C.ConstructionScorer.DEFAULT_FEAT_DIM)
        assert bool(torch.isfinite(feats_plain).all())
        vecs_plain = {tuple(round(float(x), 6) for x in row) for row in feats_plain[0].tolist()}
        assert len(vecs_plain) == expected_n, f"{fname} had tied feature vectors without frame hints"

        feats_ctx = C.ConstructionScorer.extract_row_features(
            rows,
            target_lang=lang,
            target_intent=Intent.ASSERT,
            frame_roles={"THEME", "IS_A"},
            frame_predicate="CONCEPT:be",
            frame_has_neg=True,
        )
        assert feats_ctx.shape == (1, expected_n, C.ConstructionScorer.DEFAULT_FEAT_DIM)
        assert bool(torch.isfinite(feats_ctx).all())
        vecs_ctx = {tuple(round(float(x), 6) for x in row) for row in feats_ctx[0].tolist()}
        assert len(vecs_ctx) == expected_n, f"{fname} had tied feature vectors with frame hints"

        by_id = {str(r["construction_id"]): idx for idx, r in enumerate(rows)}
        assert not torch.allclose(feats_plain[0, by_id[pair[0]]], feats_plain[0, by_id[pair[1]]])

    bad_rows = [
        {"construction_id": "nan_row", "priority": float("nan"), "mdl_gain": float("inf"), "usage_count": float("-inf")},
        {"construction_id": "inf_row", "priority": float("inf"), "mdl_gain": float("nan"), "usage_count": float("nan")},
    ]
    bad_feats = C.ConstructionScorer.extract_row_features(
        bad_rows, collocation_scores=[float("nan"), float("inf")]
    )
    assert bool(torch.isfinite(bad_feats).all())
    scorer = C.ConstructionScorer(64)
    scores, best = scorer.score_rows(torch.zeros((1, 64)), bad_rows, collocation_scores=[float("nan"), float("-inf")])
    assert bool(torch.isfinite(scores).all()) and best in {0, 1}

    # Explicit 8-d ConstructionScorer remains backward-compatible.
    scorer_8 = C.ConstructionScorer(64, feat_dim=8)
    s8, b8 = scorer_8.score_rows(torch.zeros((1, 64)), bad_rows)
    assert s8.shape == (2,) and bool(torch.isfinite(s8).all()) and b8 in {0, 1}


def test_collator_slot_align_no_collision_and_cross_lingual_cx(tmp_path: pathlib.Path) -> None:
    """NEW-P1-01 & NEW-P1-02: fallback align skips inactive/colliding slots & cross-lingual cx resolves."""
    from scripts._common import SurfaceBatchCollator
    from src.representation.frames import FrameArgument, FrameEntity, SemanticFrame

    root = pathlib.Path(__file__).resolve().parent.parent
    cfg = _cpu_cfg("bin-nano", "M1")
    store = MemoryStore(
        tmp_path / "base.db",
        tmp_path / "user.db",
        model_config=get_default_model_config(),
        preset_name="bin-base",
    )
    try:
        store.load_seed_dir(root / "data" / "seed")
        collator = SurfaceBatchCollator(store, cfg)
        an = collator.analyze_text("Translate door.", Lang.EN)
        surf_mask = torch.ones((1, len(an.tokens)), dtype=torch.bool)
        in_g = BinGraph(
            Domain.NL,
            Intent.TRANSLATE,
            (
                GraphNode(0, NodeKind.EVENT_PRED, None),
                GraphNode(1, NodeKind.ENTITY, "CONCEPT:door"),
            ),
            (GraphEdge(0, 1, EdgeType.THEME),),
        )
        out_g = BinGraph(
            Domain.NL,
            Intent.TEACH_WORD,
            (
                GraphNode(0, NodeKind.EVENT_PRED, None),
                GraphNode(1, NodeKind.ENTITY, "CONCEPT:door"),
                GraphNode(2, NodeKind.ENTITY, "CONCEPT:door"),
            ),
            (GraphEdge(0, 1, EdgeType.THEME), GraphEdge(0, 2, EdgeType.TRANSLATION_OF)),
        )
        stt, _ = collator._pack_slot_align([in_g], [an], surf_mask, fallback_graphs=[out_g])
        assert int(stt[0, 1].item()) >= 0
        assert int(stt[0, 2].item()) == -100
        assigned = [int(v) for v in stt[0].tolist() if v >= 0]
        assert len(assigned) == len(set(assigned))

        ent = FrameEntity("CONCEPT:door")
        tgt_f = SemanticFrame(
            Intent.TEACH_WORD,
            arguments=(FrameArgument(EdgeType.THEME, ent), FrameArgument(EdgeType.TRANSLATION_OF, ent)),
        )
        cx_vi = collator._pack_constructions(
            [Lang.VI], [Intent.TEACH_WORD], ["en_translate_concept"], target_frames=[tgt_f]
        )
        vi_rows = list(store.get_constructions(lang="VI", status=("SEED", "VERIFIED")))
        vi_idx = int(cx_vi["cx_target_idx"][0].item())
        assert vi_idx >= 0 and vi_rows[vi_idx]["construction_id"] == "vi_teach_word"
        assert cx_vi["cx_features"].shape[-1] == C.ConstructionScorer.DEFAULT_FEAT_DIM

        cx_swap = collator._pack_constructions([Lang.EN], [Intent.TRANSLATE], ["vi_translate_concept"])
        en_rows = list(store.get_constructions(lang="EN", status=("SEED", "VERIFIED")))
        en_idx = int(cx_swap["cx_target_idx"][0].item())
        assert en_idx >= 0 and en_rows[en_idx]["construction_id"] == "en_translate_concept"
    finally:
        store.close()


def test_wave2_mup_scaling_buffers_and_coordinate_ratio() -> None:
    """CR-01: persistent mup_logit_scale/attn_scale buffers, bias-after-scale, LR groups & ~1.0 width ratio."""
    from scripts._common import apply_mup_logit_scale
    from src.learning.plasticity import build_optimizer

    lin = nn.Linear(4, 2, bias=True)
    with torch.no_grad():
        lin.weight.fill_(1.0)
        lin.bias.copy_(torch.tensor([3.0, -2.0]))
    y_scaled = C.linear_f32(lin, torch.ones(1, 4), scale=0.25)
    assert torch.allclose(y_scaled, torch.tensor([[4.0, -1.0]]))

    cfg_b = _cpu_cfg("bin-base", "M1")
    m_mup = C.BinCoreModel(cfg_b, use_mup=True, d_base=128)
    mup_mods = [mod for mod in m_mup.modules() if hasattr(mod, "mup_logit_scale")]
    assert len(mup_mods) == 7
    assert all(isinstance(mod._buffers.get("mup_logit_scale"), torch.Tensor) for mod in mup_mods)
    assert m_mup.construction_scorer.DEFAULT_FEAT_DIM == 24

    lrs = C.build_mup_lr_multipliers(m_mup, d_model=256, d_base=128, use_mup=True)
    assert lrs["coda.intent_head.weight"] == 1.0 and lrs["coda.edge_cls.weight"] == 1.0
    assert lrs["prelude.slot_extractor.slot_init"] == 1.0 and lrs["construction_scorer.feat_proj.weight"] == 1.0
    assert math.isclose(lrs["coda.w_ptr.weight"], 0.5)
    assert math.isclose(lrs["reasoning_core.active_retrieval_head.bridge_proj.weight"], 0.5)

    m_sp = C.BinCoreModel(cfg_b, use_mup=False)
    assert math.isclose(m_sp.prelude.surface_encoder.layers[0].attn.scale, 1.0 / math.sqrt(64.0))
    assert math.isclose(m_sp.prelude.slot_extractor.scale, 1.0 / math.sqrt(256.0))
    m_sp.load_state_dict(m_mup.state_dict(), strict=True)
    assert all(math.isclose(float(mod.mup_logit_scale), 0.5) for mod in m_sp.modules() if hasattr(mod, "mup_logit_scale"))
    exp_head = math.sqrt(32.0) / 64.0
    exp_model = math.sqrt(128.0) / 256.0
    assert math.isclose(m_sp.prelude.surface_encoder.layers[0].attn.scale, exp_head, rel_tol=1e-6)
    assert math.isclose(m_sp.prelude.slot_extractor.scale, exp_model, rel_tol=1e-6)
    assert math.isclose(m_sp.local_window_attn.scale, exp_head, rel_tol=1e-6)
    assert math.isclose(m_sp.reasoning_core.shared_block.sublayers[0].graph_attn.scale, exp_head, rel_tol=1e-6)  # type: ignore[union-attr]
    assert math.isclose(m_sp.coda.layers[0].self_attn.scale, exp_head, rel_tol=1e-6)
    assert math.isclose(float(m_sp.coda.ptr_scale), exp_model, rel_tol=1e-6)
    assert math.isclose(float(m_sp.reasoning_core.active_retrieval_head.slot_scale), exp_model, rel_tol=1e-6)  # type: ignore[union-attr]
    # Base-width anchor at d=128 (d_base=128) matches SP 1/sqrt(128), with strict 1/d scaling at 256 (0.5x) and 512 (0.25x).
    s128 = float(C.ActiveRetrievalHead(128, use_mup=True, d_base=128).slot_scale)
    s256 = float(C.ActiveRetrievalHead(256, use_mup=True, d_base=128).slot_scale)
    s512 = float(C.ActiveRetrievalHead(512, use_mup=True, d_base=128).slot_scale)
    assert math.isclose(s128, 1.0 / math.sqrt(128.0), rel_tol=1e-6)
    assert math.isclose(s256 / s128, 0.5, rel_tol=1e-6) and math.isclose(s512 / s128, 0.25, rel_tol=1e-6)
    apply_mup_logit_scale(m_sp, use_mup=True, d_base=64)
    assert all(math.isclose(float(mod.mup_logit_scale), 0.25) for mod in m_sp.modules() if hasattr(mod, "mup_logit_scale"))

    base_cfg = get_default_model_config()
    deltas: dict[int, dict[str, float]] = {}
    for d_m in (128, 256):
        torch.manual_seed(11)
        preset = dataclasses.replace(
            base_cfg.presets["bin-nano"],
            d_model=d_m, n_heads=4, d_head=d_m // 4, d_ff=d_m * 3, oov_byte_dim=64, concept_vec_dim=32,
        )
        cfg_w = dataclasses.replace(base_cfg, presets={**base_cfg.presets, "w": preset})
        eff = resolve_effective_config(cfg_w, cuda_available=False, profile_override="cpu-debug", preset_override="w", variant_override="M1")
        mw = C.BinCoreModel(eff, use_mup=True, d_base=128, init_model_weights=False).train()
        C.init_weights(mw, eff, use_mup=True, d_base=128, zero_init_readout=True)
        opt = build_optimizer(mw, eff, use_mup=True, d_base=128)
        for grp in opt.param_groups:
            grp["lr"], grp["weight_decay"] = 1e-4 * grp["lr_mult"], 0.0
        gen = torch.Generator().manual_seed(111)
        bsz, seq_len, m_slots = 4, 6, eff.structure.max_entity_slots
        sb = torch.randint(3, 90, (bsz, seq_len, eff.structure.max_oov_bytes), generator=gen, dtype=torch.int16)
        sm = torch.ones((bsz, seq_len), dtype=torch.bool)
        cc = torch.zeros((bsz, seq_len, 4), dtype=torch.int32)
        cv = torch.randn((bsz, seq_len, 2, 32), generator=gen)
        nm = torch.ones((bsz, m_slots), dtype=torch.bool)
        me = torch.randn((bsz, 4, d_m), generator=gen)
        em = torch.ones((bsz, 4), dtype=torch.bool)
        di = torch.tensor([[1, 5, 6]] * bsz, dtype=torch.long)

        def _heads(
            model: C.BinCoreModel,
            sb: torch.Tensor = sb,
            sm: torch.Tensor = sm,
            cc: torch.Tensor = cc,
            cv: torch.Tensor = cv,
            nm: torch.Tensor = nm,
            me: torch.Tensor = me,
            em: torch.Tensor = em,
            di: torch.Tensor = di,
        ) -> dict[str, torch.Tensor]:
            o = model(sb, sm, cc, cv, node_mask=nm, m_ext=me, ext_mask=em, dec_input_ids=di, fixed_steps=1, enable_halting=False)
            assert o.verifier_logits is not None and o.prelude_out.edge_logits is not None
            return {
                "intent": o.intent_logits, "vocab": o.logits_vocab, "edge": o.edge_logits,
                "p_edge": o.prelude_out.edge_logits, "pres": o.prelude_out.slot_presence_logits,
                "ver": o.verifier_logits, "ptr": o.logits_ptr, "ar_slot": o.active_ret_outputs[-1].slot_logits,
            }

        h0 = _heads(mw)
        s0 = {k: v.detach().clone() for k, v in h0.items()}
        opt.zero_grad()
        sum((v - 0.5).pow(2).mean() for v in h0.values()).backward()
        opt.step()
        with torch.no_grad():
            h1 = _heads(mw)
        deltas[d_m] = {k: float((h1[k] - s0[k]).pow(2).mean().sqrt().item()) for k in h0}
    for key in deltas[128]:
        ratio = deltas[256][key] / deltas[128][key]
        assert 0.55 <= ratio <= 1.5, f"{key} muP 1-step ratio out of band: {ratio:.3f}"


def test_wave2_core_bugfixes_cr02_to_cr09(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Regressions for CR-02 (bool), CR-03, CR-04, CR-05, CR-06, CR-08, and CR-09."""
    cfg = _cpu_cfg("bin-nano", "M1")

    # CR-02: bool slot-only mask with cur > m_slots keeps appended external positions False.
    pm_b = torch.zeros((1, 1, 6), dtype=torch.bool)
    pm_b[0, 0, 2] = True
    assert not _pad_ptr_mask(pm_b, 4, 8, torch.ones((1, 4), dtype=torch.bool))[0, 0, 6:].any()

    # CR-03: SharedReasonBlock clamps step_embed to r_max_train - 1 during eval extrapolation and persists buffer.
    block = C.SharedReasonBlock(cfg, r_max_train=4).eval()
    assert block.step_embed is not None and block.r_max_train == 4
    with torch.no_grad():
        block.step_embed.weight[3].fill_(0.25)
        block.step_embed.weight[4:].fill_(99.0)
    x = torch.randn(1, 3, cfg.preset.d_model)
    z0, y0 = block.init_states(x)
    with torch.no_grad():
        z4, y4 = block(x, z0, y0, step_idx=4)
        z9, y9 = block(x, z0, y0, step_idx=9)
    assert torch.equal(z4, z9) and torch.equal(y4, y9)
    block_hi = C.SharedReasonBlock(cfg, r_max_train=10).eval()
    block_hi.load_state_dict(block.state_dict(), strict=True)
    assert block_hi.r_max_train == 4

    # CR-04: B2 puts 0% of core_first parameter compensation into world_model.
    m1 = C.build_variant_model(cfg, variant="M1")
    b2 = C.build_variant_model(cfg, variant="B2", compensation_scope="core_first")
    assert b2.parameter_breakdown()["latent_world_model"] == m1.parameter_breakdown()["latent_world_model"]
    assert b2.reasoning_core.shared_block.sublayers[0].d_ff > m1.reasoning_core.shared_block.sublayers[0].d_ff  # type: ignore[union-attr]

    # CR-05: non-finite raw verifier logits fail closed to abstain even with verifier_temperature set.
    brain = C.BinBrain(m1, verifier_temperature=(1.0, 1.0, 1.0))
    orig_ver = m1.verifier
    assert orig_ver is not None
    for bad_val in (float("nan"), float("inf")):
        monkeypatch.setattr(
            orig_ver,
            "forward",
            lambda z, y, nm=None, _v=bad_val: C.VerifierOutput(
                torch.sigmoid(torch.tensor([[_v, 1.0, 1.0]], device=z.device)),
                torch.tensor([[_v, 1.0, 1.0]], device=z.device),
                torch.sigmoid(torch.tensor([_v], device=z.device)),
                torch.sigmoid(torch.tensor([1.0], device=z.device)),
                torch.sigmoid(torch.tensor([1.0], device=z.device)),
            ),
        )
        brain.observe(Observation(text="cat", domain=Domain.NL, lang=Lang.EN))
        tr = brain.think()
        assert tr["verifier_decision"] == "abstain" and tr["conformal_set_size"] == 0

    # CR-06: intermediate ancestor HAS_PROP negation blocks inheritance; child override wins; negated IS_A excluded.
    with MemoryStore(tmp_path / "base.db", tmp_path / "user.db", preset_name="bin-nano") as st:
        for cid in ("CONCEPT:bird", "CONCEPT:penguin", "CONCEPT:emperor", "CONCEPT:super_emp", "CONCEPT:fly", "CONCEPT:swimmer"):
            st.upsert_concept(cid, "ENTITY", status="VERIFIED")
        st.add_semantic_fact("CONCEPT:bird", "HAS_PROP", "CONCEPT:fly", polarity=1, status="VERIFIED")
        st.add_semantic_fact("CONCEPT:penguin", "IS_A", "CONCEPT:bird", polarity=1, status="VERIFIED")
        st.add_semantic_fact("CONCEPT:penguin", "HAS_PROP", "CONCEPT:fly", polarity=-1, status="VERIFIED")
        st.add_semantic_fact("CONCEPT:penguin", "IS_A", "CONCEPT:swimmer", polarity=1, status="VERIFIED")
        st.add_semantic_fact("CONCEPT:emperor", "IS_A", "CONCEPT:penguin", polarity=1, status="VERIFIED")
        st.add_semantic_fact("CONCEPT:emperor", "IS_A", "CONCEPT:swimmer", polarity=-1, status="VERIFIED")
        st.add_semantic_fact("CONCEPT:super_emp", "IS_A", "CONCEPT:penguin", polarity=1, status="VERIFIED")
        st.add_semantic_fact("CONCEPT:super_emp", "HAS_PROP", "CONCEPT:fly", polarity=1, status="VERIFIED")
        emp_c = m1.concept_encoder.resolve_concept_components(st, "CONCEPT:emperor")
        sup_c = m1.concept_encoder.resolve_concept_components(st, "CONCEPT:super_emp")
        assert "CONCEPT:fly" not in emp_c["properties"]
        assert "CONCEPT:swimmer" not in emp_c["ancestors"]
        assert "CONCEPT:fly" in sup_c["properties"]

    # CR-08: ActiveRetrievalHead defaults to scale_slot_logits=True (1/sqrt(d) SP, sqrt(d_base)/d muP).
    ar_sp = C.ActiveRetrievalHead(256)
    ar_mup = C.ActiveRetrievalHead(256, use_mup=True, d_base=128)
    assert ar_sp.scale_slot_logits is True
    assert math.isclose(float(ar_sp.slot_scale), 1.0 / math.sqrt(256.0), rel_tol=1e-6)
    assert math.isclose(float(ar_mup.slot_scale), math.sqrt(128.0) / 256.0, rel_tol=1e-6)

    # CR-09: HaltingGate instantiates only the active head; graph-only encoding omits node_kind_embed.
    hg_c = C.HaltingGate(32, dataclasses.replace(cfg.reasoning.halting, mode="convergence"))
    hg_p = C.HaltingGate(32, dataclasses.replace(cfg.reasoning.halting, mode="ponder_kl"))
    assert hg_c.q_head is not None and hg_c.ponder_head is None
    assert hg_p.ponder_head is not None and hg_p.q_head is None
    hg_c.q_head = None
    with pytest.raises(RuntimeError, match="q_head"):
        hg_c(torch.zeros(1, 2, 32), torch.zeros(1, 2, 32))
    assert C.ClosedClassEmbeddings(32, 4, include_unused_embeds=True).domain_embed is not None
    g_only = BinGraph(Domain.NL, Intent.ASSERT, (GraphNode(0, NodeKind.ENTITY, "CONCEPT:bird"),), ())
    enc_slots = brain._encode_obs_graph_slots(g_only, torch.tensor([[True] + [False] * (cfg.structure.max_entity_slots - 1)]))
    assert enc_slots.shape == (1, cfg.structure.max_entity_slots, cfg.preset.d_model) and torch.isfinite(enc_slots).all()
