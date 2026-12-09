"""M3-B tests: EMA, Continual Backprop, Shrink-Perturb, Dr. GRPO, SimPO, DER++, Conformal, WSD, G3 & SleepTrainer."""

from __future__ import annotations

import dataclasses
import gc
import json
import math
import pathlib
import random
import weakref
from collections import Counter

import numpy as np
import pytest
import torch
import torch.nn as nn
import torch.nn.functional as F

import src.learning as L
from src.config import (
    EffectiveConfig,
    ReplayMixConfig,
    get_default_model_config,
    resolve_effective_config,
)
from src.core import BinCoreModel, SwiGLU
from src.core.working_memory import (
    GatedDeltaMemory,
    WorkingMemoryBuffer,
    chunked_symmetric_delta_update,
    symmetric_delta_update,
)
from src.env.curriculum import (
    MAX_RECALL_TURNS,
    MIN_RECALL_TURNS,
    VERIFIER_CATEGORIES,
    generate_associative_recall_episode,
    generate_verifier_dataset,
)
from src.learning.replay import TEACHER_NEGINF_MASK_KEY
from src.memory.store import MemoryStore
from src.representation.frames import FrameArgument, FrameEntity, SemanticFrame
from src.representation.graph import (
    EdgeType,
    Intent,
    Lang,
    ModifierFlag,
    NodeKind,
    PosTag,
    closed_vocab_sizes,
    validate_bin_graph,
)
from src.representation.oov import BOS_ID, EOS_ID, PAD_ID
from src.representation.surface_common import ParticleHint

ROOT = pathlib.Path(__file__).resolve().parent.parent
SEED_DIR = ROOT / "data" / "seed"


def _cfg(preset: str = "bin-nano", variant: str = "M1", *, cuda: bool = False) -> EffectiveConfig:
    raw = get_default_model_config()
    if cuda and torch.cuda.is_available():
        return resolve_effective_config(raw, cuda_available=True, total_vram_gb=6.0, bf16_supported=bool(torch.cuda.is_bf16_supported()), profile_override="rtx3050-6gb", preset_override=preset, variant_override=variant)
    return resolve_effective_config(raw, cuda_available=False, profile_override="cpu-debug", preset_override=preset, variant_override=variant)


def _open_store(tmp_path: pathlib.Path, name: str, *, seed: bool = False, preset: str = "bin-nano") -> MemoryStore:
    store = MemoryStore(base_db_path=tmp_path / f"{name}_base.db", user_db_path=tmp_path / f"{name}_user.db", model_config=get_default_model_config(), preset_name=preset)
    if seed:
        store.load_seed_dir(SEED_DIR)
    return store


def _vi_ind_examples() -> list[L.ObservedUtterance]:
    return [
        L.ObservedUtterance(
            txt, Lang.VI,
            SemanticFrame(
                intent=Intent.ASSERT, predicate="CONCEPT:at_in", source_lang=Lang.VI, target_lang=Lang.VI,
                arguments=(
                    FrameArgument(EdgeType.THEME, FrameEntity(concept_id=s, kind=NodeKind.ENTITY, modifiers=ModifierFlag.NONE)),
                    FrameArgument(EdgeType.LOCATION, FrameEntity(concept_id=o, kind=NodeKind.ENTITY, modifiers=ModifierFlag.NONE)),
                ),
            ),
        )
        for txt, s, o in (("Con mèo nằm gần cái hộp ạ.", "CONCEPT:cat", "CONCEPT:box"), ("Con chó nằm gần cái bàn đấy.", "CONCEPT:dog", "CONCEPT:table"), ("Con chim nằm gần cái ghế nhé.", "CONCEPT:bird", "CONCEPT:chair"))
    ]


def _make_batch(cfg: EffectiveConfig, bsz: int = 2, seq_len: int = 6, *, seed: int = 11, device: torch.device | str = "cpu") -> dict[str, torch.Tensor]:
    g = torch.Generator(device="cpu").manual_seed(seed)
    sb = torch.zeros((bsz, seq_len, cfg.structure.max_oov_bytes), dtype=torch.int16)
    sm = torch.ones((bsz, seq_len), dtype=torch.bool)
    sb[:, :, 0] = BOS_ID
    sb[:, :, 1:5] = torch.randint(65, 122, (bsz, seq_len, 4), generator=g, dtype=torch.int16)
    sb[:, :, 5] = EOS_ID
    cc = torch.zeros((bsz, seq_len, 4), dtype=torch.int32)
    cc[..., 0] = torch.randint(0, closed_vocab_sizes()["Lang"], (bsz, seq_len), generator=g, dtype=torch.int32)
    cc[..., 1] = torch.randint(1, len(PosTag), (bsz, seq_len), generator=g, dtype=torch.int32)
    cc[..., 2] = torch.randint(1, len(ParticleHint), (bsz, seq_len), generator=g, dtype=torch.int32)
    cc[..., 3] = torch.randint(0, 2, (bsz, seq_len), generator=g, dtype=torch.int32)
    cv = torch.randn((bsz, seq_len, 2, cfg.preset.concept_vec_dim), generator=g) * 0.3
    cm = torch.ones((bsz, seq_len, 2), dtype=torch.bool)
    ml = torch.randn((bsz, cfg.memory.local_window_turns, cfg.preset.d_model), generator=g) * 0.2
    lm = torch.ones((bsz, cfg.memory.local_window_turns), dtype=torch.bool)
    me = torch.randn((bsz, 4, cfg.preset.d_model), generator=g) * 0.2
    em = torch.ones((bsz, 4), dtype=torch.bool)
    return {k: v.to(device) for k, v in dict(
        surf_bytes=sb, surf_mask=sm, cand_closed_ids=cc, cand_concept_vecs=cv,
        cand_mask=cm, m_local=ml, local_mask=lm, m_ext=me, ext_mask=em,
    ).items()}


def _fwd(model: BinCoreModel, batch: dict[str, torch.Tensor], **kw):
    return model(
        batch["surf_bytes"], batch["surf_mask"], batch["cand_closed_ids"], batch["cand_concept_vecs"],
        cand_mask=batch["cand_mask"], m_local=batch["m_local"], local_mask=batch["local_mask"],
        m_ext=batch["m_ext"], ext_mask=batch["ext_mask"], **kw,
    )


# 1. EMA warmup, FP32 shadow, exception-safe context manager & state_dict


def test_ema_warmup_context_manager_and_state_dict() -> None:
    torch.manual_seed(1)
    net = nn.Linear(8, 4, bias=True).to(dtype=torch.bfloat16)
    ema = L.EMAModel(net, decay=0.999, warmup=True)
    assert all(t.dtype == torch.float32 for t in ema.shadow.values())
    for t in (0, 1, 9, 99, 100_000):
        assert math.isclose(ema.compute_decay(t), min(0.999, (1.0 + t) / (10.0 + t)), rel_tol=1e-12)

    w0 = net.weight.detach().float().clone()
    with torch.no_grad():
        net.weight.fill_(2.0)
    mu0 = ema.update(net, step=0)
    assert math.isclose(mu0, 1.0 / 10.0, rel_tol=1e-12)
    assert torch.allclose(ema.shadow["weight"], mu0 * w0 + (1.0 - mu0) * 2.0, atol=1e-5)

    live_before = net.weight.detach().clone()
    with ema.use_ema_weights(net):
        assert torch.allclose(net.weight.float(), ema.shadow["weight"].bfloat16().float())
    assert torch.equal(net.weight, live_before)

    with pytest.raises(RuntimeError, match="boom"), ema.use_ema_weights(net):
        assert not torch.equal(net.weight, live_before)
        raise RuntimeError("boom")
    assert torch.equal(net.weight, live_before)

    saved = ema.state_dict()
    ema2 = L.EMAModel(net, decay=0.5, warmup=False)
    ema2.load_state_dict(saved)
    assert ema2.decay == 0.999 and ema2.warmup is True and ema2.num_updates == 1
    assert torch.equal(ema2.shadow["weight"], ema.shadow["weight"])


# 2. ContinualBackprop zero-jump guarantee & AdamW state zeroing


def test_continual_backprop_zero_jump_and_adamw_state() -> None:
    torch.manual_seed(2)
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = _cfg("bin-nano", "M1", cuda=(dev.type == "cuda"))
    model = BinCoreModel(cfg).to(dev).train()
    opt = L.build_optimizer(model, cfg)
    batch = _make_batch(cfg, bsz=2, seq_len=6, seed=2, device=dev)

    with L.ContinualBackprop(model, cfg=cfg, maturity_steps=50) as cbp:
        assert len(cbp.module_names) >= 3
        for _ in range(3):
            opt.zero_grad(set_to_none=True)
            out = _fwd(model, batch, fixed_steps=2, enable_halting=False)
            (out.intent_logits.pow(2).mean() + out.logits_vocab.pow(2).mean()).backward()
            opt.step()
            cbp.commit_step()

        # Immature units (age < 50) must NOT be replaced.
        assert sum(cbp.step_replace(optimizer=opt).values()) == 0

        # no_track() prevents eval forward from aging units.
        ages_pre = cbp.get_ages()
        model.eval()
        with torch.no_grad(), cbp.no_track():
            y_before_f32 = _fwd(model, batch, fixed_steps=2, enable_halting=False).intent_logits.clone()
            y_before_bf16 = None
            if dev.type == "cuda" and torch.cuda.is_bf16_supported():
                with torch.amp.autocast(device_type="cuda", dtype=torch.bfloat16):
                    y_before_bf16 = _fwd(model, batch, fixed_steps=2, enable_halting=False).intent_logits.clone()
            elif dev.type == "cpu":
                with torch.amp.autocast(device_type="cpu", dtype=torch.bfloat16):
                    y_before_bf16 = _fwd(model, batch, fixed_steps=2, enable_halting=False).intent_logits.clone()
        assert all(torch.equal(cbp.get_ages()[k], ages_pre[k]) for k in ages_pre)

        gen = torch.Generator(device="cpu").manual_seed(123)
        replaced = cbp.step_replace(optimizer=opt, maturity_override=2, force_count=2, generator=gen)
        assert sum(replaced.values()) >= 2 * len(cbp.module_names)

        by_mod = dict(model.named_modules())
        ages_post = cbp.get_ages()
        for name, cnt in replaced.items():
            assert cnt == 2
            mod = by_mod[name]
            assert isinstance(mod, SwiGLU)
            reset_idx = torch.nonzero(ages_post[name] == 0, as_tuple=False).squeeze(-1)
            assert int(reset_idx.numel()) == 2
            assert (mod.w_down.weight[:, reset_idx] == 0.0).all()
            for p, dim in ((mod.w_gate.weight, 0), (mod.w_up.weight, 0), (mod.w_down.weight, 1)):
                st = opt.state[p]
                for key in ("exp_avg", "exp_avg_sq"):
                    sl = st[key].index_select(dim, reset_idx.to(st[key].device))
                    assert (sl == 0.0).all(), f"Stale AdamW {key} on {name}"

        with torch.no_grad(), cbp.no_track():
            y_after_f32 = _fwd(model, batch, fixed_steps=2, enable_halting=False).intent_logits
            diff_f32 = float((y_after_f32 - y_before_f32).abs().max().item())
            assert diff_f32 < 1e-3, f"CBP live forced replacement caused large fp32 jump: {diff_f32}"
            y_after_bf16 = None
            if y_before_bf16 is not None:
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16):
                    y_after_bf16 = _fwd(model, batch, fixed_steps=2, enable_halting=False).intent_logits
                assert float((y_after_bf16 - y_before_bf16).abs().max().item()) < 5e-3
            # Re-replacing truly dead units (utility == 0, w_down[:, j] == 0) yields exact < 1e-5 zero-jump in fp32 & bf16!
            cbp.step_replace(optimizer=opt, maturity_override=0, force_count=2, generator=gen)
            y_dead_f32 = _fwd(model, batch, fixed_steps=2, enable_halting=False).intent_logits
            assert float((y_dead_f32 - y_after_f32).abs().max().item()) < 1e-5
            if y_after_bf16 is not None:
                with torch.amp.autocast(device_type=dev.type, dtype=torch.bfloat16):
                    y_dead_bf16 = _fwd(model, batch, fixed_steps=2, enable_halting=False).intent_logits
                assert float((y_dead_bf16 - y_after_bf16).abs().max().item()) < 1e-5

        sd = cbp.state_dict()
        cbp.load_state_dict(sd)
        assert cbp.total_replaced >= sum(replaced.values())


# 3. Shrink & Perturb invariants


def test_apply_shrink_perturb_preserves_invariants() -> None:
    torch.manual_seed(3)
    cfg = _cfg("bin-nano", "M1")
    model = BinCoreModel(cfg)
    w_before = model.prelude.surface_encoder.layers[0].attn.w_q.weight.detach().clone()
    with torch.no_grad():
        model.prelude.surface_encoder.final_norm.weight.fill_(1.2)
    gen = torch.Generator().manual_seed(33)
    stats = L.apply_shrink_perturb(model, shrink_lambda=0.995, perturb_noise=0.005, cfg=cfg, generator=gen)
    assert stats["shrink_lambda"] == 0.995 and stats["perturb_noise"] == 0.005
    w_after = model.prelude.surface_encoder.layers[0].attn.w_q.weight.detach()
    assert not torch.equal(w_after, w_before)
    assert torch.allclose(w_after, 0.995 * w_before, atol=5e-3)
    # padding_idx stays 0, RMSNorm shrinks toward 1, Delta biases preserved at 2.2 / -1.9459.
    assert (model.byte_encoder.byte_embed.weight[PAD_ID] == 0.0).all()
    assert (model.closed_embed.edge_type_embed.weight[int(EdgeType.NO_EDGE)] == 0.0).all()
    assert torch.allclose(model.prelude.surface_encoder.final_norm.weight, torch.full_like(model.prelude.surface_encoder.final_norm.weight, 0.995 * 1.2 + 0.005), atol=1e-6)
    assert model.delta_memory is not None
    assert torch.allclose(model.delta_memory.w_alpha.bias, torch.full_like(model.delta_memory.w_alpha.bias, cfg.memory.delta_alpha_init_bias), atol=1e-6)
    assert torch.allclose(model.delta_memory.w_beta.bias, torch.full_like(model.delta_memory.w_beta.bias, cfg.memory.delta_beta_init_bias), atol=1e-6)


# 4. Dr. GRPO vs GRPO ablation


def test_dr_grpo_vs_grpo_length_bias_zero_std_kl_and_hop_penalty() -> None:
    mask = torch.zeros((4, 16), dtype=torch.bool)
    mask[0, :4] = True
    mask[1, :16] = True
    mask[2, :4] = True
    mask[3, :16] = True
    rewards = torch.tensor([-1.0, -1.0, 1.0, 1.0])

    lp_dr = torch.full((4, 16), -1.0, requires_grad=True)
    out_dr = L.dr_grpo_loss(lp_dr, lp_dr.detach().clone(), rewards, response_mask=mask, l_const=16.0)
    out_dr.loss.backward()
    assert lp_dr.grad is not None
    g_short_dr = float(lp_dr.grad[0, 0].abs().item())
    g_long_dr = float(lp_dr.grad[1, 0].abs().item())
    assert math.isclose(g_short_dr, g_long_dr, rel_tol=1e-6) and math.isclose(g_short_dr, 1.0 / 64.0, rel_tol=1e-6)
    assert (lp_dr.grad[~mask] == 0.0).all()

    # Standard GRPO exhibits 4x per-token length bias (16 / 4 = 4.0).
    lp_gr = torch.full((4, 16), -1.0, requires_grad=True)
    out_gr = L.grpo_loss(lp_gr, lp_gr.detach().clone(), rewards, response_mask=mask)
    out_gr.loss.backward()
    assert lp_gr.grad is not None
    assert math.isclose(float(lp_gr.grad[0, 0].abs().item()) / float(lp_gr.grad[1, 0].abs().item()), 4.0, rel_tol=1e-5)

    # Equal-reward group (std == 0): zero advantage, zero policy grad, NO NaN.
    eq_r = torch.full((4,), 0.5)
    for algo in ("dr_grpo", "grpo"):
        lp_eq = torch.full((4, 8), -0.7, requires_grad=True)
        res = L.rlvr_loss(lp_eq, lp_eq.detach().clone(), eq_r, algorithm=algo)
        assert torch.isfinite(res.loss) and (res.advantages == 0.0).all()
        res.loss.backward()
        assert lp_eq.grad is not None and torch.isfinite(lp_eq.grad).all() and (lp_eq.grad == 0.0).all()

    # Positive k3 KL finite even under huge ref_logp - logp = 50, plus batched [B, G, T] & -0.02 hop penalty.
    lp_b = torch.full((2, 4, 6), -1.0, requires_grad=True)
    ref_b = torch.full((2, 4, 6), 49.0)
    hops = torch.tensor([[0, 2, 1, 3], [1, 0, 0, 2]])
    base_r = torch.tensor([[1.0, 1.0, 0.0, 0.0], [1.0, 0.0, 0.0, 1.0]])
    pen = L.apply_retrieval_penalty(base_r, hops, penalty_per_hop=-0.02)
    assert torch.allclose(pen, base_r - 0.02 * hops.float())
    out_kl = L.dr_grpo_loss(lp_b, lp_b.detach(), base_r, ref_logp=ref_b, kl_beta=0.05, extra_retrieval_hops=hops)
    assert torch.isfinite(out_kl.loss) and float(out_kl.kl_loss.item()) >= 0.0


# 5. SimPO vs DPO preference losses


def test_simpo_vs_dpo_preference_losses() -> None:
    cw2 = torch.full((2, 10), -0.5)
    m2 = torch.zeros((2, 10), dtype=torch.bool)
    m2[:, :2] = True
    m10 = torch.ones((2, 10), dtype=torch.bool)
    rl = torch.full((2, 10), -1.5)
    s2 = L.simpo_loss(cw2, rl, chosen_mask=m2, rejected_mask=m2, beta=2.0, margin=0.5)
    s10 = L.simpo_loss(cw2, rl, chosen_mask=m10, rejected_mask=m10, beta=2.0, margin=0.5)
    assert torch.allclose(s2.loss, s10.loss, atol=1e-6) and s2.preference_acc == 1.0
    s_hi_margin = L.preference_loss(cw2, rl, chosen_mask=m10, rejected_mask=m10, beta=2.0, margin=2.5, algorithm="simpo")
    assert s_hi_margin.loss.item() > s10.loss.item()

    ref_w = torch.tensor([-0.6, -0.4], requires_grad=True)
    ref_l = torch.tensor([-1.2, -1.0], requires_grad=True)
    pol_w = torch.tensor([-0.3, -0.5], requires_grad=True)
    pol_l = torch.tensor([-1.4, -0.9], requires_grad=True)
    dpo = L.preference_loss(pol_w, pol_l, ref_chosen_logp=ref_w, ref_rejected_logp=ref_l, beta=0.1, algorithm="dpo")
    dpo.loss.backward()
    assert ref_w.grad is None and ref_l.grad is None and pol_w.grad is not None and pol_l.grad is not None


# 6. DER++ loss & PrioritizedReplayManager (0-backward Wake, 40/40/20, 3x boost)


def test_der_pp_loss_and_prioritized_replay_manager(tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch) -> None:
    torch.manual_seed(6)
    cur = torch.randn((3, 5), requires_grad=True)
    tea = torch.randn((3, 5), requires_grad=True)
    tgt = torch.tensor([1, 3, 0])
    d_out = L.der_pp_loss(cur, tea, targets=tgt, alpha_der=0.5, beta_der=1.0)
    expected = 0.5 * F.mse_loss(cur, tea.detach()) + 1.0 * F.cross_entropy(cur, tgt)
    assert torch.allclose(d_out.loss, expected, atol=1e-6)
    d_out.loss.backward()
    assert tea.grad is None and cur.grad is not None and torch.isfinite(cur.grad).all()

    # NaN-safe row & elementwise masks.
    cur_n = torch.randn((3, 5))
    cur_n[2] = float("nan")
    cur_n[0, 4] = float("nan")
    cur_n.requires_grad_(True)
    tea_n = torch.randn((3, 5))
    tea_n[2] = float("nan")
    tea_n[0, 4] = float("nan")
    emask = torch.tensor([[True, True, True, True, False], [True] * 5, [False] * 5])
    dn = L.der_pp_loss(cur_n, tea_n, targets=torch.tensor([1, 2, 0]), mask=emask, alpha_der=0.5, beta_der=1.0)
    assert torch.isfinite(dn.loss)
    dn.loss.backward()
    assert cur_n.grad is not None and torch.isfinite(cur_n.grad).all() and (cur_n.grad[~emask] == 0.0).all()

    # PrioritizedReplayManager with backward() strictly forbidden.
    def _no_backward(*_a, **_k):
        raise AssertionError("backward() must never be called during Wake replay logging")

    monkeypatch.setattr(torch.Tensor, "backward", _no_backward)
    monkeypatch.setattr(torch.autograd, "backward", _no_backward)

    with _open_store(tmp_path, "replay") as store:
        cfg = _cfg("bin-nano", "M1")
        mgr = L.PrioritizedReplayManager(store, cfg)
        ratio = L.compute_delta_error_ratio(torch.tensor([3.0, 4.0]), torch.tensor([3.0, 0.0]))
        raw_u = L.compute_raw_surprise(p_known=0.2, p_consistent=0.5, delta_error_ratio=ratio, corrected=False)
        assert math.isclose(ratio, 4.0 / (5.0 + 1e-6), rel_tol=1e-6) and raw_u > 0.0

        t_single = torch.linspace(-1.0, 1.0, 12, dtype=torch.bfloat16).reshape(2, 6).requires_grad_(True)
        r_new = mgr.record_wake_item({"k": "new0"}, bucket="new", level=2, raw_surprise=0.8, teacher_logits=t_single, created_tick=1)
        assert math.isclose(r_new.surprise_score, 0.4) and math.isclose(mgr.ema_surprise, 0.4)
        r_flag = mgr.record_wake_item({"k": "flag"}, bucket="new", level=2, raw_surprise=0.4, corrected=True, created_tick=2)
        assert math.isclose(r_flag.priority, 3.0 * ((0.4 + 1e-6) ** 0.6), rel_tol=1e-6)

        heads = {"intent": torch.randn((2, 15)), "ver": np.ones((2, 3), dtype=np.float32)}
        r_mh = mgr.record_wake_item({"k": "mh"}, bucket="new", level=2, raw_surprise=0.6, teacher_logits=heads, created_tick=3)
        ep_id = store.add_episode("VI", "mèo ở đâu", output_text="mèo ở bàn", session_id="s1", tick=4)
        cid, r_corr = mgr.record_correction("VI", "mèo ở bàn", "Con mèo ở trong hộp.", session_id="s1", episode_id=ep_id, level=2, tick=5, simpo_metadata={"src": "fix"})
        assert r_corr.payload["y_w"] == "Con mèo ở trong hộp." and r_corr.payload["y_l"] == "mèo ở bàn"
        assert math.isclose(r_corr.priority, 3.0 * ((r_corr.surprise_score + 1e-6) ** 0.6), rel_tol=1e-6)

        for i in range(6):
            mgr.record_wake_item({"n": i}, bucket="new", level=2, raw_surprise=0.3, use_momentum=False, created_tick=10 + i)
        for i in range(8):
            mgr.record_wake_item({"m": i}, bucket="mini_world", level=2, raw_surprise=0.4, use_momentum=False, created_tick=20 + i)
        for i in range(6):
            mgr.record_wake_item({"r": i}, bucket="review", level=0, raw_surprise=0.5, use_momentum=False, created_tick=30 + i)

        sampled = mgr.sample_mix(10, current_level=2, seed=42, unpack_teacher=True, as_torch=True)
        assert L.mix_group_counts(sampled, current_level=2) == {"new_and_corrections": 4, "mini_world_current": 4, "older_levels_review": 2}
        assert sum(L.bucket_counts(sampled).values()) == 10
        alt = mgr.sample_mix(10, current_level=2, seed=7, mix_override=ReplayMixConfig(0.2, 0.5, 0.3))
        assert L.mix_group_counts(alt, current_level=2) == {"new_and_corrections": 2, "mini_world_current": 5, "older_levels_review": 3}
        assert store.memory_config.replay_mix == ReplayMixConfig(0.4, 0.4, 0.2)

        all_r = {r.row_id: r for r in mgr.sample_mix(50, current_level=2, unpack_teacher=True, as_torch=True)}
        assert isinstance(all_r[r_new.row_id].teacher_logits, torch.Tensor) and all_r[r_new.row_id].teacher_logits.shape == (2, 6)
        assert all_r[r_mh.row_id].teacher_logits_heads is not None and all_r[r_mh.row_id].teacher_logits_heads["intent"].shape == (2, 15)

        probs = L.compute_sampling_probabilities([0.0, 0.5, 2.0], alpha=0.6)
        assert math.isclose(float(probs.sum()), 1.0, rel_tol=1e-12) and probs[0] < probs[1] < probs[2]
        assert math.isclose(mgr.update_priorities({r_new.row_id: 7.5})[r_new.row_id], 7.5)
        assert mgr.mark_corrections_applied([cid]) == 1
        assert mgr.archive_consolidated(replay_ids=[r_new.row_id, r_corr.row_id], episode_ids=[ep_id]) == {"replay_archived": 2, "episodes_archived": 1}


# 7. Other losses, Active Inference EFE & staged aggregator


def test_auxiliary_losses_efe_and_staged_aggregator() -> None:
    torch.manual_seed(7)
    cfg = _cfg("bin-nano", "M1")
    nm = torch.tensor([[True, True, False], [True, False, False]])
    p_out = L.parse_loss(
        intent_logits=torch.randn((2, 15)), intent_targets=torch.tensor([1, 2]),
        node_kind_logits=torch.randn((2, 3, 13)), node_kind_targets=torch.tensor([[1, 2, 0], [3, 0, 0]]),
        edge_logits=torch.randn((2, 3, 3, 62)), edge_targets=torch.zeros((2, 3, 3), dtype=torch.int16),
        node_mask=nm, label_smoothing=0.05,
    )
    probs = torch.softmax(torch.randn((2, 4, 10)), dim=-1)
    r_out = L.reason_loss(probs_combined=probs, pointer_targets=torch.tensor([[1, 2, -100, 0], [0, -100, -100, 3]]))
    assert torch.isfinite(p_out.loss) and torch.isfinite(r_out.loss)

    ql = torch.zeros((2, 3, 1))
    ds = L.depth_supervision_loss(ql, torch.tensor([2, 4]), step_correct=torch.tensor([[True, True, True], [False, True, True]]), step_offset=2)
    assert torch.isfinite(ds) and ds.item() > 0.0
    hc = L.halting_loss(q_logits_seq=ql, mode="convergence", hop_depths=torch.tensor([1, 2]))
    hp = L.halting_loss(ponder_lambdas_seq=torch.full((2, 4), 0.25), mode="ponder_kl", prior_lambda=0.25)
    assert torch.isfinite(hc) and hp.item() < 1e-6

    sl = torch.randn((2, 4))
    sl[0, 3] = float("-inf")
    sl[1] = float("nan")  # negative row ignored
    ar = L.active_retrieval_loss(torch.randn((2,)), torch.tensor([1.0, 0.0]), slot_logits=sl, slot_targets=torch.tensor([1, 0]), rel_logits=torch.randn((2, 62)), rel_targets=torch.tensor([61, 0]))
    assert torch.isfinite(ar.loss)

    vl = torch.randn((3, 3))
    yk, yc, yg = torch.tensor([1.0, 0.0, 1.0]), torch.tensor([1.0, 1.0, 0.0]), torch.tensor([1.0, 0.0, 0.0])
    vo = L.verifier_loss(vl, yk, yc, yg)
    ref_v = sum(F.binary_cross_entropy_with_logits(vl[:, i], y) for i, y in enumerate((yk, yc, yg)))
    assert torch.allclose(vo.loss, ref_v, atol=1e-6)

    zp, zt = torch.randn((2, 4, 32), requires_grad=True), torch.randn((2, 4, 32), requires_grad=True)
    L.jepa_world_model_loss(zp, zt).backward()
    assert zt.grad is None and zp.grad is not None

    # EFE with posterior==0 and outcome_log_probs==-inf yields finite 0.0 grad!
    post = torch.tensor([[0.0, 0.4, 0.6]], requires_grad=True)
    prior = torch.tensor([[0.0, 0.5, 0.5]], requires_grad=True)
    olp = torch.tensor([[float("-inf"), -1.0, -0.2]], requires_grad=True)
    efe, epi, prag = L.score_action_efe(post, prior, outcome_log_probs=olp)
    assert torch.allclose(efe, -epi - prag, atol=1e-6) and torch.allclose(efe, L.compute_efe(post, prior, outcome_log_probs=olp), atol=1e-6)
    efe.sum().backward()
    assert post.grad is not None and torch.isfinite(post.grad).all() and post.grad[0, 0].item() == 0.0
    assert L.decide_epistemic_action(torch.tensor([0.99, 0.01])) == "answer"
    assert L.decide_epistemic_action(torch.tensor([0.5, 0.5]), retrieval_hops_used=0, max_hops=3) == "retrieve"
    assert L.decide_epistemic_action(torch.tensor([0.5, 0.5]), oov_ratio=0.8) == "clarify"

    raw_cfg = get_default_model_config()
    comps = {f.name: torch.tensor(1.0, requires_grad=True) for f in dataclasses.fields(cfg.loss_weights)}
    tot0, m0 = L.compute_staged_loss(comps, raw_cfg.loss_stages["stage_0_grounding"])
    assert math.isclose(tot0.item(), 2.0, rel_tol=1e-6) and m0["total"] == pytest.approx(2.0)
    tot0.backward()
    assert comps["parse"].grad is not None and comps["rlvr"].grad is None


# 8. Split Conformal Prediction & Calibration metrics


def test_split_conformal_prediction_and_calibration_metrics() -> None:
    assert L.calibrate_threshold(np.linspace(0.0, 0.9, 18), alpha=0.05) == 1.0  # ceil(19*0.95)=19 > 18
    assert math.isclose(L.calibrate_threshold(np.linspace(0.0, 0.9, 19), alpha=0.05), 0.9, rel_tol=1e-6)

    rng = np.random.default_rng(88)
    n_cal, n_test, alpha, trials = 200, 200, 0.05, 160
    covs: list[float] = []
    for _ in range(trials):
        logits = rng.normal(size=(n_cal + n_test, 5))
        logits[np.arange(n_cal + n_test), 0] += 1.5
        exp = np.exp(logits - logits.max(axis=-1, keepdims=True))
        probs = exp / exp.sum(axis=-1, keepdims=True)
        # Draw exchangeable labels from probs.
        cdf = np.cumsum(probs, axis=-1)
        y = (rng.random((n_cal + n_test, 1)) > cdf).sum(axis=-1).clip(0, 4)
        q_hat = L.calibrate_threshold(L.nonconformity_scores(probs[:n_cal], y[:n_cal]), alpha=alpha)
        covs.append(L.compute_conformal_coverage(probs[n_cal:], y[n_cal:], q_hat)["coverage"])
    mean_cov = float(np.mean(covs))
    assert mean_cov >= 1.0 - alpha, f"Empirical conformal coverage {mean_cov:.4f} < {1.0 - alpha}"

    cs = L.conformal_predict_set(torch.tensor([[0.2, 0.2, 0.2], [0.9, 0.05, 0.05], [0.55, 0.45, 0.0]]), q_hat=0.6)
    assert cs.decisions == ("abstain", "answer", "clarify") and cs.set_sizes.tolist() == [0, 1, 2]

    assert L.compute_ece([1.0, 1.0, 0.0, 0.0], [1, 1, 0, 0]) == pytest.approx(0.0, abs=1e-6)
    assert L.compute_brier([0.8, 0.2], [1, 0]) == pytest.approx(0.04, abs=1e-6)
    assert L.compute_brier([[0.8, 0.2], [0.1, 0.9]], [0, 1]) == pytest.approx(0.05, abs=1e-6)
    conf_t = np.array([0.8, 0.5, 0.5, 0.5, 0.2])
    corr_t = np.array([1.0, 1.0, 0.0, 1.0, 0.0])
    perm = np.array([0, 2, 1, 3, 4])
    assert math.isclose(L.compute_aurc(conf_t, corr_t), L.compute_aurc(conf_t[perm], corr_t[perm]), rel_tol=1e-12)


# 9. WSD / constant / cosine scheduler & build_optimizer


def test_wsd_scheduler_and_build_optimizer() -> None:
    cfg = _cfg("bin-nano", "M1")
    model = BinCoreModel(cfg)
    opt = L.build_optimizer(model, cfg)
    assigned = sum(len(g["params"]) for g in opt.param_groups)
    assert assigned == sum(1 for p in model.parameters() if p.requires_grad)

    base_lr = cfg.training.lr
    p_to_group = {id(p): g for g in opt.param_groups for p in g["params"]}
    by_mod = dict(model.named_modules())
    for name, p in model.named_parameters():
        g = p_to_group[id(p)]
        own = by_mod.get(name.rsplit(".", 1)[0] if "." in name else "", model)
        if p.ndim < 2 or name.endswith(".bias") or isinstance(own, (nn.Embedding, nn.LayerNorm)):
            assert g["weight_decay"] == 0.0, f"Unexpected WD on {name}"
        if "reasoning_core.shared_block." in name:
            assert math.isclose(g["lr"], base_lr * 0.5, rel_tol=1e-9)
        if "halting_gate." in name or name.startswith("verifier.") or "active_retrieval_head." in name:
            assert math.isclose(g["lr"], base_lr * 1.0, rel_tol=1e-9)

    wsd = L.WSDScheduler(opt, total_steps=100, mode="wsd", warmup_steps=10, decay_ratio=0.2, min_lr_ratio=0.1)
    assert wsd.stable_end_step == 80
    assert math.isclose(wsd.lr_factor_at(0), 0.0) and math.isclose(wsd.lr_factor_at(5), 0.5)
    assert math.isclose(wsd.lr_factor_at(10), 1.0) and math.isclose(wsd.lr_factor_at(80), 1.0)
    assert math.isclose(wsd.lr_factor_at(90), 0.55) and math.isclose(wsd.lr_factor_at(100), 0.1)
    wsd.set_step(80)
    assert wsd.is_stable_end and wsd.in_stable_phase
    wsd.resume_from_stable(new_total_steps=50, warmup_steps=0)
    assert math.isclose(wsd.lr_factor_at(0), 1.0) and math.isclose(wsd.get_last_lr()[0], wsd.base_lrs[0])

    cst = L.WSDScheduler(opt, total_steps=20, mode="constant", warmup_steps=0)
    assert math.isclose(cst.lr_factor_at(1), 1.0) and math.isclose(cst.lr_factor_at(20), 1.0)
    cos = L.WSDScheduler(opt, total_steps=20, mode="cosine", warmup_steps=0, min_lr_ratio=0.1)
    assert math.isclose(cos.lr_factor_at(0), 1.0) and math.isclose(cos.lr_factor_at(10), 0.55) and math.isclose(cos.lr_factor_at(20), 0.1)


# 10. G3 associative recall (50-200 turns) & verifier negatives


def test_g3_associative_recall_and_verifier_negatives() -> None:
    assert (MIN_RECALL_TURNS, MAX_RECALL_TURNS) == (50, 200)
    for bad in (49, 201):
        with pytest.raises(ValueError):
            generate_associative_recall_episode(num_turns=bad, include_world_snapshots=False)

    for n_turns in (60, 200):
        ep = generate_associative_recall_episode(num_turns=n_turns, num_queries=8, lang=Lang.EN, seed=42, include_world_snapshots=False)
        assert ep.num_turns == n_turns and len(ep.turns) == n_turns and len(ep.queries) == 8
        assert any(q.is_overwritten for q in ep.queries)
        assert any(q.recall_distance >= n_turns // 3 for q in ep.queries)
        assert all(q.recall_distance == q.query_tick - q.last_update_tick for q in ep.queries)
        validate_bin_graph(ep.queries[0].expected_graph, max_entity_slots=32)
        assert len(json.dumps(ep.to_dict())) > 100

    ds = generate_verifier_dataset(num_positive=16, num_unknown=12, num_contradiction=16, num_ungrounded=16, seed=42, shuffle=False)
    cats = Counter(x.category for x in ds)
    assert set(cats.keys()) == set(VERIFIER_CATEGORIES)
    assert cats["positive"] == 16 and cats["unknown"] == 12 and cats["ungrounded"] == 16
    assert cats["contradiction_transient"] + cats["contradiction_definitional"] == 16

    onto = {c["concept_id"]: c.get("parent_id") for c in json.loads((SEED_DIR / "concepts.json").read_text(encoding="utf-8"))}

    def _is_sub(a: str, b: str) -> bool:
        cur: str | None = a
        seen: set[str] = set()
        while cur and cur not in seen:
            if cur == b:
                return True
            seen.add(cur)
            cur = onto.get(cur)
        return False

    for ex in ds:
        if ex.category == "positive":
            assert ex.targets == (1.0, 1.0, 1.0)
        elif ex.category in {"contradiction_transient", "contradiction_definitional"}:
            assert ex.targets == (1.0, 0.0, 0.0)
        elif ex.category == "ungrounded":
            assert ex.targets == (0.0, 1.0, 0.0) and len(ex.evidence_facts) >= 1
            src = str(ex.metadata["claim_triple"][0])
            for ef in ex.evidence_facts:
                for key in ("src_concept_id", "dst_concept_id", "src_id", "dst_id"):
                    val = ef.get(key)
                    if isinstance(val, str) and val.startswith("CONCEPT:"):
                        assert not _is_sub(val, src), f"Ungrounded leak: {val} matches/sub of {src}"
        elif ex.category == "unknown":
            assert ex.targets[0] == 0.0 and ex.targets[2] == 0.0

    for cat in ("positive", "ungrounded"):
        sub = [x for x in ds if x.category == cat]
        assert Counter((x.lang, x.fact_kind) for x in sub) == {
            (Lang.EN, "TRANSIENT"): 4, (Lang.EN, "DEFINITIONAL"): 4,
            (Lang.VI, "TRANSIENT"): 4, (Lang.VI, "DEFINITIONAL"): 4,
        }


# 11. End-to-end G0 -> G4 smoke, Wake-Sleep cycle, real rollback & src.learning exports


def test_e2e_g0_to_g4_sleep_cycle_rollback_and_exports(tmp_path: pathlib.Path) -> None:
    for sym in (
        "SleepTrainer", "PrioritizedReplayManager", "FormulaInducer", "ObservedUtterance",
        "EMAModel", "ContinualBackprop", "WSDScheduler", "apply_shrink_perturb", "build_optimizer",
        "dr_grpo_loss", "grpo_loss", "simpo_loss", "dpo_loss", "der_pp_loss",
        "calibrate_threshold", "conformal_predict_set", "compute_staged_loss", "make_g0_sanity_config",
    ):
        assert sym in L.__all__ and hasattr(L, sym)

    torch.manual_seed(11)
    use_cuda = torch.cuda.is_available() and bool(torch.cuda.is_bf16_supported())
    g0_cfg = L.make_g0_sanity_config(preset="bin-nano", profile="cpu-debug", fixed_steps=2)
    g0_model = BinCoreModel(g0_cfg)
    g0_batch = _make_batch(g0_cfg, bsz=2, seq_len=6, seed=11)
    with L.SleepTrainer(g0_model, g0_cfg, enable_ema=False, enable_cbp=False, total_steps=4) as g0_tr:
        m_g0 = g0_tr.train_step(g0_batch, loss_fn=lambda m, b: _fwd(m, b, fixed_steps=2, enable_halting=False).intent_logits.pow(2).mean())
        assert math.isfinite(m_g0.total_loss) and m_g0.step == 1

    cfg = _cfg("bin-nano", "M1", cuda=use_cuda)
    dev = torch.device(cfg.device)
    model = BinCoreModel(cfg).to(dev)
    batch = _make_batch(cfg, bsz=2, seq_len=6, seed=12, device=dev)
    tgt_i = torch.tensor([1, 2], device=dev)
    runs_dir = tmp_path / "runs"

    def _stage_loss(m: BinCoreModel, b: dict[str, torch.Tensor], _w):
        out = _fwd(m, b, fixed_steps=2, enable_halting=False, world_action_vec=torch.zeros((2, cfg.preset.d_model), device=dev))
        return {
            "parse": F.cross_entropy(out.intent_logits, tgt_i),
            "reason": F.cross_entropy(out.node_kind_logits[:, 0], torch.tensor([1, 2], device=dev)),
            "depth_sup": L.depth_supervision_loss(out.q_logits_seq, torch.tensor([1, 2], device=dev)),
            "active_ret": L.active_retrieval_loss(out.active_ret_outputs[-1].gate_logits, torch.ones((2, 1), device=dev)).loss,
            "halting": L.halting_loss(q_logits_seq=out.q_logits_seq, mode="convergence", hop_depths=torch.tensor([1, 2], device=dev)),
            "verifier": L.verifier_loss(out.verifier_logits, torch.ones(2, device=dev), torch.ones(2, device=dev), torch.ones(2, device=dev)).loss,  # type: ignore[arg-type]
            "world_model": L.jepa_world_model_loss(out.z_next_pred, out.z_final.mean(dim=1)),  # type: ignore[arg-type]
            "rlvr": L.dr_grpo_loss(torch.log_softmax(out.intent_logits, dim=-1), torch.log_softmax(out.intent_logits.detach(), dim=-1), torch.tensor([1.0, -1.0], device=dev)).loss,
            "collocation": L.simpo_loss(torch.log_softmax(out.intent_logits, dim=-1)[:, :2], torch.log_softmax(out.intent_logits, dim=-1)[:, 2:4]).loss,
        }, out

    with L.SleepTrainer(model, cfg, total_steps=20) as trainer:
        for stage in ("stage_0_grounding", "stage_1_reasoning", "stage_2_calibration", "stage_3_interactive"):
            trainer.set_loss_stage(stage)
            sm = trainer.train_step(batch, loss_fn=_stage_loss)
            assert math.isfinite(sm.total_loss) and sm.loss_stage == stage and sm.delta_state_norm is not None

        # Rolling keep_last=3 & checkpoint save/load resume parity.
        roll_dir = runs_dir / "rolling"
        for s in (1, 2, 3, 4, 5):
            trainer.save_rolling_checkpoint(roll_dir, step=s, keep_last=3)
        kept = sorted(p.name for p in roll_dir.glob("step_*.pt"))
        assert kept == ["step_3.pt", "step_4.pt", "step_5.pt"]
        ckpt_path = trainer.save_checkpoint(roll_dir / "last.pt")
        snap_before = trainer.snapshot_weights()
        trainer.train_step(batch, loss_fn=_stage_loss)
        cs = trainer.load_checkpoint(ckpt_path)
        assert cs.global_step == 4 and cs.loss_stage == "stage_3_interactive"
        assert all(torch.equal(v.cpu(), snap_before["model"][k]) for k, v in model.state_dict().items())
        assert trainer.ema is not None and all(torch.equal(v.cpu(), snap_before["ema"]["shadow"][k]) for k, v in trainer.ema.shadow.items())

        # Wake-Sleep cycle with replay + FormulaInducer (CANDIDATE only) + passing gate (drop=0.01 <= 0.02).
        with _open_store(tmp_path, "sleep", seed=True) as store:
            mgr = L.PrioritizedReplayManager(store, cfg)
            for i in range(6):
                mgr.record_wake_item({"i": i}, bucket=("new" if i < 3 else "mini_world"), level=1, raw_surprise=0.5, created_tick=i)
            inducer = L.FormulaInducer(store, cfg)
            pre_pass = trainer.snapshot_weights()
            scores_ok = iter([0.90, 0.89])  # drop = 0.01 <= 0.02 -> keep weights!
            res_ok = trainer.run_sleep_cycle("standard", batch_iter=lambda _i, _recs: batch, loss_fn=_stage_loss, replay_manager=mgr, replay_batch_size=4, formula_inducer=inducer, induction_examples=_vi_ind_examples(), regression_eval_fn=lambda _m: next(scores_ok), steps_override=6, warmup_override=1, run_dir=runs_dir / "cycle_ok")
            assert res_ok.rolled_back is False and res_ok.replay_batches_sampled == 6
            assert res_ok.last_ckpt_path and pathlib.Path(res_ok.last_ckpt_path).is_file()
            assert res_ok.stable_ckpt_path and pathlib.Path(res_ok.stable_ckpt_path).is_file()
            assert (runs_dir / "cycle_ok" / "metrics.jsonl").is_file()
            assert any(not torch.equal(v.cpu(), pre_pass["model"][k]) for k, v in model.state_dict().items())
            cands = inducer.list_candidates(status="CANDIDATE")
            assert len(cands) >= 1 and res_ok.induction_result is not None and len(res_ok.induction_result.admitted) >= 1

        # Real regression rollback on /sleep deep (Shrink & Perturb + drop=0.05 > 0.02 -> bit-for-bit restore).
        pre_rb = trainer.snapshot_weights()
        scores_bad = iter([0.90, 0.85])
        res_rb = trainer.run_sleep_cycle("deep", batch_iter=lambda _i, _recs: batch, loss_fn=_stage_loss, regression_eval_fn=lambda _m: next(scores_bad), steps_override=3, warmup_override=0, run_dir=runs_dir / "cycle_rb")
        assert res_rb.rolled_back is True and res_rb.shrink_perturb_applied is True
        assert all(torch.equal(v.cpu(), pre_rb["model"][k]) for k, v in model.state_dict().items())
        assert all(torch.equal(v.cpu(), pre_rb["ema"]["shadow"][k]) for k, v in trainer.ema.shadow.items())

        # abort_on_non_finite leaves weights bit-for-bit uncorrupted on injected NaN loss.
        pre_nan = trainer.snapshot_weights()
        with pytest.raises(FloatingPointError):
            trainer.train_step(batch, loss_fn=lambda m, b: _fwd(m, b, fixed_steps=1, enable_halting=False).intent_logits.sum() * float("nan"))
        assert all(torch.equal(v.cpu(), pre_nan["model"][k]) for k, v in model.state_dict().items())


# 12. Audit P1/P2 regressions: CBP aging/GC, optimizer fairness, rollback, EMA, WSD, DER++/replay, delta scan


def test_p1_cbp_single_step_aging_weakref_gc_and_optimizer_lr_fairness() -> None:
    torch.manual_seed(120)
    # P1 #1: M1 with R=8, tbptt=4, dual_state_zy=True -> age increments by 1 (NOT 16!) per step.
    base = _cfg("bin-nano", "M1")
    cfg_r8 = dataclasses.replace(base, hardware=dataclasses.replace(base.hardware, r_max_train=8), reasoning=dataclasses.replace(base.reasoning, dual_state_zy=True, tbptt_steps=4), diagnostics=dataclasses.replace(base.diagnostics, abort_on_non_finite=False))
    model, batch = BinCoreModel(cfg_r8).train(), _make_batch(cfg_r8, bsz=2, seq_len=4, seed=120)
    with L.SleepTrainer(model, cfg_r8, enable_ema=False, enable_cbp=True, total_steps=6) as tr:
        assert tr.cbp is not None
        core_keys = [k for k in tr.cbp.module_names if "shared_block" in k]
        assert core_keys
        with torch.no_grad():
            _fwd(model, batch, fixed_steps=8, enable_halting=False)
        tr.cbp.commit_step()
        assert all(int(tr.cbp.get_ages()[k].max().item()) == 0 for k in core_keys)
        sm = tr.train_step(batch, loss_fn=lambda m, b: _fwd(m, b, fixed_steps=8, enable_halting=False).intent_logits.pow(2).mean())
        assert not sm.skipped_non_finite and tr.global_step == 1 and all((tr.cbp.get_ages()[k] == 1).all() for k in core_keys)
        sm_nan = tr.train_step(batch, loss_fn=lambda m, b: _fwd(m, b, fixed_steps=8, enable_halting=False).intent_logits.sum() * float("nan"))
        assert sm_nan.skipped_non_finite and tr.global_step == 1 and all((tr.cbp.get_ages()[k] == 1).all() for k in core_keys)

    # P1 #2: Discarding 10 SleepTrainer + 10 ContinualBackprop without .close() leaks 0 hooks & 0 weakrefs.
    m_gc, refs = BinCoreModel(base), []
    for _ in range(10):
        c_tmp, t_tmp = L.ContinualBackprop(m_gc, cfg=base), L.SleepTrainer(m_gc, base, enable_ema=False, enable_cbp=True, total_steps=4)
        refs.extend((weakref.ref(c_tmp), weakref.ref(t_tmp), weakref.ref(t_tmp.cbp)))
        del c_tmp, t_tmp
    gc.collect()
    assert all(r() is None for r in refs)
    assert sum(len(mod._forward_pre_hooks) + len(mod._forward_hooks) for mod in m_gc.modules()) == 0

    # P1 #3: build_optimizer -> 1.0x world_model (M1 & B0) & unshared B0/B1 core, 0.5x ONLY shared_block.
    for variant in ("B0", "B1", "B2", "M1"):
        vc = _cfg("bin-nano", variant)
        vm = BinCoreModel(vc)
        vo, bl = L.build_optimizer(vm, vc), vc.training.lr
        p2g = {id(p): g for g in vo.param_groups for p in g["params"]}
        saw_wm = saw_core = False
        for name, p in vm.named_parameters():
            lr_got, parts = p2g[id(p)]["lr"], name.split(".")
            if "world_model" in parts or "_fixed_world_model" in parts:
                saw_wm = True
                assert math.isclose(lr_got, bl, rel_tol=1e-9), (variant, name, lr_got)
            elif "shared_block" in parts:
                saw_core = True
                assert variant in ("B2", "M1") and math.isclose(lr_got, bl * 0.5, rel_tol=1e-9), (variant, name, lr_got)
            elif "reasoning_core" in parts and not any(s in parts for s in ("halting_gate", "active_retrieval_head")):
                saw_core = True
                assert math.isclose(lr_got, bl, rel_tol=1e-9), (variant, name, lr_got)
        assert saw_core and (saw_wm or variant not in ("B0", "M1"))


def test_p1_atomic_rollback_load_ema_sync_and_wsd_resume(tmp_path: pathlib.Path) -> None:
    torch.manual_seed(121)
    cfg = _cfg("bin-nano", "M1")
    model, batch = BinCoreModel(cfg), _make_batch(cfg, bsz=2, seq_len=4, seed=121)
    def _lfn(m: BinCoreModel, b: dict[str, torch.Tensor]) -> torch.Tensor:
        return _fwd(m, b, fixed_steps=2, enable_halting=False).intent_logits.pow(2).mean()

    with _open_store(tmp_path, "rb", seed=True) as store, L.SleepTrainer(model, cfg, total_steps=12) as tr:
        assert tr.ema is not None and tr.cbp is not None
        tr.train_step(batch, loss_fn=_lfn)
        pre_model = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
        pre_ema = {k: v.detach().cpu().clone() for k, v in tr.ema.shadow.items()}
        pre_opt = {k: {sk: (sv.detach().cpu().clone() if isinstance(sv, torch.Tensor) else sv) for sk, sv in sd.items()} for k, sd in tr.optimizer.state_dict()["state"].items()}
        pre_init_lrs = [float(g.get("initial_lr", g["lr"])) for g in tr.optimizer.param_groups]
        pre_cbp_ages = {k: v.cpu().clone() for k, v in tr.cbp.get_ages().items()}
        pre_sched, pre_step, inducer = tr.scheduler.state_dict(), tr.global_step, L.FormulaInducer(store, cfg)

        # P1 #4a: Rollback removes degraded stable.pt (when absent before) & skips CANDIDATE persistence.
        rb_dir_new, it_bad = tmp_path / "rb_new", iter([0.90, 0.82])
        res1 = tr.run_sleep_cycle("standard", batch_iter=lambda _i, _r: batch, loss_fn=_lfn, formula_inducer=inducer, induction_examples=_vi_ind_examples(), regression_eval_fn=lambda _m: next(it_bad), steps_override=5, warmup_override=0, run_dir=rb_dir_new)
        assert res1.rolled_back is True and res1.induction_result is None and not (rb_dir_new / "stable.pt").exists()
        assert len(inducer.list_candidates(status="CANDIDATE")) == 0 and tr.global_step == pre_step and tr.scheduler.state_dict() == pre_sched
        assert [float(g.get("initial_lr", g["lr"])) for g in tr.optimizer.param_groups] == pre_init_lrs
        assert all(torch.equal(v.cpu(), pre_model[k]) for k, v in model.state_dict().items())
        assert all(torch.equal(v.cpu(), pre_ema[k]) for k, v in tr.ema.shadow.items())
        assert all(torch.equal(v.cpu(), pre_cbp_ages[k]) for k, v in tr.cbp.get_ages().items())
        post_opt = tr.optimizer.state_dict()["state"]
        assert set(post_opt.keys()) == set(pre_opt.keys()) and all((torch.equal(post_opt[k][sk].cpu(), sv) if isinstance(sv, torch.Tensor) else post_opt[k][sk] == sv) for k, sd in pre_opt.items() for sk, sv in sd.items())

        # P1 #4b: Pre-existing stable.pt bytes restored verbatim on rollback.
        rb_dir_prev, sentinel, it_bad2 = tmp_path / "rb_prev", b"PRIOR_GOOD_STABLE_BYTES", iter([0.90, 0.80])
        rb_dir_prev.mkdir()
        (rb_dir_prev / "stable.pt").write_bytes(sentinel)
        assert tr.run_sleep_cycle("standard", batch_iter=lambda _i, _r: batch, loss_fn=_lfn, regression_eval_fn=lambda _m: next(it_bad2), steps_override=5, warmup_override=0, run_dir=rb_dir_prev).rolled_back
        assert (rb_dir_prev / "stable.pt").read_bytes() == sentinel

        # P1 #5: load_checkpoint(..., load_ema=False) syncs EMA shadow directly to loaded model weights.
        ckpt = tr.save_checkpoint(tmp_path / "sync_test.pt")
        with torch.no_grad():
            for p in model.parameters():
                p.add_(1.0)
            for s in tr.ema.shadow.values():
                s.fill_(99.0)
        tr.load_checkpoint(ckpt, load_ema=False)
        assert all(torch.allclose(tr.ema.shadow[n].cpu(), p.detach().float().cpu(), atol=1e-6) for n, p in model.named_parameters() if n in tr.ema.shadow)

    # P1 #6: WSDScheduler.resume_from_stable(..., reset_step=False) honors warmup_steps & cosine factor==1.0.
    opt = torch.optim.AdamW([nn.Parameter(torch.zeros(2))], lr=1e-3)
    wsd = L.WSDScheduler(opt, total_steps=100, mode="wsd", warmup_steps=10, decay_ratio=0.2, min_lr_ratio=0.1)
    wsd.set_step(50)
    wsd.resume_from_stable(new_total_steps=150, warmup_steps=5, reset_step=False)
    assert wsd.warmup_steps == 5 and math.isclose(wsd.lr_factor_at(50), 0.0) and math.isclose(wsd.lr_factor_at(52), 0.4) and math.isclose(wsd.lr_factor_at(55), 1.0)
    cos = L.WSDScheduler(opt, total_steps=100, mode="cosine", warmup_steps=0, min_lr_ratio=0.1)
    cos.set_step(50)
    cos.resume_from_stable(new_total_steps=150, warmup_steps=0, reset_step=False)
    assert math.isclose(cos.lr_factor_at(50), 1.0, rel_tol=1e-12) and math.isclose(cos.lr_factor_at(150), 0.1, rel_tol=1e-12)


def test_p1_der_pp_neg_inf_replay_guards_purge_and_two_phase(tmp_path: pathlib.Path) -> None:
    # P1 #17: der_pp_loss with grammar-masked -inf logits is NaN-free with zero grad on mutual -inf.
    cur = torch.tensor([[1.0, float("-inf"), -0.5, 0.2], [0.5, 0.0, float("-inf"), 1.5]], requires_grad=True)
    tea = torch.tensor([[0.5, float("-inf"), -0.5, 0.2], [0.5, 0.5, float("-inf"), 1.5]])
    out = L.der_pp_loss(cur, tea, targets=torch.tensor([0, 3]), alpha_der=1.0, beta_der=0.5)
    assert torch.isfinite(out.loss) and torch.isfinite(out.mse_loss) and torch.isfinite(out.ce_loss)
    out.loss.backward()
    assert cur.grad is not None and torch.isfinite(cur.grad).all() and cur.grad[0, 1].item() == 0.0 and cur.grad[1, 2].item() == 0.0

    # P1 #17: pack_teacher_logits(..., allow_neg_inf=True) roundtrips -inf in float16 & rejects overflow/+inf/nan.
    raw_logits = np.array([[1.25, -np.inf, -2.5, 0.0], [-np.inf, 0.75, -np.inf, 3.0]], dtype=np.float32)
    with pytest.raises(ValueError):
        L.pack_teacher_logits(raw_logits, dtype="float16")
    packed = L.pack_teacher_logits(raw_logits, dtype="float16", allow_neg_inf=True)
    with pytest.raises(ValueError):
        L.unpack_teacher_logits(*packed)
    restored = L.unpack_teacher_logits(*packed, allow_neg_inf=True)
    assert np.array_equal(np.isneginf(restored), np.isneginf(raw_logits))
    np.testing.assert_allclose(restored[~np.isneginf(raw_logits)], raw_logits[~np.isneginf(raw_logits)], atol=1e-2)
    for bad in (np.array([1.0, np.inf], np.float32), np.array([1.0, np.nan], np.float32), np.array([-1e5, -np.inf], np.float32)):
        with pytest.raises(ValueError):
            L.pack_teacher_logits(bad, dtype="float16", allow_neg_inf=True)

    # P1 #18, #19, #20 + P2: level guard, 3x boost preserved on bucket="new" corrected=True, two-phase, purge, EMA.
    with _open_store(tmp_path, "rp_p1") as store:
        mgr = L.PrioritizedReplayManager(store, _cfg("bin-nano", "M1"))
        rc = mgr.record_wake_item({"k": "c"}, bucket="new", level=1, raw_surprise=0.4, corrected=True, created_tick=1)
        assert rc.teacher_logits_dtype == "" and rc.payload.get("_corrected") is True
        assert math.isclose(mgr.update_priorities({rc.row_id: 0.9}, is_surprise=True, use_momentum=False)[rc.row_id], 3.0 * ((0.9 + 1e-6) ** 0.6), rel_tol=1e-6)
        meta = store.get_replay_item_meta(rc.row_id)
        assert meta is not None and "teacher_logits" not in meta
        mh = {"vocab": np.array([1.0, -np.inf, 2.0], np.float32), "ptr": np.array([[-np.inf, 0.5]], np.float32)}
        r_mh = mgr.record_wake_item({"k": "mh"}, bucket="new", level=1, raw_surprise=0.5, teacher_logits=mh, teacher_logits_dtype="float16", allow_neg_inf=True, created_tick=2)
        assert TEACHER_NEGINF_MASK_KEY in r_mh.payload
        mgr.record_wake_item({"k": "mw1"}, bucket="mini_world", level=1, raw_surprise=0.3, created_tick=3)
        for i, bkt in enumerate(("mini_world", "new", "review"), start=4):
            mgr.record_wake_item({"k": f"fut_{bkt}"}, bucket=bkt, level=3, raw_surprise=9.0, created_tick=i)
        ba = mgr.sample_mix(20, current_level=1, seed=9, unpack_teacher=True, as_torch=False)
        bb = mgr.sample_mix(20, current_level=1, seed=9, unpack_teacher=True, as_torch=False)
        balt = mgr.sample_mix(20, current_level=1, seed=9, mix_override=ReplayMixConfig(0.1, 0.8, 0.1))
        assert [r.row_id for r in ba] == [r.row_id for r in bb] and len(ba) == len(balt) == 3
        assert all(r.level <= 1 for r in (*ba, *balt))
        rec_mh = next(r for r in ba if r.row_id == r_mh.row_id)
        assert rec_mh.teacher_logits_heads is not None and isinstance(rec_mh.teacher_logits, np.ndarray)
        assert np.shares_memory(rec_mh.teacher_logits_heads["vocab"], rec_mh.teacher_logits)
        assert np.isneginf(rec_mh.teacher_logits_heads["vocab"][1]) and np.isneginf(rec_mh.teacher_logits_heads["ptr"][0, 0])
        assert mgr.archive_consolidated(replay_ids=[rc.row_id])["replay_archived"] == 1
        assert mgr.purge_archived() == 1 and store.get_replay_item_meta(rc.row_id) is None and store.get_replay_item_meta(r_mh.row_id) is not None
        store.upsert_session("sess_ema", metadata={"keep": "ok"})
        mgr.save_ema_surprise(session_id="sess_ema")
        mgr2 = L.PrioritizedReplayManager(store, initial_ema_surprise=0.0)
        assert math.isclose(mgr2.load_ema_surprise(session_id="sess_ema") or 0.0, mgr.ema_surprise, rel_tol=1e-12)
        assert store.get_session("sess_ema")["metadata"]["keep"] == "ok"  # type: ignore[index]


def test_p1_chunked_delta_scan_and_p2_validation_regressions() -> None:
    torch.manual_seed(123)
    # P1 #24: chunked_symmetric_delta_update matches sequential (atol=1e-5 fp32) across T=64, beta in (0, 2).
    dev = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    s0 = torch.randn((2, 4, 32, 32), device=dev, dtype=torch.float32) * 0.2
    k, v = torch.randn((2, 4, 64, 32), device=dev), torch.randn((2, 4, 64, 32), device=dev)
    alpha = torch.rand((2, 4, 64), device=dev) * 0.99 + 0.01
    alpha[0, 1, 13] = 0.0
    beta = torch.rand((2, 4, 64), device=dev) * 1.98 + 0.01
    s_seq, d_list = s0.clone(), []
    for t in range(64):
        s_seq, dt = symmetric_delta_update(s_seq, k[:, :, t], v[:, :, t], alpha[:, :, t], beta[:, :, t])
        d_list.append(dt)
    s_chk, d_chk = chunked_symmetric_delta_update(s0, k, v, alpha, beta, chunk_size=32)
    assert torch.allclose(s_chk, s_seq, atol=1e-5) and torch.allclose(d_chk, torch.stack(d_list, dim=2), atol=1e-5)

    # P1 #16 atomic push_turn + P2 step(update=False, update_mask=...) preserves readout.
    buf = WorkingMemoryBuffer(16, 2, local_window_turns=4)
    buf.push_turn(torch.ones((1, 16)), surprise=0.5, delta_state=torch.ones((1, 2, 8, 8)) * 0.25)
    with pytest.raises(ValueError):
        buf.push_turn(torch.ones((1, 16)) * 2.0, surprise=0.9, delta_state=torch.zeros((1, 2, 4, 4)))
    assert len(buf) == 1 and buf.turn_count == 1 and math.isclose(buf.surprise_ema, 0.25)
    dm, xq, stq, um = GatedDeltaMemory(16, 2), torch.randn((2, 16)), torch.randn((2, 2, 8, 8)), torch.tensor([True, False])
    ro_m = dm.step(xq, stq, update=False, update_mask=um)
    assert torch.allclose(ro_m.readout, dm.step(xq, stq, update=False).readout, atol=1e-6) and ro_m.surprise_delta[1].item() == 0.0

    # P2 losses.py (NaN hyperparams + binding clip_fraction), calibration.py (float targets + AURC), g3_eval.py.
    t2 = torch.zeros((2, 4))
    for fn, kw in ((lambda: L.simpo_loss(t2, t2, beta=float("nan")), "simpo"), (lambda: L.dpo_loss(t2, t2, t2, t2, beta=float("nan")), "dpo"), (lambda: L.dr_grpo_loss(t2, t2, torch.tensor([1.0, -1.0]), clip_eps=float("nan")), "dr"), (lambda: L.der_pp_loss(t2, t2, alpha_der=float("nan")), "der")):
        with pytest.raises(ValueError, match="."):
            _ = kw
            fn()
    assert math.isclose(L.dr_grpo_loss(torch.full((2, 2), -0.5), torch.full((2, 2), -1.0), torch.tensor([-1.0, 1.0]), clip_eps=0.2).clip_fraction, 0.5, rel_tol=1e-6)
    for fn, args in ((L.nonconformity_scores, (np.array([[0.7, 0.3], [0.2, 0.8]]), np.array([0.0, 1.0]))), (L.compute_ece, (np.array([[0.9, 0.1], [0.1, 0.9]]), np.array([0.9, 0.1]))), (L.compute_brier, (np.array([[0.8, 0.2], [0.2, 0.8]]), np.array([0.5, 1.0]))), (L.compute_conformal_coverage, (np.array([[0.8, 0.2], [0.2, 0.8]]), np.array([0.0, 1.0]), 0.5))):
        with pytest.raises(ValueError):
            fn(*args)
    conf, corr = np.array([0.9, 0.6, 0.6, 0.6, 0.3, 0.3, 0.1]), np.array([1.0, 1.0, 0.0, 1.0, 0.0, 1.0, 0.0])
    order = np.argsort(-conf, kind="mergesort")
    sc, sy, n, i_idx, cum_err, risks = conf[order], corr[order], len(conf), 0, 0.0, []
    while i_idx < n:
        j_idx = i_idx + 1
        while j_idx < n and sc[j_idx] == sc[i_idx]:
            j_idx += 1
        g_err = float(np.sum(1.0 - sy[i_idx:j_idx])) / float(j_idx - i_idx)
        for m_idx in range(i_idx, j_idx):
            cum_err += g_err
            risks.append(cum_err / float(m_idx + 1))
        i_idx = j_idx
    assert math.isclose(L.compute_aurc(conf, corr), float(np.mean(risks)), rel_tol=1e-6)
    assert math.isclose(L.compute_aurc(conf, corr), L.compute_aurc(conf[[0, 3, 1, 2, 5, 4, 6]], corr[[0, 3, 1, 2, 5, 4, 6]]), rel_tol=1e-12)
    assert L.calibrate_threshold(np.array([0.5, 2.0]), alpha=0.05) == float("inf")
    for bad_arg in (True, 60.5):
        with pytest.raises(ValueError):
            generate_associative_recall_episode(num_turns=bad_arg, include_world_snapshots=False)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        generate_associative_recall_episode(num_turns=MAX_RECALL_TURNS + 1, allow_short_debug=True, include_world_snapshots=False)


def test_wave2_cbp_ema_sync_use_ema_rollback_and_ln12() -> None:
    """Regressions for LN-09 (CBP->EMA sync), LN-10 (mid-swap rollback), and LN-12 (muon & shrink-perturb guards)."""
    from src.config import VALID_OPTIMIZERS
    from src.core.layers import mark_skip_init

    assert "muon" not in VALID_OPTIMIZERS

    # LN-09: ContinualBackprop.step_replace syncs replaced slices into EMAModel.shadow (incl. tied SwiGLU).
    torch.manual_seed(209)
    shared_ffn = SwiGLU(16, 8, bias=True)

    class _TiedWrap(nn.Module):
        def __init__(self, ffn: SwiGLU) -> None:
            super().__init__()
            self.a = ffn
            self.b = ffn

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            return self.a(x)

    wrap = _TiedWrap(shared_ffn).train()
    ema = L.EMAModel(wrap, decay=0.999, warmup=False)
    with torch.no_grad():
        ema.shadow["a.w_down.weight"].fill_(7.5)
        ema.shadow["a.w_gate.weight"].fill_(3.0)
        ema.shadow["a.w_up.weight"].fill_(-3.0)
    with L.ContinualBackprop(wrap, maturity_steps=1) as cbp:
        wrap(torch.randn(2, 16)).sum().backward()
        cbp.commit_step()
        rep = cbp.step_replace(ema=ema, maturity_override=1, force_count=2, generator=torch.Generator().manual_seed(9))
        assert sum(rep.values()) == 2
        sel = torch.nonzero(cbp.get_ages()["a"] == 0, as_tuple=False).squeeze(-1)
        assert int(sel.numel()) == 2
        assert torch.allclose(ema.shadow["a.w_gate.weight"][sel], shared_ffn.w_gate.weight.detach()[sel].float())
        assert torch.allclose(ema.shadow["a.w_up.weight"][sel], shared_ffn.w_up.weight.detach()[sel].float())
        assert (ema.shadow["a.w_down.weight"][:, sel] == 0.0).all()
        assert (ema.shadow["a.w_gate.bias"][sel] == 0.0).all()
        assert (ema.shadow["a.w_up.bias"][sel] == 0.0).all()
        keep = torch.nonzero(cbp.get_ages()["a"] > 0, as_tuple=False).squeeze(-1)
        assert (ema.shadow["a.w_down.weight"][:, keep] == 7.5).all()

    # LN-10: Mid-loop failure inside EMAModel.use_ema_weights restores already-swapped parameters.
    pair = nn.Sequential(nn.Linear(4, 4, bias=False), nn.Linear(4, 4, bias=False))
    ema_p = L.EMAModel(pair, decay=0.9, warmup=False)
    with torch.no_grad():
        pair[0].weight.fill_(1.0)
        pair[1].weight.fill_(2.0)
        ema_p.shadow["0.weight"].fill_(9.0)
        ema_p.shadow["1.weight"] = torch.zeros(3, 3)  # force shape mismatch on second param mid-swap
    with pytest.raises(ValueError, match="shape mismatch"), ema_p.use_ema_weights(pair):
        pass
    assert (pair[0].weight == 1.0).all() and (pair[1].weight == 2.0).all()

    # LN-12: apply_shrink_perturb skips frozen params, mark_skip_init modules (e.g. edge_bias), and skip-init params.
    cfg = _cfg("bin-nano", "M1")
    model = BinCoreModel(cfg)
    frozen_p = model.coda.intent_head.weight
    frozen_p.requires_grad_(False)
    frozen_before = frozen_p.detach().clone()
    skip_mod_p = model.reasoning_core.shared_block.sublayers[0].graph_attn.edge_bias.weight
    skip_mod_before = skip_mod_p.detach().clone()
    marked_p = mark_skip_init(model.coda.node_kind_head.weight)
    marked_before = marked_p.detach().clone()
    L.apply_shrink_perturb(model, shrink_lambda=0.5, perturb_noise=0.1, cfg=cfg, generator=torch.Generator().manual_seed(5))
    assert torch.equal(frozen_p, frozen_before)
    assert torch.equal(skip_mod_p, skip_mod_before)
    assert torch.equal(marked_p, marked_before)


_SLEEP_PICKLE_FIRED: list[str] = []


def _record_sleep_pickle(tag: str) -> dict[str, torch.Tensor]:
    _SLEEP_PICKLE_FIRED.append(tag)
    return {"weight": torch.zeros((2, 4))}


class _EvilSleepPicklePayload:
    def __reduce__(self):
        return (_record_sleep_pickle, ("sleep_pwned",))


def test_ts03_sleep_trainer_load_checkpoint_blocks_unsafe_pickle(tmp_path: pathlib.Path) -> None:
    """TS-03: SleepTrainer.load_checkpoint blocks pickle __reduce__ side effects & enforces strict bool flag."""
    cfg = _cfg("bin-nano", "M1")
    model = nn.Linear(4, 2)
    evil_pt = tmp_path / "evil_sleep.pt"
    torch.save({"model": model.state_dict(), "evil": _EvilSleepPicklePayload()}, evil_pt)
    _SLEEP_PICKLE_FIRED.clear()
    try:
        with L.SleepTrainer(model, cfg, device="cpu", enable_ema=False, enable_cbp=False, total_steps=4) as trainer:
            with pytest.raises(ValueError, match="weights_only=True"):
                trainer.load_checkpoint(evil_pt)
            with pytest.raises(ValueError, match="weights_only=True"):
                trainer.load_checkpoint(evil_pt, allow_unsafe_pickle=False)
            for bad_flag in (1, 0, "true", None, [True]):
                with pytest.raises(TypeError, match="allow_unsafe_pickle must be a bool"):
                    trainer.load_checkpoint(evil_pt, allow_unsafe_pickle=bad_flag)  # type: ignore[arg-type]
        assert _SLEEP_PICKLE_FIRED == []
    finally:
        _SLEEP_PICKLE_FIRED.clear()


def test_ts08_simpo_closed_form_asymmetric_mask_and_grad() -> None:
    """TS-08: closed-form SimPO value (margin outside beta), asymmetric masks & exact finite gradients."""
    beta, margin = 2.0, 0.5
    chosen_raw = torch.tensor(
        [
            [-0.4, -0.8, 99.0, float("nan"), -50.0, float("nan")],
            [-0.2, -0.6, -1.0, float("nan"), 42.0, -77.0],
        ],
        dtype=torch.float32,
    )
    rejected_raw = torch.tensor(
        [
            [-1.2, -1.6, -1.4, -1.8, -2.0, float("nan")],
            [-0.9, -1.1, -1.5, -1.7, float("nan"), 88.0],
        ],
        dtype=torch.float32,
    )
    c_mask = torch.tensor(
        [
            [True, True, False, False, False, False],
            [True, True, True, False, False, False],
        ],
        dtype=torch.bool,
    )
    r_mask = torch.tensor(
        [
            [True, True, True, True, True, False],
            [True, True, True, True, False, False],
        ],
        dtype=torch.bool,
    )
    chosen = chosen_raw.clone().requires_grad_(True)
    rejected = rejected_raw.clone().requires_grad_(True)
    out = L.simpo_loss(chosen, rejected, chosen_mask=c_mask, rejected_mask=r_mask, beta=beta, margin=margin)

    # Analytical row means: chosen = [-0.6, -0.6], rejected = [-1.6, -1.3].
    mean_w = torch.tensor([-0.6, -0.6], dtype=torch.float32)
    mean_l = torch.tensor([-1.6, -1.3], dtype=torch.float32)
    expected = -F.logsigmoid(beta * (mean_w - mean_l) - margin).mean()
    wrong_margin_inside = -F.logsigmoid(beta * (mean_w - mean_l - margin)).mean()
    assert torch.allclose(out.loss, expected, atol=1e-6, rtol=1e-6)
    assert not torch.allclose(out.loss, wrong_margin_inside, atol=1e-2)
    assert torch.allclose(out.chosen_rewards, beta * mean_w, atol=1e-6)
    assert torch.allclose(out.rejected_rewards, beta * mean_l, atol=1e-6)
    assert torch.allclose(out.margins, beta * (mean_w - mean_l), atol=1e-6)
    assert out.preference_acc == 1.0

    out.loss.backward()
    assert chosen.grad is not None and rejected.grad is not None
    assert torch.isfinite(chosen.grad).all() and torch.isfinite(rejected.grad).all()
    assert (chosen.grad[~c_mask] == 0.0).all() and (rejected.grad[~r_mask] == 0.0).all()
    assert (chosen.grad[c_mask] < 0.0).all() and (rejected.grad[r_mask] > 0.0).all()
    # Exact analytical derivative: dL/dx_{b,t} = -(1/B) * sigmoid(margin - beta * (mw_b - ml_b)) * (beta / len_b).
    d_diff = -torch.sigmoid(margin - beta * (mean_w - mean_l)) / 2.0
    for row_i, (cw_len, rl_len) in enumerate(((2.0, 5.0), (3.0, 4.0))):
        exp_cg = float((d_diff[row_i] * beta / cw_len).item())
        exp_rg = float((-d_diff[row_i] * beta / rl_len).item())
        assert torch.allclose(chosen.grad[row_i, c_mask[row_i]], torch.full((int(cw_len),), exp_cg), atol=1e-6)
        assert torch.allclose(rejected.grad[row_i, r_mask[row_i]], torch.full((int(rl_len),), exp_rg), atol=1e-6)

    # Verify closed-form DPO scalar formula with finite non-zero policy grads and detached refs.
    pw = torch.tensor([-0.3, -0.5], dtype=torch.float32, requires_grad=True)
    pl = torch.tensor([-1.4, -0.9], dtype=torch.float32, requires_grad=True)
    rw = torch.tensor([-0.6, -0.4], dtype=torch.float32, requires_grad=True)
    rl = torch.tensor([-1.2, -1.0], dtype=torch.float32, requires_grad=True)
    dpo = L.dpo_loss(pw, pl, rw, rl, beta=0.2)
    exp_dpo = -F.logsigmoid(0.2 * ((pw.detach() - rw.detach()) - (pl.detach() - rl.detach()))).mean()
    assert torch.allclose(dpo.loss, exp_dpo, atol=1e-6)
    dpo.loss.backward()
    assert rw.grad is None and rl.grad is None
    assert pw.grad is not None and pl.grad is not None
    assert torch.isfinite(pw.grad).all() and (pw.grad.abs() > 0.0).all()
    assert torch.isfinite(pl.grad).all() and (pl.grad.abs() > 0.0).all()


def test_ts09_sleep_trainer_checkpoint_resume_next_step_equivalence(tmp_path: pathlib.Path) -> None:
    """TS-09: save -> reload in a fresh SleepTrainer matches uninterrupted next-step params, moments, RNG & loss."""
    from tests.conftest import make_base_model_config

    py_state, np_state, th_state = random.getstate(), np.random.get_state(), torch.get_rng_state()
    try:
        raw_cfg = make_base_model_config()
        cfg = resolve_effective_config(
            raw_cfg, cuda_available=False, profile_override="cpu-debug", preset_override="bin-nano", variant_override="M1",
        )
        batch = _make_batch(cfg, bsz=2, seq_len=4, seed=309, device="cpu")
        random.seed(309)
        np.random.seed(309)
        torch.manual_seed(309)
        m_cont = BinCoreModel(cfg).train()

        def _make_loss_fn(log: list[tuple[float, float, float]]):
            def _loss_fn(m: BinCoreModel, b: dict[str, torch.Tensor]) -> torch.Tensor:
                r_py = random.random()
                r_np = float(np.random.rand())
                r_th = float(torch.rand(()).item())
                log.append((r_py, r_np, r_th))
                scale = 1.0 + 0.05 * (r_py + r_np + r_th)
                out = _fwd(m, b, fixed_steps=2, enable_halting=False)
                return scale * (out.intent_logits.pow(2).mean() + out.node_kind_logits.pow(2).mean())
            return _loss_fn

        draws_cont: list[tuple[float, float, float]] = []
        draws_res: list[tuple[float, float, float]] = []
        ckpt_path = tmp_path / "step3.pt"
        with L.SleepTrainer(m_cont, cfg, device="cpu", enable_ema=True, enable_cbp=True, total_steps=10) as tr_cont:
            for _ in range(3):
                tr_cont.train_step(batch, loss_fn=_make_loss_fn(draws_cont))
            tr_cont.save_checkpoint(ckpt_path)
            assert tr_cont.ema is not None and tr_cont.cbp is not None
            snap_model = {k: v.detach().cpu().clone() for k, v in m_cont.state_dict().items()}
            snap_ema = {k: v.detach().cpu().clone() for k, v in tr_cont.ema.shadow.items()}
            snap_opt = {
                k: {sk: (sv.detach().cpu().clone() if isinstance(sv, torch.Tensor) else sv) for sk, sv in sd.items()}
                for k, sd in tr_cont.optimizer.state_dict()["state"].items()
            }
            snap_lrs = [float(g["lr"]) for g in tr_cont.optimizer.param_groups]
            snap_sched = tr_cont.scheduler.state_dict()
            snap_cbp = {k: v.detach().cpu().clone() for k, v in tr_cont.cbp.get_ages().items()}

            draws_cont.clear()
            m4_cont = tr_cont.train_step(batch, loss_fn=_make_loss_fn(draws_cont))
            post_model_cont = {k: v.detach().cpu().clone() for k, v in m_cont.state_dict().items()}
            post_ema_cont = {k: v.detach().cpu().clone() for k, v in tr_cont.ema.shadow.items()}
            post_opt_cont = {
                k: {sk: (sv.detach().cpu().clone() if isinstance(sv, torch.Tensor) else sv) for sk, sv in sd.items()}
                for k, sd in tr_cont.optimizer.state_dict()["state"].items()
            }

        # Scrub RNG states and initialize a distinct model/trainer before restoring.
        random.seed(9991)
        np.random.seed(9991)
        torch.manual_seed(9992)
        m_res = BinCoreModel(cfg).train()
        with L.SleepTrainer(m_res, cfg, device="cpu", enable_ema=True, enable_cbp=True, total_steps=10) as tr_res:
            cs = tr_res.load_checkpoint(ckpt_path)
            assert cs.global_step == 3 and tr_res.global_step == 3
            assert tr_res.ema is not None and tr_res.cbp is not None
            assert all(torch.equal(v.cpu(), snap_model[k]) for k, v in m_res.state_dict().items())
            assert all(torch.equal(v.cpu(), snap_ema[k]) for k, v in tr_res.ema.shadow.items())
            assert [float(g["lr"]) for g in tr_res.optimizer.param_groups] == pytest.approx(snap_lrs)
            assert tr_res.scheduler.state_dict() == snap_sched
            assert all(torch.equal(v.cpu(), snap_cbp[k]) for k, v in tr_res.cbp.get_ages().items())
            res_opt = tr_res.optimizer.state_dict()["state"]
            assert set(res_opt) == set(snap_opt)
            for k, sd in snap_opt.items():
                for sk, sv in sd.items():
                    if isinstance(sv, torch.Tensor):
                        assert torch.equal(res_opt[k][sk].cpu(), sv), (k, sk)
                    else:
                        assert res_opt[k][sk] == sv, (k, sk)

            m4_res = tr_res.train_step(batch, loss_fn=_make_loss_fn(draws_res))
            assert draws_res == draws_cont
            assert math.isclose(m4_res.total_loss, m4_cont.total_loss, rel_tol=1e-6, abs_tol=1e-6)
            for k, ref_t in post_model_cont.items():
                assert torch.allclose(m_res.state_dict()[k].cpu(), ref_t, atol=1e-6, rtol=1e-5), k
            for k, ref_t in post_ema_cont.items():
                assert torch.allclose(tr_res.ema.shadow[k].cpu(), ref_t, atol=1e-6, rtol=1e-5), k
            post_opt_res = tr_res.optimizer.state_dict()["state"]
            for k, sd in post_opt_cont.items():
                for sk, sv in sd.items():
                    if isinstance(sv, torch.Tensor):
                        assert torch.allclose(post_opt_res[k][sk].cpu(), sv, atol=1e-6, rtol=1e-5), (k, sk)
                    else:
                        assert post_opt_res[k][sk] == sv, (k, sk)
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.set_rng_state(th_state)
