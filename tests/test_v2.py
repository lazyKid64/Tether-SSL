"""
Tether v2 tests: untrained model == zero-shot SigLIP, equivariance for any weights,
gradient flow, ablation paths, text degradation, hard-class sampling, fixed LP++.
    python -m pytest tests -q
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pytest
import torch
import torch.nn.functional as F

from data.episodes import EpisodicFeatureSampler, degrade_text
from eval.baselines import lp_plus_plus, zeroshot
from models.tether_v2 import TetherV2

B, C, U, D = 3, 7, 40, 64
SMALL = dict(D=D, d_model=32, n_heads=2, n_layers_rep=2, phi_dim=16, n_layers_sup=2, dropout=0.0)


def episode(k=1, C=C, U=U, seed=0):
    g = torch.Generator().manual_seed(seed)
    text = F.normalize(torch.randn(B, C, D, generator=g), dim=-1)
    M = k * C
    shots = F.normalize(torch.randn(B, M, D, generator=g), dim=-1)
    ys = torch.zeros(B, M, C)
    if M:
        ys.scatter_(2, torch.arange(M).remainder(C).view(1, M, 1).expand(B, M, 1), 1.0)
    q = F.normalize(torch.randn(B, U, D, generator=g), dim=-1)
    return text, shots, ys, q


def model(**kw):
    torch.manual_seed(0)
    cfg = dict(SMALL)
    cfg.update(kw)
    return TetherV2(**cfg).eval()


def perturb(m, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in m.parameters():
            p.add_(0.3 * torch.randn(p.shape, generator=g) * (p.abs().mean() + 1e-2))


@pytest.mark.parametrize("k", [0, 2])
def test_zero_correction_scale_equals_zero_shot(k):
    """The prior path is exactly zero-shot SigLIP: with no correction, logits == z0."""
    m = model()
    t, s, y, q = episode(k)
    with torch.no_grad():
        m.log_corr_scale.fill_(-1e4)                      # exp -> 0, no correction
        out = m(t, s, y, q, scale=117.0)
    assert torch.equal(out, 117.0 * q @ t.transpose(1, 2))


def test_gate_is_bounded_and_starts_half_open():
    t, s, y, q = episode(1)
    _, aux = model()(t, s, y, q, scale=117.0, return_aux=True)
    assert torch.allclose(aux["gate"], torch.full_like(aux["gate"], 0.5))


@pytest.mark.parametrize("k", [0, 2])
def test_class_permutation_equivariance_any_weights(k):
    m = model()
    perturb(m)
    t, s, y, q = episode(k, seed=3)
    perm = torch.randperm(C, generator=torch.Generator().manual_seed(4))
    with torch.no_grad():
        a = m(t, s, y, q, scale=117.0)
        b = m(t[:, perm], s, y[:, :, perm], q, scale=117.0)
    assert torch.allclose(b, a[:, :, perm], atol=1e-3, rtol=1e-4), (b - a[:, :, perm]).abs().max()


def test_query_order_equivariance():
    m = model()
    perturb(m)
    t, s, y, q = episode(2, seed=5)
    pq = torch.randperm(U)
    with torch.no_grad():
        a = m(t, s, y, q, scale=117.0)
        b = m(t, s, y, q[:, pq], scale=117.0)
    assert torch.allclose(b, a[:, pq], atol=1e-3, rtol=1e-4)


def test_gradients_reach_every_component():
    m = model().train()
    t, s, y, q = episode(1)
    logits = m(t, s, y, q, scale=117.0)
    F.cross_entropy(logits.reshape(-1, C), torch.randint(0, C, (B * U,))).backward()
    for name, p in [("text_adapter", m.text_adapter[0].weight), ("input_proj", m.input_proj.weight),
                    ("raw kernel", m.tfrep.layers[0].log_gamma_raw), ("W_z", m.tfrep.layers[0].W_z.weight),
                    ("tfsup", m.tfsup.W_k[0].weight), ("alpha_txt", m.alpha_txt),
                    ("beta_q", m.beta_q), ("gate out", m.gate.mlp[-1].weight)]:
        assert p.grad is not None and p.grad.abs().sum() > 0, name


def test_gate_gets_gradient_at_init():
    m = model().train()
    t, s, y, q = episode(1)
    logits = m(t, s, y, q, scale=117.0)
    F.cross_entropy(logits.reshape(-1, C), torch.randint(0, C, (B * U,))).backward()
    assert m.gate.mlp[-1].bias.grad is not None and m.gate.mlp[-1].bias.grad.abs().sum() > 0


def test_ablation_paths():
    t, s, y, q = episode(1)
    assert model(use_prior=False)(t, s, y, q).shape == (B, U, C)
    uni = model(use_text=False, use_prior=False)
    assert uni(t, s, y, q).shape == (B, U, C)
    with pytest.raises(ValueError):
        t0, s0, y0, q0 = episode(0)
        uni(t0, s0, y0, q0)
    with pytest.raises(ValueError):
        TetherV2(**SMALL, use_text=False, use_prior=True)
    out = model()(t, s, y, q, scale=50.0, use_text_adapter=False, return_aux=True)
    assert out[1]["gate"].shape == (B, U)


def test_variable_C_and_large_episode():
    m = model()
    for c in (3, 30):
        t, s, y, q = episode(2, C=c, U=60)
        assert m(t, s, y, q).shape == (B, 60, c)


def test_degrade_text():
    t = F.normalize(torch.randn(4, 5, D), dim=-1)
    same = degrade_text(t, torch.zeros(4))
    assert torch.allclose(same, t, atol=1e-6)
    noisy = degrade_text(t, torch.full((4,), 1.0), torch.Generator().manual_seed(0))
    assert torch.allclose(noisy.norm(dim=-1), torch.ones(4, 5), atol=1e-5)
    cos = (noisy * t).sum(-1)
    assert bool((cos < 0.99).all()) and bool((cos > 0.2).all())


def test_hard_class_sampler():
    g = torch.Generator().manual_seed(0)
    n_cls, per = 40, 20
    labels = torch.arange(n_cls).repeat_interleave(per)
    feats = F.normalize(torch.randn(n_cls * per, D, generator=g), dim=-1)
    protos = F.normalize(torch.randn(n_cls, D, generator=g), dim=-1)
    smp = EpisodicFeatureSampler(feats, labels, protos, range(n_cls), U=30, seed=1, hard_prob=1.0)
    for C_ in (5, 20):
        ep = smp.sample_batch(4, C=C_, k=1)
        for b in range(4):
            ids = ep.class_ids[b].tolist()
            assert len(set(ids)) == C_
            assert torch.equal(labels[ep.query_index[b]], ep.class_ids[b][ep.query_labels[b]])


def test_lp_plus_plus_starts_at_zero_shot_and_improves():
    g = torch.Generator().manual_seed(0)
    Cc, Dd = 10, 64
    cen = F.normalize(torch.randn(Cc, Dd, generator=g), dim=-1)
    T = F.normalize(cen + 4.0 * F.normalize(torch.randn(Cc, Dd, generator=g), dim=-1), dim=-1)
    y = torch.randint(0, Cc, (300,), generator=g)
    X = F.normalize(cen[y] + 0.8 * F.normalize(torch.randn(300, Dd, generator=g), dim=-1), dim=-1)
    ys = torch.arange(Cc).repeat_interleave(4)
    S = F.normalize(cen[ys] + 0.8 * F.normalize(torch.randn(len(ys), Dd, generator=g), dim=-1), dim=-1)
    Ys = F.one_hot(ys, Cc).float()
    zs = zeroshot(X, T, 117.0)
    assert torch.allclose(lp_plus_plus(X, T, S, Ys, 117.0, steps=0), zs, atol=1e-3)
    acc_zs = (zs.argmax(-1) == y).float().mean()
    acc = (lp_plus_plus(X, T, S, Ys, 117.0, steps=300).argmax(-1) == y).float().mean()
    assert acc >= acc_zs
