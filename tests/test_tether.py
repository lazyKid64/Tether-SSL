"""
Verification tests for Tether-SSL.

    python -m pytest tests/ -q

Covers: shapes/backward for M=0 and M>0, gradient flow into every component,
class-permutation equivariance for ARBITRARY (perturbed) weights, token-order
equivariance/invariance, non-vanishing cross-modal attention, variable C,
the unimodal ablation, the spectral loss, the episode sampler (no label
leakage, balance, determinism), the class split, and Tip-Adapter at k=0.
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pytest
import torch
import torch.nn.functional as F

from data.episodes import EpisodicFeatureSampler, get_class_splits
from models.tether_ssl import TetherSSL, spectral_subspace_loss

B, C, U, D = 4, 10, 80, 768
SMALL = dict(D=D, d_model=64, n_heads=4, n_layers_rep=2, phi_dim=16, n_layers_sup=2)


def make_model(**kw):
    torch.manual_seed(0)
    cfg = dict(SMALL)
    cfg.update(kw)
    return TetherSSL(**cfg)


def random_episode(M_per_class=1, C=C, U=U, seed=0):
    g = torch.Generator().manual_seed(seed)
    text = F.normalize(torch.randn(B, C, D, generator=g), dim=-1)
    M = M_per_class * C
    img_l = F.normalize(torch.randn(B, M, D, generator=g), dim=-1)
    y = torch.zeros(B, M, C)
    if M:
        y.scatter_(2, torch.arange(M).remainder(C).view(1, M, 1).expand(B, M, 1), 1.0)
    img_u = F.normalize(torch.randn(B, U, D, generator=g), dim=-1)
    return text, img_l, y, img_u


def clustered_episode(C=5, k=1, U=25, noise=0.5, seed=0):
    """Images = own class text prototype + noise of norm `noise` (cos ~0.9)."""
    g = torch.Generator().manual_seed(seed)
    text = F.normalize(torch.randn(B, C, D, generator=g), dim=-1)

    def around(lbl):
        n = F.normalize(torch.randn(B, lbl.shape[1], D, generator=g), dim=-1)
        return F.normalize(text.gather(1, lbl.unsqueeze(-1).expand(-1, -1, D)) + noise * n, dim=-1)

    ql = torch.arange(U).remainder(C).view(1, U).expand(B, U)
    img_u = around(ql)
    M = C * k
    sl = torch.arange(M).remainder(C).view(1, M).expand(B, M)
    img_l = around(sl)
    y = F.one_hot(sl, C).float() if M else torch.zeros(B, 0, C)
    return text, img_l, y, img_u, ql


def perturb_(model, scale=0.3, seed=1):
    g = torch.Generator().manual_seed(seed)
    with torch.no_grad():
        for p in model.parameters():
            p.add_(scale * torch.randn(p.shape, generator=g) * (p.abs().mean() + 1e-2))


# ---------------------------------------------------------------- model --
@pytest.mark.parametrize("k", [0, 1])
def test_forward_backward_shapes(k):
    model = make_model()
    text, img_l, y, img_u = random_episode(k)
    logits = model(text, img_l, y, img_u)
    assert logits.shape == (B, U, C)
    assert torch.isfinite(logits).all()
    F.cross_entropy(logits.reshape(-1, C), torch.randint(0, C, (B * U,))).backward()


def test_gradient_flow_all_components():
    model = make_model()
    text, img_l, y, img_u = random_episode(1)
    logits = model(text, img_l, y, img_u)
    F.cross_entropy(logits.reshape(-1, C), torch.randint(0, C, (B * U,))).backward()
    checks = {
        "text_adapter.0": model.text_adapter[0].weight,
        "text_adapter.2": model.text_adapter[2].weight,
        "input_proj": model.input_proj.weight,
        "role_emb": model.role_emb.weight,
        "alpha_txt": model.alpha_txt,
        "tfrep.W_z": model.tfrep.layers[0].W_z.weight,
        "tfrep.log_gamma": model.tfrep.layers[0].log_gamma,
        "tfrep.W_v": model.tfrep.layers[-1].W_v.weight,
        "phi_head": model.phi_head.weight,
        "tfsup.W_k": model.tfsup.W_k[0].weight,
        "tfsup.eta": model.tfsup.eta,
        "tfsup.log_tau": model.tfsup.log_tau,
        "log_logit_scale": model.log_logit_scale,
    }
    for name, p in checks.items():
        assert p.grad is not None, f"{name}: no grad"
        assert p.grad.abs().sum() > 0, f"{name}: zero grad"
    # every role row (text / labelled / unlabelled) must receive gradient
    assert (model.role_emb.weight.grad.abs().sum(1) > 0).all()


@pytest.mark.parametrize("k", [0, 2])
def test_class_permutation_equivariance_any_weights(k):
    model = make_model()
    perturb_(model)                       # equivariance must not depend on init
    model.eval()
    text, img_l, y, img_u = random_episode(k, seed=3)
    perm = torch.randperm(C, generator=torch.Generator().manual_seed(5))
    with torch.no_grad():
        a = model(text, img_l, y, img_u)
        b = model(text[:, perm], img_l, y[:, :, perm], img_u)
    assert torch.allclose(b, a[:, :, perm], atol=1e-4, rtol=1e-4), (b - a[:, :, perm]).abs().max()


def test_query_order_equivariance_and_support_order_invariance():
    model = make_model()
    perturb_(model)
    model.eval()
    text, img_l, y, img_u = random_episode(2, seed=4)
    pq = torch.randperm(U)
    ps = torch.randperm(img_l.shape[1])
    with torch.no_grad():
        a = model(text, img_l, y, img_u)
        b = model(text, img_l[:, ps], y[:, ps], img_u[:, pq])
    assert torch.allclose(b, a[:, pq], atol=1e-4, rtol=1e-4)


def test_variable_num_classes_same_model():
    model = make_model()
    for c in (5, 15):
        text, img_l, y, img_u = random_episode(1, C=c)
        assert model(text, img_l, y, img_u).shape == (B, U, c)


def test_return_attn_is_row_stochastic():
    model = make_model()
    text, img_l, y, img_u = random_episode(1)
    logits, attn = model(text, img_l, y, img_u, return_attn=True)
    N = C + C + U
    assert attn.shape == (B, N, N)
    assert torch.allclose(attn.sum(-1), torch.ones(B, N), atol=1e-4)


def test_cross_modal_attention_not_vanishing_at_init():
    """Regression test for the old bug (text<->image attention ~1e-115)."""
    model = make_model()
    Cc, k, Uu = 5, 1, 25
    text, img_l, y, img_u, ql = clustered_episode(Cc, k, Uu)
    with torch.no_grad():
        _, attn = model(text, img_l, y, img_u, return_attn=True)
    N = Cc + Cc * k + Uu
    q2t = attn[:, Cc + Cc * k:, :Cc]                       # queries -> text anchors
    uniform_share = Cc / N
    # old implementation: ~1e-115. Require a non-trivial share of attention mass.
    assert q2t.sum(-1).mean() > 0.1 * uniform_share, q2t.sum(-1).mean()
    hit = (q2t.argmax(-1) == ql).float().mean()
    assert hit > 0.6, f"anchor hit-rate {hit:.2f} (chance {1/Cc:.2f})"


def test_no_text_adapter_path_ignores_adapter():
    model = make_model()
    text, img_l, y, img_u = random_episode(1)
    logits = model(text, img_l, y, img_u, use_text_adapter=False)
    logits.sum().backward()
    assert model.text_adapter[0].weight.grad is None


def test_unimodal_model():
    model = make_model(use_text=True)
    uni = make_model(use_text=False)
    text, img_l, y, img_u = random_episode(1)
    out = uni(text, img_l, y, img_u)
    assert out.shape == (B, U, C)
    out.sum().backward()
    assert uni.alpha_txt.grad is None and uni.text_adapter[0].weight.grad is None
    with pytest.raises(ValueError):
        t0, l0, y0, u0 = random_episode(0)
        uni(t0, l0, y0, u0)
    # changing text must not change the unimodal output
    with torch.no_grad():
        a = uni(text, img_l, y, img_u)
        b = uni(torch.roll(text, 1, dims=1), img_l, y, img_u)
    assert torch.equal(a, b)
    assert model(text, img_l, y, img_u).shape == (B, U, C)


def test_spectral_loss_range_and_grad():
    feats = F.normalize(torch.randn(2, 40, 32), dim=-1)
    phi = torch.randn(2, 40, 6, requires_grad=True)
    loss = spectral_subspace_loss(phi, feats, 6)
    assert 0.0 <= loss.item() <= 1.0
    loss.backward()
    assert phi.grad.abs().sum() > 0
    # feeding the target eigenvectors themselves gives ~0 loss
    d2 = (2 - 2 * feats @ feats.transpose(-1, -2)).clamp_min(0)
    s2 = d2.flatten(1).median(1).values.view(-1, 1, 1)
    W = torch.exp(-d2 / s2)
    W = W - torch.diag_embed(torch.diagonal(W, dim1=-2, dim2=-1))
    dinv = W.sum(-1).rsqrt()
    L = torch.eye(40) - dinv.unsqueeze(-1) * W * dinv.unsqueeze(-2)
    V = torch.linalg.eigh(L)[1][..., :6]
    assert spectral_subspace_loss(V @ torch.linalg.qr(torch.randn(6, 6))[0], feats, 6) < 1e-4


# -------------------------------------------------------------- sampler --
def _toy_cache(n_cls=12, per=30, d=16):
    g = torch.Generator().manual_seed(0)
    labels = torch.arange(n_cls).repeat_interleave(per)
    feats = F.normalize(torch.randn(n_cls * per, d, generator=g), dim=-1)
    protos = F.normalize(torch.randn(n_cls, d, generator=g), dim=-1)
    return feats, labels, protos


@pytest.mark.parametrize("k", [0, 1, 4])
def test_sampler_no_leakage_balance_and_labels(k):
    feats, labels, protos = _toy_cache()
    s = EpisodicFeatureSampler(feats, labels, protos, range(12), U=23, seed=0)
    ep = s.sample_batch(8, C=5, k=k)
    assert ep.img_labeled.shape == (8, 5 * k, 16) and ep.img_unlabeled.shape == (8, 23, 16)
    for b in range(8):
        sup, qry = set(ep.support_index[b].tolist()), ep.query_index[b].tolist()
        assert not (sup & set(qry)), "support image re-used as query (label leakage)"
        assert len(set(qry)) == len(qry), "duplicate query image"
        assert len(set(ep.class_ids[b].tolist())) == 5
        # labels are consistent with the true image labels
        true = labels[ep.query_index[b]]
        assert torch.equal(true, ep.class_ids[b][ep.query_labels[b]])
        if k:
            sl = ep.y_labeled[b].argmax(-1)
            assert torch.equal(labels[ep.support_index[b]], ep.class_ids[b][sl])
        counts = torch.bincount(ep.query_labels[b], minlength=5)
        assert counts.max() - counts.min() <= 1
        assert torch.equal(ep.text_proto[b], protos[ep.class_ids[b]])


def test_sampler_reseed_is_deterministic():
    feats, labels, protos = _toy_cache()
    s = EpisodicFeatureSampler(feats, labels, protos, range(12), U=20)
    s.reseed(7); a = s.sample_batch(4, C=5, k=1)
    s.reseed(7); b = s.sample_batch(4, C=5, k=1)
    assert torch.equal(a.query_index, b.query_index) and torch.equal(a.class_ids, b.class_ids)


def test_with_text_bank_swaps_only_text():
    feats, labels, protos = _toy_cache()
    s = EpisodicFeatureSampler(feats, labels, protos, range(12), U=20, seed=1)
    ep = s.sample_batch(2, C=4, k=1)
    other = torch.randn_like(protos)
    e2 = ep.with_text_bank(other)
    assert torch.equal(e2.text_proto, other[ep.class_ids])
    assert torch.equal(e2.img_unlabeled, ep.img_unlabeled)


def test_class_split_disjoint_and_deterministic():
    cache = {"train_classes": torch.arange(80), "test_classes": torch.arange(80, 100)}
    tr, va, te = get_class_splits(cache, 10, 42)
    assert (len(tr), len(va), len(te)) == (70, 10, 20)
    assert not (set(tr) & set(va)) and not (set(va) & set(te)) and not (set(tr) & set(te))
    assert get_class_splits(cache, 10, 42) == (tr, va, te)


def test_tip_adapter_k0_equals_zero_shot():
    from eval.benchmark_and_plot import tip_adapter_logits, zeroshot_logits
    feats, labels, protos = _toy_cache()
    s = EpisodicFeatureSampler(feats, labels, protos, range(12), U=20, seed=2)
    ep = s.sample_batch(3, C=5, k=0)
    assert torch.equal(tip_adapter_logits(ep, 10.0, 1.0, 5.5), zeroshot_logits(ep, 10.0))
