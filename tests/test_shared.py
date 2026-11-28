"""
Shared components used by the final method: the episode sampler (no label leakage,
balance, determinism, text-bank swap, hard classes), the class split, text degradation,
and the Tip-Adapter / LP++ baselines. (Moved here from the deleted prototype tests.)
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

from data.episodes import EpisodicFeatureSampler, degrade_text, get_class_splits
from eval.baselines import lp_plus_plus, tip_adapter, zeroshot

D = 64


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


def test_tip_adapter_without_shots_equals_zero_shot():
    g = torch.Generator().manual_seed(2)
    X = F.normalize(torch.randn(20, 16, generator=g), dim=-1)
    T = F.normalize(torch.randn(5, 16, generator=g), dim=-1)
    S, Ys = torch.zeros(0, 16), torch.zeros(0, 5)
    assert torch.allclose(tip_adapter(X, T, S, Ys, 10.0, alpha=1.0, beta=5.5), zeroshot(X, T, 10.0))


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
