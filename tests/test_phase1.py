"""
Phase 1 tests: full-class sampler, split derivation, training-free baselines,
cache-script helpers. Run:  python -m pytest tests -q
"""

import os
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pytest
import torch
import torch.nn.functional as F

from data.episodes import FullClassSampler, ensure_split
from eval.baselines import (GRIDS, METHODS, label_prop, lp_plus_plus, tip_adapter,
                            transclip, zeroshot)


def toy_cache(C=6, per=40, D=32, with_split=True, seed=0):
    g = torch.Generator().manual_seed(seed)
    centres = F.normalize(torch.randn(C, D, generator=g), dim=-1)
    labels = torch.arange(C).repeat_interleave(per)
    feats = F.normalize(centres[labels] + 0.6 * F.normalize(torch.randn(C * per, D, generator=g), dim=-1), dim=-1)
    text = F.normalize(centres + 1.2 * F.normalize(torch.randn(C, D, generator=g), dim=-1), dim=-1)
    split = (torch.arange(C * per) % per >= per // 2).long() if with_split else torch.zeros(C * per, dtype=torch.long)
    return {"image_features": feats, "image_labels": labels, "image_split": split,
            "text_prototypes": text, "class_names": [f"c{i}" for i in range(C)]}


# ------------------------------------------------------------- splits --
def test_ensure_split_keeps_valid_split():
    c = toy_cache()
    assert torch.equal(ensure_split(c), c["image_split"])


def test_ensure_split_derives_when_single_split():
    c = toy_cache(with_split=False)
    s = ensure_split(c)
    for k in range(6):
        m = c["image_labels"] == k
        assert (s[m] == 0).sum() > 0 and (s[m] == 1).sum() > 0
    assert torch.equal(s, ensure_split(c))                     # deterministic


# ------------------------------------------------------------ sampler --
@pytest.mark.parametrize("k", [0, 1, 4])
def test_fullclass_sampler(k):
    c = toy_cache()
    split = ensure_split(c)
    smp = FullClassSampler(c["image_features"], c["image_labels"], split,
                           c["text_prototypes"], range(6), seed=3)
    ep = smp.sample(k, U=50)
    assert ep.text.shape == (6, 32) and ep.queries.shape == (50, 32)
    assert ep.shots.shape == (6 * k, 32) and ep.y_shots.shape == (6 * k, 6)
    # queries come from the test split, with correct labels
    assert bool((split[ep.query_index] == 1).all())
    assert torch.equal(c["image_labels"][ep.query_index], ep.class_ids[ep.y_queries])
    assert len(set(ep.query_index.tolist())) == 50
    if k:
        assert torch.equal(ep.y_shots.sum(0), torch.full((6,), float(k)))
    smp.reseed(3)
    assert torch.equal(smp.sample(k, 50).query_index, ep.query_index)


def test_fullclass_sampler_subset_pool_relabels():
    c = toy_cache()
    smp = FullClassSampler(c["image_features"], c["image_labels"], ensure_split(c),
                           c["text_prototypes"], [1, 4, 5], seed=0)
    ep = smp.sample(1, 30)
    assert ep.text.shape[0] == 3 and int(ep.y_queries.max()) <= 2
    assert torch.equal(ep.text, c["text_prototypes"][[1, 4, 5]])


# ---------------------------------------------------------- baselines --
def _episode(k, seed=0):
    c = toy_cache(seed=seed)
    smp = FullClassSampler(c["image_features"], c["image_labels"], ensure_split(c),
                           c["text_prototypes"], range(6), seed=seed)
    return smp.sample(k, 100)


@pytest.mark.parametrize("k", [0, 2])
def test_all_methods_shapes_and_finite(k):
    ep = _episode(k)
    for name, fn in METHODS.items():
        out = fn(ep, 100.0, {})
        assert out.shape == (100, 6), name
        assert torch.isfinite(out).all(), name


def test_inductive_methods_equal_zeroshot_at_k0():
    ep = _episode(0)
    zs = zeroshot(ep.queries, ep.text, 100.0)
    assert torch.equal(tip_adapter(ep.queries, ep.text, ep.shots, ep.y_shots, 100.0), zs)
    assert torch.equal(lp_plus_plus(ep.queries, ep.text, ep.shots, ep.y_shots, 100.0), zs)


def test_transductive_beats_noisy_zeroshot():
    """Tight image clusters + noisy text prototypes: propagation must help."""
    accs = {"zs": [], "lp": [], "tc": []}
    for seed in range(3):
        ep = _episode(0, seed)
        y = ep.y_queries
        accs["zs"].append((zeroshot(ep.queries, ep.text, 100.0).argmax(-1) == y).float().mean())
        accs["lp"].append((label_prop(ep.queries, ep.text, ep.shots, ep.y_shots, 100.0,
                                      lam=0.5, alpha=0.95).argmax(-1) == y).float().mean())
        accs["tc"].append((transclip(ep.queries, ep.text, ep.shots, ep.y_shots, 100.0,
                                     tau=1.0).argmax(-1) == y).float().mean())
    m = {k: sum(v).item() / len(v) for k, v in accs.items()}
    assert m["lp"] >= m["zs"] - 0.02, m
    assert m["tc"] >= m["zs"] - 0.02, m


def test_shots_help_tip_adapter_and_lpp():
    ep0, ep4 = _episode(0, 5), _episode(4, 5)
    zs = (zeroshot(ep4.queries, ep4.text, 100.0).argmax(-1) == ep4.y_queries).float().mean()
    tip = (tip_adapter(ep4.queries, ep4.text, ep4.shots, ep4.y_shots, 100.0, alpha=5.0, beta=3.0)
           .argmax(-1) == ep4.y_queries).float().mean()
    lpp = (lp_plus_plus(ep4.queries, ep4.text, ep4.shots, ep4.y_shots, 100.0)
           .argmax(-1) == ep4.y_queries).float().mean()
    assert tip >= zs - 0.02 and lpp >= zs - 0.05
    assert ep0.shots.shape[0] == 0


def test_grids_are_valid_kwargs():
    ep = _episode(1)
    for name, grid in GRIDS.items():
        out = METHODS[name](ep, 100.0, {name: grid[0]})
        assert out.shape == (100, 6)


# --------------------------------------------------------- cache helpers --
def test_cache_helpers():
    from data import cache_siglip as cs
    assert len(cs.FLOWERS102_NAMES) == 102
    for ds in ("eurosat", "pets", "dtd", "flowers", "food101", "imagenet100", "imagenet1k"):
        t = cs.templates_for(ds)
        assert len(t) >= 1 and all("{}" in x for x in t)
    wnids = [f"n{i:08d}" for i in range(1000)]
    names = [f"class {i}" for i in range(1000)]
    ex = cs.imagenet1k_exclusions(wnids, names, exclude_wnids=[wnids[0]], similar=[(5, "sim")])
    assert 0 in ex and 5 in ex and 151 in ex and 268 in ex and 963 in ex and 985 in ex
    assert 150 not in ex and 269 not in ex
    samples = [(i, i % 3, i % 2) for i in range(60)]
    capped = cs._cap_per_class(samples, 2, split_only=0)
    for c in range(3):
        assert sum(1 for s in capped if s[1] == c and s[2] == 0) == 2
    assert sum(1 for s in capped if s[2] == 1) == 30          # test split untouched


def test_imagenet1k_names_are_unique():
    from data import cache_siglip as cs
    out = cs.disambiguate(["n02012849", "n03126707", "n03710637", "n03710721", "a", "b"],
                          ["crane", "crane", "maillot", "maillot", "x", "x"])
    assert len(set(out)) == len(out)
    assert out[:4] == ["crane bird", "construction crane", "maillot swimsuit", "tank suit"]
