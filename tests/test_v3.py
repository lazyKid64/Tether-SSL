"""
Tether v3 tests: experts/features on every k, controller, class-permutation
equivariance, rule logic, and a full END-TO-END run of train_v3.py + eval/run_v3.py
(including report and figures) on tiny synthetic caches.
    python -m pytest tests -q
"""

import os
import subprocess
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pytest
import torch
import torch.nn.functional as F

from models.tether_v3 import (EXPERTS, FI, N_FEATS, ExpertController, RuleSelector,
                              compute_episode)

D = 32


def toy_episode(C=6, k=2, U=40, text_noise=1.5, seed=0):
    g = torch.Generator().manual_seed(seed)
    cen = F.normalize(torch.randn(C, D, generator=g), dim=-1)
    T = F.normalize(cen + text_noise * F.normalize(torch.randn(C, D, generator=g), dim=-1), dim=-1)
    y = torch.arange(U) % C
    X = F.normalize(cen[y] + 0.6 * F.normalize(torch.randn(U, D, generator=g), dim=-1), dim=-1)
    ys = torch.arange(C).repeat_interleave(k)
    S = F.normalize(cen[ys] + 0.6 * F.normalize(torch.randn(len(ys), D, generator=g), dim=-1), dim=-1) \
        if k else torch.zeros(0, D)
    Ys = F.one_hot(ys, C).float() if k else torch.zeros(0, C)
    return X, T, S, Ys, y


@pytest.mark.parametrize("k", [0, 1, 2, 4])
def test_compute_episode_all_k(k):
    X, T, S, Ys, y = toy_episode(k=k)
    scores, feats, base = compute_episode(X, T, S, Ys, 100.0)
    assert set(scores) == set(EXPERTS)
    assert feats.shape == (N_FEATS,) and torch.isfinite(feats).all()
    assert base.shape == (40, 6, len(EXPERTS)) and torch.isfinite(base).all()
    assert feats[FI["is_k0"]].item() == float(k == 0)
    assert feats[FI["has_shots"]].item() == float(k > 0)
    assert feats[FI["cv_avail"]].item() == float(k >= 2)


def test_controller_uniform_at_init_and_normalised():
    X, T, S, Ys, y = toy_episode(k=2)
    _, feats, base = compute_episode(X, T, S, Ys, 100.0)
    ctrl = ExpertController()
    logp, w = ctrl(feats, base)
    assert torch.allclose(w, torch.full_like(w, 1 / len(EXPERTS)))
    assert torch.allclose(logp.exp().sum(-1), torch.ones(40), atol=1e-5)


@pytest.mark.parametrize("k", [0, 2])
def test_class_permutation_equivariance(k):
    X, T, S, Ys, y = toy_episode(k=k, seed=3)
    ctrl = ExpertController()
    with torch.no_grad():
        for p in ctrl.parameters():
            p.add_(0.5 * torch.randn_like(p))
    perm = torch.randperm(6, generator=torch.Generator().manual_seed(1))
    _, f1, b1 = compute_episode(X, T, S, Ys, 100.0)
    _, f2, b2 = compute_episode(X, T[perm], S, Ys[:, perm], 100.0)
    assert torch.allclose(f1, f2, atol=1e-4)
    l1, _ = ctrl(f1, b1)
    l2, _ = ctrl(f2, b2)
    assert torch.allclose(l2, l1[:, perm], atol=1e-3)


def test_features_detect_weak_text():
    """Shot-based statistics must reveal an unreliable text prior."""
    _, f_good, _ = compute_episode(*toy_episode(k=2, text_noise=0.2)[:4], 100.0)
    _, f_bad, _ = compute_episode(*toy_episode(k=2, text_noise=4.0)[:4], 100.0)
    assert f_good[FI["zs_shot"]] > f_bad[FI["zs_shot"]]


def test_rule_selector():
    f = torch.zeros(N_FEATS)
    rule = RuleSelector("lp", 0.8, "tip")
    f[FI["is_k0"]] = 1.0
    assert rule.choose(f) == "lp"
    f[FI["is_k0"]] = 0.0
    f[FI["zs_shot"]] = 0.95
    assert rule.choose(f) == "zs"
    f[FI["zs_shot"]] = 0.5
    assert rule.choose(f) == "tip"
    f[FI["cv_avail"]] = 1.0
    f[FI["cv_gap_lpp"]] = 0.1
    assert rule.choose(f) == "lpp"
    f[FI["cv_gap_lpp"]] = -0.1
    assert rule.choose(f) == "zs"


def _toy_cache(path, n_cls, per, n_test, dataset, seed, with_split=True):
    g = torch.Generator().manual_seed(seed)
    cen = F.normalize(torch.randn(n_cls, D, generator=g), dim=-1)
    labels = torch.arange(n_cls).repeat_interleave(per)
    feats = F.normalize(cen[labels] + 0.6 * F.normalize(torch.randn(len(labels), D, generator=g), dim=-1), dim=-1)
    text = F.normalize(cen + 1.0 * F.normalize(torch.randn(n_cls, D, generator=g), dim=-1), dim=-1)
    split = (torch.arange(len(labels)) % per >= per // 2).long() if with_split else torch.zeros_like(labels)
    torch.save({"image_features": feats, "image_labels": labels, "image_split": split,
                "text_prototypes": text, "single_text_prototypes": text,
                "class_names": [f"c{i}" for i in range(n_cls)],
                "train_classes": list(range(n_cls - n_test)), "test_classes": list(range(n_cls - n_test, n_cls)),
                "logit_scale": 100.0, "meta": {"dataset": dataset}}, path)


def test_end_to_end_train_and_eval(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    _toy_cache(cache_dir / "imagenet1k_train_siglip.pt", 14, 30, 5, "imagenet1k", 0, with_split=False)
    _toy_cache(cache_dir / "imagenet100_siglip.pt", 10, 30, 4, "imagenet100", 1)
    _toy_cache(cache_dir / "eurosat_siglip.pt", 5, 40, 2, "eurosat", 2, with_split=False)
    ck = tmp_path / "ckpt" / "tether_v3.pt"
    env = dict(os.environ, MPLBACKEND="Agg")
    r = subprocess.run([sys.executable, os.path.join(_ROOT, "train_v3.py"),
                        "--train_cache", str(cache_dir / "imagenet1k_train_siglip.pt"), "--out", str(ck),
                        "--train_episodes", "6", "--C_choices", "3", "4", "--k_choices", "0", "1", "2",
                        "--U_choices", "12", "--val_episodes", "1", "--val_C", "4", "--val_U", "12",
                        "--epochs", "2", "--batch", "4"], capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    assert ck.is_file()
    res, assets = tmp_path / "res", tmp_path / "assets"
    r = subprocess.run([sys.executable, os.path.join(_ROOT, "eval", "run_v3.py"),
                        "--cache_dir", str(cache_dir), "--ckpt", str(ck), "--results_dir", str(res),
                        "--assets_dir", str(assets), "--U", "20", "--episodes", "2"],
                       capture_output=True, text=True, env=env)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    md = (res / "final_results.md").read_text()
    assert "Tether v3 (learned)" in md and "Upper bound" in md
    for fig in ("average_accuracy_vs_shots.png", "gain_over_zero_shot.png", "controller_weights.png"):
        assert (assets / fig).is_file()
