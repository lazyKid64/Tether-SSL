"""
v4 Phase 3 tests: rotating held-out evidence, statistics, prior/shrinkage, controller
invariances, trust gate, fallback, realistic source episodes, and an end-to-end run of
build_bank_v4.py -> fit_v4.py -> eval/run_dev.py --ckpt_v4 on toy caches.
    python -m pytest tests -q
"""

import json
import os
import random
import subprocess
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import pytest

torch = pytest.importorskip("torch")
import torch.nn.functional as F  # noqa: E402

from models.tether_v3 import base_logits, run_experts  # noqa: E402
from models.tether_v4 import (EXPERTS, N_STATS, SI, PriorTable, V4Controller, correctness,  # noqa: E402
                              default_expert, episode_inputs, evidence, expert_logits, gate_and_fallback,
                              predict, rotating_cv, shrink, static_stats)

D = 32


def toy(C=6, k=2, U=40, text_noise=1.0, seed=0):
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


def test_expert_logits_match_v3_base_logits():
    X, T, S, Ys, _ = toy(k=2)
    a = expert_logits(X, T, S, Ys, 100.0)
    b = base_logits(run_experts(X, T, S, Ys, 100.0), 100.0)
    assert torch.allclose(a, b, atol=1e-4)


@pytest.mark.parametrize("k", [1, 2, 4, 8])
def test_rotating_cv_scores_every_shot_once(k):
    X, T, S, Ys, _ = toy(k=k)
    z_ho, y_ho = rotating_cv(X, T, S, Ys, 100.0)
    assert z_ho.shape == (S.shape[0], 6, len(EXPERTS)) and torch.isfinite(z_ho).all()
    assert torch.equal(y_ho, Ys.argmax(-1))
    # zero-shot ignores labels: its held-out logits are just s * S T^T
    assert torch.allclose(z_ho[..., 0], 100.0 * S @ T.T, atol=1e-4)
    if k == 1:   # one fold: every shot held out, so shot experts reduce to zero-shot
        assert torch.allclose(z_ho[..., EXPERTS.index("tip")], z_ho[..., 0], atol=1e-4)


def test_rotating_cv_no_shots():
    X, T, S, Ys, _ = toy(k=0)
    assert rotating_cv(X, T, S, Ys, 100.0) == (None, None)


@pytest.mark.parametrize("k", [0, 2])
def test_stats_weights_permutation_invariant(k):
    X, T, S, Ys, _ = toy(k=k, seed=3)
    perm = torch.randperm(6, generator=torch.Generator().manual_seed(1))
    i1 = episode_inputs(X, T, S, Ys, 100.0)
    i2 = episode_inputs(X, T[perm], S, Ys[:, perm], 100.0)
    assert i1["stats"].shape == (N_STATS,) and torch.isfinite(i1["stats"]).all()
    assert torch.allclose(i1["stats"], i2["stats"], atol=1e-4)
    ctrl = V4Controller()
    with torch.no_grad():
        for p in ctrl.parameters():
            p.add_(0.3 * torch.randn_like(p))
    prior = PriorTable().fit([{"k": kk, "zs_maxp": 0.5, "zs_shot": 0.6, "acc": [0.5, 0.6, 0.55, 0.7, 0.65]}
                              for kk in (0, 1, 2) for _ in range(6)])
    cfg = {"m": 5.0, "z_gate": 1.0, "w_cap": 0.2, "h_min": 0.0, "delta": 0.03, "use_g": True}
    l1, w1, _ = predict(i1, ctrl, prior, cfg)
    l2, w2, _ = predict(i2, ctrl, prior, cfg)
    assert torch.allclose(w1, w2, atol=1e-4)
    assert torch.allclose(l2, l1[:, perm], atol=1e-3)


def test_prior_table_and_shrinkage():
    recs = [{"k": 4, "zs_maxp": 0.4, "zs_shot": 0.9, "acc": [0.9, 0.8, 0.8, 0.85, 0.7]}] * 6 + \
           [{"k": 4, "zs_maxp": 0.4, "zs_shot": 0.2, "acc": [0.2, 0.5, 0.4, 0.6, 0.3]}] * 6
    pr = PriorTable().fit(recs)
    assert pr.mu(4, 0.4, 0.9).tolist() == pytest.approx([0.9, 0.8, 0.8, 0.85, 0.7])
    assert pr.mu(4, 0.4, 0.1).tolist() == pytest.approx([0.2, 0.5, 0.4, 0.6, 0.3])
    assert pr.mu(0, 0.4, 0.0).tolist() == pytest.approx([0.55, 0.65, 0.6, 0.725, 0.5])   # empty group -> global
    st = PriorTable.from_state(pr.state())
    assert st.mu(4, 0.4, 0.9).tolist() == pr.mu(4, 0.4, 0.9).tolist()
    corr = torch.zeros(10, 5, dtype=torch.bool)
    corr[:, 3] = True                                              # LP++ right on all 10 shots
    mu = torch.full((5,), 0.5)
    p, n = shrink(corr, mu, 10.0)
    assert n == 10 and p[3].item() == pytest.approx(0.75) and p[0].item() == pytest.approx(0.25)
    ev, scale, _ = evidence(corr, mu, 10.0, k=4)
    assert ev[EXPERTS.index("lpp")].item() == 0.0 and scale == pytest.approx(20 ** 0.5)


def _stats(marg=1.0):
    s = torch.zeros(N_STATS)
    s[SI["marg_lp"]] = marg
    s[SI["marg_tc"]] = marg
    return s


def test_gate_caps_transduction_that_loses_to_inductive():
    k = 4
    n = 40
    corr = torch.zeros(n, 5, dtype=torch.bool)
    corr[:, EXPERTS.index("lpp")] = True                            # LP++ right everywhere
    corr[:10, EXPERTS.index("tc")] = True                           # TransCLIP right on 10 / 40
    w = torch.tensor([0.0, 0.05, 0.05, 0.2, 0.7])
    p = corr.float().mean(0)
    cfg = {"z_gate": 1.0, "w_cap": 0.2, "h_min": 0.0, "delta": None}
    w2, info = gate_and_fallback(w, k, corr, p, _stats(), cfg)
    assert info["gated"] == ["tc"] and w2[EXPERTS.index("tc")].item() == pytest.approx(0.2)
    assert w2[EXPERTS.index(default_expert(k))].item() == pytest.approx(0.7) and w2.sum().item() == pytest.approx(1.0)
    corr[:, EXPERTS.index("tc")] = True                             # now TransCLIP ties LP++ -> z = 0 < 1 -> still gated
    w3, info3 = gate_and_fallback(w, k, corr, corr.float().mean(0), _stats(), {**cfg, "z_gate": 0.0})
    assert info3["gated"] == [] and torch.allclose(w3, w)            # z_gate 0 admits a tie
    w4, info4 = gate_and_fallback(w, k, corr, corr.float().mean(0), _stats(marg=0.1), {**cfg, "z_gate": 0.0, "h_min": 0.5})
    assert "tc" in info4["gated"]                                    # collapsed label marginal


def test_fallback_to_default():
    k, n, C = 4, 20, 3
    corr = torch.zeros(n, 5, dtype=torch.bool)
    corr[:, EXPERTS.index("lpp")] = True
    y_ho = torch.zeros(n, dtype=torch.long)
    z_ho = torch.zeros(n, C, 5)
    bad_mix = (lambda z, w: torch.log_softmax(torch.tensor([[0.0, 5.0, 0.0]]).repeat(n, 1), -1))
    w = torch.tensor([0.2, 0.2, 0.2, 0.2, 0.2])
    w2, info = gate_and_fallback(w, k, corr, corr.float().mean(0), _stats(), {"z_gate": None, "delta": 0.03},
                                 bad_mix, z_ho, y_ho)
    assert info["fallback"] and w2.tolist() == [0.0, 0.0, 0.0, 1.0, 0.0]


def test_controller_starts_from_evidence_only():
    ctrl = V4Controller()
    ev = torch.tensor([0.0, 0.1, -0.1, 0.0, 0.2])
    w = ctrl.weights(torch.zeros(N_STATS), ev, 4.0)
    assert torch.allclose(w, torch.softmax(2.0 * ev * 4.0, -1), atol=1e-5)   # g = 0 at init, beta = 2


# --------------------------------------------------------------------------- #
def _toy_cache(path, n_cls, per, dataset, seed, with_split=True):
    from tests.test_v3 import _toy_cache as mk
    mk(path, n_cls, per, max(1, n_cls // 5), dataset, seed, with_split=with_split)


def test_source_pool_modes(tmp_path):
    from data.source_episodes import SourcePool
    _toy_cache(tmp_path / "src_siglip.pt", 12, 30, "src", 0)
    cache = torch.load(tmp_path / "src_siglip.pt", weights_only=False)
    pool = SourcePool("src", cache, keep=list(range(10)))
    assert pool.classes == list(range(10))
    rng = random.Random(0)
    for qmode in ("natural", "dirichlet", "subset"):
        for text in ("multi", "single", "noise", "shuffle"):
            spec = {**pool.sample_spec(rng), "qmode": qmode, "text": text, "C": 8, "k": 16, "U": 64}
            ep = pool.sample(spec)
            assert ep["k"] == 15                                    # capped by the 15 train images per class
            assert set(ep["shot_index"]).isdisjoint(ep["query_index"])
            assert ep["S"].shape == (8 * 15, D) and ep["Ys"].shape == (8 * 15, 8)
            assert ep["X"].shape[0] == ep["y"].shape[0] <= 64
            if qmode == "subset":
                assert len(set(ep["y"].tolist())) <= 2
            assert torch.isfinite(ep["T"]).all()
    spec = {**pool.sample_spec(rng), "text": "shuffle", "C": 8, "lookalike": False}
    ep_s, ep_m = pool.sample(spec), pool.sample({**spec, "text": "multi"})
    assert not torch.allclose(ep_s["T"], ep_m["T"])                 # some prototypes moved


def test_end_to_end_bank_fit_dev(tmp_path):
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    keep = {"sources": {}}
    for i, name in enumerate(["sa", "sb", "sc"]):
        _toy_cache(cache_dir / f"{name}_siglip.pt", 12, 24, name, 10 + i)
        keep["sources"][name] = {"keep": list(range(12))}
    (tmp_path / "keep.json").write_text(json.dumps(keep))
    banks = []
    for name in ["sa", "sb", "sc"]:
        out = tmp_path / "banks" / f"{name}.pt"
        r = subprocess.run([sys.executable, os.path.join(_ROOT, "build_bank_v4.py"), "--source", name,
                            "--cache", str(cache_dir / f"{name}_siglip.pt"), "--keep", str(tmp_path / "keep.json"),
                            "--episodes", "6", "--out", str(out)], capture_output=True, text=True)
        assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
        banks.append(str(out))
    ck4 = tmp_path / "ck" / "tether_v4.pt"
    rep = tmp_path / "res" / "v4_loso.md"
    r = subprocess.run([sys.executable, os.path.join(_ROOT, "fit_v4.py"), "--banks", *banks, "--out", str(ck4),
                        "--report", str(rep), "--epochs", "1"], capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    md = rep.read_text()
    assert "cv_argmax" in md and "v4_no_gate" in md and "worst" in md
    ck = torch.load(ck4, weights_only=False)
    assert set(ck["cfg"]) >= {"m", "z_gate", "w_cap", "h_min", "delta"}

    # DEV evaluation with v3 + v4 on a toy DEV cache
    from models.tether_v3 import DEFAULT_HP, ExpertController
    _toy_cache(cache_dir / "eurosat_siglip.pt", 5, 40, "eurosat", 2, with_split=False)
    ck3 = tmp_path / "v3.pt"
    torch.save({"controller": ExpertController().state_dict(), "hp": DEFAULT_HP,
                "rule": {"k0_expert": "tc", "k1_threshold": 0.95, "k1_expert": "tc"},
                "val_mean": {"tc": 0.9}}, ck3)
    out = tmp_path / "dev"
    base = [sys.executable, os.path.join(_ROOT, "eval", "run_dev.py"), "--cache_dir", str(cache_dir),
            "--ckpt", str(ck3), "--out_dir", str(out), "--datasets", "eurosat", "--k", "0", "2",
            "--episodes", "3", "--U", "15", "--n_boot", "200"]
    r = subprocess.run(base, capture_output=True, text=True)                    # v3 only first
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    r = subprocess.run(base + ["--ckpt_v4", str(ck4)], capture_output=True, text=True)   # then add v4
    assert r.returncode == 0, r.stdout[-2000:] + r.stderr[-3000:]
    raw = json.loads((out / "raw" / "eurosat_k2.json").read_text())
    assert {"v3_learned", "v4", "v4_no_gate", "v4_soft_only"} <= set(raw["acc"])
    assert "Tether v4" in (out / "dev_report.md").read_text()
