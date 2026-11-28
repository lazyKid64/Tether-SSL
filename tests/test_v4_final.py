"""
Tests for the one-time FROZEN-TEST machinery: realistic episode banks, the tag guard on
eval/run_final.py, and the final report built from synthetic raw results (numpy only).
"""

import json
import os
import subprocess
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import numpy as np
import pytest

from eval import harness


def _labels(C=8, per=40):
    labels = np.repeat(np.arange(C), per)
    split = np.tile((np.arange(per) >= per // 2).astype(int), C)
    return labels, split


@pytest.mark.parametrize("mode,U", [("natural", 16), ("subset", 1000), ("dirichlet", 100)])
def test_realistic_bank(mode, U):
    labels, split = _labels()
    b = harness.make_realistic_bank(labels, split, range(8), 4, U, 5, seed=1, mode=mode)
    assert b["shots"].shape == (5, 32)
    for i in range(5):
        q = b["queries"][i][b["queries"][i] >= 0]
        assert set(q).isdisjoint(b["shots"][i]) and all(split[q] == 1)
        assert len(set(q)) == len(q)
        if mode == "subset":
            assert len(set(labels[q])) <= 2 and len(q) == 40            # 2 classes x 20 query images
        else:
            assert len(q) == min(U, 160)
    again = harness.make_realistic_bank(labels, split, range(8), 4, U, 5, seed=1, mode=mode)
    assert harness.bank_digest(again) == harness.bank_digest(b)


def test_dirichlet_is_imbalanced():
    labels, split = _labels(C=10, per=2000)
    b = harness.make_realistic_bank(labels, split, range(10), 1, 1000, 20, seed=0, mode="dirichlet")
    shares = [np.bincount(labels[b["queries"][i]], minlength=10).max() / 1000 for i in range(20)]
    assert np.mean(shares) > 0.15                                      # uniform: ~0.11


def test_run_final_refuses_without_tag(tmp_path):
    r = subprocess.run([sys.executable, os.path.join(_ROOT, "eval", "run_final.py"), "--cache_dir", str(tmp_path),
                        "--datasets", "sun397", "--out_dir", str(tmp_path / "o")], capture_output=True, text=True)
    from eval.guard import head_has_final_tag
    if head_has_final_tag()[0]:
        pytest.skip("HEAD is tagged v4-final (final run): the guard is open by design")
    assert r.returncode != 0 and "FrozenTestLocked" in r.stderr


def test_run_final_rejects_dev_datasets(tmp_path):
    r = subprocess.run([sys.executable, os.path.join(_ROOT, "eval", "run_final.py"), "--cache_dir", str(tmp_path),
                        "--datasets", "eurosat"], capture_output=True, text=True)
    assert r.returncode != 0 and "FROZEN-TEST datasets only" in r.stderr


def test_final_report_from_synthetic_raw(tmp_path):
    from eval.run_final import ALL_METHODS, BOUND, PRIMARY_K, REALISTIC, SECONDARY_K
    rng = np.random.default_rng(0)
    raw = tmp_path / "raw"
    raw.mkdir()
    for d in ["caltech101", "stanford_cars", "fgvc_aircraft", "sun397", "ucf101"]:
        for k in PRIMARY_K + SECONDARY_K:
            acc = {m: rng.normal(0.8, 0.02, 30).clip(0, 1).tolist() for m in ALL_METHODS + [BOUND]}
            acc["v4"] = (np.asarray(acc["lpp"]) + 0.01).tolist()
            (raw / f"{d}_k{k}.json").write_text(json.dumps(
                {"dataset": d, "k": k, "kind": "main", "setting": "natural", "digest": "ab" * 32, "C": 10,
                 "U": 1000, "n": 30, "seconds": 1.0, "weights_mean": [0.2] * 5, "acc": acc}))
        for name in REALISTIC:
            acc = {m: rng.normal(0.8, 0.02, 10).tolist() for m in ALL_METHODS + [BOUND]}
            (raw / f"{d}_k4_{name}.json").write_text(json.dumps(
                {"dataset": d, "k": 4, "kind": "real", "setting": name, "digest": "cd" * 32, "C": 10,
                 "U": 100, "n": 10, "seconds": 1.0, "weights_mean": [0.2] * 5, "acc": acc}))
    r = subprocess.run([sys.executable, os.path.join(_ROOT, "eval", "run_final.py"), "--out_dir", str(tmp_path),
                        "--report_only", "--n_boot", "300"], capture_output=True, text=True)
    assert r.returncode == 0, r.stderr[-3000:]
    md = (tmp_path / "final_report.md").read_text()
    assert "H1: v4 > LP++" in md and "H2" in md and "H3" in md and "H4" in md
    assert md.count("**supported**") >= 3                               # v4 = LP++ + 1 point -> H1 holds
    assert "INCOMPLETE" not in md and "Realistic transductive settings" in md
