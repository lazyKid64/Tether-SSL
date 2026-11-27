"""
v4 Phase 2 tests: FROZEN-TEST guard, dataset builders (on tiny synthetic copies of the
Kaggle layouts), episode banks, paired statistics, and an end-to-end run of
eval/run_dev.py (evaluation + report) on toy caches.
    python -m pytest tests -q
Tests that need torch are skipped where torch is not installed.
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
from PIL import Image

from data import builders_v4 as B
from eval import guard, harness


# --------------------------------------------------------------------------- #
# guard
# --------------------------------------------------------------------------- #
def test_guard_blocks_frozen_without_tag(monkeypatch):
    monkeypatch.setattr(guard, "head_has_final_tag", lambda: (False, "HEAD is not tagged 'v4-final'"))
    for ds in guard.FROZEN_TEST:
        with pytest.raises(guard.FrozenTestLocked):
            guard.check_evaluation_allowed(ds)
    for ds in guard.DEV + guard.SOURCE:
        guard.check_evaluation_allowed(ds)                         # never blocked


def test_guard_allows_frozen_with_tag(monkeypatch):
    monkeypatch.setattr(guard, "head_has_final_tag", lambda: (True, "ok"))
    guard.check_evaluation_allowed("sun397")


def test_guard_reads_git_tags(tmp_path, monkeypatch):
    """A real throw-away repo: locked without the tag, unlocked with it, locked again when dirty."""
    def git(*a):
        subprocess.run(["git", *a], cwd=tmp_path, check=True, capture_output=True)
    git("init", "-q")
    (tmp_path / "f.txt").write_text("x")
    git("add", "f.txt")
    git("-c", "user.name=t", "-c", "user.email=t@t", "commit", "-q", "-m", "init")
    monkeypatch.setattr(guard, "_ROOT", str(tmp_path))
    assert guard.head_has_final_tag()[0] is False
    git("tag", guard.FINAL_TAG)
    assert guard.head_has_final_tag() == (True, "ok")
    (tmp_path / "f.txt").write_text("changed")
    assert guard.head_has_final_tag()[0] is False


def test_guard_dataset_of_cache():
    assert guard.dataset_of_cache("/x/y/sun397_siglip.pt") == "sun397"
    assert guard.dataset_of_cache("imagenet1k_train_siglip.pt") == "imagenet1k_train"
    assert set(guard.FROZEN_TEST).isdisjoint(guard.DEV)
    assert set(guard.FROZEN_TEST) == set(B.V4_BUILDERS) - {"cifar100", "gtsrb", "omniglot"}


# --------------------------------------------------------------------------- #
# builders on synthetic layouts
# --------------------------------------------------------------------------- #
def _img(path, size=(8, 8)):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    Image.new("RGB", size, (120, 30, 200)).save(path)


def test_caltech101(tmp_path):
    root = tmp_path / "caltech101" / "101_ObjectCategories"
    folders = ["BACKGROUND_Google", "Faces_easy", "Faces", "Leopards", "airplanes", "Motorbikes", "accordion",
               "yin_yang"] + [f"cls{i:03d}" for i in range(94)]
    for f in folders:
        for j in range(10):
            _img(str(root / f / f"image_{j:04d}.jpg"))
    samples, ids, names, _ = B.build_caltech101(str(tmp_path))
    assert len(ids) == 100 and "BACKGROUND_Google" not in ids and "Faces_easy" not in ids
    assert {"face", "leopard", "airplane", "motorbike", "yin yang"} <= set(names)
    flags = [s[2] for s in samples if s[1] == 0]
    assert sorted(flags).count(0) == 5 and flags.count(2) == 2 and flags.count(1) == 3
    again = B.build_caltech101(str(tmp_path))[0]
    assert again == samples                                         # deterministic split


def test_sun397(tmp_path):
    img_root = tmp_path / "sun397" / "SUN397" / "SUN397"
    other = tmp_path / "sun397" / "sun397_other"
    classes = [f"/a/c{i}" for i in range(396)] + ["/b/bakery/shop"]
    os.makedirs(other)
    img_root.mkdir(parents=True)
    (img_root / "a").mkdir()
    (img_root / "ClassName.txt").write_text("\n".join(classes) + "\n")
    tr, te = [], []
    for c in classes[:2] + classes[-1:]:
        for j in range(3):
            tr.append(f"{c}/tr{j}.jpg")
            te.append(f"{c}/te{j}.jpg")
    (other / "Training_01.txt").write_text("\n".join(tr))
    (other / "Testing_01.txt").write_text("\n".join(te))
    samples, ids, names, _ = B.build_sun397(str(tmp_path))
    assert len(names) == 397 and names[-1] == "shop bakery"
    assert sum(1 for s in samples if s[2] == 0) == 9 and sum(1 for s in samples if s[2] == 1) == 9
    assert samples[0][0].endswith(os.path.join("SUN397", "a", "c0", "tr0.jpg"))


def test_fgvc_aircraft(tmp_path):
    d = tmp_path / "fgvc-aircraft-2013b" / "data"
    (d / "images").mkdir(parents=True)
    variants = [f"7{i:02d}-300" for i in range(100)]
    (d / "variants.txt").write_text("\n".join(variants) + "\n")
    (d / "images_variant_trainval.txt").write_text("0001 700-300\n0002 701-300\n")
    (d / "images_variant_test.txt").write_text("0003 799-300\n")
    samples, ids, names, _ = B.build_fgvc_aircraft(str(tmp_path))
    assert len(names) == 100
    assert samples[-1][1:] == (99, 1) and samples[-1][0].endswith("0003.jpg")


def test_stanford_cars(tmp_path):
    from scipy.io import savemat
    root = tmp_path / "stanford_cars"
    (root / "devkit").mkdir(parents=True)
    (root / "cars_train").mkdir()
    (root / "cars_test").mkdir()
    names = np.array([f"Make Model {i}" for i in range(196)], dtype=object)
    savemat(str(root / "devkit" / "cars_meta.mat"), {"class_names": names.reshape(1, -1)})
    dt = [("fname", "O"), ("class", "O")]
    savemat(str(root / "devkit" / "cars_train_annos.mat"),
            {"annotations": np.array([("00001.jpg", 1), ("00002.jpg", 196)], dtype=dt).reshape(1, -1)})
    savemat(str(root / "cars_test_annos_withlabels.mat"),
            {"annotations": np.array([("00001.jpg", 5), ("00002.jpg", 7)], dtype=dt).reshape(1, -1)})
    samples, ids, nm, _ = B.build_stanford_cars(str(tmp_path))
    assert len(nm) == 196 and nm[0] == "Make Model 0"
    assert [(s[1], s[2]) for s in samples] == [(0, 0), (195, 0), (4, 1), (6, 1)]


def _video(path, n_frames=9):
    cv2 = pytest.importorskip("cv2")
    os.makedirs(os.path.dirname(path), exist_ok=True)
    w = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*"MJPG"), 5, (16, 16))
    for i in range(n_frames):
        w.write(np.full((16, 16, 3), i * 25, dtype=np.uint8))
    w.release()


def test_ucf101_and_middle_frame(tmp_path):
    vids = tmp_path / "ucf101" / "UCF101" / "UCF-101"
    lists = tmp_path / "ucf101" / "UCF101TrainTestSplits-RecognitionTask" / "ucfTrainTestlist"
    lists.mkdir(parents=True)
    cls = ["ApplyEyeMakeup", "HandstandPushups"] + [f"Class{i}" for i in range(99)]
    (lists / "classInd.txt").write_text("\n".join(f"{i + 1} {c}" for i, c in enumerate(cls)))
    _video(str(vids / "ApplyEyeMakeup" / "v_ApplyEyeMakeup_g08_c01.avi"))
    _video(str(vids / "HandstandPushups" / "v_HandStandPushups_g01_c01.avi"))
    (lists / "trainlist01.txt").write_text("ApplyEyeMakeup/v_ApplyEyeMakeup_g08_c01.avi 1\n")
    (lists / "testlist01.txt").write_text("HandstandPushups/v_HandStandPushups_g01_c01.avi\n")
    samples, ids, names, _ = B.build_ucf101(str(tmp_path))
    assert names[:2] == ["Apply Eye Makeup", "Handstand Pushups"]
    assert [(s[1], s[2]) for s in samples] == [(0, 0), (1, 1)]
    img = B.load_image(samples[0][0])
    assert img.size == (16, 16)
    assert 75 <= np.asarray(img).mean() <= 150                       # a middle frame, not the first/last


def test_split_camel():
    assert B.split_camel("YoYo") == "Yo Yo"
    assert B.split_camel("PlayingDaf") == "Playing Daf"


def test_cifar_gtsrb_omniglot(tmp_path):
    c = tmp_path / "cifar" / "cifar100"
    classes = ["apple", "aquarium_fish"] + [f"c{i:02d}" for i in range(98)]
    for cl in classes:
        for sub, n in (("train", 3), ("test", 2)):
            for j in range(n):
                _img(str(c / sub / cl / f"{cl}-{j}.png"))
    s, ids, names, _ = B.build_cifar100(str(tmp_path / "cifar"))
    assert len(names) == 100 and names[1] == "aquarium fish" and len(s) == 500

    g = tmp_path / "gtsrb"
    rows = ["Width,Height,Roi.X1,Roi.Y1,Roi.X2,Roi.Y2,ClassId,Path"]
    for label in range(43):
        _img(str(g / "Train" / str(label) / f"{label:05d}_0.png"))
        _img(str(g / "Test" / f"{label:05d}.png"))
        rows.append(f"8,8,0,0,8,8,{label},Test/{label:05d}.png")
    (g / "Test.csv").write_text("\n".join(rows))
    s, ids, names, _ = B.build_gtsrb(str(g))
    assert len(names) == 43 and len(s) == 86 and names[14] == "stop"

    o = tmp_path / "omniglot" / "images_background"
    n = 0
    for a in range(30):
        for ch in range(1, 34 if a < 4 else 33):
            if n == 964:
                break
            for j in range(2):
                _img(str(o / f"Alpha_{a}" / f"character{ch:02d}" / f"{j}.png"))
            n += 1
    s, ids, names, _ = B.build_omniglot(str(tmp_path / "omniglot"))
    assert len(ids) == 964 and names[0] == "character 1 of the Alpha 0 alphabet"


def test_cap_train_only_touches_split0():
    samples = [(f"p{i}", 0, 0) for i in range(50)] + [(f"q{i}", 0, 1) for i in range(50)]
    out = B.cap_train(samples, 32, "x")
    assert sum(s[2] == 0 for s in out) == 32 and sum(s[2] == 1 for s in out) == 50
    assert out == B.cap_train(samples, 32, "x")


# --------------------------------------------------------------------------- #
# episode banks + statistics
# --------------------------------------------------------------------------- #
def _toy_labels(C=5, per=20):
    labels = np.repeat(np.arange(C), per)
    split = np.tile((np.arange(per) >= per // 2).astype(int), C)
    return labels, split


@pytest.mark.parametrize("k", [0, 1, 4, 16])
def test_episode_bank(tmp_path, k):
    labels, split = _toy_labels()
    b = harness.make_episode_bank(labels, split, range(5), k, 30, 7, seed=3)
    M = sum(min(k, 10) for _ in range(5))
    assert b["shots"].shape == (7, M) and b["queries"].shape == (7, 30)
    for i in range(7):
        assert set(b["shots"][i]).isdisjoint(b["queries"][i])        # no leak between shots and queries
        assert all(split[j] == 0 for j in b["shots"][i]) and all(split[j] == 1 for j in b["queries"][i])
        if k:
            assert np.bincount(labels[b["shots"][i]], minlength=5).tolist() == [min(k, 10)] * 5
    p = str(tmp_path / "b.npz")
    b1 = harness.get_or_make_bank(p, labels, split, range(5), k, 30, 7, 3)
    b2 = harness.get_or_make_bank(p, labels, split, range(5), k, 30, 7, 3)
    assert harness.bank_digest(b1) == harness.bank_digest(b2) == harness.bank_digest(b)
    with pytest.raises(ValueError):
        harness.get_or_make_bank(p, labels, split, range(5), k, 30, 7, 4)


def test_paired_bootstrap_and_holm():
    rng = np.random.default_rng(0)
    a = rng.normal(0.8, 0.05, 500)
    r = harness.paired_bootstrap(a, a - 0.01, n_boot=2000)
    assert abs(r["mean"] - 0.01) < 1e-9 and r["p"] < 0.01
    r = harness.paired_bootstrap(a, a + rng.normal(0, 0.05, 500), n_boot=2000)
    assert r["lo"] < 0 < r["hi"] and r["p"] > 0.05
    strat = harness.paired_bootstrap([np.ones(10), np.zeros(30)], [np.zeros(10), np.zeros(30)], n_boot=500)
    assert abs(strat["mean"] - 0.5) < 1e-9                          # equal weight per stratum
    assert harness.holm([0.01, 0.04, 0.03]) == pytest.approx([0.03, 0.06, 0.06])
    assert harness.win_tie_loss([{"lo": 0.1, "hi": 0.2}, {"lo": -0.1, "hi": 0.2}, {"lo": -0.3, "hi": -0.1}]) == (1, 1, 1)
    assert harness.average_ranks([[3, 2, 1], [3, 1, 2]]) == pytest.approx([1.0, 2.5, 2.5])
    stat, p = harness.friedman([[3, 2, 1]] * 6)
    assert p < 0.01


def test_source_filter_decide():
    from data.source_filter import clean_name, decide, norm_name
    assert clean_name("crane (n02012849)") == "crane"
    assert norm_name("Tulips") == norm_name("tulip")
    names = ["tulip", "bus", "zebra"]
    ev = [("flowers", "Tulip"), ("caltech101", "dalmatian")]
    sim = [[0.99, 0.1], [0.2, 0.3], [0.5, 0.95]]
    keep, removed = decide(names, ev, sim, 0.9)
    assert keep == [1] and [r[0] for r in removed] == [0, 2]


# --------------------------------------------------------------------------- #
# end to end (torch)
# --------------------------------------------------------------------------- #
def test_run_dev_end_to_end(tmp_path):
    torch = pytest.importorskip("torch")
    from tests.test_v3 import _toy_cache
    from models.tether_v3 import ExpertController, DEFAULT_HP
    cache_dir = tmp_path / "cache"
    cache_dir.mkdir()
    _toy_cache(cache_dir / "imagenet100_siglip.pt", 10, 30, 4, "imagenet100", 1)
    _toy_cache(cache_dir / "eurosat_siglip.pt", 5, 40, 2, "eurosat", 2, with_split=False)
    ck = tmp_path / "v3.pt"
    torch.save({"controller": ExpertController().state_dict(), "hp": DEFAULT_HP,
                "rule": {"k0_expert": "tc", "k1_threshold": 0.95, "k1_expert": "tc"},
                "val_mean": {"zs": 0.8, "tc": 0.9, "learned": 0.91}}, ck)
    out = tmp_path / "res"
    cmd = [sys.executable, os.path.join(_ROOT, "eval", "run_dev.py"), "--cache_dir", str(cache_dir),
           "--ckpt", str(ck), "--out_dir", str(out), "--datasets", "imagenet100", "eurosat",
           "--k", "0", "2", "--episodes", "3", "--U", "15", "--n_boot", "200"]
    r = subprocess.run(cmd, capture_output=True, text=True)
    assert r.returncode == 0, r.stdout[-3000:] + r.stderr[-3000:]
    md = (out / "dev_report.md").read_text()
    for s in ("IN-SAMPLE", "CV-argmax", "Win / tie / loss", "Friedman", "EuroSAT"):
        assert s in md
    raw = json.loads((out / "raw" / "eurosat_k2.json").read_text())
    assert len(raw["acc"]["v3_learned"]) == 3 and len(raw["weights_mean"]) == 5
    r2 = subprocess.run(cmd, capture_output=True, text=True)              # resumable: all cells cached
    assert r2.returncode == 0 and "[done]" in r2.stdout


def test_run_dev_refuses_frozen(tmp_path):
    r = subprocess.run([sys.executable, os.path.join(_ROOT, "eval", "run_dev.py"), "--cache_dir", str(tmp_path),
                        "--ckpt", "x", "--datasets", "sun397"], capture_output=True, text=True)
    assert r.returncode != 0 and "DEV datasets only" in r.stderr
