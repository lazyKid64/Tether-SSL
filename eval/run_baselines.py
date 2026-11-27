"""
Phase 1: how much can transduction gain over zero-shot SigLIP, per dataset?

Full-class protocol: every episode uses ALL classes of a dataset (ImageNet-100:
its 20 held-out test classes), U unlabelled TEST images (natural class balance),
and k labelled TRAIN shots per class. All methods see identical episodes.

Hyper-parameters of Tip-Adapter / label propagation / TransCLIP are tuned ONCE on
50 held-out ImageNet-1k validation classes (imagenet1k_train_siglip.pt), never on
an evaluation dataset.

    python -u eval/run_baselines.py --cache_dir /kaggle/working/cache \
        --results_dir /kaggle/working/results_p1

With --ckpt_dir, every Tether v2 checkpoint is evaluated on the SAME episodes,
and seeds are aggregated into 'Tether v2 (<ablation>, mean of N seeds)' rows
(± = standard deviation across seeds for those rows, 95% CI elsewhere).

Outputs: baselines.md, baselines.json, tuned_hparams.json
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from data.episodes import FullClassSampler, ensure_split, stable_seed          # noqa: E402
from eval.baselines import GRIDS, INDUCTIVE_FEWSHOT, METHODS, TRANSDUCTIVE      # noqa: E402

EVAL_DATASETS = ["imagenet100", "pets", "eurosat", "dtd", "flowers", "food101"]
PRETTY = {"imagenet100": "ImageNet-100 (20 test classes)", "pets": "Oxford-Pets",
          "eurosat": "EuroSAT", "dtd": "DTD", "flowers": "Flowers-102", "food101": "Food-101"}
K_SHOTS = [0, 1, 2, 4]


def load_cache(cache_dir, name):
    p = Path(cache_dir) / f"{name}_siglip.pt"
    if not p.is_file():
        return None
    return torch.load(p, map_location="cpu", weights_only=False)


def make_sampler(cache, pool, seed=0):
    return FullClassSampler(cache["image_features"].float(), cache["image_labels"],
                            ensure_split(cache), cache["text_prototypes"].float(), pool, seed)


def mean_ci(accs):
    t = torch.tensor(accs)
    sd = t.std(unbiased=True).item() if len(accs) > 1 else 0.0
    return t.mean().item(), 1.96 * sd / math.sqrt(len(accs))


@torch.no_grad()
def episode_acc(name, ep, s, hp, methods=METHODS):
    scores = methods[name](ep, s, hp)
    return (scores.argmax(-1) == ep.y_queries).float().mean().item()


def load_tether_methods(ckpt_dir, device):
    """Every tether_v2_<ablation>_s<seed>_best.pt in ckpt_dir -> a method
    'Tether v2 (<ablation>, s<seed>)'. Returns (methods, needs_shots set)."""
    from train_v2 import load_v2
    methods, needs_shots = {}, set()
    for p in sorted(Path(ckpt_dir).glob("tether_v2_*_best.pt")):
        model, ck = load_v2(p, device)
        name = f"Tether v2 ({ck['ablation']}, s{ck['seed']})"
        uta = ck["use_text_adapter"]

        def fn(ep, s, hp, model=model, uta=uta):
            with torch.autocast(device_type=ep.queries.device.type, dtype=torch.float16,
                                enabled=ep.queries.device.type == "cuda"):
                out = model(ep.text[None], ep.shots[None], ep.y_shots[None], ep.queries[None],
                            scale=s, use_text_adapter=uta)
            return out[0].float()

        methods[name] = fn
        if not model.use_text:
            needs_shots.add(name)
        print(f"Loaded {name} <- {p.name} (step {ck['step']}, val {ck['val'].get('mean_val_acc')})")
    return methods, needs_shots


def aggregate_seeds(res):
    """Add 'Tether v2 (<ablation>) mean' rows: mean of seed means, ± sd across seeds."""
    groups = {}
    for name in res:
        if name.startswith("Tether v2 (") and ", s" in name:
            groups.setdefault(name.split(", s")[0] + ")", []).append(name)
    for gname, members in groups.items():
        row = {}
        for k in K_SHOTS:
            vals = [res[m][k][0] for m in members if res[m].get(k) is not None]
            if not vals:
                row[k] = None
                continue
            t = torch.tensor(vals)
            row[k] = (t.mean().item(), t.std(unbiased=True).item() if len(vals) > 1 else 0.0)
        res[f"{gname[:-1]}, mean of {len(members)} seeds)"] = row


@torch.no_grad()
def tune(cache_dir, device, U, episodes):
    tune_cache = load_cache(cache_dir, "imagenet1k_train")
    if tune_cache is not None:
        pool = [int(c) for c in tune_cache["test_classes"]]        # 50 validation classes
        src = "50 held-out ImageNet-1k validation classes"
    else:
        tune_cache = load_cache(cache_dir, "imagenet100")
        if tune_cache is None:
            print("[WARN] no tuning cache found; using default hyper-parameters")
            return {}, "defaults (no tuning cache)"
        pool = [int(c) for c in tune_cache["train_classes"]][:50]
        src = "50 ImageNet-100 TRAIN classes (fallback; no imagenet1k_train cache)"
    print(f"\nTuning on {src}")
    sampler = make_sampler(tune_cache, pool)
    s = float(tune_cache.get("logit_scale", 100.0))
    best = {}
    for name, grid in GRIDS.items():
        ks = (1, 4) if name in INDUCTIVE_FEWSHOT else (0, 1, 4)
        scored = []
        for hp in grid:
            accs = []
            for k in ks:
                sampler.reseed(stable_seed("tune", k))
                for _ in range(episodes):
                    ep = sampler.sample(k, U).to(device)
                    accs.append(episode_acc(name, ep, s, {name: hp}))
            scored.append((sum(accs) / len(accs), hp))
        acc, hp = max(scored, key=lambda t: t[0])
        best[name] = hp
        print(f"  {name:32s} best {hp}  (val acc {acc*100:.2f}%)")
    return best, src


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out = Path(args.results_dir)
    out.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    if args.hparams and Path(args.hparams).is_file():
        saved = json.load(open(args.hparams))
        hp, tune_src = saved["hparams"], saved["source"] + " (loaded)"
        print(f"Loaded tuned hyper-parameters from {args.hparams}")
    else:
        hp, tune_src = tune(args.cache_dir, device, args.U, args.tune_episodes)
    with open(out / "tuned_hparams.json", "w") as f:
        json.dump({"source": tune_src, "hparams": hp}, f, indent=2)

    methods, skip_k0 = dict(METHODS), set(INDUCTIVE_FEWSHOT)
    if args.ckpt_dir:
        tm, ns = load_tether_methods(args.ckpt_dir, device)
        methods.update(tm)
        skip_k0 |= ns

    results, setup = {}, {}
    for ds in EVAL_DATASETS:
        cache = load_cache(args.cache_dir, ds)
        if cache is None:
            print(f"[skip] {ds}: no cache in {args.cache_dir}")
            continue
        pool = ([int(c) for c in cache["test_classes"]] if ds == "imagenet100"
                else list(range(len(cache["class_names"]))))
        sampler = make_sampler(cache, pool)
        s = float(cache.get("logit_scale", 100.0))
        U = min(args.U, len(sampler.test_idx))
        setup[ds] = {"C": len(pool), "U": U, "test_images": len(sampler.test_idx),
                     "templates": cache.get("templates", [])[:1]}
        print(f"\n== {PRETTY[ds]}: C={len(pool)}, U={U} (of {len(sampler.test_idx)} test images) ==")
        res = {m: {} for m in methods}
        for k in K_SHOTS:
            sampler.reseed(stable_seed("phase1", ds, k))
            accs = {m: [] for m in methods}
            for _ in range(args.episodes):
                ep = sampler.sample(k, U).to(device)
                for m in methods:
                    if k == 0 and m in skip_k0:
                        continue
                    accs[m].append(episode_acc(m, ep, s, hp, methods))
            for m, a in accs.items():
                res[m][k] = mean_ci(a) if a else None
            print(f"  k={k}: " + "  ".join(f"{m}={res[m][k][0]*100:.2f}"
                                          for m in methods if res[m][k] is not None))
        aggregate_seeds(res)
        results[ds] = res

    write_report(results, setup, hp, tune_src, args, out)
    print(f"\n✓ Phase 1 done in {(time.time() - t0) / 60:.1f} min -> {out / 'baselines.md'}")


def write_report(results, setup, hp, tune_src, args, out):
    md = ["# Phase 1 — training-free baselines (full-class protocol)", "",
          f"Every episode uses all classes of the dataset, U ≤ {args.U} unlabelled test images and "
          f"k labelled train shots per class; {args.episodes} episodes per cell, mean accuracy (%) ± 95% CI. "
          "All methods see identical episodes. Hyper-parameters tuned on: " + tune_src + ".", ""]
    md += ["## Headroom at k = 0", "",
           "| Dataset | C | Zero-shot | Best transductive | Gain (points) |", "|---|---|---|---|---|"]
    for ds, res in results.items():
        zs = res["Zero-Shot SigLIP"][0][0]
        best_m = max(TRANSDUCTIVE, key=lambda m: res[m][0][0])
        b = res[best_m][0][0]
        md.append(f"| {PRETTY[ds]} | {setup[ds]['C']} | {zs*100:.2f} | {b*100:.2f} ({best_m}) | "
                  f"{(b - zs)*100:+.2f} |")
    md.append("")
    # average over all datasets, per method and k (the headline comparison)
    names = [m for m in next(iter(results.values())) if ", s" not in m]
    md += ["## Average over all datasets", "",
           "| Method | " + " | ".join(f"k={k}" for k in K_SHOTS) + " |", "|---|" + "---|" * len(K_SHOTS)]
    for m in names:
        cells = []
        for k in K_SHOTS:
            vals = [r[m][k][0] for r in results.values() if m in r and r[m].get(k) is not None]
            cells.append(f"{sum(vals)/len(vals)*100:.2f}" if len(vals) == len(results) else "—")
        md.append(f"| {m} | " + " | ".join(cells) + " |")
    md.append("")
    for ds, res in results.items():
        md += [f"## {PRETTY[ds]}", "",
               f"C = {setup[ds]['C']}, U = {setup[ds]['U']} of {setup[ds]['test_images']} test images, "
               f"prompt 1 = {setup[ds]['templates']}", "",
               "| Method | " + " | ".join(f"k={k}" for k in K_SHOTS) + " |",
               "|---|" + "---|" * len(K_SHOTS)]
        for m in res:
            cells = []
            for k in K_SHOTS:
                v = res[m].get(k)
                cells.append("—" if v is None else f"{v[0]*100:.2f} ± {v[1]*100:.2f}")
            md.append(f"| {m} | " + " | ".join(cells) + " |")
        md.append("")
    md += ["## Tuned hyper-parameters", "", "```", json.dumps(hp, indent=2), "```", ""]
    (out / "baselines.md").write_text("\n".join(md), encoding="utf-8")

    ser = {ds: {m: {str(k): v for k, v in r.items()} for m, r in res.items()}
           for ds, res in results.items()}
    with open(out / "baselines.json", "w") as f:
        json.dump({"results": ser, "setup": setup, "hparams": hp, "tuned_on": tune_src}, f, indent=2)


def parse_args():
    p = argparse.ArgumentParser(description="Phase 1 training-free baselines.")
    p.add_argument("--cache_dir", default="/kaggle/working/cache")
    p.add_argument("--results_dir", default="/kaggle/working/results_p1")
    p.add_argument("--U", type=int, default=1000)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--tune_episodes", type=int, default=5)
    p.add_argument("--ckpt_dir", default=None,
                   help="Also evaluate every tether_v2_*_best.pt found here (same episodes).")
    p.add_argument("--hparams", default=None,
                   help="Reuse a tuned_hparams.json instead of re-tuning the baselines.")
    return p.parse_args()


if __name__ == "__main__":
    main()
