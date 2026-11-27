"""
Final benchmark (v3). Full-class protocol on 6 datasets, k in {0,1,2,4}: every class
in each episode, U <= 1000 unlabelled TEST images, k labelled TRAIN shots per class.
All methods are computed on the SAME episodes from the same expert outputs.

Rows:
  5 training-free experts (= the Phase 1 baselines, fixed hyper-parameters tuned on
  ImageNet-1k validation), Tether v3 (rule), Tether v3 (learned controller), and two
  clearly labelled UPPER BOUNDS that use test labels: best single expert per dataset
  ("oracle-dataset") and per episode ("oracle-episode").

    python -u eval/run_v3.py --cache_dir <caches> --ckpt /kaggle/working/checkpoints/tether_v3.pt \
        --results_dir /kaggle/working/results_final --assets_dir /kaggle/working/assets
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

from data.episodes import FullClassSampler, ensure_split, stable_seed                    # noqa: E402
from models.tether_v3 import EXPERTS, PRETTY, ExpertController, RuleSelector, compute_episode  # noqa: E402

DATASETS = ["imagenet100", "pets", "eurosat", "dtd", "flowers", "food101"]
DNAME = {"imagenet100": "ImageNet-100 (20 test cl.)", "pets": "Oxford-Pets", "eurosat": "EuroSAT",
         "dtd": "DTD", "flowers": "Flowers-102", "food101": "Food-101"}
K_SHOTS = [0, 1, 2, 4]
METHODS = [PRETTY[e] for e in EXPERTS] + ["Tether v3 (rule)", "Tether v3 (learned)"]
BOUNDS = ["Upper bound: best expert per dataset", "Upper bound: best expert per episode"]


def mean_ci(v):
    t = torch.tensor(v)
    sd = t.std(unbiased=True).item() if len(v) > 1 else 0.0
    return t.mean().item(), 1.96 * sd / math.sqrt(len(v))


@torch.no_grad()
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    out, assets = Path(args.results_dir), Path(args.assets_dir)
    out.mkdir(parents=True, exist_ok=True)
    assets.mkdir(parents=True, exist_ok=True)
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    ctrl = ExpertController().to(device)
    ctrl.load_state_dict(ck["controller"])
    ctrl.eval()
    rule = RuleSelector(**ck["rule"])
    hp = ck["hp"]
    print(f"Loaded controller + rule {ck['rule']} from {args.ckpt}")
    t0 = time.time()

    per_ep, weights, setup = {}, {}, {}
    for ds in DATASETS:
        p = Path(args.cache_dir) / f"{ds}_siglip.pt"
        if not p.is_file():
            print(f"[skip] {ds}: no cache")
            continue
        cache = torch.load(p, map_location="cpu", weights_only=False)
        pool = ([int(c) for c in cache["test_classes"]] if ds == "imagenet100"
                else list(range(len(cache["class_names"]))))
        sampler = FullClassSampler(cache["image_features"].float(), cache["image_labels"],
                                   ensure_split(cache), cache["text_prototypes"].float(), pool)
        s = float(cache.get("logit_scale", 100.0))
        U = min(args.U, len(sampler.test_idx))
        setup[ds] = {"C": len(pool), "U": U, "test_images": len(sampler.test_idx)}
        print(f"\n== {DNAME[ds]}: C={len(pool)}, U={U} ==")
        per_ep[ds], weights[ds] = {}, {}
        for k in K_SHOTS:
            sampler.reseed(stable_seed("phase1", ds, k))          # same episodes as Phase 1/2
            rows, ws = [], []
            for _ in range(args.episodes):
                ep = sampler.sample(k, U).to(device)
                scores, feats, base = compute_episode(ep.queries, ep.text, ep.shots, ep.y_shots, s, hp)
                acc = {PRETTY[e]: (scores[e].argmax(-1) == ep.y_queries).float().mean().item() for e in EXPERTS}
                logp, w = ctrl(feats.to(device), base)
                acc["Tether v3 (learned)"] = (logp.argmax(-1) == ep.y_queries).float().mean().item()
                acc["Tether v3 (rule)"] = acc[PRETTY[rule.choose(feats)]]
                acc[BOUNDS[1]] = max(acc[PRETTY[e]] for e in EXPERTS)
                rows.append(acc)
                ws.append(w.cpu())
            per_ep[ds][k] = rows
            weights[ds][k] = torch.stack(ws).mean(0).tolist()
            m = {n: sum(r[n] for r in rows) / len(rows) for n in rows[0]}
            print(f"  k={k}: " + "  ".join(f"{n.split(' (')[0] if 'Tether' not in n else n}={m[n]*100:.2f}"
                                           for n in METHODS) + f" | w={['%.2f' % x for x in weights[ds][k]]}")
    print(f"\nEvaluation done in {(time.time() - t0) / 60:.1f} min")

    # aggregate
    res = {}
    for ds, byk in per_ep.items():
        res[ds] = {}
        for k, rows in byk.items():
            res[ds][k] = {n: mean_ci([r[n] for r in rows]) for n in METHODS + [BOUNDS[1]]}
            res[ds][k][BOUNDS[0]] = max((res[ds][k][PRETTY[e]] for e in EXPERTS), key=lambda t: t[0])
    write_report(res, setup, weights, ck, out)
    make_figures(res, weights, assets)
    with open(out / "final_results.json", "w") as f:
        json.dump({"results": {ds: {str(k): v for k, v in r.items()} for ds, r in res.items()},
                   "controller_weights": {ds: {str(k): v for k, v in w.items()} for ds, w in weights.items()},
                   "setup": setup, "rule": ck["rule"], "hp": ck["hp"], "val_mean": ck["val_mean"]}, f, indent=2)
    print(f"✓ wrote {out / 'final_results.md'} and figures in {assets}")


def average_table(res):
    rows = {}
    for n in METHODS + BOUNDS:
        rows[n] = [sum(res[ds][k][n][0] for ds in res) / len(res) for k in K_SHOTS]
    return rows


def write_report(res, setup, weights, ck, out):
    avg = average_table(res)
    best = {i: max(METHODS, key=lambda n, i=i: avg[n][i]) for i in range(len(K_SHOTS))}
    md = ["# Tether-SSL — final results (v3)", "",
          f"Full-class protocol, {len(res)} datasets, 50 episodes per cell, U ≤ 1000 unlabelled test images, "
          "k labelled train shots per class. Every method sees identical episodes. Expert hyper-parameters, "
          "the controller and the rule were fitted on ImageNet-1k classes only (no evaluation data). "
          "Upper-bound rows use test labels and are NOT methods.", "",
          "## Average accuracy over all datasets (%)", "",
          "| Method | " + " | ".join(f"k={k}" for k in K_SHOTS) + " |", "|---|" + "---|" * len(K_SHOTS)]
    for n in METHODS + BOUNDS:
        cells = [f"**{avg[n][i]*100:.2f}**" if best[i] == n else f"{avg[n][i]*100:.2f}"
                 for i in range(len(K_SHOTS))]
        md.append(f"| {n} | " + " | ".join(cells) + " |")
    md.append("")
    for ds, byk in res.items():
        md += [f"## {DNAME[ds]} (C = {setup[ds]['C']}, U = {setup[ds]['U']})", "",
               "| Method | " + " | ".join(f"k={k}" for k in K_SHOTS) + " |", "|---|" + "---|" * len(K_SHOTS)]
        for n in METHODS + BOUNDS:
            md.append(f"| {n} | " + " | ".join(f"{byk[k][n][0]*100:.2f} ± {byk[k][n][1]*100:.2f}"
                                               for k in K_SHOTS) + " |")
        md.append("")
    md += ["## Mean controller weights (Tether v3, learned)", "",
           "| Dataset | k | " + " | ".join(EXPERTS) + " |", "|---|---|" + "---|" * len(EXPERTS)]
    for ds, byk in weights.items():
        for k, w in byk.items():
            md.append(f"| {DNAME[ds]} | {k} | " + " | ".join(f"{x:.2f}" for x in w) + " |")
    md += ["", "## Setup", "", f"- rule (tuned on ImageNet-1k validation): `{ck['rule']}`",
           f"- expert hyper-parameters: `{ck['hp']}`",
           "- validation mean accuracy (ImageNet-1k held-out classes): " +
           ", ".join(f"{m}={v*100:.2f}" for m, v in ck["val_mean"].items()), ""]
    (out / "final_results.md").write_text("\n".join(md), encoding="utf-8")


def make_figures(res, weights, assets):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    avg = average_table(res)
    fig, ax = plt.subplots(figsize=(8, 5))
    styles = {"Tether v3 (learned)": dict(lw=3, marker="o", color="#d62728"),
              "Tether v3 (rule)": dict(lw=2, marker="s", ls="--", color="#d62728")}
    for n in METHODS:
        ax.plot(K_SHOTS, [v * 100 for v in avg[n]], label=n, **styles.get(n, dict(lw=1.5, marker=".")))
    ax.plot(K_SHOTS, [v * 100 for v in avg[BOUNDS[0]]], color="grey", ls=":", label=BOUNDS[0])
    ax.set_xticks(K_SHOTS)
    ax.set_xlabel("labelled shots per class (k)")
    ax.set_ylabel("accuracy averaged over 6 datasets (%)")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=8)
    plt.tight_layout()
    plt.savefig(assets / "average_accuracy_vs_shots.png", dpi=300)
    plt.close(fig)

    dsl = list(res)
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.5), sharey=True)
    for ax, k in zip(axes, (0, 4)):
        zs = [res[ds][k][PRETTY["zs"]][0] for ds in dsl]
        names = [n for n in METHODS if n != PRETTY["zs"]]
        width = 0.8 / len(names)
        for i, n in enumerate(names):
            ax.bar([j + i * width for j in range(len(dsl))],
                   [(res[ds][k][n][0] - z) * 100 for ds, z in zip(dsl, zs)], width, label=n)
        ax.axhline(0, color="black", lw=0.8)
        ax.set_xticks([j + 0.4 - width / 2 for j in range(len(dsl))], [DNAME[d].split(" (")[0] for d in dsl],
                      rotation=20)
        ax.set_title(f"gain over zero-shot SigLIP, k = {k}")
        ax.grid(axis="y", alpha=0.3)
    axes[0].set_ylabel("accuracy points")
    axes[1].legend(fontsize=7)
    plt.tight_layout()
    plt.savefig(assets / "gain_over_zero_shot.png", dpi=300)
    plt.close(fig)

    fig, axes = plt.subplots(1, 2, figsize=(12, 4.2), sharey=True)
    for ax, k in zip(axes, (0, 4)):
        bottom = [0.0] * len(dsl)
        for i, e in enumerate(EXPERTS):
            vals = [weights[ds][k][i] for ds in dsl]
            ax.bar([DNAME[d].split(" (")[0] for d in dsl], vals, bottom=bottom, label=PRETTY[e])
            bottom = [b + v for b, v in zip(bottom, vals)]
        ax.set_title(f"Tether v3 controller weights, k = {k}")
        ax.tick_params(axis="x", rotation=20)
    axes[0].set_ylabel("mean mixture weight")
    axes[1].legend(fontsize=7, loc="upper right")
    plt.tight_layout()
    plt.savefig(assets / "controller_weights.png", dpi=300)
    plt.close(fig)


def parse_args():
    p = argparse.ArgumentParser(description="Tether-SSL v3 final benchmark")
    p.add_argument("--cache_dir", required=True)
    p.add_argument("--ckpt", required=True)
    p.add_argument("--results_dir", default="/kaggle/working/results_final")
    p.add_argument("--assets_dir", default="/kaggle/working/assets")
    p.add_argument("--U", type=int, default=1000)
    p.add_argument("--episodes", type=int, default=50)
    return p.parse_args()


if __name__ == "__main__":
    main()
