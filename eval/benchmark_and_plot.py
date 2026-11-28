"""
NOTE: exploratory prototype, kept for the record only. It is not used by the final
method (models/tether_v3.py, models/tether_v4.py) or by any reported result; see
README §2 for why this learned feature-transform approach was abandoned.

Tether-SSL evaluation suite.

Every method is evaluated on EXACTLY the same episodes (same classes, same
support and query images), generated from process-independent seeds, using
the same cached SigLIP-base features.

Outputs
    results/summary.md          accuracy (mean ± 95% CI) per dataset / method / k
    results/results.json        raw numbers + setup (tuned Tip-Adapter params, etc.)
    results/failure_cases.json  10 most confident misclassified queries + top confusions
    assets/unlabeled_scaling.png
    assets/cross_modal_attention.png

Usage (Kaggle):
    python -u eval/benchmark_and_plot.py \
        --cache_path /kaggle/working/cache/imagenet100_siglip.pt \
        --eurosat_cache /kaggle/working/cache/eurosat_siglip.pt \
        --pets_cache /kaggle/working/cache/pets_siglip.pt \
        --ckpt_dir /kaggle/working/checkpoints \
        --assets_dir /kaggle/working/assets --results_dir /kaggle/working/results
"""

import argparse
import json
import math
import os
import sys
from collections import Counter
from pathlib import Path

import torch

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **_kw):
        return it

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from data.episodes import EpisodicFeatureSampler, get_class_splits, stable_seed  # noqa: E402
from train_tether import ckpt_path_for, load_checkpoint, run_model              # noqa: E402

import matplotlib                                                               # noqa: E402
matplotlib.use("Agg")
import matplotlib.pyplot as plt                                                 # noqa: E402

K_SHOTS = [0, 1, 2, 4]
METHOD_ORDER = [
    "Zero-Shot SigLIP",
    "Tip-Adapter",
    "Unimodal IC-SSL",
    "Tether-SSL (w/o Text Adapter)",
    "Tether-SSL (Single-Prompt Text)",
    "Tether-SSL (Full)",
]
CKPTS = {  # label -> ablation name used by train_tether.py
    "Tether-SSL (Full)": "full",
    "Tether-SSL (w/o Text Adapter)": "no_text_adapter",
    "Unimodal IC-SSL": "unimodal_only",
}


# ======================================================================
# Baselines
# ======================================================================
def zeroshot_logits(ep, scale):
    """Cosine similarity to text prototypes (ignores shots and other queries)."""
    return scale * ep.img_unlabeled @ ep.text_proto.transpose(1, 2)


def tip_adapter_logits(ep, scale, alpha, beta):
    """Training-free Tip-Adapter (Zhang et al., ECCV 2022):
       scale * f T^T  +  alpha * exp(-beta (1 - f F_s^T)) L_s"""
    logits = zeroshot_logits(ep, scale)
    if ep.img_labeled.shape[1] == 0:
        return logits
    aff = torch.exp(-beta * (1.0 - ep.img_unlabeled @ ep.img_labeled.transpose(1, 2)))
    return logits + alpha * aff @ ep.y_labeled


# ======================================================================
# Episode-paired evaluation
# ======================================================================
@torch.no_grad()
def eval_paired(predictors, sampler, seed, n_episodes, C, k, device, use_amp,
                U=None, chunk=50):
    """Run all predictors on the same episodes. predictors: name -> fn(ep) or None.
    Returns name -> tensor of per-episode accuracies (None = not applicable)."""
    sampler.reseed(seed)
    accs = {name: [] for name in predictors}
    left = n_episodes
    while left > 0:
        b = min(chunk, left)
        ep = sampler.sample_batch(b, C=C, k=k, U=U).to(device)
        for name, fn in predictors.items():
            if fn is None:
                continue
            with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
                logits = fn(ep)
            accs[name].append((logits.float().argmax(-1) == ep.query_labels).float().mean(1).cpu())
        left -= b
    return {n: (torch.cat(a) if a else None) for n, a in accs.items()}


def mean_ci(a):
    if a is None:
        return None
    n = a.numel()
    sd = a.std(unbiased=True).item() if n > 1 else 0.0
    return a.mean().item(), 1.96 * sd / math.sqrt(n)


def model_predictor(model, use_text_adapter, text_bank=None, needs_shots=False):
    def fn(ep):
        if needs_shots and ep.k == 0:
            raise RuntimeError("unimodal model called with k=0")
        e = ep.with_text_bank(text_bank) if text_bank is not None else ep
        return run_model(model, e, use_text_adapter)
    return fn


# ======================================================================
# Tip-Adapter hyper-parameter search (on VALIDATION classes only)
# ======================================================================
def tune_tip_adapter(sampler, scale, n_episodes, C, device):
    grid_a = [0.5, 1.0, 2.0, 5.0, 10.0, 20.0]
    grid_b = [1.0, 3.0, 5.5, 8.0, 12.0]
    best = (-1.0, None, None)
    for a in grid_a:
        for b in grid_b:
            preds = {"tip": lambda ep, a=a, b=b: tip_adapter_logits(ep, scale, a, b)}
            accs = [eval_paired(preds, sampler, stable_seed("tune", k), n_episodes, C, k,
                                device, False)["tip"].mean().item() for k in (1, 2, 4)]
            m = sum(accs) / len(accs)
            if m > best[0]:
                best = (m, a, b)
    print(f"  Tip-Adapter tuned on val classes: alpha={best[1]} beta={best[2]} "
          f"(val acc {best[0]*100:.2f}%)")
    return best[1], best[2]


# ======================================================================
# Attention diagnostics
# ======================================================================
@torch.no_grad()
def anchor_hit_rate(model, sampler, seed, n_episodes, C, k, device):
    """Fraction of unlabelled queries whose most-attended text anchor (TF_rep
    layer 1, head-averaged) is their own class. Chance = 1/C."""
    sampler.reseed(seed)
    ep = sampler.sample_batch(n_episodes, C=C, k=k).to(device)
    _, attn = model(ep.text_proto, ep.img_labeled, ep.y_labeled, ep.img_unlabeled,
                    return_attn=True)
    M = ep.img_labeled.shape[1]
    q2t = attn[:, C + M:, :C]                                   # [B,U,C]
    hit = (q2t.argmax(-1) == ep.query_labels).float().mean().item()
    mass = q2t.sum(-1).mean().item()                            # total mass on text anchors
    return hit, mass


@torch.no_grad()
def plot_cross_modal_attention(model, sampler, class_names, device, out_path,
                               C=5, k=1, U=25, seed=1234):
    sampler.reseed(seed)
    ep = sampler.sample_batch(1, C=C, k=k, U=U).to(device)
    _, attn = model(ep.text_proto, ep.img_labeled, ep.y_labeled, ep.img_unlabeled,
                    return_attn=True)
    attn = attn[0].float().cpu()
    M = ep.img_labeled.shape[1]
    lbl_cls = ep.y_labeled[0].argmax(-1).cpu() if M else torch.empty(0, dtype=torch.long)
    ulb_cls = ep.query_labels[0].cpu()
    order = (list(range(C))
             + [C + i for i in lbl_cls.argsort(stable=True).tolist()]
             + [C + M + i for i in ulb_cls.argsort(stable=True).tolist()])
    A = attn[order][:, order]
    tok_cls = list(range(C)) + sorted(lbl_cls.tolist()) + sorted(ulb_cls.tolist())

    fig, ax = plt.subplots(figsize=(9, 8))
    vmax = torch.quantile(A.flatten(), 0.99).item()
    im = ax.imshow(A.numpy(), cmap="viridis", vmin=0, vmax=vmax, interpolation="nearest")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="attention weight (row-normalised)")
    for b in (C, C + M):
        ax.axhline(b - 0.5, color="white", lw=2.0)
        ax.axvline(b - 0.5, color="white", lw=2.0)
    for i in range(C + M + 1, len(tok_cls)):
        if tok_cls[i] != tok_cls[i - 1]:
            ax.axhline(i - 0.5, color="white", lw=0.7, ls="--")
            ax.axvline(i - 0.5, color="white", lw=0.7, ls="--")
    centres = [C / 2 - 0.5, C + M / 2 - 0.5, C + M + U / 2 - 0.5]
    names = ["Text\nAnchors", "Labeled\nShots", "Unlabeled\nQueries"]
    ax.set_xticks(centres, names)
    ax.set_yticks(centres, names)
    gids = ep.class_ids[0].tolist()
    legend = ", ".join(f"{i}={class_names[g]}" for i, g in enumerate(gids))
    ax.set_title(f"TF_rep layer-1 attention (head-averaged), {C}-way {k}-shot, U={U}\n"
                 f"rows/cols sorted by class: {legend}", fontsize=9)
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out_path}")


def plot_unlabeled_scaling(res, U_values, out_path):
    """res[method][k][U] = (mean, ci)."""
    styles = {"Tether-SSL (Full)": ("o", "#1f77b4", "-"),
              "Tip-Adapter": ("s", "#ff7f0e", "-"),
              "Unimodal IC-SSL": ("^", "#2ca02c", "-"),
              "Zero-Shot SigLIP": ("", "#7f7f7f", "--")}
    fig, axes = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    for ax, k in zip(axes, (0, 1)):
        for m, (mk, col, ls) in styles.items():
            if m not in res or k not in res[m]:
                continue
            ys = [res[m][k][u] for u in U_values]
            ax.errorbar(U_values, [y[0] * 100 for y in ys], yerr=[y[1] * 100 for y in ys],
                        label=m, marker=mk, color=col, ls=ls, capsize=3, lw=2, ms=6)
        ax.set_title("k = 0 (zero-shot)" if k == 0 else "k = 1 (1-shot)", fontweight="bold")
        ax.set_xlabel("unlabelled context size U")
        ax.set_xticks(U_values)
        ax.grid(alpha=0.3)
        ax.legend(fontsize=9)
    axes[0].set_ylabel("query accuracy (%)")
    plt.tight_layout()
    plt.savefig(out_path, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"  -> {out_path}")


# ======================================================================
# Failure cases
# ======================================================================
@torch.no_grad()
def collect_failures(model, use_text_adapter, sampler, cache, seed, n_episodes, C, k,
                     device, top_n=10, chunk=50):
    names = cache["class_names"]
    refs = cache.get("meta", {}).get("image_refs")
    sampler.reseed(seed)
    errors, confusions = [], Counter()
    ep_offset, left = 0, n_episodes
    while left > 0:
        b = min(chunk, left)
        ep = sampler.sample_batch(b, C=C, k=k).to(device)
        prob = torch.softmax(run_model(model, ep, use_text_adapter).float(), -1)
        pred = prob.argmax(-1)
        cos = ep.img_unlabeled @ ep.text_proto.transpose(1, 2)        # [B,U,C]
        wrong = (pred != ep.query_labels).nonzero(as_tuple=False).tolist()
        for bi, u in wrong:
            t, p = ep.query_labels[bi, u].item(), pred[bi, u].item()
            gt, gp = ep.class_ids[bi, t].item(), ep.class_ids[bi, p].item()
            confusions[(names[gt], names[gp])] += 1
            row = ep.query_index[bi, u].item()
            errors.append({
                "episode": ep_offset + bi,
                "true_class": names[gt],
                "pred_class": names[gp],
                "p_pred": round(prob[bi, u, p].item(), 4),
                "p_true": round(prob[bi, u, t].item(), 4),
                "cos_to_true_text": round(cos[bi, u, t].item(), 4),
                "cos_to_pred_text": round(cos[bi, u, p].item(), 4),
                "text_margin_pred_minus_true": round((cos[bi, u, p] - cos[bi, u, t]).item(), 4),
                "image": refs[row] if refs else row,
            })
        ep_offset += b
        left -= b
    errors.sort(key=lambda e: -e["p_pred"])
    total_q = n_episodes * sampler.U
    return {
        "setting": {"C": C, "k": k, "U": sampler.U, "episodes": n_episodes,
                    "error_rate": round(len(errors) / total_q, 4)},
        "top_confident_errors": errors[:top_n],
        "most_common_confusions": [
            {"true": a, "pred": b, "count": c} for (a, b), c in confusions.most_common(10)],
    }


# ======================================================================
# Summary
# ======================================================================
def write_summary(all_res, setup, path):
    md = ["# Tether-SSL Evaluation Summary", ""]
    md.append(f"C = {setup['C']}-way, U = {setup['U']} unlabelled queries, "
              f"{setup['n_episodes']} episodes per cell; mean accuracy ± 95% CI. "
              "All methods see identical episodes. ImageNet-100 rows use the 20 held-out "
              "test classes (never used for training or model selection); EuroSAT and "
              "Oxford-Pets use all their classes (cross-dataset transfer, no fine-tuning).")
    md.append("")
    for ds, res in all_res.items():
        md += [f"## {ds}", "", "| Method | " + " | ".join(f"k={k}" for k in K_SHOTS) + " |",
               "|---|" + "---|" * len(K_SHOTS)]
        for m in METHOD_ORDER:
            if m not in res:
                continue
            cells = []
            for k in K_SHOTS:
                v = res[m].get(k)
                cells.append("N/A" if v is None else f"{v[0]*100:.2f} ± {v[1]*100:.2f}")
            md.append(f"| {m} | " + " | ".join(cells) + " |")
        md.append("")
    md += ["## Setup notes", ""]
    for key, val in setup.items():
        md.append(f"- **{key}**: {val}")
    Path(path).write_text("\n".join(md) + "\n", encoding="utf-8")
    print(f"  -> {path}")


# ======================================================================
# Main
# ======================================================================
def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    assets, results = Path(args.assets_dir), Path(args.results_dir)
    assets.mkdir(parents=True, exist_ok=True)
    results.mkdir(parents=True, exist_ok=True)
    print(f"Device: {device} | AMP: {use_amp}")

    primary = torch.load(args.cache_path, map_location="cpu", weights_only=False)
    _, val_cls, test_cls = get_class_splits(primary, args.n_val_classes, args.split_seed)

    # ── checkpoints ───────────────────────────────────────────────────
    models = {}
    for label, abl in CKPTS.items():
        p = ckpt_path_for(args.ckpt_dir, abl)
        if not p.is_file():
            print(f"[WARN] missing checkpoint {p} -> skipping {label}")
            continue
        model, ck = load_checkpoint(p, device)
        if "splits" in ck and sorted(ck["splits"]["test"]) != test_cls:
            raise RuntimeError(f"{p} was trained with a different class split")
        models[label] = (model, ck["use_text_adapter"])
        print(f"Loaded {label} <- {p} (step {ck['step']})")

    # ── datasets ──────────────────────────────────────────────────────
    datasets = {"ImageNet-100": (primary, test_cls)}
    for name, path in (("EuroSAT", args.eurosat_cache), ("Oxford-Pets", args.pets_cache)):
        if path and os.path.isfile(path):
            c = torch.load(path, map_location="cpu", weights_only=False)
            datasets[name] = (c, list(range(len(c["class_names"]))))
        elif path:
            print(f"[WARN] missing cache {path} -> skipping {name}")

    scale = float(primary.get("logit_scale", 100.0))
    val_sampler = EpisodicFeatureSampler(primary["image_features"].float(),
                                         primary["image_labels"],
                                         primary["text_prototypes"].float(),
                                         val_cls, U=args.U)
    tip_a, tip_b = tune_tip_adapter(val_sampler, scale, args.tune_episodes,
                                    min(args.C, len(val_cls)), device)

    # ── A. main table ─────────────────────────────────────────────────
    all_res = {}
    for ds, (cache, pool) in datasets.items():
        print(f"\n== {ds} ({len(pool)} classes in pool) ==")
        feats = cache["image_features"].float()
        bank = cache["text_prototypes"].float()
        single = cache.get("single_text_prototypes")
        sampler = EpisodicFeatureSampler(feats, cache["image_labels"], bank, pool, U=args.U)
        C = min(args.C, len(pool))
        ds_scale = float(cache.get("logit_scale", scale))
        res = {m: {} for m in METHOD_ORDER}
        for k in K_SHOTS:
            preds = {
                "Zero-Shot SigLIP": lambda ep: zeroshot_logits(ep, ds_scale),
                "Tip-Adapter": lambda ep: tip_adapter_logits(ep, ds_scale, tip_a, tip_b),
            }
            for label, (model, uta) in models.items():
                needs_shots = not model.use_text
                preds[label] = None if (needs_shots and k == 0) else \
                    model_predictor(model, uta, needs_shots=needs_shots)
            if "Tether-SSL (Full)" in models and single is not None:
                m, uta = models["Tether-SSL (Full)"]
                preds["Tether-SSL (Single-Prompt Text)"] = model_predictor(
                    m, uta, text_bank=single.float().to(device))
            accs = eval_paired(preds, sampler, stable_seed("test", ds, k), args.n_episodes,
                               C, k, device, use_amp)
            for name, a in accs.items():
                res[name][k] = mean_ci(a)
                if a is not None:
                    print(f"  k={k} {name:34s} {res[name][k][0]*100:6.2f} ± {res[name][k][1]*100:.2f}")
        all_res[ds] = {m: v for m, v in res.items() if v}
        if single is None and ds == "ImageNet-100":
            print("  [note] cache has no single_text_prototypes -> run cache_siglip.py --text_only")

    # ── B. unlabelled-context scaling (ImageNet-100 test) ─────────────
    print("\n== Unlabelled-context scaling ==")
    test_sampler = EpisodicFeatureSampler(primary["image_features"].float(), primary["image_labels"],
                                          primary["text_prototypes"].float(), test_cls, U=args.U)
    C = min(args.C, len(test_cls))
    scaling = {}
    n_sc = min(args.n_episodes, 200)
    for k in (0, 1):
        for U in args.U_sweep:
            preds = {"Zero-Shot SigLIP": lambda ep: zeroshot_logits(ep, scale),
                     "Tip-Adapter": lambda ep: tip_adapter_logits(ep, scale, tip_a, tip_b)}
            if "Tether-SSL (Full)" in models:
                preds["Tether-SSL (Full)"] = model_predictor(*models["Tether-SSL (Full)"])
            if "Unimodal IC-SSL" in models and k > 0:
                preds["Unimodal IC-SSL"] = model_predictor(*models["Unimodal IC-SSL"], needs_shots=True)
            accs = eval_paired(preds, test_sampler, stable_seed("scaling", k, U), n_sc,
                               C, k, device, use_amp, U=U)
            for name, a in accs.items():
                scaling.setdefault(name, {}).setdefault(k, {})[U] = mean_ci(a)
            print(f"  k={k} U={U}: " + ", ".join(
                f"{n}={scaling[n][k][U][0]*100:.1f}" for n in accs))
    plot_unlabeled_scaling(scaling, args.U_sweep, assets / "unlabeled_scaling.png")

    setup = {"C": C, "U": args.U, "n_episodes": args.n_episodes,
             "Tip-Adapter (tuned on 10 val classes)": f"alpha={tip_a}, beta={tip_b}, "
                                                     f"text logit scale={scale:.1f}",
             "test classes": [primary["class_names"][i] for i in test_cls]}

    # ── C. attention figure + diagnostics, D. failures ────────────────
    if "Tether-SSL (Full)" in models:
        model, uta = models["Tether-SSL (Full)"]
        setup["learned sigma(alpha_txt)"] = round(model.text_confidence(), 4)
        print("\n== Cross-modal attention ==")
        plot_cross_modal_attention(model, test_sampler, primary["class_names"], device,
                                   assets / "cross_modal_attention.png")
        for k in (0, 1):
            hit, mass = anchor_hit_rate(model, test_sampler, stable_seed("anchor", k), 200, C, k, device)
            setup[f"anchor hit-rate k={k}"] = (f"{hit*100:.1f}% of queries attend most to their own "
                                               f"class text anchor (chance {100/C:.0f}%); "
                                               f"{mass*100:.1f}% of layer-1 attention mass on text anchors")
            print(f"  k={k}: {setup[f'anchor hit-rate k={k}']}")
        print("\n== Failure cases ==")
        fails = collect_failures(model, uta, test_sampler, primary, stable_seed("fail"),
                                 args.n_episodes, C, 1, device)
        with open(results / "failure_cases.json", "w", encoding="utf-8") as f:
            json.dump(fails, f, indent=2)
        print(f"  -> {results / 'failure_cases.json'}")

    # ── E. write-up ───────────────────────────────────────────────────
    write_summary(all_res, setup, results / "summary.md")

    def _ser(r):
        return {ds: {m: {str(k): v for k, v in d.items()} for m, d in res.items()}
                for ds, res in r.items()}
    with open(results / "results.json", "w", encoding="utf-8") as f:
        json.dump({"main": _ser(all_res),
                   "scaling": {m: {str(k): {str(u): v for u, v in d.items()} for k, d in kd.items()}
                               for m, kd in scaling.items()},
                   "setup": setup}, f, indent=2)
    print("\n✓ Benchmark complete.")


def parse_args():
    p = argparse.ArgumentParser(description="Tether-SSL evaluation, baselines and plots.")
    p.add_argument("--cache_path", required=True, help="ImageNet-100 cache")
    p.add_argument("--eurosat_cache", default=None)
    p.add_argument("--pets_cache", default=None)
    p.add_argument("--ckpt_dir", default="checkpoints")
    p.add_argument("--n_episodes", type=int, default=500)
    p.add_argument("--tune_episodes", type=int, default=200)
    p.add_argument("--C", type=int, default=10)
    p.add_argument("--U", type=int, default=80)
    p.add_argument("--U_sweep", type=int, nargs="+", default=[5, 10, 25, 50, 80])
    p.add_argument("--n_val_classes", type=int, default=10)
    p.add_argument("--split_seed", type=int, default=42)
    p.add_argument("--assets_dir", default="assets")
    p.add_argument("--results_dir", default="results")
    p.add_argument("--no_amp", action="store_true")
    return p.parse_args()


if __name__ == "__main__":
    main()
