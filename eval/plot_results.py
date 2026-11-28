"""
Redraw the README figures from results/final_results.md (no GPU, no caches needed).

    python eval/plot_results.py --results results/final_results.md --assets assets

Figures
    average_accuracy_vs_shots.png  mean accuracy over the 6 datasets vs k; the five experts are
                                   recessive grey with direct labels, Tether-SSL is highlighted
    gain_over_best_expert.png      Tether-SSL (learned) minus the best single expert, per
                                   dataset and k (diverging blue/red, values printed in cells)
    controller_weights.png         mean mixture weight per dataset at k = 0 and k = 4
"""

import argparse
import re
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402

EXPERTS = ["Zero-Shot SigLIP", "Label Propagation (ZLaP-style)", "Tip-Adapter", "LP++ (re-impl.)",
           "TransCLIP (re-impl.)"]
SHORT = {"Zero-Shot SigLIP": "Zero-shot", "Label Propagation (ZLaP-style)": "Label propagation",
         "Tip-Adapter": "Tip-Adapter", "LP++ (re-impl.)": "LP++", "TransCLIP (re-impl.)": "TransCLIP"}
LEARNED, RULE = "Tether-SSL (learned)", "Tether-SSL (rule)"            # row names in the results file
BOUND = "Upper bound: best expert per dataset"
K = [0, 1, 2, 4]
# reference categorical palette (validated: blue / orange / aqua), recessive inks
BLUE, ORANGE, AQUA, YELLOW = "#257de0", "#f47230", "#00b894", "#f2a600"
INK, INK2, GRID, MID = "#191919", "#666666", "#e6e6e6", "#efefef"
RED = "#ec4647"


def parse(md_path):
    """{section title: {row name: [values per k]}} for every markdown table in the file."""
    tables, title = {}, None
    for line in Path(md_path).read_text(encoding="utf-8").splitlines():
        if line.startswith("## "):
            title = line[3:].strip()
            tables[title] = {}
        elif line.startswith("| ") and title and not line.startswith("| Method") and not line.startswith("|---") \
                and not line.startswith("| Dataset"):
            cells = [c.strip() for c in line.strip().strip("|").split("|")]
            vals = [float(re.sub(r"[*]", "", c).split("±")[0]) for c in cells[1:] if re.search(r"\d", c)]
            tables[title][cells[0]] = vals
    return tables


def weights_table(md_path):
    rows, on = [], False
    for line in Path(md_path).read_text(encoding="utf-8").splitlines():
        if line.startswith("## Mean controller weights"):
            on = True
        elif line.startswith("## "):
            on = False
        elif on and line.startswith("| ") and not line.startswith("| Dataset"):
            c = [x.strip() for x in line.strip().strip("|").split("|")]
            rows.append((c[0], int(c[1]), [float(x) for x in c[2:7]]))
    return rows


def style(ax):
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color(INK2)
        ax.spines[s].set_linewidth(0.8)
    ax.tick_params(colors=INK2, labelsize=9)
    ax.grid(axis="y", color=GRID, lw=0.8)
    ax.set_axisbelow(True)


def fig_average(tables, out):
    avg = tables["Average accuracy over all datasets (%)"]
    fig, ax = plt.subplots(figsize=(8.2, 5))
    style(ax)
    greys = ["#9c9c9c", "#7a7a7a", "#b5b5b5", "#5c5c5c", "#8a8a8a"]
    markers = ["o", "s", "^", "D", "v"]
    # end-of-line labels, spread so close lines do not collide (label y, line y)
    ends = sorted([(avg[e][-1], SHORT[e], False) for e in EXPERTS]
                  + [(avg[RULE][-1], "Tether-SSL (rule)", True), (avg[LEARNED][-1], "Tether-SSL (learned)", True)],
                  reverse=True)
    label_y, prev = {}, None
    for y, name, _ in ends:
        y_lab = y if prev is None else min(y, prev - 0.42)
        label_y[name], prev = y_lab, y_lab
    for e, g, m in zip(EXPERTS, greys, markers):
        ax.plot(K, avg[e], color=g, lw=1.6, marker=m, ms=5)
    for y, name, bold in ends:
        ax.annotate(name, (K[-1], y), xytext=(K[-1] + 0.15, label_y[name]), textcoords="data", va="center",
                    fontsize=9 if bold else 8.5, color=INK if bold else INK2,
                    fontweight="bold" if bold else "normal",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6) if abs(label_y[name] - y) > 0.1 else None)
    ax.plot(K, avg[BOUND], color=INK2, lw=1.2, ls=":")
    ax.annotate("best expert per dataset\n(upper bound, uses test labels)", (K[-1], avg[BOUND][-1]),
                xytext=(8, 0), textcoords="offset points", va="center", fontsize=8, color=INK2)
    ax.plot(K, avg[RULE], color=ORANGE, lw=2, ls="--", marker="s", ms=6)
    ax.plot(K, avg[LEARNED], color=BLUE, lw=2.6, marker="o", ms=8, markeredgecolor="white", markeredgewidth=1.5)
    i2 = K.index(2)
    ax.annotate(f"{avg[LEARNED][i2]:.2f}", (2, avg[LEARNED][i2]), xytext=(8, -14), textcoords="offset points",
                ha="left", fontsize=8.5, color=BLUE, fontweight="bold")
    ax.set_xticks(K)
    ax.set_xlim(-0.2, 5.6)
    ax.set_xlabel("labelled shots per class (k)", color=INK, fontsize=10)
    ax.set_ylabel("accuracy, mean over 6 datasets (%)", color=INK, fontsize=10)
    ax.set_title("Average accuracy vs. number of shots", loc="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out / "average_accuracy_vs_shots.png", dpi=200)
    plt.close(fig)


def fig_gain(tables, out):
    names = [t for t in tables if "(C =" in t]
    rows, labels = [], []
    for t in names:
        tb = tables[t]
        rows.append([tb[LEARNED][i] - max(tb[e][i] for e in EXPERTS) for i in range(len(K))])
        labels.append(t.split(" (")[0])
    d = np.array(rows)
    lim = 4.0
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list("div", [RED, MID, BLUE])
    fig, ax = plt.subplots(figsize=(6.6, 4.4))
    ax.imshow(np.clip(d, -lim, lim), cmap=cmap, vmin=-lim, vmax=lim, aspect="auto")
    for i in range(d.shape[0]):
        for j in range(d.shape[1]):
            v = d[i, j]
            ax.text(j, i, f"{v:+.2f}", ha="center", va="center", fontsize=9.5,
                    color="white" if abs(v) > 2.5 else INK)
    ax.set_xticks(range(len(K)), [f"k = {k}" for k in K])
    ax.set_yticks(range(len(labels)), labels)
    ax.tick_params(length=0, colors=INK, labelsize=9.5)
    for s in ax.spines.values():
        s.set_visible(False)
    ax.set_xticks(np.arange(-.5, len(K)), minor=True)
    ax.set_yticks(np.arange(-.5, len(labels)), minor=True)
    ax.grid(which="minor", color="white", lw=2)
    ax.tick_params(which="minor", length=0)
    ax.set_title("Tether-SSL (learned) minus the best single expert (points)\n"
                 "blue = better, red = worse; colour saturates at ±4", loc="left", fontsize=10.5, color=INK)
    fig.tight_layout()
    fig.savefig(out / "gain_over_best_expert.png", dpi=200)
    plt.close(fig)


def fig_weights(rows, out):
    ds = list(dict.fromkeys(r[0].split(" (")[0] for r in rows))
    get = {(r[0].split(" (")[0], r[1]): r[2] for r in rows}
    # columns in the file: zs, lp, tip, lpp, tc
    parts = [("LP++", 3, AQUA), ("TransCLIP", 4, YELLOW), ("Label propagation", 1, BLUE),
             ("zero-shot + Tip-Adapter", None, "#b5b5b5")]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.2), sharey=True)
    for ax, k in zip(axes, (0, 4)):
        style(ax)
        ax.grid(False)
        bottom = np.zeros(len(ds))
        for name, col, colour in parts:
            vals = np.array([(get[(d, k)][0] + get[(d, k)][2]) if col is None else get[(d, k)][col] for d in ds])
            ax.bar(range(len(ds)), vals, bottom=bottom, color=colour, width=0.7, edgecolor="white", linewidth=2,
                   label=name)
            for i, v in enumerate(vals):
                if v >= 0.12:
                    ax.text(i, bottom[i] + v / 2, f"{v:.2f}", ha="center", va="center", fontsize=8, color=INK)
            bottom += vals
        ax.set_xticks(range(len(ds)), ds, rotation=35, ha="right", rotation_mode="anchor")
        ax.set_title(f"k = {k}", loc="left", fontsize=11, color=INK)
        ax.set_ylim(0, 1.0)
    axes[0].set_ylabel("mean mixture weight", color=INK)
    axes[1].legend(loc="upper left", bbox_to_anchor=(1.01, 1.0), frameon=False, fontsize=9)
    fig.suptitle("Where the controller puts its weight", x=0.01, ha="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out / "controller_weights.png", dpi=200)
    plt.close(fig)


def fig_final(summary_path, out):
    """Average accuracy over the five FROZEN-TEST datasets vs k (results/final_v4/final_summary.json)."""
    import json
    S = json.loads(Path(summary_path).read_text())
    main = {tuple(k.split("|")): v for k, v in S.items() if "real" not in k}
    ks = sorted({int(k) for _, k in main})
    ds = sorted({d for d, _ in main})
    series = [("zs", "Zero-shot", "#b5b5b5", "-", "o"), ("lpp", "LP++", "#8a8a8a", "-", "D"),
              ("tc", "TransCLIP", "#5c5c5c", "-", "v"), ("uniform", "Uniform mixture", "#7a7a7a", ":", "s"),
              ("v3_learned", "Tether-SSL, statistics controller", ORANGE, "--", "s"),
              ("v4", "Tether-SSL, evidence controller", BLUE, "-", "o")]
    fig, ax = plt.subplots(figsize=(8.2, 5))
    style(ax)
    xs = list(range(len(ks)))
    ends = []
    for key, name, colour, ls, mk in series:
        ys = [sum(main[(d, str(k))][key] for d in ds) / len(ds) * 100 for k in ks]
        bold = key in ("v4", "v3_learned")
        ax.plot(xs, ys, color=colour, ls=ls, lw=2.6 if key == "v4" else (2 if bold else 1.5), marker=mk,
                ms=7 if bold else 5, markeredgecolor="white" if key == "v4" else colour)
        ends.append((ys[-1], name, bold))
    prev = None
    for y, name, bold in sorted(ends, reverse=True):              # spread end labels, top to bottom
        y_lab = y if prev is None else min(y, prev - 0.38)
        prev = y_lab
        ax.annotate(name, (xs[-1], y), xytext=(xs[-1] + 0.15, y_lab), textcoords="data", va="center",
                    fontsize=9 if bold else 8.5, color=INK if bold else INK2,
                    fontweight="bold" if bold else "normal",
                    arrowprops=dict(arrowstyle="-", color=INK2, lw=0.6) if abs(y_lab - y) > 0.1 else None)
    ax.set_xticks(xs, [str(k) for k in ks])
    ax.set_xlim(-0.2, len(ks) + 1.9)
    ax.set_xlabel("labelled shots per class (k)", color=INK, fontsize=10)
    ax.set_ylabel("accuracy, mean over 5 unseen datasets (%)", color=INK, fontsize=10)
    ax.set_title("Pre-registered test on five unseen datasets", loc="left", fontsize=12, color=INK)
    fig.tight_layout()
    fig.savefig(out / "frozen_test_accuracy.png", dpi=200)
    plt.close(fig)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--results", default="results/final_results.md")
    p.add_argument("--final", default="results/final_v4/final_summary.json")
    p.add_argument("--assets", default="assets")
    a = p.parse_args()
    out = Path(a.assets)
    out.mkdir(parents=True, exist_ok=True)
    tables = parse(a.results)
    fig_average(tables, out)
    fig_gain(tables, out)
    fig_weights(weights_table(a.results), out)
    if Path(a.final).is_file():
        fig_final(a.final, out)
    print(f"✓ figures written to {out}")


if __name__ == "__main__":
    main()
