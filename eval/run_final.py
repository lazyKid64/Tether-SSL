"""
THE ONE-TIME FROZEN-TEST EVALUATION (PREREGISTRATION.md §5, §7).

Refuses to run unless HEAD carries the git tag `v4-final` and tracked files are clean
(eval/guard.py). Evaluates, on Caltech101, StanfordCars, FGVCAircraft, SUN397 and UCF101:
  every expert, the uniform mixture, CV-argmax, the v3 rule, v3 learned, Tether v4 (the
  LOSO-selected configuration) and the v4 diagnostics, all on identical stored episodes.

Cells (fixed in PREREGISTRATION.md §9 before this run):
  primary    k in {1, 2, 4}, 500 episodes per (dataset, k)            -> hypotheses H1-H3
  secondary  k in {0, 8, 16}, 200 episodes per (dataset, k)           -> H4 + secondary tables
  realistic  k = 4, 200 episodes: Dirichlet(2) queries, 25%-of-classes subset (U <= 1000),
             natural queries with U in {16, 64, 256}                   -> secondary only
Every cell is written to <out_dir>/raw/ as soon as it is done (resumable; shardable with
--datasets / --part across GPUs or sessions). The report needs only numpy, so it can be rebuilt
anywhere from the raw files:  python eval/run_final.py --out_dir <dir> --report_only
"""

import argparse
import json
import os
import sys
import time
from pathlib import Path

import numpy as np

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from eval.guard import FROZEN_TEST, check_evaluation_allowed  # noqa: E402
from eval.harness import (average_ranks, bank_digest, friedman, holm, load_bank, make_realistic_bank,  # noqa: E402
                          mean_ci, paired_bootstrap, save_bank, stable_seed, win_tie_loss, get_or_make_bank)
from eval.run_dev import BOUND, EXPERT_KEYS, LABEL, METHODS, V4_METHODS  # noqa: E402

PRIMARY_K, SECONDARY_K = [1, 2, 4], [0, 8, 16]
N_PRIMARY, N_SECONDARY, N_REAL = 500, 200, 200
REAL_K = 4
REALISTIC = {"dirichlet2": ("dirichlet", 1000), "subset25": ("subset", 1000),
             "U16": ("natural", 16), "U64": ("natural", 64), "U256": ("natural", 256)}
PRIMARY_REFS = {"H1": "lpp", "H2": "cv_argmax", "H3": "zs"}
DNAME = {"caltech101": "Caltech101", "stanford_cars": "StanfordCars", "fgvc_aircraft": "FGVCAircraft",
         "sun397": "SUN397", "ucf101": "UCF101"}
ALL_METHODS = METHODS + V4_METHODS


# --------------------------------------------------------------------------- #
def cells_for(part):
    out = []
    if part in ("primary", "all"):
        out += [("main", k, None) for k in PRIMARY_K]
    if part in ("secondary", "all"):
        out += [("main", k, None) for k in SECONDARY_K]
    if part in ("realistic", "all"):
        out += [("real", REAL_K, name) for name in REALISTIC]
    return out


def evaluate(args):
    import torch
    from data.episodes import ensure_split
    from eval.guard import load_eval_cache
    from eval.run_dev import run_cell, run_cell_v4
    from models.tether_v3 import ExpertController, RuleSelector
    from models.tether_v4 import load_v4

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    ctrl = ExpertController().to(device)
    ctrl.load_state_dict(ck["controller"])
    ctrl.eval()
    uniform = ExpertController().to(device).eval()
    rule = RuleSelector(**ck["rule"])
    hp = ck["hp"]
    c4, p4, cfg4, ck4 = load_v4(args.ckpt_v4, device)
    v4 = (c4, p4, cfg4)
    out = Path(args.out_dir)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    (out / "episodes").mkdir(parents=True, exist_ok=True)
    meta = {"v3_ckpt": str(args.ckpt), "v4_ckpt": str(args.ckpt_v4), "v4_cfg": cfg4,
            "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"}
    (out / f"run_meta_{os.getpid()}.json").write_text(json.dumps(meta, indent=1))

    with torch.no_grad():
        for ds in args.datasets:
            check_evaluation_allowed(ds)
            cache = load_eval_cache(Path(args.cache_dir) / f"{ds}_siglip.pt")
            pool = list(range(len(cache["class_names"])))
            split = ensure_split(cache).numpy()
            labels = cache["image_labels"].numpy()
            s = float(cache.get("logit_scale", 100.0))
            for kind, k, name in cells_for(args.part):
                tag = f"{ds}_k{k}" if kind == "main" else f"{ds}_k{k}_{name}"
                bpath = str(out / "episodes" / f"{tag}.npz")
                if kind == "main":
                    n = N_PRIMARY if k in PRIMARY_K else N_SECONDARY
                    bank = get_or_make_bank(bpath, labels, split, pool, k, 1000, n, stable_seed("v4", ds, k))
                else:
                    mode, U = REALISTIC[name]
                    if os.path.isfile(bpath):
                        bank = load_bank(bpath)
                    else:
                        bank = make_realistic_bank(labels, split, pool, k, U, N_REAL,
                                                   stable_seed("v4-real", ds, name), mode)
                        save_bank(bank, bpath)
                dig = bank_digest(bank)
                raw = out / "raw" / f"{tag}.json"
                if raw.is_file() and json.loads(raw.read_text()).get("digest") == dig:
                    print(f"[done] {tag}")
                    continue
                t0 = time.time()
                acc, w = run_cell(cache, bank, ctrl, uniform, rule, hp, s, device)
                acc4, extra = run_cell_v4(cache, bank, v4, hp, s, device)
                acc.update(acc4)
                rec = {"dataset": ds, "k": k, "kind": kind, "setting": name or "natural", "digest": dig,
                       "C": len(pool), "U": bank["U"], "n": int(bank["shots"].shape[0]),
                       "seconds": time.time() - t0, "weights_mean": w, "acc": acc, **extra}
                raw.write_text(json.dumps(rec))
                m = {x: 100 * float(np.mean(v)) for x, v in acc.items()}
                print(f"[{tag}] {rec['seconds'] / 60:.1f} min | v4={m['v4']:.2f} lpp={m['lpp']:.2f} "
                      f"cv_argmax={m['cv_argmax']:.2f} zs={m['zs']:.2f} uniform={m['uniform']:.2f} "
                      f"v3={m['v3_learned']:.2f} | oracle={m[BOUND]:.2f}", flush=True)


# --------------------------------------------------------------------------- #
def load_raw(out_dir):
    main, real = {}, {}
    for p in sorted(Path(out_dir, "raw").glob("*.json")):
        r = json.loads(p.read_text())
        if r.get("kind", "main") == "main":
            main[(r["dataset"], int(r["k"]))] = r
        else:
            real[(r["dataset"], r["setting"])] = r
    return main, real


def best_expert(r):
    return max(EXPERT_KEYS, key=lambda e: np.mean(r["acc"][e]))


def report(out_dir, n_boot=10000):
    main, real = load_raw(out_dir)
    if not main:
        raise SystemExit(f"no results in {out_dir}/raw")
    dsets = [d for d in FROZEN_TEST if any(c[0] == d for c in main)]
    ks = sorted({c[1] for c in main})
    full_k = [k for k in ks if all((d, k) in main for d in dsets)]
    methods = [m for m in ALL_METHODS if all(m in c["acc"] for c in main.values())]
    complete = len(dsets) == len(FROZEN_TEST) and all(k in full_k for k in PRIMARY_K + SECONDARY_K)
    md = ["# Tether-SSL v4: FROZEN-TEST results (one-time run)", "",
          "Datasets never used for any design decision: " + ", ".join(DNAME[d] for d in dsets) + ".",
          "Run from the git tag `v4-final`; protocol and hypotheses fixed in PREREGISTRATION.md before this run.",
          "" if complete else "**INCOMPLETE: not every pre-registered cell is present yet.**", ""]

    # ---- primary hypotheses -------------------------------------------------------
    md += ["## Primary hypotheses (pre-registered, Holm-corrected over 9 tests)", "",
           "Pooled over the FROZEN-TEST datasets (equal weight), paired dataset-stratified bootstrap "
           f"({n_boot} resamples), two-sided.", "",
           "| Hypothesis | k | Tether v4 − reference (points) | 95% CI | p | p (Holm) | verdict |",
           "|---|---|---|---|---|---|---|"]
    tests = []
    for h, ref in PRIMARY_REFS.items():
        for k in PRIMARY_K:
            if k not in full_k:
                continue
            a = [np.asarray(main[(d, k)]["acc"]["v4"]) for d in dsets]
            b = [np.asarray(main[(d, k)]["acc"][ref]) for d in dsets]
            tests.append((h, ref, k, paired_bootstrap(a, b, n_boot=n_boot, seed=stable_seed("final", h, k))))
    adj = holm([t[3]["p"] for t in tests]) if tests else []
    for (h, ref, k, r), pa in zip(tests, adj):
        verdict = "supported" if (r["mean"] > 0 and pa < 0.05) else (
            "reversed" if (r["mean"] < 0 and pa < 0.05) else "not supported")
        md.append(f"| {h}: v4 > {LABEL[ref]} | {k} | {100 * r['mean']:+.2f} | "
                  f"[{100 * r['lo']:+.2f}, {100 * r['hi']:+.2f}] | {r['p']:.4f} | {pa:.4f} | **{verdict}** |")
    md.append("")

    # ---- H4 safety ----------------------------------------------------------------------
    viol = []
    for (d, k), r in sorted(main.items()):
        if k >= 1:
            be = best_expert(r)
            gap = np.mean(r["acc"]["v4"]) - np.mean(r["acc"][be])
            if gap < -0.02:
                viol.append(f"{DNAME[d]} k={k}: {100 * gap:+.2f} vs {LABEL[be]}")
    md += ["## H4 (safety): no cell with k ≥ 1 where v4 is more than 2.0 points below that cell's best expert", "",
           f"**{'Holds' if not viol else 'Violated'}**" + (" — no violations." if not viol else
                                                            f" in {len(viol)} cell(s): " + "; ".join(viol)), ""]

    # ---- averages --------------------------------------------------------------------
    rows = methods + [BOUND]
    md += ["## Average over FROZEN-TEST datasets (%)", "", "Mean of per-dataset means; dataset-stratified 95% CI.", "",
           "| Method | " + " | ".join(f"k={k}" for k in full_k) + " |", "|---|" + "---|" * len(full_k)]
    for m in rows:
        cs = []
        for k in full_k:
            strata = [np.asarray(main[(d, k)]["acc"][m]) for d in dsets]
            r = paired_bootstrap(strata, [np.zeros_like(x) for x in strata], n_boot=n_boot,
                                 seed=stable_seed("favg", m, k))
            cs.append(f"{100 * r['mean']:.2f} [{100 * r['lo']:.2f}, {100 * r['hi']:.2f}]")
        md.append(f"| {LABEL[m]} | " + " | ".join(cs) + " |")
    md.append("")

    # ---- win / tie / loss + ranks ---------------------------------------------------
    md += ["## Win / tie / loss of Tether v4 over all (dataset, k) cells", "", "Tie = paired 95% CI contains 0.", "",
           "| Versus | win | tie | loss |", "|---|---|---|---|"]
    for ref in ["best_single"] + [m for m in methods if m != "v4"]:
        res = []
        for (d, k), r in sorted(main.items()):
            other = best_expert(r) if ref == "best_single" else ref
            res.append(paired_bootstrap(np.asarray(r["acc"]["v4"]), np.asarray(r["acc"][other]),
                                        n_boot=n_boot, seed=stable_seed("fwtl", d, k, ref)))
        w, t, l = win_tie_loss(res)
        md.append(f"| {'best single expert (per cell, test-label choice)' if ref == 'best_single' else LABEL[ref]} "
                  f"| {w} | {t} | {l} |")
    keys = sorted(main)
    table = [[np.mean(main[c]["acc"][m]) for m in methods] for c in keys]
    ranks = average_ranks(table)
    stat, p = friedman(table)
    md += ["", f"Average rank over {len(keys)} cells (1 = best); Friedman χ² = {stat:.2f}, p = {p:.2e}.", "",
           "| Method | average rank |", "|---|---|"]
    md += [f"| {LABEL[m]} | {rk:.2f} |" for m, rk in sorted(zip(methods, ranks), key=lambda t: t[1])]
    md.append("")

    # ---- per dataset ------------------------------------------------------------------
    for d in dsets:
        dk = [k for k in ks if (d, k) in main]
        r0 = main[(d, dk[0])]
        md += [f"## {DNAME[d]} (C = {r0['C']}, U = {r0['U']})", "",
               "| Method | " + " | ".join(f"k={k} (n={main[(d, k)]['n']})" for k in dk) + " |",
               "|---|" + "---|" * len(dk)]
        for m in rows:
            cs = []
            for k in dk:
                mu, lo, hi = mean_ci(main[(d, k)]["acc"][m], n_boot=n_boot, seed=stable_seed("fci", d, k, m))
                cs.append(f"{100 * mu:.2f} [{100 * lo:.2f}, {100 * hi:.2f}]")
            md.append(f"| {LABEL[m]} | " + " | ".join(cs) + " |")
        md.append("")

    # ---- realistic ----------------------------------------------------------------------
    if real:
        show = ["v4", "uniform", "cv_argmax", "lpp", "lp", "tc", "zs", "v3_learned"]
        md += [f"## Realistic transductive settings (secondary, k = {REAL_K}, {N_REAL} episodes)", "",
               "Mean over the datasets that have the setting; per-dataset values in the raw files.", "",
               "| Setting | " + " | ".join(LABEL[m] for m in show) + " | v4 − best expert |",
               "|---|" + "---|" * (len(show) + 1)]
        for name in REALISTIC:
            rs = [real[(d, name)] for d in dsets if (d, name) in real]
            if not rs:
                continue
            vals = [np.mean([np.mean(r["acc"][m]) for r in rs]) for m in show]
            gap = np.mean([np.mean(r["acc"]["v4"]) - np.mean(r["acc"][best_expert(r)]) for r in rs])
            md.append(f"| {name} ({len(rs)} ds) | " + " | ".join(f"{100 * v:.2f}" for v in vals) +
                      f" | {100 * gap:+.2f} |")
        md.append("")

    # ---- provenance ---------------------------------------------------------------------
    md += ["## Episode banks (SHA-256) and run time", "", "| cell | episodes | seconds | digest |", "|---|---|---|---|"]
    for (d, k), r in sorted(main.items()):
        md.append(f"| {d} k={k} | {r['n']} | {r['seconds']:.0f} | `{r['digest'][:16]}…` |")
    for (d, name), r in sorted(real.items()):
        md.append(f"| {d} k={r['k']} {name} | {r['n']} | {r['seconds']:.0f} | `{r['digest'][:16]}…` |")
    md.append("")
    Path(out_dir, "final_report.md").write_text("\n".join(md), encoding="utf-8")
    summary = {f"{d}|{k}": {m: float(np.mean(r["acc"][m])) for m in rows} for (d, k), r in main.items()}
    summary.update({f"{d}|real|{n}": {m: float(np.mean(r["acc"][m])) for m in rows if m in r["acc"]}
                    for (d, n), r in real.items()})
    Path(out_dir, "final_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"✓ wrote {Path(out_dir, 'final_report.md')}")


def main():
    p = argparse.ArgumentParser(description="one-time FROZEN-TEST evaluation (requires tag v4-final)")
    p.add_argument("--cache_dir")
    p.add_argument("--ckpt", default=os.path.join(_ROOT, "checkpoints", "tether_v3.pt"))
    p.add_argument("--ckpt_v4", default=os.path.join(_ROOT, "checkpoints", "tether_v4.pt"))
    p.add_argument("--datasets", nargs="+", default=list(FROZEN_TEST))
    p.add_argument("--part", choices=["primary", "secondary", "realistic", "all"], default="all")
    p.add_argument("--out_dir", default="/kaggle/working/results_final_v4")
    p.add_argument("--n_boot", type=int, default=10000)
    p.add_argument("--report_only", action="store_true")
    p.add_argument("--no_report", action="store_true")
    a = p.parse_args()
    bad = [d for d in a.datasets if d not in FROZEN_TEST]
    if bad:
        p.error(f"run_final.py evaluates FROZEN-TEST datasets only; got {bad}")
    if not a.report_only:
        if not a.cache_dir:
            p.error("--cache_dir is required")
        for d in a.datasets:                       # fail fast, before any GPU work
            check_evaluation_allowed(d)
        evaluate(a)
    if not a.no_report:
        report(a.out_dir, a.n_boot)


if __name__ == "__main__":
    main()
