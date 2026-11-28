"""
v4 Phase 2: re-evaluate v3 and every baseline on the six DEV datasets with the v4 harness
(PREREGISTRATION.md §4): stored episode banks (500 episodes per cell by default, shared by
all methods), k in {0, 1, 2, 4, 8, 16}, paired bootstrap CIs, win/tie/loss, average rank and
a Friedman test. DEV results are IN-SAMPLE (these datasets were inspected for v3) and are
labelled that way in the report.

The run is resumable: every (dataset, k) cell is written to <out_dir>/raw/ as soon as it
finishes and is skipped on the next run, so a Kaggle time-out loses at most one cell. Use
--datasets to split the work over two GPUs (two processes, same --out_dir).

    python -u eval/run_dev.py --cache_dir <caches> --ckpt <tether_v3.pt> --out_dir results_dev
    python -u eval/run_dev.py --out_dir results_dev --report_only      # rebuild the report

FROZEN-TEST datasets are refused by eval/guard.py unless HEAD is tagged v4-final.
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

from eval.guard import DEV, check_evaluation_allowed  # noqa: E402
from eval.harness import (average_ranks, bank_digest, friedman, get_or_make_bank, holm,  # noqa: E402
                          mean_ci, paired_bootstrap, stable_seed, win_tie_loss)

EXPERT_KEYS = ["zs", "lp", "tip", "lpp", "tc"]
METHODS = EXPERT_KEYS + ["uniform", "cv_argmax", "v3_rule", "v3_learned"]
V4_METHODS = ["v4", "v4_no_gate", "v4_no_fallback", "v4_soft_only", "v4_gate_on", "v4_fallback_on"]
BOUND = "oracle_episode"
LABEL = {"zs": "Zero-Shot SigLIP", "lp": "Label Propagation (ZLaP-style)", "tip": "Tip-Adapter",
         "lpp": "LP++ (re-impl.)", "tc": "TransCLIP (re-impl.)", "uniform": "Uniform mixture",
         "cv_argmax": "CV-argmax (no learning)", "v3_rule": "Tether v3 (rule)",
         "v3_learned": "Tether v3 (learned)", BOUND: "Upper bound: best expert per episode",
         "v4": "Tether v4", "v4_no_gate": "v4 without trust gate", "v4_no_fallback": "v4 without fallback",
         "v4_soft_only": "v4 without gate and fallback",
         "v4_gate_on": "v4 with trust gate forced on (z 1.0, cap 0.2, h 0.5)",
         "v4_fallback_on": "v4 with fallback forced on (delta 0.03)"}
DNAME = {"imagenet100": "ImageNet-100 (20 cl.)", "pets": "Oxford-Pets", "eurosat": "EuroSAT", "dtd": "DTD",
         "flowers": "Flowers-102", "food101": "Food-101"}
# v3 learned is compared against these (paired, per cell and pooled per k)
COMPARE = ["best_single", "lpp", "cv_argmax", "zs", "v3_rule"]
COMPARE_V4 = ["best_single", "lpp", "cv_argmax", "zs", "v3_learned"]


def cv_argmax_choice(f, FI):
    """Expert with the best 2-fold held-out-shot accuracy (zero-shot when CV is unavailable,
    i.e. k <= 1; ties go to zero-shot, then in EXPERT_KEYS order). No learning."""
    if f[FI["cv_avail"]] != 1.0:
        return "zs"
    gaps = {"zs": 0.0, "lp": f[FI["cv_gap_lp"]], "tip": f[FI["cv_gap_tip"]],
            "lpp": f[FI["cv_gap_lpp"]], "tc": f[FI["cv_gap_tc"]]}
    return max(gaps, key=gaps.get)


# --------------------------------------------------------------------------- #
# evaluation
# --------------------------------------------------------------------------- #
def run_cell(cache, bank, ctrl, uniform, rule, hp, s, device):
    import torch
    import torch.nn.functional as F
    from models.tether_v3 import FI, compute_episode

    feats_all = cache["image_features"].float()
    labels = cache["image_labels"].long()
    pool = torch.as_tensor(bank["pool"], dtype=torch.long)
    C = len(pool)
    remap = torch.full((int(labels.max()) + 1,), -1, dtype=torch.long)
    remap[pool] = torch.arange(C)
    T = cache["text_prototypes"].float()[pool].to(device)
    acc = {m: [] for m in METHODS + [BOUND]}
    wsum = torch.zeros(len(EXPERT_KEYS))
    for i in range(bank["shots"].shape[0]):
        s_idx = torch.as_tensor(bank["shots"][i], dtype=torch.long)
        q_idx = torch.as_tensor(bank["queries"][i], dtype=torch.long)
        q_idx = q_idx[q_idx >= 0]                                   # realistic banks pad with -1
        S = feats_all[s_idx].to(device)
        Ys = F.one_hot(remap[labels[s_idx]], C).float().to(device)
        X = feats_all[q_idx].to(device)
        y = remap[labels[q_idx]].to(device)
        assert int(y.min()) >= 0 and (len(s_idx) == 0 or int(remap[labels[s_idx]].min()) >= 0)
        scores, f, base = compute_episode(X, T, S, Ys, s, hp)
        a = {e: (scores[e].argmax(-1) == y).float().mean().item() for e in EXPERT_KEYS}
        logp, w = ctrl(f.to(device), base)
        a["v3_learned"] = (logp.argmax(-1) == y).float().mean().item()
        logp_u, _ = uniform(f.to(device), base)
        a["uniform"] = (logp_u.argmax(-1) == y).float().mean().item()
        fl = f.tolist()
        a["v3_rule"] = a[rule.choose(f.cpu())]
        a["cv_argmax"] = a[cv_argmax_choice(fl, FI)]
        a[BOUND] = max(a[e] for e in EXPERT_KEYS)
        for m in acc:
            acc[m].append(a[m])
        wsum += w.detach().float().cpu()
    return acc, (wsum / bank["shots"].shape[0]).tolist()


def run_cell_v4(cache, bank, v4, hp, s, device):
    """v4 and its ablations on the same stored episodes (experts + rotating CV recomputed)."""
    import torch
    import torch.nn.functional as F
    from models.tether_v4 import EXPERTS as V4E, episode_inputs, predict

    ctrl, prior, cfg = v4
    variants = {"v4": cfg, "v4_no_gate": {**cfg, "z_gate": None}, "v4_no_fallback": {**cfg, "delta": None},
                "v4_soft_only": {**cfg, "z_gate": None, "delta": None},
                # diagnostics: the pre-registered mechanisms switched on even if LOSO switched them off
                "v4_gate_on": {**cfg, "z_gate": 1.0, "w_cap": 0.2, "h_min": 0.5},
                "v4_fallback_on": {**cfg, "delta": 0.03}}
    feats_all = cache["image_features"].float()
    labels = cache["image_labels"].long()
    pool = torch.as_tensor(bank["pool"], dtype=torch.long)
    C = len(pool)
    remap = torch.full((int(labels.max()) + 1,), -1, dtype=torch.long)
    remap[pool] = torch.arange(C)
    T = cache["text_prototypes"].float()[pool].to(device)
    acc = {m: [] for m in variants}
    wsum, n_gated, n_fb = torch.zeros(len(V4E)), 0, 0
    for i in range(bank["shots"].shape[0]):
        s_idx = torch.as_tensor(bank["shots"][i], dtype=torch.long)
        q_idx = torch.as_tensor(bank["queries"][i], dtype=torch.long)
        q_idx = q_idx[q_idx >= 0]                                   # realistic banks pad with -1
        S = feats_all[s_idx].to(device)
        Ys = F.one_hot(remap[labels[s_idx]], C).float().to(device)
        X = feats_all[q_idx].to(device)
        y = remap[labels[q_idx]].to(device)
        inp = episode_inputs(X, T, S, Ys, s, hp)
        for name, c in variants.items():
            logp, w, info = predict(inp, ctrl, prior, c)
            acc[name].append((logp.argmax(-1) == y).float().mean().item())
            if name == "v4":
                wsum += w
                n_gated += bool(info["gated"])
                n_fb += info["fallback"]
    n = bank["shots"].shape[0]
    return acc, {"weights_mean_v4": (wsum / n).tolist(), "gate_rate": n_gated / n, "fallback_rate": n_fb / n}


def evaluate(args):
    import torch
    from data.episodes import ensure_split
    from models.tether_v3 import ExpertController, RuleSelector
    from eval.guard import load_eval_cache

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ck = torch.load(args.ckpt, map_location=device, weights_only=False)
    ctrl = ExpertController().to(device)
    ctrl.load_state_dict(ck["controller"])
    ctrl.eval()
    uniform = ExpertController().to(device).eval()            # zero-init -> uniform weights, T = 1
    rule = RuleSelector(**ck["rule"])
    hp = ck["hp"]
    v4 = None
    if args.ckpt_v4:
        from models.tether_v4 import load_v4
        c4, p4, cfg4, _ = load_v4(args.ckpt_v4, device)
        v4 = (c4, p4, cfg4)
    out = Path(args.out_dir)
    (out / "raw").mkdir(parents=True, exist_ok=True)
    bank_dir = Path(args.bank_dir or out / "episodes")
    bank_dir.mkdir(parents=True, exist_ok=True)
    meta_path = out / "run_meta.json"
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    meta.update({"ckpt": str(args.ckpt), "rule": ck["rule"], "hp": ck["hp"],
                 "val_mean": ck.get("val_mean", {}), "episodes": args.episodes, "U": args.U,
                 "k": args.k, "device": str(device),
                 "gpu": torch.cuda.get_device_name(0) if device.type == "cuda" else "cpu"})
    meta_path.write_text(json.dumps(meta, indent=1))

    with torch.no_grad():
        for ds in args.datasets:
            check_evaluation_allowed(ds)
            p = Path(args.cache_dir) / f"{ds}_siglip.pt"
            if not p.is_file():
                print(f"[skip] {ds}: no cache at {p}")
                continue
            cache = load_eval_cache(p)
            pool = ([int(c) for c in cache["test_classes"]] if ds == "imagenet100"
                    else list(range(len(cache["class_names"]))))
            split = ensure_split(cache).numpy()
            labels = cache["image_labels"].numpy()
            s = float(cache.get("logit_scale", 100.0))
            for k in args.k:
                raw = out / "raw" / f"{ds}_k{k}.json"
                bank = get_or_make_bank(str(bank_dir / f"{ds}_k{k}.npz"), labels, split, pool, k,
                                        args.U, args.episodes, stable_seed("v4", ds, k))
                dig = bank_digest(bank)
                rec = None
                if raw.is_file():
                    old = json.loads(raw.read_text())
                    if old.get("digest") == dig:
                        rec = old
                        if v4 is None or "v4" in old["acc"]:
                            print(f"[done] {ds} k={k} (cached result)")
                            continue
                t0 = time.time()
                if rec is None:
                    acc, w = run_cell(cache, bank, ctrl, uniform, rule, hp, s, device)
                    rec = {"dataset": ds, "k": k, "digest": dig, "C": len(pool), "U": bank["U"],
                           "n": bank["shots"].shape[0], "seconds": time.time() - t0, "weights_mean": w, "acc": acc}
                if v4 is not None:
                    t1 = time.time()
                    acc4, extra = run_cell_v4(cache, bank, v4, hp, s, device)
                    rec["acc"].update(acc4)
                    rec.update(extra)
                    rec["seconds_v4"] = time.time() - t1
                acc = rec["acc"]
                sec = time.time() - t0
                raw.write_text(json.dumps(rec))
                m = {x: 100 * float(np.mean(v)) for x, v in acc.items()}
                print(f"[{ds} k={k}] {sec / 60:.1f} min | " + "  ".join(
                    f"{x}={m[x]:.2f}" for x in METHODS + V4_METHODS if x in m) + f" | oracle={m[BOUND]:.2f}",
                    flush=True)


# --------------------------------------------------------------------------- #
# report
# --------------------------------------------------------------------------- #
def load_raw(out_dir):
    cells = {}
    for p in sorted(Path(out_dir, "raw").glob("*_k*.json")):
        r = json.loads(p.read_text())
        cells[(r["dataset"], int(r["k"]))] = r
    return cells


def best_single(r):
    return max(EXPERT_KEYS, key=lambda e: np.mean(r["acc"][e]))


def fmt(x):
    return f"{100 * x:.2f}"


def report(out_dir, n_boot=10000):
    cells = load_raw(out_dir)
    if not cells:
        raise SystemExit(f"no results in {out_dir}/raw")
    meta_path = Path(out_dir, "run_meta.json")
    meta = json.loads(meta_path.read_text()) if meta_path.is_file() else {}
    dsets = [d for d in DEV if any(c[0] == d for c in cells)]
    ks = sorted({c[1] for c in cells})
    complete_k = [k for k in ks if all((d, k) in cells for d in dsets)]
    methods = METHODS + [m for m in V4_METHODS if all(m in c["acc"] for c in cells.values())]
    primary = "v4" if "v4" in methods else "v3_learned"
    compare = COMPARE_V4 if primary == "v4" else COMPARE
    rows = methods + [BOUND]
    vm = {e: v for e, v in meta.get("val_mean", {}).items() if e in EXPERT_KEYS}
    src_best = LABEL[max(vm, key=vm.get)] if vm else "unknown"
    md = ["# Tether-SSL v4 harness: v3 and baselines on DEV (IN-SAMPLE)", "",
          "These six datasets were inspected while diagnosing v3, so every number here is "
          "**in-sample** (PREREGISTRATION.md §2). They are a stronger re-measurement of v3, not "
          "evidence for v4. Clean claims come only from the one-time FROZEN-TEST run.", "",
          f"- Episodes per cell: {meta.get('episodes', '?')} (stored banks, identical for every method); "
          f"U ≤ {meta.get('U', '?')}; full-class protocol (ImageNet-100: its 20 held-out classes).",
          "- CIs: 95% percentile bootstrap over episodes "
          f"({n_boot} resamples); pooled rows use a dataset-stratified paired bootstrap.",
          "- `CV-argmax` = expert with the best 2-fold held-out-shot accuracy (zero-shot at k ≤ 1). "
          "`Uniform mixture` = equal weights, unit temperatures.",
          "- The v3 controller was trained on k ∈ {0, 1, 2, 4}; k = 8 and 16 are extrapolation.",
          f"- Best single expert on SOURCE validation (v3 checkpoint): `{src_best}` "
          "(its rows above are that baseline).",
          f"- Hardware: {meta.get('gpu', '?')}.", ""]

    # 1. average over datasets
    md += ["## Average over DEV datasets (%)", "",
           f"Datasets: {', '.join(DNAME[d] for d in dsets)}. Mean of per-dataset means, with a "
           "dataset-stratified 95% bootstrap CI.", "",
           "| Method | " + " | ".join(f"k={k}" for k in complete_k) + " |", "|---|" + "---|" * len(complete_k)]
    avg = {}
    for m in rows:
        cs = []
        for k in complete_k:
            strata = [np.asarray(cells[(d, k)]["acc"][m]) for d in dsets]
            r = paired_bootstrap(strata, [np.zeros_like(x) for x in strata], n_boot=n_boot,
                                 seed=stable_seed("avg", m, k))
            avg[(m, k)] = r["mean"]
            cs.append(f"{fmt(r['mean'])} [{fmt(r['lo'])}, {fmt(r['hi'])}]")
        md.append(f"| {LABEL[m]} | " + " | ".join(cs) + " |")
    md.append("")

    # 2. v3 learned vs references
    md += [f"## {LABEL[primary]} minus reference, pooled over DEV (points)", "",
           "Paired, dataset-stratified bootstrap. `best single` = the single expert with the highest "
           "mean in each (dataset, k) cell, chosen with test labels, i.e. an optimistic reference. "
           "Holm correction over this table only; these are secondary, in-sample analyses.", "",
           "| Reference | k | diff | 95% CI | p | p (Holm) |", "|---|---|---|---|---|---|"]
    pooled = []
    for ref in compare:
        for k in complete_k:
            a = [np.asarray(cells[(d, k)]["acc"][primary]) for d in dsets]
            b = [np.asarray(cells[(d, k)]["acc"][best_single(cells[(d, k)]) if ref == "best_single" else ref])
                 for d in dsets]
            pooled.append((ref, k, paired_bootstrap(a, b, n_boot=n_boot, seed=stable_seed("cmp", ref, k))))
    adj = holm([r["p"] for _, _, r in pooled])
    for (ref, k, r), pa in zip(pooled, adj):
        name = "best single (per cell)" if ref == "best_single" else LABEL[ref]
        md.append(f"| {name} | {k} | {100 * r['mean']:+.2f} | [{100 * r['lo']:+.2f}, {100 * r['hi']:+.2f}] | "
                  f"{r['p']:.4f} | {pa:.4f} |")
    md.append("")

    # 3. per-cell win / tie / loss
    md += [f"## Win / tie / loss of {LABEL[primary]} over all cells", "",
           "Tie = the paired 95% CI of the difference contains 0.", "",
           f"| Versus | win | tie | loss | cells where {LABEL[primary]} is worse by > 2 points |", "|---|---|---|---|---|"]
    for ref in ["best_single"] + [m for m in methods if m != primary]:
        res, bad = [], []
        for (d, k), r in sorted(cells.items()):
            other = best_single(r) if ref == "best_single" else ref
            pr = paired_bootstrap(np.asarray(r["acc"][primary]), np.asarray(r["acc"][other]),
                                  n_boot=n_boot, seed=stable_seed("wtl", d, k, ref))
            res.append(pr)
            if pr["mean"] < -0.02:
                bad.append(f"{DNAME[d].split(' (')[0]} k={k} ({100 * pr['mean']:+.1f})")
        w, t, l = win_tie_loss(res)
        name = "best single (per cell)" if ref == "best_single" else LABEL[ref]
        md.append(f"| {name} | {w} | {t} | {l} | {', '.join(bad) or '-'} |")
    md.append("")

    # 4. ranks + Friedman
    keys = sorted(cells)
    table = [[np.mean(cells[c]["acc"][m]) for m in methods] for c in keys]
    ranks = average_ranks(table)
    stat, p = friedman(table)
    md += ["## Average rank over all cells (1 = best)", "",
           f"{len(keys)} cells; Friedman χ² = {stat:.2f}, p = {p:.2e}.", "",
           "| Method | average rank |", "|---|---|"]
    for m, rk in sorted(zip(methods, ranks), key=lambda t: t[1]):
        md.append(f"| {LABEL[m]} | {rk:.2f} |")
    md.append("")

    # 5. per dataset
    for d in dsets:
        dk = [k for k in ks if (d, k) in cells]
        any_cell = cells[(d, dk[0])]
        md += [f"## {DNAME[d]} (C = {any_cell['C']}, U = {any_cell['U']})", "",
               "| Method | " + " | ".join(f"k={k}" for k in dk) + " |", "|---|" + "---|" * len(dk)]
        for m in rows:
            cs = []
            for k in dk:
                mu, lo, hi = mean_ci(cells[(d, k)]["acc"][m], n_boot=n_boot, seed=stable_seed("ci", d, k, m))
                cs.append(f"{fmt(mu)} [{fmt(lo)}, {fmt(hi)}]")
            md.append(f"| {LABEL[m]} | " + " | ".join(cs) + " |")
        md.append("")

    # 6. controller weights + provenance
    md += ["## Mean v3 controller weights", "", "| Dataset | k | " + " | ".join(EXPERT_KEYS) + " |",
           "|---|---|" + "---|" * len(EXPERT_KEYS)]
    for (d, k), r in sorted(cells.items()):
        md.append(f"| {DNAME[d]} | {k} | " + " | ".join(f"{x:.2f}" for x in r["weights_mean"]) + " |")
    if primary == "v4":
        md += ["", "## Mean Tether v4 weights, trust-gate and fallback rates", "",
               "| Dataset | k | " + " | ".join(EXPERT_KEYS) + " | gated | fallback |",
               "|---|---|" + "---|" * (len(EXPERT_KEYS) + 2)]
        for (d, k), r in sorted(cells.items()):
            md.append(f"| {DNAME[d]} | {k} | " + " | ".join(f"{x:.2f}" for x in r["weights_mean_v4"]) +
                      f" | {r['gate_rate']:.2f} | {r['fallback_rate']:.2f} |")
    md += ["", "## Episode banks (SHA-256)", "", "| Dataset | k | episodes | digest |", "|---|---|---|---|"]
    for (d, k), r in sorted(cells.items()):
        md.append(f"| {d} | {k} | {r['n']} | `{r['digest'][:16]}…` |")
    md.append("")
    Path(out_dir, "dev_report.md").write_text("\n".join(md), encoding="utf-8")
    summary = {f"{d}|{k}": {m: float(np.mean(r["acc"][m])) for m in rows} for (d, k), r in cells.items()}
    Path(out_dir, "dev_summary.json").write_text(json.dumps(summary, indent=1))
    print(f"✓ wrote {Path(out_dir, 'dev_report.md')}")


def parse_args():
    p = argparse.ArgumentParser(description="v4 harness: v3 + baselines on DEV")
    p.add_argument("--cache_dir")
    p.add_argument("--ckpt")
    p.add_argument("--ckpt_v4", default=None, help="also evaluate Tether v4 (+ ablations) from this checkpoint")
    p.add_argument("--datasets", nargs="+", default=list(DEV))
    p.add_argument("--k", type=int, nargs="+", default=[0, 1, 2, 4, 8, 16])
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--U", type=int, default=1000)
    p.add_argument("--out_dir", default="/kaggle/working/results_dev")
    p.add_argument("--bank_dir", default=None, help="default: <out_dir>/episodes")
    p.add_argument("--n_boot", type=int, default=10000)
    p.add_argument("--report_only", action="store_true")
    p.add_argument("--no_report", action="store_true", help="evaluate only (e.g. one shard of two)")
    a = p.parse_args()
    if not a.report_only and (a.cache_dir is None or a.ckpt is None):
        p.error("--cache_dir and --ckpt are required unless --report_only")
    bad = [d for d in a.datasets if d not in DEV]
    if bad:
        p.error(f"run_dev.py evaluates DEV datasets only; got {bad}")
    return a


def main():
    args = parse_args()
    if not args.report_only:
        evaluate(args)
    if not args.no_report:
        report(args.out_dir, args.n_boot)


if __name__ == "__main__":
    main()
