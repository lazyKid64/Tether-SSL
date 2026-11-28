"""
Fit the v4 controller on SOURCE banks only, choosing everything that is not learned by
gradient by LEAVE-ONE-SOURCE-OUT (PREREGISTRATION.md §3, §9).

For every held-out source h and every prior strength m in M_GRID:
  1. fit the PriorTable on the other sources' episodes,
  2. train beta, g and the per-expert temperatures on the other sources (NLL on queries,
     L2 penalty on g),
  3. score every gate/fallback setting of GATE_GRID on source h.
(m, gate setting) = the pair with the best mean held-out accuracy (each source weighted
equally). The final controller is then refitted on ALL sources with that m and setting.
The report also scores, under the same leave-one-source-out split, every expert, the
uniform mixture, CV-argmax, the best single expert of the training sources, fixed weights
fitted on the training sources, and v4 without the gate / fallback / g.

    python -u fit_v4.py --banks /kaggle/working/banks/*.pt --out /kaggle/working/checkpoints/tether_v4.pt \
        --report /kaggle/working/results/v4_loso.md
"""

import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from models.tether_v4 import (EXPERTS, SI, PriorTable, V4Controller, default_expert,  # noqa: E402
                              evidence, gate_and_fallback)

M_GRID = [0.0, 5.0, 20.0, 80.0]
GATE_GRID = [{"z_gate": None, "w_cap": 1.0, "h_min": 0.0, "delta": dl} for dl in (None, 0.0, 0.03)] + [
    {"z_gate": zg, "w_cap": wc, "h_min": hm, "delta": dl}
    for zg in (-0.5, 0.0, 1.0, 2.0) for wc in (0.0, 0.2) for hm in (0.0, 0.5) for dl in (None, 0.0, 0.03)]
TRAIN = {"epochs": 15, "lr": 3e-3, "batch": 16, "lam_g": 1e-3, "seed": 0}


# --------------------------------------------------------------------------- #
def load_banks(paths, device):
    eps = []
    for p in paths:
        b = torch.load(p, map_location="cpu", weights_only=False)
        assert b["experts"] == EXPERTS, f"{p}: experts {b['experts']} != {EXPERTS}"
        for r in b["episodes"]:
            r["z"] = r["z"].float().to(device)
            r["y"] = r["y"].to(device)
            if r["z_ho"] is not None:
                r["z_ho"] = r["z_ho"].float().to(device)
                r["y_ho"] = r["y_ho"].to(device)
                r["correct"] = (r["z_ho"].argmax(1) == r["y_ho"][:, None]).cpu()
            else:
                r["correct"] = None
            eps.append(r)
        print(f"  {p}: {len(b['episodes'])} episodes ({b['source']})")
    return eps


def prior_records(eps):
    return [{"k": r["k"], "zs_maxp": float(r["stats"][SI["zs_maxp"]]),
             "zs_shot": float(r["stats"][SI["zs_shot"]]), "acc": r["acc"]} for r in eps]


def with_evidence(eps, prior, m):
    out = []
    for r in eps:
        mu = prior.mu(r["k"], float(r["stats"][SI["zs_maxp"]]), float(r["stats"][SI["zs_shot"]]))
        ev, scale, p = evidence(r["correct"], mu, m, r["k"])
        out.append((r, ev, scale, p))
    return out


def train_ctrl(eps_ev, device, cfg=TRAIN, use_g=True):
    torch.manual_seed(cfg["seed"])
    rng = random.Random(cfg["seed"])
    ctrl = V4Controller().to(device)
    opt = torch.optim.Adam(ctrl.parameters(), lr=cfg["lr"])
    order = list(range(len(eps_ev)))
    for _ in range(cfg["epochs"]):
        rng.shuffle(order)
        for i in range(0, len(order), cfg["batch"]):
            opt.zero_grad(set_to_none=True)
            loss = 0.0
            chunk = order[i:i + cfg["batch"]]
            for j in chunk:
                r, ev, scale, _ = eps_ev[j]
                w = ctrl.weights(r["stats"].to(device), ev.to(device), scale, use_g=use_g)
                loss = loss + F.nll_loss(ctrl.mix(r["z"], w), r["y"])
            loss = loss / len(chunk) + cfg["lam_g"] * ctrl.g_penalty()
            loss.backward()
            opt.step()
    ctrl.eval()
    return ctrl


@torch.enable_grad()                       # also called from inside the no_grad baselines()
def fit_fixed_weights(eps, device, epochs=15, lr=3e-2):
    """Constant mixture weights + temperatures fitted by NLL (a 'best fixed weights' baseline)."""
    a = torch.zeros(len(EXPERTS), device=device, requires_grad=True)
    lt = torch.zeros(len(EXPERTS), device=device, requires_grad=True)
    opt = torch.optim.Adam([a, lt], lr=lr)
    for _ in range(epochs):
        for r in eps:
            opt.zero_grad(set_to_none=True)
            logp = torch.log_softmax(r["z"] * lt.exp(), 1)
            F.nll_loss(torch.log_softmax((logp * torch.softmax(a, 0)).sum(-1), -1), r["y"]).backward()
            opt.step()
    return torch.softmax(a, 0).detach(), lt.detach()


@torch.no_grad()
def eval_episode(r, ctrl, w_soft, p, cfgs):
    """Accuracy of each gate/fallback cfg for one episode, sharing the expensive parts."""
    temps = ctrl.log_temp.exp()
    logp_q = torch.log_softmax(r["z"] * temps, 1)                     # [U, C, E]
    mix_fn = (lambda z_ho, w: torch.log_softmax((torch.log_softmax(z_ho * temps, 1) * w).sum(-1), -1))
    accs = []
    for cfg in cfgs:
        w, _ = gate_and_fallback(w_soft, r["k"], r["correct"], p, r["stats"], cfg, mix_fn,
                                 r["z_ho"], r["y_ho"])
        pred = (logp_q * w.to(logp_q.device)).sum(-1).argmax(-1)
        accs.append((pred == r["y"]).float().mean().item())
    return accs


@torch.no_grad()
def eval_v4(eps_ev, ctrl, cfgs, use_g=True):
    dev = next(ctrl.parameters()).device
    rows = []
    for r, ev, scale, p in eps_ev:
        w_soft = ctrl.weights(r["stats"].to(dev), ev.to(dev), scale, use_g=use_g)
        rows.append(eval_episode(r, ctrl, w_soft, p, cfgs))
    return rows                                                         # [n_eps][n_cfg]


@torch.no_grad()
def baselines(test_eps, train_eps, device):
    best_single = max(range(len(EXPERTS)), key=lambda j: sum(r["acc"][j] for r in train_eps))
    wf, lt = fit_fixed_weights(train_eps, device)
    out = {e: [] for e in EXPERTS}
    out.update({"uniform": [], "cv_argmax": [], "best_single_src": [], "fixed_weights_src": []})
    for r in test_eps:
        for j, e in enumerate(EXPERTS):
            out[e].append(r["acc"][j])
        lp = torch.log_softmax(r["z"], 1)
        out["uniform"].append((lp.mean(-1).argmax(-1) == r["y"]).float().mean().item())
        if r["correct"] is None:
            j = EXPERTS.index(default_expert(r["k"]))
        else:
            c = r["correct"].float().mean(0).tolist()
            j = max(range(len(EXPERTS)), key=lambda t: (c[t], -t))        # ties -> earlier (zero-shot first)
        out["cv_argmax"].append(r["acc"][j])
        out["best_single_src"].append(r["acc"][best_single])
        lpw = torch.log_softmax(r["z"] * lt.exp(), 1)
        out["fixed_weights_src"].append(((lpw * wf).sum(-1).argmax(-1) == r["y"]).float().mean().item())
    return out


def mean(v):
    return sum(v) / max(len(v), 1)


# --------------------------------------------------------------------------- #
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--banks", nargs="+", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--report", required=True)
    ap.add_argument("--epochs", type=int, default=TRAIN["epochs"])
    a = ap.parse_args()
    TRAIN["epochs"] = a.epochs
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    t0 = time.time()
    eps = load_banks(a.banks, device)
    sources = sorted({r["source"] for r in eps})
    if len(sources) < 2:
        raise SystemExit("leave-one-source-out needs at least 2 sources")
    print(f"{len(eps)} episodes from {sources} | {len(M_GRID)} x {len(GATE_GRID)} settings | device {device}")

    # ---- leave-one-source-out grid --------------------------------------------------
    score = {}                                    # (m, cfg index) -> list of per-source mean acc
    per_source = {}
    for h in sources:
        tr = [r for r in eps if r["source"] != h]
        te = [r for r in eps if r["source"] == h]
        prior = PriorTable().fit(prior_records(tr))
        per_source[h] = {"baselines": {n: mean(v) for n, v in baselines(te, tr, device).items()}}
        for m in M_GRID:
            ctrl = train_ctrl(with_evidence(tr, prior, m), device)
            te_ev = with_evidence(te, prior, m)
            rows = eval_v4(te_ev, ctrl, GATE_GRID)
            for ci in range(len(GATE_GRID)):
                score.setdefault((m, ci), []).append(mean([row[ci] for row in rows]))
            if m == M_GRID[0]:
                per_source[h]["n"] = len(te)
        print(f"  held-out {h}: done ({(time.time() - t0) / 60:.1f} min)", flush=True)

    best = max(score, key=lambda key: (mean(score[key]), -M_GRID.index(key[0]), -key[1]))
    m_best, cfg = best[0], dict(GATE_GRID[best[1]])
    cfg.update({"m": m_best, "use_g": True})
    print(f"chosen by LOSO: m={m_best}, gate={GATE_GRID[best[1]]}, mean held-out acc {mean(score[best]) * 100:.2f}")

    # ---- LOSO report for the chosen setting and its ablations ---------------------
    ablations = {"v4": dict(cfg), "v4_no_gate": {**cfg, "z_gate": None},
                 "v4_no_fallback": {**cfg, "delta": None},
                 "v4_soft_only": {**cfg, "z_gate": None, "delta": None}}
    for h in sources:
        tr = [r for r in eps if r["source"] != h]
        te = [r for r in eps if r["source"] == h]
        prior = PriorTable().fit(prior_records(tr))
        te_ev = with_evidence(te, prior, m_best)
        ctrl = train_ctrl(with_evidence(tr, prior, m_best), device)
        rows = eval_v4(te_ev, ctrl, list(ablations.values()))
        for i, name in enumerate(ablations):
            per_source[h][name] = mean([row[i] for row in rows])
        ctrl_e = train_ctrl(with_evidence(tr, prior, m_best), device, use_g=False)
        per_source[h]["v4_evidence_only"] = mean([row[0] for row in eval_v4(te_ev, ctrl_e, [cfg], use_g=False)])

    # ---- final fit on all sources ---------------------------------------------------
    prior = PriorTable().fit(prior_records(eps))
    ctrl = train_ctrl(with_evidence(eps, prior, m_best), device)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({"controller": {k: v.cpu() for k, v in ctrl.state_dict().items()}, "prior": prior.state(),
                "cfg": cfg, "experts": EXPERTS, "train": dict(TRAIN), "m_grid": M_GRID, "gate_grid": GATE_GRID,
                "loso": per_source, "loso_score": {f"{k[0]}|{k[1]}": v for k, v in score.items()},
                "sources": sources, "beta": float(ctrl.beta.detach())}, a.out)
    write_report(a.report, per_source, sources, cfg, score, best, float(ctrl.beta.detach()), time.time() - t0)
    print(f"✓ {a.out} | ✓ {a.report} | {(time.time() - t0) / 60:.1f} min")


def write_report(path, per_source, sources, cfg, score, best, beta, secs):
    rows = list(EXPERTS) + ["uniform", "cv_argmax", "best_single_src", "fixed_weights_src"]
    v4rows = ["v4", "v4_no_gate", "v4_no_fallback", "v4_soft_only", "v4_evidence_only"]
    md = ["# v4 controller: leave-one-source-out results (SOURCE datasets only)", "",
          "Every row is scored on a source the method did not see during fitting (prior, controller "
          "and all baselines refitted per fold). No DEV or FROZEN-TEST data is used here.", "",
          f"- Chosen setting: m = {cfg['m']}, z_gate = {cfg['z_gate']}, w_cap = {cfg['w_cap']}, "
          f"h_min = {cfg['h_min']}, delta = {cfg['delta']}; final beta = {beta:.2f}.",
          f"- Mean held-out accuracy of the chosen setting: {mean(score[best]) * 100:.2f}%.",
          f"- Fit time: {secs / 60:.1f} min.", "",
          "| Method | " + " | ".join(sources) + " | mean | worst |", "|---|" + "---|" * (len(sources) + 2)]
    for n in rows + v4rows:
        vals = [per_source[s]["baselines"][n] if n in rows else per_source[s][n] for s in sources]
        md.append(f"| {n} | " + " | ".join(f"{v * 100:.2f}" for v in vals) +
                  f" | {mean(vals) * 100:.2f} | {min(vals) * 100:.2f} |")
    md += ["", "## Grid (mean held-out accuracy, top 10)", "", "| m | z_gate | w_cap | h_min | delta | mean |",
           "|---|---|---|---|---|---|"]
    for key in sorted(score, key=lambda k: -mean(score[k]))[:10]:
        g = GATE_GRID[key[1]]
        md.append(f"| {key[0]} | {g['z_gate']} | {g['w_cap']} | {g['h_min']} | {g['delta']} | "
                  f"{mean(score[key]) * 100:.2f} |")
    os.makedirs(os.path.dirname(os.path.abspath(path)), exist_ok=True)
    with open(path, "w", encoding="utf-8") as f:
        f.write("\n".join(md) + "\n")
    with open(os.path.splitext(path)[0] + ".json", "w") as f:
        json.dump({"per_source": per_source, "cfg": cfg}, f, indent=1)


if __name__ == "__main__":
    main()
