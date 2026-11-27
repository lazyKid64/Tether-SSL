"""
Tether-SSL v4 controller (PREREGISTRATION.md §3): held-out-shot evidence drives the weights.

Per episode (X [U,D] unlabelled, T [C,D] text, S [M,D] shots, Ys [M,C] one-hot):
 1. z      = expert logits on a common scale                                  [U, C, E]
 2. z_ho   = ROTATING hold-out over the shots: F = min(k, 4) folds; fold f holds out the
             shots whose within-class rank % F == f, runs every expert on the rest, and
             scores the held-out shots, which are appended as UNLABELLED queries (so
             transductive experts never see their labels). Every shot is scored once:
             n = M votes per expert, for only F runs.                         [M, C, E]
 3. p~_e   = (correct_e + m * mu_e) / (n + m): held-out accuracy shrunk toward a prior mu_e
             learned on SOURCE episodes (PriorTable: by k-group and zero-shot-reliability bin).
 4. weights w = softmax( beta * (p~_e - p~_default) * sqrt(n + m) + g(stats, evidence) ),
             beta > 0 (softplus), g a small MLP with zero-initialised output and an L2
             penalty, so the evidence term dominates unless the data says otherwise.
 5. gate   : a transductive expert (label propagation, TransCLIP) keeps more than w_cap only if
             it beats the best inductive expert on the SAME held-out shots (paired,
             McNemar-style z = (b - c) / sqrt(b + c + 1) >= z_gate) and its predicted label
             marginal has not collapsed (normalised entropy >= h_min). Removed weight goes
             to the default expert. At k = 0 (no labels) the prior decides.
 6. fallback: if the mixture's own held-out-shot accuracy is more than delta below the
             default expert's, output the default expert alone.
 Default expert: LP++ for k >= 2, zero-shot for k <= 1.

m, z_gate, w_cap, h_min and delta are chosen by leave-one-source-out (fit_v4.py) and stored
in the checkpoint; beta, g and the per-expert temperatures are learned by gradient descent.
"""

import bisect
import math

import torch
import torch.nn as nn
import torch.nn.functional as F

from eval.baselines import label_prop, lp_plus_plus, tip_adapter, transclip, zeroshot
from models.tether_v3 import DEFAULT_HP

EXPERTS = ["zs", "lp", "tip", "lpp", "tc"]
INDUCTIVE = ("zs", "tip", "lpp")
TRANSDUCTIVE = ("lp", "tc")
MAX_FOLDS = 4
STAT_NAMES = ["is_k0", "k", "logC", "logU", "zs_maxp", "zs_entropy",
              "agree_lp", "agree_tip", "agree_lpp", "agree_tc",
              "marg_lp", "marg_tc", "zs_shot", "has_cv", "n_votes"]
N_STATS = len(STAT_NAMES)
SI = {n: i for i, n in enumerate(STAT_NAMES)}


def default_expert(k):
    return "lpp" if k >= 2 else "zs"


# --------------------------------------------------------------------------- #
# experts and held-out evidence
# --------------------------------------------------------------------------- #
@torch.no_grad()
def expert_logits(X, T, S, Ys, s, hp=DEFAULT_HP, experts=EXPERTS):
    """[N, C, E] logits on a common scale (same convention as v3's base_logits):
    zero-shot / Tip-Adapter / LP++ are logits, label propagation x s, TransCLIP -> log."""
    out = []
    for e in experts:
        if e == "zs":
            v = zeroshot(X, T, s)
        elif e == "lp":
            v = label_prop(X, T, S, Ys, s, **hp["lp"]) * s
        elif e == "tip":
            v = tip_adapter(X, T, S, Ys, s, **hp["tip"])
        elif e == "lpp":
            v = lp_plus_plus(X, T, S, Ys, s, **hp["lpp"])
        elif e == "tc":
            v = torch.log(transclip(X, T, S, Ys, s, **hp["tc"]).clamp_min(1e-6))
        else:
            raise KeyError(e)
        out.append(v.float())
    return torch.stack(out, -1)


def fold_ids(y, C, n_folds):
    """Within-class rank % n_folds for every shot."""
    fold = torch.zeros(len(y), dtype=torch.long, device=y.device)
    counts = torch.bincount(y, minlength=C)
    for c in torch.nonzero(counts > 0, as_tuple=False).flatten().tolist():
        idx = torch.nonzero(y == c, as_tuple=False).flatten()
        fold[idx] = torch.arange(len(idx), device=y.device) % n_folds
    return fold


@torch.no_grad()
def rotating_cv(X, T, S, Ys, s, hp=DEFAULT_HP, experts=EXPERTS, max_folds=MAX_FOLDS):
    """Held-out logits for every shot: ([M, C, E], y [M]); (None, None) when M == 0."""
    M, C, U = S.shape[0], T.shape[0], X.shape[0]
    if M == 0:
        return None, None
    y = Ys.argmax(-1)
    n_folds = int(min(max_folds, int(torch.bincount(y, minlength=C).max())))
    fold = fold_ids(y, C, n_folds)
    out = torch.empty(M, C, len(experts), device=X.device)
    for f in range(n_folds):
        ho = fold == f
        if not bool(ho.any()):
            continue
        lab = ~ho
        z = expert_logits(torch.cat([X, S[ho]], 0), T, S[lab], Ys[lab], s, hp, experts)
        out[ho] = z[U:]
    return out, y


def marginal_entropy(pred, C):
    """Entropy of the predicted label histogram, normalised by log(min(C, N)) (1 = balanced)."""
    n = pred.numel()
    if n == 0 or C < 2:
        return 1.0
    p = torch.bincount(pred, minlength=C).float() / n
    h = -(p[p > 0] * p[p > 0].log()).sum().item()
    return h / math.log(max(2, min(C, n)))


@torch.no_grad()
def static_stats(z, z_ho, y_ho, k, experts=EXPERTS):
    """15 domain-free statistics (STAT_NAMES); invariant to class permutations."""
    U, C, _ = z.shape
    ei = {e: i for i, e in enumerate(experts)}
    p0 = torch.softmax(z[..., ei["zs"]], -1)
    zs_maxp = p0.max(-1).values.mean().item()
    zs_ent = (-(p0 * p0.clamp_min(1e-8).log()).sum(-1) / math.log(max(C, 2))).mean().item()
    arg = z.argmax(1)                                                    # [U, E]
    agree = [(arg[:, ei[e]] == arg[:, ei["zs"]]).float().mean().item() for e in ("lp", "tip", "lpp", "tc")]
    marg = [marginal_entropy(arg[:, ei[e]], C) for e in ("lp", "tc")]
    if z_ho is not None:
        zs_shot = (z_ho[..., ei["zs"]].argmax(-1) == y_ho).float().mean().item()
        n = z_ho.shape[0]
    else:
        zs_shot, n = 0.0, 0
    f = [float(k == 0), k / 16.0, math.log(max(C, 2)) / 5.0, math.log(max(U, 1)) / 7.0, zs_maxp, zs_ent,
         *agree, *marg, zs_shot, float(n > 0), math.log1p(n) / math.log(1601.0)]
    return torch.tensor(f, dtype=torch.float32)


# --------------------------------------------------------------------------- #
# prior + shrinkage
# --------------------------------------------------------------------------- #
class PriorTable:
    """Prior mean accuracy of every expert, by k-group (0: k=0, 1: k=1, 2: k>=2) and by a
    bin of zero-shot reliability (k = 0: mean zero-shot max-probability; k >= 1: zero-shot
    accuracy on the shots). Fitted on SOURCE episodes (query accuracy of each expert)."""

    EDGES = (0.3, 0.5, 0.7, 0.85, 0.95)

    def __init__(self, experts=EXPERTS):
        self.experts = list(experts)
        self.table = None

    @staticmethod
    def group(k):
        return 0 if k == 0 else (1 if k == 1 else 2)

    def key(self, k, zs_maxp, zs_shot):
        x = zs_maxp if k == 0 else zs_shot
        return self.group(k), bisect.bisect_right(self.EDGES, x)

    def fit(self, records):
        """records: iterable of dicts with k, zs_maxp, zs_shot, acc (list[E] query accuracy)."""
        nb = len(self.EDGES) + 1
        sums = [[[0.0] * len(self.experts) for _ in range(nb)] for _ in range(3)]
        cnts = [[0] * nb for _ in range(3)]
        g_sums = [[0.0] * len(self.experts) for _ in range(3)]
        g_cnts = [0] * 3
        all_sum, all_cnt = [0.0] * len(self.experts), 0
        for r in records:
            g, b = self.key(r["k"], r["zs_maxp"], r["zs_shot"])
            for i, a in enumerate(r["acc"]):
                sums[g][b][i] += a
                g_sums[g][i] += a
                all_sum[i] += a
            cnts[g][b] += 1
            g_cnts[g] += 1
            all_cnt += 1
        if all_cnt == 0:
            raise ValueError("no records to fit the prior")
        glob = [v / all_cnt for v in all_sum]
        table = []
        for g in range(3):
            gm = [v / g_cnts[g] for v in g_sums[g]] if g_cnts[g] else glob
            table.append([[v / cnts[g][b] for v in sums[g][b]] if cnts[g][b] >= 5 else list(gm)
                          for b in range(nb)])
        self.table = table
        return self

    def mu(self, k, zs_maxp, zs_shot):
        g, b = self.key(k, zs_maxp, zs_shot)
        return torch.tensor(self.table[g][b], dtype=torch.float32)

    def state(self):
        return {"experts": self.experts, "edges": list(self.EDGES), "table": self.table}

    @classmethod
    def from_state(cls, st):
        p = cls(st["experts"])
        p.table = st["table"]
        return p


def correctness(z_ho, y_ho):
    """[M, E] bool: is each expert right on each held-out shot."""
    return z_ho.argmax(1) == y_ho[:, None]


def shrink(correct, mu, m):
    """p~ [E] and n. correct: [n, E] bool or None."""
    if correct is None or correct.shape[0] == 0:
        return mu.clone(), 0
    n = correct.shape[0]
    c = correct.float().sum(0).cpu()
    return (c + m * mu) / (n + m), n


def evidence(correct, mu, m, k, experts=EXPERTS):
    """(ev [E] = p~ - p~_default, scale = sqrt(n + m), p~ [E])."""
    p, n = shrink(correct, mu, m)
    d = experts.index(default_expert(k))
    return p - p[d], math.sqrt(n + m), p


# --------------------------------------------------------------------------- #
# controller
# --------------------------------------------------------------------------- #
class V4Controller(nn.Module):
    def __init__(self, n_stats=N_STATS, n_experts=len(EXPERTS), hidden=16, beta0=2.0):
        super().__init__()
        self.beta_raw = nn.Parameter(torch.tensor(math.log(math.expm1(beta0))))
        self.g = nn.Sequential(nn.Linear(n_stats + n_experts, hidden), nn.GELU(), nn.Linear(hidden, n_experts))
        nn.init.zeros_(self.g[-1].weight)
        nn.init.zeros_(self.g[-1].bias)
        self.log_temp = nn.Parameter(torch.zeros(n_experts))

    @property
    def beta(self):
        return F.softplus(self.beta_raw)

    def weights(self, stats, ev, scale, use_g=True):
        a = self.beta * ev * scale
        if use_g:
            a = a + self.g(torch.cat([stats, ev], -1))
        return torch.softmax(a, -1)

    def mix(self, z, w):
        """z [N, C, E], w [E] -> log-probs [N, C]."""
        logp = torch.log_softmax(z * self.log_temp.exp(), dim=1)
        return torch.log_softmax((logp * w).sum(-1), -1)

    def g_penalty(self):
        return sum((p ** 2).sum() for p in self.g.parameters())


DEFAULT_CFG = {"m": 20.0, "z_gate": 1.0, "w_cap": 0.2, "h_min": 0.5, "delta": 0.03, "use_g": True}


def gate_and_fallback(w, k, correct, p_tilde, stats, cfg, mix_fn=None, z_ho=None, y_ho=None,
                      experts=EXPERTS):
    """Apply the trust gate and the fallback to weights w [E] (CPU). Returns (w, info)."""
    w = w.detach().float().cpu().clone()
    ei = {e: i for i, e in enumerate(experts)}
    d = ei[default_expert(k)]
    info = {"gated": [], "fallback": False}
    if cfg.get("z_gate") is not None:
        inc = max(INDUCTIVE, key=lambda e: float(p_tilde[ei[e]]))
        for t in TRANSDUCTIVE:
            marg_ok = float(stats[SI[f"marg_{t}"]]) >= cfg.get("h_min", 0.0)
            if correct is not None and correct.shape[0] > 0:
                b = int((correct[:, ei[t]] & ~correct[:, ei[inc]]).sum())
                c = int((~correct[:, ei[t]] & correct[:, ei[inc]]).sum())
                ok = (b - c) / math.sqrt(b + c + 1.0) >= cfg["z_gate"]
            else:                                                     # k = 0: the prior decides
                ok = float(p_tilde[ei[t]]) >= float(p_tilde[ei[inc]])
            if not (ok and marg_ok) and w[ei[t]] > cfg["w_cap"]:
                excess = float(w[ei[t]]) - cfg["w_cap"]
                w[ei[t]] = cfg["w_cap"]
                w[d] += excess
                info["gated"].append(t)
    if cfg.get("delta") is not None and correct is not None and correct.shape[0] > 0 and mix_fn is not None:
        acc_mix = (mix_fn(z_ho, w.to(z_ho.device)).argmax(-1) == y_ho).float().mean().item()
        acc_def = correct[:, d].float().mean().item()
        if acc_mix < acc_def - cfg["delta"]:
            w = torch.zeros_like(w)
            w[d] = 1.0
            info["fallback"] = True
    return w, info


@torch.no_grad()
def episode_inputs(X, T, S, Ys, s, hp=DEFAULT_HP, experts=EXPERTS, z=None):
    """Everything v4 needs from one episode (expensive part: experts + rotating CV)."""
    C, M = T.shape[0], S.shape[0]
    k = int(torch.bincount(Ys.argmax(-1), minlength=C).max()) if M else 0
    if z is None:
        z = expert_logits(X, T, S, Ys, s, hp, experts)
    z_ho, y_ho = rotating_cv(X, T, S, Ys, s, hp, experts)
    stats = static_stats(z, z_ho, y_ho, k, experts)
    correct = correctness(z_ho, y_ho) if z_ho is not None else None
    return {"k": k, "z": z, "z_ho": z_ho, "y_ho": y_ho, "stats": stats, "correct": correct}


@torch.no_grad()
def decide(inp, ctrl, prior, cfg, experts=EXPERTS):
    """Weights after evidence, gate and fallback for one episode's inputs. Returns (w, info)."""
    st = inp["stats"]
    mu = prior.mu(inp["k"], float(st[SI["zs_maxp"]]), float(st[SI["zs_shot"]]))
    ev, scale, p = evidence(inp["correct"].cpu() if inp["correct"] is not None else None, mu, cfg["m"],
                            inp["k"], experts)
    dev = next(ctrl.parameters()).device
    w = ctrl.weights(st.to(dev), ev.to(dev), scale, use_g=cfg.get("use_g", True))
    corr = inp["correct"].cpu() if inp["correct"] is not None else None
    w, info = gate_and_fallback(w, inp["k"], corr, p, st, cfg, ctrl.mix, inp["z_ho"], inp["y_ho"], experts)
    info["p_tilde"] = p.tolist()
    return w, info


@torch.no_grad()
def predict(inp, ctrl, prior, cfg, experts=EXPERTS):
    w, info = decide(inp, ctrl, prior, cfg, experts)
    return ctrl.mix(inp["z"], w.to(inp["z"].device)), w, info


def load_v4(path, device="cpu"):
    ck = torch.load(path, map_location=device, weights_only=False)
    ctrl = V4Controller(n_experts=len(ck["experts"])).to(device)
    ctrl.load_state_dict(ck["controller"])
    ctrl.eval()
    return ctrl, PriorTable.from_state(ck["prior"]), ck["cfg"], ck
