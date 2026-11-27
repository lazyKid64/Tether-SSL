"""
Tether-SSL v3: in-context expert selection on frozen SigLIP features.

Why v3 (from v1/v2 results):
  * v1/v2 learned feature transforms (TF_rep/TF_sup) on ImageNet episodes. They did
    not transfer to other domains (Food-101 8%, DTD 18% without the text prior) and
    v2 collapsed back to zero-shot SigLIP.
  * Phase 1: training-free methods transfer, but none wins everywhere - zero-shot is
    best on Pets/Food/ImageNet, label propagation on DTD/Flowers, LP++ on EuroSAT.
  * Literature: model selection must rely only on the support set (CLAP, CVPR'24);
    hold-out-shot selection works (HOSO); K-shot cross-validation alone is noisy.

So v3 learns NOTHING about features. It runs five parameter-free experts directly on
the raw SigLIP features of one episode,
    zs   zero-shot SigLIP                       (text only)
    lp   text-anchored label propagation         (the "tether": text + shots + queries graph)
    tip  Tip-Adapter                              (text + shots)
    lpp  LP++ probe from the zero-shot init       (text + shots)
    tc   TransCLIP-style transduction             (text + shots + queries)
and a ~1k-parameter controller mixes their log-probabilities with weights computed
from DOMAIN-FREE statistics measured inside the episode:
    k, C, U; zero-shot confidence/entropy; expert agreement with zero-shot;
    zero-shot and transductive accuracy on the labelled shots (k >= 1);
    2-fold held-out-shot accuracy of every expert (k >= 2).
Everything is one forward pass per episode; no network is trained at test time.
"""

import math

import torch
import torch.nn as nn

from eval.baselines import label_prop, lp_plus_plus, tip_adapter, transclip, zeroshot

EXPERTS = ["zs", "lp", "tip", "lpp", "tc"]
PRETTY = {"zs": "Zero-Shot SigLIP", "lp": "Label Propagation (ZLaP-style)", "tip": "Tip-Adapter",
          "lpp": "LP++ (re-impl.)", "tc": "TransCLIP (re-impl.)"}
# Tuned once on 50 held-out ImageNet-1k classes in Phase 1/2 (never on evaluation data).
DEFAULT_HP = {"lp": dict(k_img=5, lam=1.0, alpha=0.8), "tip": dict(alpha=10.0, beta=5.5),
              "lpp": dict(steps=1000), "tc": dict(tau=0.1, lam_kl=1.0)}
FEATURE_NAMES = ["is_k0", "k", "logC", "logU", "zs_maxp", "zs_entropy",
                 "agree_lp", "agree_tip", "agree_lpp", "agree_tc",
                 "has_shots", "zs_shot", "lp0_gap", "tc0_gap",
                 "cv_avail", "cv_gap_lp", "cv_gap_tip", "cv_gap_lpp", "cv_gap_tc", "cv_zs"]
FI = {n: i for i, n in enumerate(FEATURE_NAMES)}
N_FEATS = len(FEATURE_NAMES)


def run_experts(X, T, S, Ys, s, hp=DEFAULT_HP):
    """Raw scores [U, C] of every expert for one episode."""
    return {
        "zs": zeroshot(X, T, s),
        "lp": label_prop(X, T, S, Ys, s, **hp["lp"]),
        "tip": tip_adapter(X, T, S, Ys, s, **hp["tip"]),
        "lpp": lp_plus_plus(X, T, S, Ys, s, **hp["lpp"]),
        "tc": transclip(X, T, S, Ys, s, **hp["tc"]),
    }


def base_logits(scores, s):
    """Put every expert on a logit-like scale before the learned temperatures:
    zs/tip/lpp are already logits; label-propagation scores are in ~[0,1] -> * s;
    TransCLIP returns probabilities -> log."""
    out = []
    for e in EXPERTS:
        v = scores[e].float()
        if e == "lp":
            v = v * s
        elif e == "tc":
            v = torch.log(v.clamp_min(1e-6))
        out.append(v)
    return torch.stack(out, -1)                                           # [U, C, E]


def _acc(scores, y):
    return (scores.argmax(-1) == y).float().mean().item() if y.numel() else 0.0


def _two_fold(Ys):
    """Split shots class-wise into two halves (alternating within each class)."""
    y = Ys.argmax(-1)
    a = torch.zeros(len(y), dtype=torch.bool, device=Ys.device)
    for c in torch.unique(y):
        idx = torch.nonzero(y == c, as_tuple=False).flatten()
        a[idx[0::2]] = True
    return a, ~a


@torch.no_grad()
def episode_features(X, T, S, Ys, s, scores, hp=DEFAULT_HP):
    """20 class-free, domain-free statistics of one episode (see module docstring)."""
    U, C, M = X.shape[0], T.shape[0], S.shape[0]
    k = M / max(C, 1)
    logC = math.log(max(C, 2))
    p0 = torch.softmax(scores["zs"].float(), -1)
    zs_maxp = p0.max(-1).values.mean().item()
    zs_ent = (-(p0 * torch.log(p0.clamp_min(1e-8))).sum(-1) / logC).mean().item()
    zs_arg = scores["zs"].argmax(-1)
    agree = [(scores[e].argmax(-1) == zs_arg).float().mean().item() for e in ("lp", "tip", "lpp", "tc")]

    has_shots = float(M > 0)
    zs_shot = lp0_gap = tc0_gap = 0.0
    if M > 0:
        y = Ys.argmax(-1)
        zs_shot = _acc(zeroshot(S, T, s), y)
        # transductive experts WITHOUT labels, shots treated as extra unlabelled images
        XS = torch.cat([X, S], 0)
        E0 = S[:0]
        Y0 = Ys[:0]
        lp0_gap = _acc(label_prop(XS, T, E0, Y0, s, **hp["lp"])[U:], y) - zs_shot
        tc0_gap = _acc(transclip(XS, T, E0, Y0, s, **hp["tc"])[U:], y) - zs_shot

    cv_avail = 0.0
    cv = {e: 0.0 for e in EXPERTS}
    y_all = Ys.argmax(-1) if M else None
    counts = torch.bincount(y_all, minlength=C) if M else None
    if M > 0 and int(counts.min()) >= 2:
        cv_avail = 1.0
        a, b = _two_fold(Ys)
        accs = {e: [] for e in EXPERTS}
        for lab, ev in ((a, b), (b, a)):
            Xq = torch.cat([X, S[ev]], 0)
            sc = run_experts(Xq, T, S[lab], Ys[lab], s, hp)
            for e in EXPERTS:
                accs[e].append(_acc(sc[e][U:], y_all[ev]))
        cv = {e: sum(v) / len(v) for e, v in accs.items()}

    f = [float(M == 0), k / 4.0, logC / 5.0, math.log(max(U, 1)) / 7.0,
         zs_maxp, zs_ent, *agree,
         has_shots, zs_shot, lp0_gap, tc0_gap,
         cv_avail, *[cv[e] - cv["zs"] for e in ("lp", "tip", "lpp", "tc")], cv["zs"]]
    assert len(f) == N_FEATS
    return torch.tensor(f, dtype=torch.float32)


class ExpertController(nn.Module):
    """weights = softmax(MLP(features)) over experts; per-expert temperature.
    Last layer starts at zero -> uniform mixture at initialisation."""

    def __init__(self, n_feats=N_FEATS, hidden=32, n_experts=len(EXPERTS)):
        super().__init__()
        self.mlp = nn.Sequential(nn.Linear(n_feats, hidden), nn.GELU(), nn.Linear(hidden, n_experts))
        nn.init.zeros_(self.mlp[-1].weight)
        nn.init.zeros_(self.mlp[-1].bias)
        self.log_temp = nn.Parameter(torch.zeros(n_experts))

    def weights(self, feats):
        return torch.softmax(self.mlp(feats), -1)                            # [..., E]

    def forward(self, feats, base):
        """feats [F], base [U, C, E] -> log-probs [U, C], weights [E]."""
        w = self.weights(feats)
        logp = torch.log_softmax(base * self.log_temp.exp(), dim=1)          # per expert over C
        mix = (logp * w).sum(-1)
        return torch.log_softmax(mix, -1), w


class RuleSelector:
    """Non-learned ablation: k=0 -> one fixed expert; k=1 -> zero-shot if its accuracy on
    the shots >= threshold else a fixed shot expert; k>=2 -> best 2-fold held-out expert.
    All choices tuned on ImageNet-1k validation episodes."""

    def __init__(self, k0_expert="lp", k1_threshold=0.9, k1_expert="lp"):
        self.k0_expert, self.k1_threshold, self.k1_expert = k0_expert, k1_threshold, k1_expert

    def choose(self, feats):
        f = feats.tolist()
        if f[FI["is_k0"]] == 1.0:                         # k == 0
            return self.k0_expert
        if f[FI["cv_avail"]] == 1.0:                      # cross-validation available
            gaps = dict(zip(("lp", "tip", "lpp", "tc"), f[FI["cv_gap_lp"]:FI["cv_gap_tc"] + 1]))
            best = max(gaps, key=gaps.get)
            return best if gaps[best] > 0 else "zs"
        return "zs" if f[FI["zs_shot"]] >= self.k1_threshold else self.k1_expert

    def state(self):
        return dict(k0_expert=self.k0_expert, k1_threshold=self.k1_threshold, k1_expert=self.k1_expert)


@torch.no_grad()
def compute_episode(X, T, S, Ys, s, hp=DEFAULT_HP):
    """Everything v3 needs for one episode: raw scores, features, stacked base logits."""
    scores = run_experts(X, T, S, Ys, s, hp)
    feats = episode_features(X, T, S, Ys, s, scores, hp)
    return scores, feats, base_logits(scores, s)
