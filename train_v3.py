"""
Tether-SSL v3 training: fit the ~1k-parameter expert controller (and the rule
ablation) on ImageNet-1k episodes ONLY. Evaluation datasets are never touched.

1. Bank: sample episodes from the 662 training classes (C in {10,20,50,100},
   k in {0,1,2,4}, U in {100,300}) with text-reliability augmentation (single
   prompt / noise / look-alike classes) so zero-shot accuracy spans weak to strong.
   For each episode, run the 5 parameter-free experts once and store their logits
   and the 20 episode statistics. Validation bank: the 50 held-out classes,
   clean and degraded text, k in {0,1,2,4}.
2. Train the controller on the cached bank (seconds), select the epoch on validation.
3. Tune the rule ablation's three choices on the same validation bank.

    python -u train_v3.py --train_cache /kaggle/input/.../imagenet1k_train_siglip.pt \
        --out /kaggle/working/checkpoints/tether_v3.pt
"""

import argparse
import json
import os
import random
import sys
import time

import torch
import torch.nn.functional as F

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **_kw):
        return it

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from data.episodes import EpisodicFeatureSampler, degrade_text, stable_seed     # noqa: E402
from models.tether_v3 import (DEFAULT_HP, EXPERTS, FEATURE_NAMES, ExpertController,  # noqa: E402
                              RuleSelector, compute_episode)


@torch.no_grad()
def build_bank(sampler, single, scale, specs, device, desc):
    """specs: list of dicts (C, k, U, text, sigma, seed). Returns list of episode records."""
    bank = []
    for sp in tqdm(specs, desc=desc, dynamic_ncols=True):
        sampler.reseed(sp["seed"])
        ep = sampler.sample_batch(1, C=sp["C"], k=sp["k"], U=sp["U"])
        T = ep.text_proto[0]
        if sp["text"] == "single":
            T = single[ep.class_ids[0]]
        if sp["sigma"] > 0:
            g = torch.Generator().manual_seed(sp["seed"] + 1)
            T = degrade_text(T[None], torch.tensor([sp["sigma"]]), g)[0]
        X, S, Ys = ep.img_unlabeled[0].to(device), ep.img_labeled[0].to(device), ep.y_labeled[0].to(device)
        T = T.to(device)
        y = ep.query_labels[0].to(device)
        scores, feats, base = compute_episode(X, T, S, Ys, scale)
        bank.append({"feats": feats, "base": base.cpu(), "y": y.cpu(), "k": sp["k"], "cond": sp["cond"],
                     "acc": {e: (scores[e].argmax(-1) == y).float().mean().item() for e in EXPERTS}})
    return bank


def evaluate(ctrl, rule, bank, device):
    """Per (k, cond): mean accuracy of every expert, the rule, the controller, the oracle."""
    groups = {}
    ctrl.eval()
    with torch.no_grad():
        for r in bank:
            key = f"k{r['k']}_{r['cond']}"
            logp, _ = ctrl(r["feats"].to(device), r["base"].to(device))
            row = dict(r["acc"])
            row["learned"] = (logp.argmax(-1).cpu() == r["y"]).float().mean().item()
            row["rule"] = r["acc"][rule.choose(r["feats"])]
            row["oracle_episode"] = max(r["acc"].values())
            groups.setdefault(key, []).append(row)
    table = {k: {m: sum(x[m] for x in rows) / len(rows) for m in rows[0]} for k, rows in groups.items()}
    mean = {m: sum(t[m] for t in table.values()) / len(table) for m in next(iter(table.values()))}
    return table, mean


def tune_rule(bank):
    best = None
    for k0 in ("zs", "lp", "tc"):
        for th in [x / 100 for x in range(50, 100, 5)]:
            for k1 in ("lp", "tip", "lpp", "tc"):
                rule = RuleSelector(k0, th, k1)
                accs = [r["acc"][rule.choose(r["feats"])] for r in bank]
                m = sum(accs) / len(accs)
                if best is None or m > best[0]:
                    best = (m, rule)
    return best[1]


def main():
    args = parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    rng = random.Random(args.seed)
    torch.manual_seed(args.seed)
    t0 = time.time()

    cache = torch.load(args.train_cache, map_location="cpu", weights_only=False)
    feats, labels = cache["image_features"].float(), cache["image_labels"]
    protos = cache["text_prototypes"].float()
    single = cache.get("single_text_prototypes", protos).float()
    scale = float(cache.get("logit_scale", 100.0))
    train_cls = [int(c) for c in cache["train_classes"]]
    val_cls = [int(c) for c in cache["test_classes"]]
    assert not set(train_cls) & set(val_cls)
    print(f"Device {device} | {len(train_cls)} train / {len(val_cls)} val classes | scale {scale:.1f}")

    tr_sampler = EpisodicFeatureSampler(feats, labels, protos, train_cls, U=max(args.U_choices),
                                        seed=args.seed, hard_prob=args.p_hard)
    va_sampler = EpisodicFeatureSampler(feats, labels, protos, val_cls, U=args.val_U)

    specs = []
    for i in range(args.train_episodes):
        u = rng.random()
        text, sigma = ("single", 0.0) if u < args.p_single else ("multi", 0.0)
        if rng.random() < args.p_noise:
            sigma = rng.uniform(0.0, args.noise_max)
        specs.append({"C": rng.choice(args.C_choices), "k": rng.choice(args.k_choices),
                      "U": rng.choice(args.U_choices), "text": text, "sigma": sigma,
                      "cond": "train", "seed": stable_seed("v3train", args.seed, i)})
    vspecs = []
    for k in args.k_choices:
        for cond, sigma in (("clean", 0.0), ("noisy", 1.0)):
            for i in range(args.val_episodes):
                vspecs.append({"C": min(args.val_C, len(val_cls)), "k": k, "U": args.val_U,
                               "text": "multi", "sigma": sigma, "cond": cond,
                               "seed": stable_seed("v3val", k, cond, i)})

    train_bank = build_bank(tr_sampler, single, scale, specs, device, "train bank")
    val_bank = build_bank(va_sampler, single, scale, vspecs, device, "val bank")
    print(f"Banks built in {(time.time() - t0) / 60:.1f} min "
          f"({len(train_bank)} train / {len(val_bank)} val episodes)")

    rule = tune_rule(val_bank)
    print(f"Rule tuned on validation: {rule.state()}")

    ctrl = ExpertController().to(device)
    opt = torch.optim.Adam(ctrl.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    best_state, best_mean, history = None, -1.0, []
    for epoch in range(args.epochs + 1):
        if epoch > 0:
            ctrl.train()
            order = list(range(len(train_bank)))
            rng.shuffle(order)
            for i in range(0, len(order), args.batch):
                opt.zero_grad(set_to_none=True)
                loss = 0.0
                for j in order[i:i + args.batch]:
                    r = train_bank[j]
                    logp, _ = ctrl(r["feats"].to(device), r["base"].to(device))
                    loss = loss + F.nll_loss(logp, r["y"].to(device))
                (loss / len(order[i:i + args.batch])).backward()
                opt.step()
        _, mean = evaluate(ctrl, rule, val_bank, device)
        history.append({"epoch": epoch, **{m: round(v, 4) for m, v in mean.items()}})
        if mean["learned"] > best_mean:
            best_mean, best_state = mean["learned"], {k: v.detach().cpu().clone() for k, v in ctrl.state_dict().items()}
        if epoch % 5 == 0:
            print(f"[epoch {epoch}] val learned={mean['learned']*100:.2f} rule={mean['rule']*100:.2f} "
                  f"best single={max(mean[e] for e in EXPERTS)*100:.2f}")

    ctrl.load_state_dict(best_state)
    table, mean = evaluate(ctrl, rule, val_bank, device)
    cols = EXPERTS + ["rule", "learned", "oracle_episode"]
    print("\nValidation (50 held-out ImageNet-1k classes), accuracy %:")
    print(f"{'setting':14s}" + "".join(f"{c:>10s}" for c in cols))
    for key in sorted(table):
        print(f"{key:14s}" + "".join(f"{table[key][c]*100:10.2f}" for c in cols))
    print(f"{'MEAN':14s}" + "".join(f"{mean[c]*100:10.2f}" for c in cols))
    with torch.no_grad():
        w = {}
        for r in val_bank:
            w.setdefault(f"k{r['k']}_{r['cond']}", []).append(ctrl.weights(r["feats"].to(device)).cpu())
        print("\nMean controller weights " + " ".join(f"{e:>6s}" for e in EXPERTS))
        for key in sorted(w):
            print(f"  {key:14s}" + " ".join(f"{v:6.2f}" for v in torch.stack(w[key]).mean(0).tolist()))

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    torch.save({"controller": best_state, "rule": rule.state(), "hp": DEFAULT_HP,
                "feature_names": FEATURE_NAMES, "experts": EXPERTS, "logit_scale": scale,
                "val_table": table, "val_mean": mean, "history": history, "args": vars(args)}, args.out)
    with open(os.path.splitext(args.out)[0] + "_val.json", "w") as f:
        json.dump({"val_table": table, "val_mean": mean, "rule": rule.state(), "history": history}, f, indent=2)
    print(f"\nSaved {args.out} | total {(time.time() - t0) / 60:.1f} min")


def parse_args():
    p = argparse.ArgumentParser(description="Tether-SSL v3 controller training")
    p.add_argument("--train_cache", required=True)
    p.add_argument("--out", default="checkpoints/tether_v3.pt")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--train_episodes", type=int, default=1200)
    p.add_argument("--C_choices", type=int, nargs="+", default=[10, 20, 50, 100])
    p.add_argument("--k_choices", type=int, nargs="+", default=[0, 1, 2, 4])
    p.add_argument("--U_choices", type=int, nargs="+", default=[100, 300])
    p.add_argument("--p_single", type=float, default=0.25)
    p.add_argument("--p_noise", type=float, default=0.5)
    p.add_argument("--noise_max", type=float, default=1.5)
    p.add_argument("--p_hard", type=float, default=0.5)
    p.add_argument("--val_episodes", type=int, default=25)
    p.add_argument("--val_C", type=int, default=50)
    p.add_argument("--val_U", type=int, default=300)
    p.add_argument("--epochs", type=int, default=40)
    p.add_argument("--batch", type=int, default=16)
    p.add_argument("--lr", type=float, default=3e-3)
    p.add_argument("--weight_decay", type=float, default=1e-4)
    return p.parse_args()


if __name__ == "__main__":
    main()
