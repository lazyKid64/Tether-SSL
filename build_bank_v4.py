"""
Build a v4 meta-training bank for ONE source dataset: realistic episodes
(data/source_episodes.py), each with the experts' query logits, the rotating held-out-shot
logits and the 15 statistics (models/tether_v4.py). Run one process per source; on Kaggle
two sources in parallel, one per GPU.

    python -u build_bank_v4.py --source cifar100 --cache /kaggle/working/cache_v4/cifar100_siglip.pt \
        --keep results/source_keep.json --episodes 500 --out /kaggle/working/banks/cifar100.pt
"""

import argparse
import json
import os
import random
import sys
import time

import torch

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from data.source_episodes import SourcePool  # noqa: E402
from eval.harness import stable_seed  # noqa: E402
from models.tether_v3 import DEFAULT_HP  # noqa: E402
from models.tether_v4 import EXPERTS, episode_inputs  # noqa: E402


@torch.no_grad()
def build(pool, n_episodes, seed, device, hp=DEFAULT_HP, log_every=25):
    rng = random.Random(seed)
    bank, t0 = [], time.time()
    for i in range(n_episodes):
        spec = pool.sample_spec(rng)
        ep = pool.sample(spec)
        X, T, S, Ys = (ep[n].to(device) for n in ("X", "T", "S", "Ys"))
        y = ep["y"].to(device)
        inp = episode_inputs(X, T, S, Ys, pool.scale, hp)
        acc = [(inp["z"][..., j].argmax(-1) == y).float().mean().item() for j in range(len(EXPERTS))]
        bank.append({"source": pool.name, "spec": ep["spec"], "k": inp["k"], "C": ep["C"], "U": ep["U"],
                     "z": inp["z"].half().cpu(), "y": ep["y"],
                     "z_ho": None if inp["z_ho"] is None else inp["z_ho"].half().cpu(),
                     "y_ho": None if inp["y_ho"] is None else inp["y_ho"].cpu(),
                     "stats": inp["stats"], "acc": acc})
        if (i + 1) % log_every == 0:
            el = time.time() - t0
            print(f"  [{pool.name}] {i + 1}/{n_episodes} episodes, {el / 60:.1f} min, "
                  f"eta {el / (i + 1) * (n_episodes - i - 1) / 60:.1f} min", flush=True)
    return bank


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--source", required=True)
    p.add_argument("--cache", required=True)
    p.add_argument("--keep", required=True, help="results/source_keep.json from data/source_filter.py")
    p.add_argument("--episodes", type=int, default=500)
    p.add_argument("--out", required=True)
    a = p.parse_args()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    keep = json.load(open(a.keep))["sources"][a.source]["keep"]
    cache = torch.load(a.cache, map_location="cpu", weights_only=False)
    pool = SourcePool(a.source, cache, keep)
    print(f"{a.source}: {len(pool.classes)} usable classes, scale {pool.scale:.1f}, device {device}")
    t0 = time.time()
    bank = build(pool, a.episodes, stable_seed("v4-bank", a.source), device)
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    torch.save({"source": a.source, "experts": EXPERTS, "hp": DEFAULT_HP, "episodes": bank}, a.out)
    print(f"✓ {a.out}: {len(bank)} episodes in {(time.time() - t0) / 60:.1f} min")


if __name__ == "__main__":
    main()
