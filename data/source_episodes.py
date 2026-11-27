"""
Realistic meta-training episodes on SOURCE datasets (PREREGISTRATION.md §2 and §4; v4 plan).

Each episode draws, from ONE source dataset:
  * C classes (random, or a look-alike set: an anchor plus classes among its 3C nearest
    text neighbours), k labelled shots per class from the source's train split,
  * U unlabelled queries from the test split with one of three query distributions:
      natural   - uniform over the test images of the chosen classes,
      dirichlet - class proportions ~ Dirichlet(alpha) (imbalanced, Veilleux et al. 2021),
      subset    - only ceil(25% of C) classes are actually present (StatA-style),
  * a text condition that controls how reliable the language prior is:
      multi (template ensemble), single (first template), noise (t' = norm(t + sigma*u)),
      shuffle (the prototypes of a random fraction of the classes are permuted: a WRONG prior).
Only classes kept by data/source_filter.py are used.
"""

import math
import random

import torch
import torch.nn.functional as F

from data.episodes import degrade_text, ensure_split

SPEC_SPACE = {
    "C": [5, 10, 20, 50, 100],
    "k": [0, 1, 2, 4, 8, 16],
    "U": [16, 64, 256, 1000],
    "qmode": [("natural", 0.4), ("dirichlet", 0.4), ("subset", 0.2)],
    "text": [("multi", 0.4), ("single", 0.15), ("noise", 0.25), ("shuffle", 0.2)],
    "lookalike": 0.3,
    "alpha": 1.0,
    "sigma": (0.3, 1.5),
    "shuffle_frac": (0.2, 0.6),
}


def _weighted(rng, pairs):
    x, acc = rng.random(), 0.0
    for v, p in pairs:
        acc += p
        if x < acc:
            return v
    return pairs[-1][0]


class SourcePool:
    def __init__(self, name, cache, keep=None):
        self.name = name
        self.feats = cache["image_features"].float()
        self.labels = cache["image_labels"].long()
        split = ensure_split(cache)
        self.text = cache["text_prototypes"].float()
        self.single = cache.get("single_text_prototypes", cache["text_prototypes"]).float()
        self.scale = float(cache.get("logit_scale", 100.0))
        classes = sorted(int(c) for c in (keep if keep is not None else range(len(cache["class_names"]))))
        self.train_idx, self.test_idx = {}, {}
        for c in classes:
            m = self.labels == c
            self.train_idx[c] = torch.nonzero(m & (split == 0), as_tuple=False).flatten().tolist()
            self.test_idx[c] = torch.nonzero(m & (split == 1), as_tuple=False).flatten().tolist()
        self.classes = [c for c in classes if self.train_idx[c] and self.test_idx[c]]
        if len(self.classes) < 2:
            raise ValueError(f"{name}: fewer than 2 usable classes")
        P = F.normalize(self.text[self.classes], dim=-1)
        order = (P @ P.T).argsort(dim=1, descending=True).tolist()
        self._nbrs = [[self.classes[j] for j in row] for row in order]

    # ------------------------------------------------------------------ #
    def sample_spec(self, rng):
        C = min(rng.choice(SPEC_SPACE["C"]), len(self.classes))
        return {"C": C, "k": rng.choice(SPEC_SPACE["k"]), "U": rng.choice(SPEC_SPACE["U"]),
                "qmode": _weighted(rng, SPEC_SPACE["qmode"]), "text": _weighted(rng, SPEC_SPACE["text"]),
                "lookalike": rng.random() < SPEC_SPACE["lookalike"], "seed": rng.randrange(2 ** 31)}

    def _classes(self, rng, C, lookalike):
        if not lookalike or C >= len(self.classes):
            return rng.sample(self.classes, C)
        i = rng.randrange(len(self.classes))
        near = self._nbrs[i][1:3 * C + 1]
        picked = [self.classes[i]] + rng.sample(near, min(C - 1, len(near)))
        if len(picked) < C:
            rest = [c for c in self.classes if c not in picked]
            picked += rng.sample(rest, C - len(picked))
        rng.shuffle(picked)
        return picked

    def sample(self, spec):
        """Episode dict: X [U,D], T [C,D], S [M,D], Ys [M,C], y [U], plus spec/meta."""
        rng = random.Random(spec["seed"])
        C = spec["C"]
        classes = self._classes(rng, C, spec["lookalike"])
        k = min(spec["k"], min(len(self.train_idx[c]) for c in classes))
        s_idx, s_lab = [], []
        for slot, c in enumerate(classes):
            picks = rng.sample(self.train_idx[c], k)
            s_idx += picks
            s_lab += [slot] * k

        if spec["qmode"] == "subset":
            present = rng.sample(range(C), max(1, math.ceil(0.25 * C)))
        else:
            present = list(range(C))
        if spec["qmode"] == "dirichlet":
            g = [rng.gammavariate(SPEC_SPACE["alpha"], 1.0) for _ in present]
            tot = sum(g) or 1.0
            probs = [x / tot for x in g]
            avail = {slot: list(self.test_idx[classes[slot]]) for slot in present}
            for slot in present:
                rng.shuffle(avail[slot])
            q_idx, q_lab = [], []
            for _ in range(spec["U"]):
                alive = [(sl, p) for sl, p in zip(present, probs) if avail[sl]]
                if not alive:
                    break
                tot = sum(p for _, p in alive)
                slot = _weighted(rng, [(sl, p / tot) for sl, p in alive]) if tot > 0 else alive[0][0]
                q_idx.append(avail[slot].pop())
                q_lab.append(slot)
        else:
            pool = [(i, slot) for slot in present for i in self.test_idx[classes[slot]]]
            picks = rng.sample(pool, min(spec["U"], len(pool)))
            q_idx = [i for i, _ in picks]
            q_lab = [sl for _, sl in picks]

        cls = torch.tensor(classes, dtype=torch.long)
        text_mode = spec["text"]
        T = (self.single if text_mode == "single" else self.text)[cls].clone()
        if text_mode == "noise":
            g = torch.Generator().manual_seed(spec["seed"] % (2 ** 31 - 1))
            sigma = rng.uniform(*SPEC_SPACE["sigma"])
            T = degrade_text(T[None], torch.tensor([sigma]), g)[0]
        elif text_mode == "shuffle":
            frac = rng.uniform(*SPEC_SPACE["shuffle_frac"])
            n = max(2, int(round(frac * C))) if C >= 2 else 0
            if n >= 2:
                who = rng.sample(range(C), n)
                perm = who[1:] + who[:1]                         # a derangement of the chosen rows
                T[torch.tensor(who)] = T[torch.tensor(perm)].clone()

        S = self.feats[torch.tensor(s_idx, dtype=torch.long)] if s_idx else torch.zeros(0, self.feats.shape[1])
        Ys = F.one_hot(torch.tensor(s_lab, dtype=torch.long), C).float() if s_idx else torch.zeros(0, C)
        return {"X": self.feats[torch.tensor(q_idx, dtype=torch.long)], "T": T, "S": S, "Ys": Ys,
                "y": torch.tensor(q_lab, dtype=torch.long), "k": k, "C": C, "U": len(q_idx),
                "source": self.name, "spec": dict(spec), "query_index": q_idx, "shot_index": s_idx}
