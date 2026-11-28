"""
Shared episode sampling and class-split utilities for Tether-SSL.

Used by train_v3.py (meta-training), eval/run_baselines.py and the v3/v4 evaluation
code, so training, validation and testing all build episodes the same way.

Guarantees of EpisodicFeatureSampler.sample_batch():
  * images are drawn WITHOUT replacement, so a labelled support image can
    never re-appear as an unlabelled query (no label leakage);
  * queries are spread as evenly as possible across the C classes;
  * class -> slot assignment is random every episode (permutation
    augmentation), and the true global class ids are returned so error
    analysis can recover real class names;
  * sampling is driven by a private random.Random, so reseed(seed) gives
    an exactly repeatable stream of episodes.
"""

import random
import zlib
from dataclasses import dataclass

import torch
import torch.nn.functional as F


@dataclass
class Episode:
    text_proto: torch.Tensor     # [B, C, D]
    img_labeled: torch.Tensor    # [B, M, D]   (M = C * k, may be 0)
    y_labeled: torch.Tensor      # [B, M, C]   one-hot
    img_unlabeled: torch.Tensor  # [B, U, D]
    query_labels: torch.Tensor   # [B, U]      slot index in 0..C-1
    class_ids: torch.Tensor      # [B, C]      global class index of each slot
    support_index: torch.Tensor  # [B, M]      row index into the feature cache
    query_index: torch.Tensor    # [B, U]      row index into the feature cache
    C: int
    k: int

    def to(self, device):
        for name in ("text_proto", "img_labeled", "y_labeled", "img_unlabeled",
                     "query_labels", "class_ids", "support_index", "query_index"):
            setattr(self, name, getattr(self, name).to(device, non_blocking=True))
        return self

    def with_text_bank(self, text_bank: torch.Tensor):
        """Return a copy of this episode whose text prototypes come from another
        bank (e.g. single-template prototypes). Same images, same classes."""
        tp = text_bank.to(self.class_ids.device)[self.class_ids]
        return Episode(tp, self.img_labeled, self.y_labeled, self.img_unlabeled,
                       self.query_labels, self.class_ids, self.support_index,
                       self.query_index, self.C, self.k)


class EpisodicFeatureSampler:
    def __init__(self, image_features, image_labels, text_prototypes, class_pool,
                 C_choices=(5, 10, 15), k_choices=(0, 1, 2, 4), U=80, seed=0, hard_prob=0.0):
        self.hard_prob = float(hard_prob)
        self._nbrs = None
        self.image_features = image_features
        self.text_prototypes = text_prototypes
        self.class_pool = sorted(int(c) for c in class_pool)
        self.C_choices = list(C_choices)
        self.k_choices = list(k_choices)
        self.U = int(U)
        self.idx_by_class = {
            c: torch.nonzero(image_labels == c, as_tuple=False).flatten().tolist()
            for c in self.class_pool
        }
        empty = [c for c, v in self.idx_by_class.items() if not v]
        if empty:
            raise ValueError(f"Classes with no images in pool: {empty[:5]}")
        self.reseed(seed)

    def reseed(self, seed):
        self.rng = random.Random(int(seed))

    def sample_batch(self, batch_size, C=None, k=None, U=None):
        rng = self.rng
        C = rng.choice(self.C_choices) if C is None else int(C)
        k = rng.choice(self.k_choices) if k is None else int(k)
        U = self.U if U is None else int(U)
        if C > len(self.class_pool):
            raise ValueError(f"C={C} > {len(self.class_pool)} classes in pool")
        if U < 1:
            raise ValueError("U must be >= 1")

        sup_idx, sup_lab, qry_idx, qry_lab, cls_ids = [], [], [], [], []
        for _ in range(batch_size):
            if self.hard_prob > 0 and rng.random() < self.hard_prob:
                classes = self._hard_classes(C)        # semantically close classes
            else:
                classes = rng.sample(self.class_pool, C)   # random order = random slots
            q_per = [U // C] * C
            for i in rng.sample(range(C), U - sum(q_per)):
                q_per[i] += 1

            s_i, s_l, q_i, q_l = [], [], [], []
            for slot, c in enumerate(classes):
                cand = self.idx_by_class[c]
                need = k + q_per[slot]
                if need > len(cand):
                    raise ValueError(
                        f"class {c} has {len(cand)} images, episode needs {need}")
                picks = rng.sample(cand, need)          # no replacement
                s_i += picks[:k]
                s_l += [slot] * k
                q_i += picks[k:]
                q_l += [slot] * q_per[slot]

            q_order = list(range(U))
            rng.shuffle(q_order)
            s_order = list(range(len(s_i)))
            rng.shuffle(s_order)
            sup_idx.append([s_i[j] for j in s_order])
            sup_lab.append([s_l[j] for j in s_order])
            qry_idx.append([q_i[j] for j in q_order])
            qry_lab.append([q_l[j] for j in q_order])
            cls_ids.append(classes)

        B, M = batch_size, C * k
        D = self.image_features.shape[1]
        support_index = torch.tensor(sup_idx, dtype=torch.long).view(B, M)
        query_index = torch.tensor(qry_idx, dtype=torch.long).view(B, U)
        class_ids = torch.tensor(cls_ids, dtype=torch.long).view(B, C)
        query_labels = torch.tensor(qry_lab, dtype=torch.long).view(B, U)

        img_unlabeled = self.image_features[query_index]          # [B, U, D]
        y_labeled = torch.zeros(B, M, C)
        if M > 0:
            img_labeled = self.image_features[support_index]      # [B, M, D]
            lab = torch.tensor(sup_lab, dtype=torch.long).view(B, M)
            y_labeled.scatter_(2, lab.unsqueeze(-1), 1.0)
        else:
            img_labeled = torch.zeros(B, 0, D, dtype=self.image_features.dtype)
        text_proto = self.text_prototypes[class_ids]               # [B, C, D]

        return Episode(text_proto, img_labeled, y_labeled, img_unlabeled,
                       query_labels, class_ids, support_index, query_index, C, k)


def _hard_classes_impl(self, C):
    """Anchor class + C-1 classes drawn from its 3C nearest neighbours in text space
    (makes zero-shot harder: fine-grained, look-alike class sets). Random slot order."""
    if self._nbrs is None:
        P = F.normalize(self.text_prototypes[self.class_pool].float(), dim=-1)
        order = (P @ P.T).argsort(dim=1, descending=True).tolist()
        self._nbrs = [[self.class_pool[j] for j in row] for row in order]
    i = self.rng.randrange(len(self.class_pool))
    near = [c for c in self._nbrs[i][1:3 * C + 1]]
    picked = [self.class_pool[i]] + self.rng.sample(near, min(C - 1, len(near)))
    if len(picked) < C:                                 # tiny pools: top up randomly
        rest = [c for c in self.class_pool if c not in picked]
        picked += self.rng.sample(rest, C - len(picked))
    self.rng.shuffle(picked)
    return picked


EpisodicFeatureSampler._hard_classes = _hard_classes_impl


def degrade_text(text, sigma, generator=None):
    """Make the text prior less reliable: t' = normalize(t + sigma * u), u a random
    unit vector per class. text [B,C,D], sigma [B] (0 = unchanged)."""
    u = F.normalize(torch.randn(text.shape, generator=generator, device="cpu").to(text.device), dim=-1)
    return F.normalize(text + sigma.view(-1, 1, 1).to(text) * u, dim=-1)


def get_class_splits(cache, n_val=10, seed=42):
    """
    Three-way class split: (train, val, test), each a sorted list of ints.

    The cache stores train/test (80/20 for ImageNet-100). We carve n_val
    validation classes out of the training classes so checkpoint selection
    never sees the test classes. Deterministic given `seed`.
    """
    train = [int(c) for c in cache["train_classes"]]
    test = sorted(int(c) for c in cache["test_classes"])
    if "val_classes" in cache:
        val = sorted(int(c) for c in cache["val_classes"])
        train = sorted(set(train) - set(val))
        return sorted(train), val, test
    if not 0 < n_val < len(train):
        raise ValueError(f"n_val={n_val} must be in (0, {len(train)})")
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(train), generator=g).tolist()
    val = sorted(train[i] for i in perm[:n_val])
    tr = sorted(train[i] for i in perm[n_val:])
    return tr, val, test


def stable_seed(*parts) -> int:
    """Process-independent seed from strings/ints (Python's hash() is salted)."""
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


# ======================================================================
# Full-class protocol (v2): every class of a dataset in one episode,
# labelled shots from the TRAIN split, unlabelled queries from the TEST split.
# ======================================================================
def ensure_split(cache, train_frac=0.6, seed=42):
    """[N] long tensor: 0 = train (shots), 1 = test (queries).

    Uses the cache's own image_split when every class has images in both splits
    (Pets, DTD, Flowers, Food-101, ImageNet-100). Otherwise (EuroSAT, the
    ImageNet-1k pool) derives a deterministic per-class train_frac split.
    """
    labels = cache["image_labels"]
    split = cache.get("image_split")
    C = len(cache["class_names"])
    if split is not None:
        tr = torch.bincount(labels[split == 0], minlength=C)
        te = torch.bincount(labels[split == 1], minlength=C)
        if bool((tr > 0).all()) and bool((te > 0).all()):
            return split.long().clone()
    out = torch.zeros_like(labels)
    g = torch.Generator().manual_seed(seed)
    for c in range(C):
        idx = torch.nonzero(labels == c, as_tuple=False).flatten()
        perm = idx[torch.randperm(len(idx), generator=g)]
        n_tr = max(1, int(round(train_frac * len(idx))))
        out[perm[n_tr:]] = 1
    return out


@dataclass
class FullEpisode:
    text: torch.Tensor          # [C, D]
    shots: torch.Tensor         # [M, D]
    y_shots: torch.Tensor       # [M, C] one-hot
    queries: torch.Tensor       # [U, D]
    y_queries: torch.Tensor     # [U]   in 0..C-1
    class_ids: torch.Tensor     # [C]   global class index of each slot
    query_index: torch.Tensor   # [U]   row in the cache
    k: int

    def to(self, device):
        for n in ("text", "shots", "y_shots", "queries", "y_queries", "class_ids", "query_index"):
            setattr(self, n, getattr(self, n).to(device, non_blocking=True))
        return self


class FullClassSampler:
    """All classes of `pool` in every episode. Queries are a uniform sample of the
    pool's TEST images (natural class balance); shots are k per class from TRAIN."""

    def __init__(self, image_features, image_labels, split, text_bank, pool, seed=0):
        self.feats = image_features
        self.text_bank = text_bank
        self.pool = sorted(int(c) for c in pool)
        self.slot = {c: i for i, c in enumerate(self.pool)}
        self.train_idx = {
            c: torch.nonzero((image_labels == c) & (split == 0), as_tuple=False).flatten().tolist()
            for c in self.pool}
        in_pool = torch.isin(image_labels, torch.tensor(self.pool))
        self.test_idx = torch.nonzero(in_pool & (split == 1), as_tuple=False).flatten().tolist()
        self.labels = image_labels
        if not self.test_idx:
            raise ValueError("no test-split images in the class pool")
        self.reseed(seed)

    def reseed(self, seed):
        self.rng = random.Random(int(seed))

    def sample(self, k, U):
        rng = self.rng
        C = len(self.pool)
        s_idx, s_lab = [], []
        for c in self.pool:
            picks = rng.sample(self.train_idx[c], min(k, len(self.train_idx[c])))
            s_idx += picks
            s_lab += [self.slot[c]] * len(picks)
        q_idx = rng.sample(self.test_idx, min(U, len(self.test_idx)))
        s_t = torch.tensor(s_idx, dtype=torch.long)
        q_t = torch.tensor(q_idx, dtype=torch.long)
        y_shots = torch.zeros(len(s_idx), C)
        if s_idx:
            y_shots[torch.arange(len(s_idx)), torch.tensor(s_lab)] = 1.0
        shots = self.feats[s_t] if s_idx else torch.zeros(0, self.feats.shape[1])
        y_q = torch.tensor([self.slot[int(c)] for c in self.labels[q_t].tolist()], dtype=torch.long)
        cids = torch.tensor(self.pool, dtype=torch.long)
        return FullEpisode(self.text_bank[cids], shots, y_shots, self.feats[q_t], y_q,
                           cids, q_t, k)
