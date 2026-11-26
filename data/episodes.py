"""
Shared episode sampling and class-split utilities for Tether-SSL.

Used by both train_tether.py and eval/benchmark_and_plot.py so training,
validation and testing all build episodes the same way.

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
                 C_choices=(5, 10, 15), k_choices=(0, 1, 2, 4), U=80, seed=0):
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
