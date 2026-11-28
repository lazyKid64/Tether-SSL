"""
v4 evaluation harness (PREREGISTRATION.md §4-§5): stored, shared episode indices and the
paired statistics used for every comparison. Pure numpy/scipy - no torch - so it can be
unit-tested anywhere.

Episode banks
    One file per (dataset, k): the exact shot and query indices of every episode, generated
    from stable_seed("v4", dataset, k). Every method is evaluated on the same file, which
    makes all comparisons paired, and the file's SHA-256 identifies the episodes in reports.

Statistics
    paired_bootstrap   CI and two-sided p for mean(a - b); stratified (equal weight per
                       dataset) when given several strata
    holm               Holm-Bonferroni adjusted p-values
    win_tie_loss       tie <=> the paired 95% CI contains 0
    average_ranks      mean rank per method over cells (1 = best, ties share ranks)
    friedman           Friedman test across methods over cells
"""

import hashlib
import io
import random
import zlib

import numpy as np


def stable_seed(*parts):
    """Identical to data.episodes.stable_seed."""
    return zlib.crc32("|".join(str(p) for p in parts).encode()) & 0x7FFFFFFF


# --------------------------------------------------------------------------- #
# episode banks
# --------------------------------------------------------------------------- #
def make_episode_bank(labels, split, pool, k, U, n_episodes, seed):
    """labels, split: int arrays [N] (split 0 = shot pool, 1 = query pool; anything else unused).
    pool: class ids in the episode (all of them -> full-class protocol).
    Returns dict with int64 arrays shots [n, M] and queries [n, U'] (row indices into the cache)."""
    labels = np.asarray(labels)
    split = np.asarray(split)
    pool = sorted(int(c) for c in pool)
    train_idx = {c: np.flatnonzero((labels == c) & (split == 0)).tolist() for c in pool}
    test_idx = np.flatnonzero(np.isin(labels, pool) & (split == 1)).tolist()
    if not test_idx:
        raise ValueError("no query-split images in the class pool")
    kc = {c: min(k, len(train_idx[c])) for c in pool}     # a class with < k shot images gives all it has
    Uq = min(U, len(test_idx))
    rng = random.Random(int(seed))
    shots, queries = [], []
    for _ in range(n_episodes):
        s = []
        for c in pool:
            s += rng.sample(train_idx[c], kc[c])
        shots.append(s)
        queries.append(rng.sample(test_idx, Uq))
    M = sum(kc.values())
    return {"pool": np.asarray(pool, dtype=np.int64), "k": int(k), "U": int(Uq), "seed": int(seed),
            "shots": np.asarray(shots, dtype=np.int64).reshape(n_episodes, M),
            "queries": np.asarray(queries, dtype=np.int64).reshape(n_episodes, Uq)}


def make_realistic_bank(labels, split, pool, k, U, n_episodes, seed, mode, alpha=2.0, frac=0.25):
    """Secondary 'realistic' settings (PREREGISTRATION.md §4): k shots per class for every class
    in the pool, but the unlabelled queries are
        natural   - uniform over the query split (use a small U),
        dirichlet - class proportions ~ Dirichlet(alpha), sampled without replacement,
        subset    - only ceil(frac * C) randomly chosen classes are present.
    Queries are padded with -1 to a fixed width when fewer images are available."""
    labels = np.asarray(labels)
    split = np.asarray(split)
    pool = sorted(int(c) for c in pool)
    train_idx = {c: np.flatnonzero((labels == c) & (split == 0)).tolist() for c in pool}
    test_by = {c: np.flatnonzero((labels == c) & (split == 1)).tolist() for c in pool}
    n_test = sum(len(v) for v in test_by.values())
    Uq = min(U, n_test)
    kc = {c: min(k, len(train_idx[c])) for c in pool}
    rng = random.Random(int(seed))
    nprng = np.random.default_rng(int(seed))
    shots, queries = [], []
    for _ in range(n_episodes):
        s = []
        for c in pool:
            s += rng.sample(train_idx[c], kc[c])
        shots.append(s)
        if mode == "natural":
            q = rng.sample([i for c in pool for i in test_by[c]], Uq)
        elif mode == "subset":
            present = rng.sample(pool, max(1, int(np.ceil(frac * len(pool)))))
            cand = [i for c in present for i in test_by[c]]
            q = rng.sample(cand, min(Uq, len(cand)))
        elif mode == "dirichlet":
            p = nprng.dirichlet([alpha] * len(pool))
            avail = {c: rng.sample(test_by[c], len(test_by[c])) for c in pool}
            q = []
            while len(q) < Uq:
                alive = [j for j, c in enumerate(pool) if avail[c]]
                w = p[alive] / p[alive].sum()
                c = pool[alive[int(nprng.choice(len(alive), p=w))]]
                q.append(avail[c].pop())
        else:
            raise ValueError(mode)
        queries.append(q + [-1] * (Uq - len(q)))
    return {"pool": np.asarray(pool, dtype=np.int64), "k": int(k), "U": int(Uq), "seed": int(seed),
            "shots": np.asarray(shots, dtype=np.int64).reshape(n_episodes, sum(kc.values())),
            "queries": np.asarray(queries, dtype=np.int64).reshape(n_episodes, Uq)}


def bank_digest(bank):
    h = hashlib.sha256()
    for key in ("pool", "shots", "queries"):
        h.update(np.ascontiguousarray(bank[key]).tobytes())
    h.update(f"{bank['k']}|{bank['U']}|{bank['seed']}".encode())
    return h.hexdigest()


def save_bank(bank, path):
    buf = io.BytesIO()
    np.savez_compressed(buf, **{k: np.asarray(v) for k, v in bank.items()})
    with open(path, "wb") as f:
        f.write(buf.getvalue())


def load_bank(path):
    with np.load(path) as z:
        out = {k: z[k] for k in z.files}
    for key in ("k", "U", "seed"):
        out[key] = int(out[key])
    return out


def get_or_make_bank(path, labels, split, pool, k, U, n_episodes, seed):
    """Load the bank at `path` if it matches the request exactly, else create and save it."""
    import os
    if os.path.isfile(path):
        b = load_bank(path)
        same = (b["k"] == k and b["seed"] == seed and b["shots"].shape[0] == n_episodes
                and list(b["pool"]) == sorted(int(c) for c in pool)
                and b["U"] == min(U, int(np.sum(np.isin(labels, list(pool)) & (np.asarray(split) == 1)))))
        if same:
            return b
        raise ValueError(f"{path} exists but was made with different settings; delete it explicitly "
                         "if the change is intended")
    b = make_episode_bank(labels, split, pool, k, U, n_episodes, seed)
    save_bank(b, path)
    return b


# --------------------------------------------------------------------------- #
# statistics
# --------------------------------------------------------------------------- #
def _strata(x):
    if isinstance(x, np.ndarray) and x.ndim == 1:
        return [x.astype(float)]
    if isinstance(x, (list, tuple)) and x and np.ndim(x[0]) == 0:
        return [np.asarray(x, dtype=float)]
    return [np.asarray(s, dtype=float) for s in x]


def paired_bootstrap(a, b, n_boot=10000, seed=0, alpha=0.05):
    """Paired bootstrap for mean(a - b).
    a, b: per-episode values of two methods on the SAME episodes, either 1-D, or a list of
    1-D arrays (one per dataset = stratum). With strata the statistic is the unweighted
    mean over strata of the per-stratum mean difference, and resampling is done within
    each stratum. Returns dict(mean, lo, hi, p): percentile CI and two-sided p-value."""
    da = _strata(a)
    db = _strata(b)
    if len(da) != len(db) or any(x.shape != y.shape for x, y in zip(da, db)):
        raise ValueError("a and b must be paired (same strata and lengths)")
    diffs = [x - y for x, y in zip(da, db)]
    mean = float(np.mean([d.mean() for d in diffs]))
    rng = np.random.default_rng(seed)
    boots = np.zeros(n_boot)
    for d in diffs:
        n = len(d)
        idx = rng.integers(0, n, size=(n_boot, n))
        boots += d[idx].mean(axis=1)
    boots /= len(diffs)
    lo, hi = np.quantile(boots, [alpha / 2, 1 - alpha / 2])
    if np.allclose(boots, boots[0]):                       # degenerate: all differences identical
        p = 1.0 if abs(mean) < 1e-12 else 0.0
    else:
        p = 2 * min((np.sum(boots <= 0) + 1) / (n_boot + 1), (np.sum(boots >= 0) + 1) / (n_boot + 1))
    return {"mean": mean, "lo": float(lo), "hi": float(hi), "p": float(min(1.0, p))}


def mean_ci(values, n_boot=10000, seed=0):
    """Mean and percentile bootstrap 95% CI of one method's per-episode values."""
    v = np.asarray(values, dtype=float)
    r = paired_bootstrap(v, np.zeros_like(v), n_boot=n_boot, seed=seed)
    return r["mean"], r["lo"], r["hi"]


def holm(pvals):
    """Holm-Bonferroni step-down adjusted p-values, returned in the input order."""
    p = np.asarray(pvals, dtype=float)
    m = len(p)
    order = np.argsort(p)
    adj = np.empty(m)
    running = 0.0
    for rank, i in enumerate(order):
        running = max(running, (m - rank) * p[i])
        adj[i] = min(1.0, running)
    return adj.tolist()


def win_tie_loss(results):
    """results: iterable of paired_bootstrap dicts (method A minus method B, one per cell).
    Win if the CI is above 0, loss if below, tie if it contains 0."""
    w = t = l = 0
    for r in results:
        if r["lo"] > 0:
            w += 1
        elif r["hi"] < 0:
            l += 1
        else:
            t += 1
    return w, t, l


def average_ranks(table):
    """table: [n_cells, n_methods] scores (higher is better). Mean rank per method,
    1 = best, ties get the average rank."""
    from scipy.stats import rankdata
    t = np.asarray(table, dtype=float)
    ranks = np.vstack([rankdata(-row, method="average") for row in t])
    return ranks.mean(axis=0).tolist()


def friedman(table):
    """Friedman chi-square test over cells (rows) for the methods (columns)."""
    from scipy.stats import friedmanchisquare
    t = np.asarray(table, dtype=float)
    if t.shape[1] < 3 or t.shape[0] < 2:
        return float("nan"), float("nan")
    stat, p = friedmanchisquare(*[t[:, j] for j in range(t.shape[1])])
    return float(stat), float(p)
