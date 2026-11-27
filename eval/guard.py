"""
FROZEN-TEST guard (PREREGISTRATION.md, §2 rule 4).

The five FROZEN-TEST datasets may be *cached* at any time, but no logits,
accuracies or predictions may be computed on them until the final run. Every
evaluation entry point loads caches through `load_eval_cache`, which refuses a
FROZEN-TEST dataset unless:
  * HEAD carries the git tag `v4-final`, and
  * no tracked file has uncommitted changes (so the tag really describes the code).

This module deliberately has no torch import at module level, so it can be unit-tested
anywhere.
"""

import os
import subprocess

FROZEN_TEST = ("caltech101", "stanford_cars", "fgvc_aircraft", "sun397", "ucf101")
DEV = ("imagenet100", "pets", "eurosat", "dtd", "flowers", "food101")
SOURCE = ("imagenet1k", "cifar100", "gtsrb", "omniglot")
ALL_EVAL = DEV + FROZEN_TEST
FINAL_TAG = "v4-final"

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


class FrozenTestLocked(PermissionError):
    """Raised when code tries to evaluate on a FROZEN-TEST dataset too early."""


def _git(*args):
    try:
        return subprocess.run(["git", *args], cwd=_ROOT, capture_output=True, text=True, timeout=30)
    except (OSError, subprocess.SubprocessError) as ex:            # git missing / hung
        return subprocess.CompletedProcess(args, 1, "", str(ex))


def head_has_final_tag():
    """(ok, reason). ok only if HEAD is tagged FINAL_TAG and tracked files are clean."""
    r = _git("tag", "--points-at", "HEAD")
    if r.returncode != 0:
        return False, f"cannot read git tags ({r.stderr.strip() or 'not a git repository'})"
    if FINAL_TAG not in r.stdout.split():
        return False, f"HEAD is not tagged '{FINAL_TAG}'"
    d = _git("status", "--porcelain", "--untracked-files=no")
    if d.returncode != 0:
        return False, "cannot read git status"
    if d.stdout.strip():
        return False, "tracked files have uncommitted changes:\n" + d.stdout.strip()
    return True, "ok"


def is_frozen(dataset):
    return dataset in FROZEN_TEST


def check_evaluation_allowed(dataset):
    """Raise FrozenTestLocked if `dataset` is FROZEN-TEST and the final tag is absent."""
    if dataset not in FROZEN_TEST:
        return
    ok, why = head_has_final_tag()
    if not ok:
        raise FrozenTestLocked(
            f"'{dataset}' is a FROZEN-TEST dataset (PREREGISTRATION.md §2). Evaluation is "
            f"only allowed from the '{FINAL_TAG}' tag: {why}")


def dataset_of_cache(path):
    """'.../sun397_siglip.pt' -> 'sun397' (the naming convention of data/cache_siglip.py)."""
    name = os.path.basename(str(path))
    return name[:-len("_siglip.pt")] if name.endswith("_siglip.pt") else name


def load_eval_cache(path):
    """torch.load a cache for EVALUATION, enforcing the FROZEN-TEST guard first.
    The guard runs on both the file name and the dataset name stored inside."""
    check_evaluation_allowed(dataset_of_cache(path))
    import torch
    cache = torch.load(path, map_location="cpu", weights_only=False)
    check_evaluation_allowed(cache.get("meta", {}).get("dataset", ""))
    return cache
