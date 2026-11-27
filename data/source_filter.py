"""
Remove SOURCE classes that overlap ANY of the 11 evaluation datasets (6 DEV + 5 FROZEN-TEST),
as pre-registered (PREREGISTRATION.md §2, "Rules for overlap removal").

A SOURCE class is removed when its name
  * equals an evaluation class name after normalisation (case, punctuation, plural 's'), or
  * has text-embedding cosine >= --sim_threshold (default 0.9, as in v3) with an evaluation
    class name, both embedded with SigLIP as "a photo of a {name}.".
ImageNet-1k additionally keeps its v3 rule-based exclusions (they were applied when its
cache was built).

Only class NAMES are read from the evaluation caches - no image feature, logit or accuracy.
Output (JSON, committed to the repo afterwards):
    {"threshold": 0.9, "eval_datasets": [...],
     "sources": {"cifar100": {"n_classes": 100, "keep": [...], "removed": [[i, name, why], ...]}, ...}}

    python -u data/source_filter.py --cache_dirs <old v1-v3 caches> /kaggle/working/cache_v4 \
        --out /kaggle/working/ICL_Semi/results/source_keep.json
"""

import argparse
import json
import os
import re
import sys

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from eval.guard import ALL_EVAL  # noqa: E402

SOURCE_CACHES = {"imagenet1k": "imagenet1k_train_siglip.pt", "cifar100": "cifar100_siglip.pt",
                 "gtsrb": "gtsrb_siglip.pt", "omniglot": "omniglot_siglip.pt"}


def clean_name(name):
    """Strip the '(n01234567)' wnid suffix added to disambiguate ImageNet names."""
    return re.sub(r"\s*\(n\d{8}\)\s*$", "", str(name)).strip()


def norm_name(name):
    n = re.sub(r"[^a-z0-9]", "", clean_name(name).lower())
    return n[:-1] if n.endswith("s") and len(n) > 3 else n


def exact_matches(src_names, eval_names):
    """{source index: (dataset, eval name)} for normalised-name matches."""
    table = {}
    for ds, n in eval_names:
        table.setdefault(norm_name(n), (ds, n))
    return {i: table[norm_name(n)] for i, n in enumerate(src_names) if norm_name(n) in table}


def decide(src_names, eval_names, sim, threshold):
    """sim: [n_src, n_eval] cosine matrix (nested lists or array). Returns (keep, removed)."""
    exact = exact_matches(src_names, eval_names)
    keep, removed = [], []
    for i, n in enumerate(src_names):
        row = sim[i]
        j = max(range(len(row)), key=lambda t: row[t])
        if i in exact:
            removed.append([i, n, f"same name as {exact[i][0]}:'{exact[i][1]}'"])
        elif row[j] >= threshold:
            removed.append([i, n, f"name similar to {eval_names[j][0]}:'{eval_names[j][1]}' (cos {row[j]:.3f})"])
        else:
            keep.append(i)
    return keep, removed


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n")[1])
    p.add_argument("--cache_dirs", nargs="+", required=True,
                   help="folders holding the *_siglip.pt caches (searched in order)")
    p.add_argument("--out", required=True)
    p.add_argument("--sim_threshold", type=float, default=0.9)
    p.add_argument("--allow_missing", action="store_true",
                   help="debug only: run even if some of the 11 evaluation caches are missing")
    args = p.parse_args()

    import torch
    import torch.nn.functional as F
    from transformers import AutoModel, AutoProcessor
    from data.cache_siglip import MODEL_NAME, _as_tensor

    def find(fname):
        for d in args.cache_dirs:
            if os.path.isfile(os.path.join(d, fname)):
                return os.path.join(d, fname)
        return None

    eval_names, missing = [], []
    for ds in ALL_EVAL:
        path = find(f"{ds}_siglip.pt")
        if path is None:
            missing.append(ds)
            continue
        names = torch.load(path, map_location="cpu", weights_only=False)["class_names"]   # names only
        eval_names += [(ds, clean_name(n)) for n in names]
        print(f"  eval names: {ds:14s} {len(names)} classes")
    if missing and not args.allow_missing:
        raise SystemExit(f"missing evaluation caches {missing}: the pre-registered filter needs all 11")

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    proc = AutoProcessor.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    @torch.no_grad()
    def embed(texts):
        out = []
        for s in range(0, len(texts), 256):
            tok = proc.tokenizer([f"a photo of a {t}." for t in texts[s:s + 256]], padding="max_length",
                                 max_length=64, truncation=True, return_tensors="pt")
            f = _as_tensor(model.get_text_features(input_ids=tok["input_ids"].to(device)))
            out.append(F.normalize(f.float(), dim=-1).cpu())
        return torch.cat(out)

    B = embed([n for _, n in eval_names])
    result = {"threshold": args.sim_threshold, "eval_datasets": [d for d in ALL_EVAL if d not in missing],
              "sources": {}}
    for src, fname in SOURCE_CACHES.items():
        path = find(fname)
        if path is None:
            print(f"[skip] {src}: {fname} not found")
            continue
        names = [clean_name(n) for n in torch.load(path, map_location="cpu", weights_only=False)["class_names"]]
        sim = (embed(names) @ B.T).tolist()
        keep, removed = decide(names, eval_names, sim, args.sim_threshold)
        result["sources"][src] = {"n_classes": len(names), "keep": keep, "removed": removed}
        print(f"\n{src}: keep {len(keep)} / {len(names)} classes, removed {len(removed)}")
        for i, n, why in removed:
            print(f"  - [{i}] {n!r}: {why}")
    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", encoding="utf-8") as f:
        json.dump(result, f, indent=1)
    print(f"\n✓ wrote {args.out}")


if __name__ == "__main__":
    main()
