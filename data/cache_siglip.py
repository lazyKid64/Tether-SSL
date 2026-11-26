"""
Tether-SSL: pre-extract aligned, L2-normalised SigLIP image embeddings and
multi-template text prototypes for episodic in-context SSL.

One .pt file per dataset:
    image_features   float32 [N, 768]        L2-normalised SigLIP image embeddings
    image_labels     long    [N]             class index in [0, C_total)
    image_split      long    [N]             source split (0 = train/trainval, 1 = val/test)
    text_prototypes  float32 [C_total, 768]  mean of L2-normalised template embeddings, re-normalised
    single_text_prototypes float32 [C_total, 768]  "a photo of a {}." only (prompt-ensembling ablation)
    class_names      list[str]               human-readable names used in the prompts
    class_ids        list[str]               raw ids (e.g. ImageNet wnids / torchvision class strings)
    train_classes    long    [C_train]       class indices for episodic meta-training
    test_classes     long    [C_test]        disjoint held-out (unseen) class indices
    templates        list[str]
    logit_scale, logit_bias  float           SigLIP's learned calibration (for zero-shot logits)
    meta             dict                    model name, seed, dataset, image paths, ...

Usage (Kaggle T4 / P100, 16 GB):
    python data/cache_siglip.py --dataset imagenet100 --data_dir /kaggle/input/imagenet100 \
        --out_path /kaggle/working/cache/imagenet100_siglip.pt --batch_size 256
    python data/cache_siglip.py --dataset eurosat --data_dir /kaggle/working/tv_data \
        --out_path /kaggle/working/cache/eurosat_siglip.pt
    python data/cache_siglip.py --dataset pets --data_dir /kaggle/working/tv_data \
        --out_path /kaggle/working/cache/pets_siglip.pt

Patch an EXISTING cache with single-template prototypes (no image re-encoding, ~1 min):
    python data/cache_siglip.py --dataset imagenet100 --text_only \
        --in_path /kaggle/input/<your-cache-dataset>/imagenet100_siglip.pt \
        --out_path /kaggle/working/cache/imagenet100_siglip.pt

Requires: torch, torchvision, transformers (>=4.37, SigLIP support), sentencepiece, pillow, tqdm.
"""

import argparse
import json
import os
import time

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from tqdm import tqdm

MODEL_NAME = "google/siglip-base-patch16-224"
EMBED_DIM = 768
SPLIT_SEED = 42
IMG_EXTS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

TEMPLATES = [
    "a photo of a {}.",
    "a clear, centered photograph of a {}.",
    "a close-up photo showing the visual features of a {}.",
    "an image of a {} in its natural environment.",
    "a high-resolution picture of a {}.",
    "a cropped view of a {}.",
]

# torchvision EuroSAT folder names -> natural-language names (CoOp convention).
EUROSAT_NAMES = {
    "AnnualCrop": "annual crop land",
    "Forest": "forest",
    "HerbaceousVegetation": "herbaceous vegetation land",
    "Highway": "highway or road",
    "Industrial": "industrial buildings",
    "Pasture": "pasture land",
    "PermanentCrop": "permanent crop land",
    "Residential": "residential buildings",
    "River": "river",
    "SeaLake": "sea or lake",
}

# Default number of held-out (unseen) classes per dataset.
DEFAULT_NUM_TEST_CLASSES = {"imagenet100": 20, "eurosat": 2, "pets": 7}


# --------------------------------------------------------------------------- #
# Dataset sources: each returns (samples, class_ids, class_names)
#   samples: list of (image_ref, label, split_flag); image_ref is a path or an
#            index into a torchvision dataset object.
# --------------------------------------------------------------------------- #
def _list_images(folder):
    return sorted(
        os.path.join(folder, f) for f in os.listdir(folder) if f.lower().endswith(IMG_EXTS)
    )


def _load_imagenet_labels(data_dir, wnids):
    """Find a wnid -> readable-name mapping (Kaggle ImageNet100 ships Labels.json)."""
    for cand in ("Labels.json", "labels.json", "class_names.json"):
        p = os.path.join(data_dir, cand)
        if os.path.isfile(p):
            with open(p, "r", encoding="utf-8") as f:
                mapping = json.load(f)
            missing = [w for w in wnids if w not in mapping]
            if missing:
                raise ValueError(f"{p} is missing {len(missing)} wnids, e.g. {missing[:3]}")
            # "robin, American robin, Turdus migratorius" -> "robin"
            return [mapping[w].split(",")[0].strip() for w in wnids]
    raise FileNotFoundError(
        f"No Labels.json found in {data_dir}. Provide a JSON mapping wnid -> class name "
        "(e.g. the Labels.json from the Kaggle 'imagenet100' dataset); prompts built from "
        "raw wnids would make the text prototypes meaningless."
    )


def build_imagenet100(data_dir, max_per_class=None):
    """Supports the Kaggle layout (train.X1..X4 + val.X, as used by the original repo),
    a train/ + val/ layout, or a flat <class>/<img> layout."""
    if not os.path.isdir(data_dir):
        raise FileNotFoundError(f"--data_dir does not exist: {data_dir}")
    entries = sorted(os.listdir(data_dir))
    train_roots = [os.path.join(data_dir, e) for e in entries
                   if e.startswith("train") and os.path.isdir(os.path.join(data_dir, e))]
    val_roots = [os.path.join(data_dir, e) for e in entries
                 if e.startswith("val") and os.path.isdir(os.path.join(data_dir, e))]
    if not train_roots and not val_roots:  # flat layout
        train_roots = [data_dir]

    wnids = set()
    for root in train_roots + val_roots:
        wnids.update(d for d in os.listdir(root) if os.path.isdir(os.path.join(root, d)))
    wnids = sorted(wnids)
    assert len(wnids) == 100, f"Expected 100 ImageNet100 classes, found {len(wnids)} in {data_dir}"

    class_names = _load_imagenet_labels(data_dir, wnids)
    samples = []
    for label, wnid in enumerate(wnids):
        per_split = []
        for split_flag, roots in ((0, train_roots), (1, val_roots)):
            for root in roots:
                cdir = os.path.join(root, wnid)
                if os.path.isdir(cdir):
                    per_split.extend((p, label, split_flag) for p in _list_images(cdir))
        if max_per_class is not None and len(per_split) > max_per_class:
            g = torch.Generator().manual_seed(SPLIT_SEED + label)
            keep = torch.randperm(len(per_split), generator=g)[:max_per_class].sort().values
            per_split = [per_split[i] for i in keep.tolist()]
        assert len(per_split) > 0, f"Class {wnid} has no images"
        samples.extend(per_split)
    return samples, wnids, class_names, None


def build_eurosat(data_dir, max_per_class=None):
    from torchvision.datasets import EuroSAT
    ds = EuroSAT(root=data_dir, download=True)
    class_ids = list(ds.classes)
    class_names = [EUROSAT_NAMES.get(c, c) for c in class_ids]
    targets = [t for _, t in ds.samples]
    samples = [(i, t, 0) for i, t in enumerate(targets)]
    samples = _cap_per_class(samples, max_per_class)
    return samples, class_ids, class_names, {0: ds}


def build_pets(data_dir, max_per_class=None):
    from torchvision.datasets import OxfordIIITPet
    sources, samples = {}, []
    for split_flag, split in ((0, "trainval"), (1, "test")):
        ds = OxfordIIITPet(root=data_dir, split=split, target_types="category", download=True)
        sources[split_flag] = ds
        # torchvision stores per-image category ids in the private `_labels`; fall back
        # to a (slow) full pass if a future version renames it.
        labels = getattr(ds, "_labels", None)
        if labels is None:
            labels = [ds[i][1] for i in range(len(ds))]
        samples.extend((i, int(t), split_flag) for i, t in enumerate(labels))
    class_ids = list(sources[0].classes)  # e.g. "American Bulldog"
    assert class_ids == list(sources[1].classes), "trainval/test class lists differ"
    class_names = list(class_ids)  # keep torchvision's breed casing (proper nouns)
    samples = _cap_per_class(samples, max_per_class)
    return samples, class_ids, class_names, sources


def _cap_per_class(samples, max_per_class):
    if max_per_class is None:
        return samples
    by_cls = {}
    for s in samples:
        by_cls.setdefault(s[1], []).append(s)
    out = []
    for c in sorted(by_cls):
        lst = by_cls[c]
        if len(lst) > max_per_class:
            g = torch.Generator().manual_seed(SPLIT_SEED + c)
            keep = torch.randperm(len(lst), generator=g)[:max_per_class].sort().values
            lst = [lst[i] for i in keep.tolist()]
        out.extend(lst)
    return out


BUILDERS = {"imagenet100": build_imagenet100, "eurosat": build_eurosat, "pets": build_pets}


class ImageListDataset(Dataset):
    """Yields (PIL RGB image, index). Preprocessing happens in the collate fn with the
    official SigLIP image processor so features match the model's training pipeline."""

    def __init__(self, samples, sources):
        self.samples = samples
        self.sources = sources

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        ref, _, split_flag = self.samples[idx]
        if isinstance(ref, str):
            img = Image.open(ref)
        else:
            img = self.sources[split_flag][ref][0]
        return img.convert("RGB"), idx


class SiglipCollate:
    def __init__(self, image_processor):
        self.image_processor = image_processor

    def __call__(self, batch):
        imgs, idxs = zip(*batch)
        pixel_values = self.image_processor(images=list(imgs), return_tensors="pt")["pixel_values"]
        return pixel_values, torch.tensor(idxs, dtype=torch.long)


# --------------------------------------------------------------------------- #
# Encoding
# --------------------------------------------------------------------------- #
def _as_tensor(out):
    """transformers <5 returns a tensor from get_*_features; v5 may return a ModelOutput."""
    if isinstance(out, torch.Tensor):
        return out
    if getattr(out, "pooler_output", None) is not None:
        return out.pooler_output
    raise TypeError(f"Unexpected feature output type: {type(out)}")


def deterministic_class_split(num_classes, num_test, seed=SPLIT_SEED):
    assert 0 < num_test < num_classes, f"num_test={num_test} must be in (0, {num_classes})"
    g = torch.Generator().manual_seed(seed)
    perm = torch.randperm(num_classes, generator=g)
    test = perm[:num_test].sort().values
    train = perm[num_test:].sort().values
    return train.long(), test.long()


@torch.no_grad()
def encode_text_prototypes(model, tokenizer, class_names, device, use_amp):
    """[C, 768]: per-template L2-normalise -> mean over templates -> L2-normalise."""
    C, T = len(class_names), len(TEMPLATES)
    prompts = [t.format(name) for name in class_names for t in TEMPLATES]  # class-major
    tok = tokenizer(prompts, padding="max_length", max_length=64, truncation=True,
                    return_tensors="pt")
    feats = []
    for s in range(0, len(prompts), 256):
        ids = tok["input_ids"][s:s + 256].to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            out = _as_tensor(model.get_text_features(input_ids=ids))
        feats.append(F.normalize(out.float(), dim=-1).cpu())
    feats = torch.cat(feats).view(C, T, -1)
    assert feats.shape == (C, T, EMBED_DIM), f"text feats {tuple(feats.shape)}"
    protos = F.normalize(feats.mean(dim=1), dim=-1)
    # Single-template prototypes ("a photo of a {}.") for the prompt-ensembling ablation.
    assert TEMPLATES[0] == "a photo of a {}."
    single = F.normalize(feats[:, 0, :], dim=-1)
    # Template agreement diagnostic: mean cosine of each template to its prototype.
    template_cos = (feats * protos[:, None, :]).sum(-1).mean().item()
    return protos.contiguous(), single.contiguous(), template_cos


@torch.no_grad()
def encode_images(model, loader, n_total, device, use_amp):
    out_feats = torch.empty(n_total, EMBED_DIM, dtype=torch.float32)
    filled = torch.zeros(n_total, dtype=torch.bool)
    for pixel_values, idxs in tqdm(loader, desc="Encoding images"):
        pixel_values = pixel_values.to(device, non_blocking=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            f = _as_tensor(model.get_image_features(pixel_values=pixel_values))
        out_feats[idxs] = F.normalize(f.float(), dim=-1).cpu()
        filled[idxs] = True
    assert bool(filled.all()), f"{int((~filled).sum())} images were not encoded"
    return out_feats


# --------------------------------------------------------------------------- #
# Validation
# --------------------------------------------------------------------------- #
def validate(cache, num_test_expected):
    x, y = cache["image_features"], cache["image_labels"]
    P = cache["text_prototypes"]
    tr, te = cache["train_classes"], cache["test_classes"]
    C = len(cache["class_names"])
    N = x.shape[0]
    checks = []

    def check(name, cond, detail=""):
        checks.append((name, bool(cond), detail))

    check("image_features dtype float32", x.dtype == torch.float32, str(x.dtype))
    check("image_features shape [N, 768]", x.dim() == 2 and x.shape[1] == EMBED_DIM, str(tuple(x.shape)))
    check("image_labels dtype long", y.dtype == torch.long, str(y.dtype))
    check("image_labels shape [N]", y.shape == (N,), str(tuple(y.shape)))
    check("image_split shape [N]", cache["image_split"].shape == (N,), str(tuple(cache["image_split"].shape)))
    check("text_prototypes dtype float32", P.dtype == torch.float32, str(P.dtype))
    check("text_prototypes shape [C_total, 768]", P.shape == (C, EMBED_DIM), str(tuple(P.shape)))
    check("labels in [0, C_total)", int(y.min()) >= 0 and int(y.max()) < C, f"min={int(y.min())} max={int(y.max())} C={C}")
    counts = torch.bincount(y, minlength=C)
    check("every class has images", bool((counts > 0).all()), f"min/max per class = {int(counts.min())}/{int(counts.max())}")
    check("no NaN/Inf in features", bool(torch.isfinite(x).all() and torch.isfinite(P).all()))
    img_norm_err = (x.norm(dim=-1) - 1).abs().max().item()
    txt_norm_err = (P.norm(dim=-1) - 1).abs().max().item()
    check("image features unit-norm", img_norm_err < 1e-4, f"max|‖x‖-1| = {img_norm_err:.2e}")
    check("text prototypes unit-norm", txt_norm_err < 1e-4, f"max|‖p‖-1| = {txt_norm_err:.2e}")
    S = cache.get("single_text_prototypes")
    check("single_text_prototypes present", S is not None)
    if S is not None:
        check("single_text_prototypes shape [C_total, 768]", S.shape == (C, EMBED_DIM), str(tuple(S.shape)))
        s_err = (S.norm(dim=-1) - 1).abs().max().item()
        check("single_text_prototypes unit-norm", s_err < 1e-4, f"max|‖s‖-1| = {s_err:.2e}")
    check("train/test classes disjoint", len(set(tr.tolist()) & set(te.tolist())) == 0)
    check("train ∪ test = all classes", sorted(tr.tolist() + te.tolist()) == list(range(C)),
          f"|train|={len(tr)} |test|={len(te)}")
    check("num test classes", len(te) == num_test_expected, f"{len(te)} (expected {num_test_expected})")
    proto_sim = P @ P.T
    off_diag = proto_sim[~torch.eye(C, dtype=torch.bool)]
    check("prototypes distinct", off_diag.max().item() < 0.999, f"max off-diag cos = {off_diag.max().item():.4f}")

    # Zero-shot sanity check: verifies image/text spaces are actually aligned.
    acc_all = ((x @ P.T).argmax(-1) == y).float().mean().item()
    te_mask = torch.isin(y, te)
    Pte = P[te]
    remap = torch.full((C,), -1, dtype=torch.long)
    remap[te] = torch.arange(len(te))
    acc_te = ((x[te_mask] @ Pte.T).argmax(-1) == remap[y[te_mask]]).float().mean().item()
    chance = 1.0 / C
    check("zero-shot acc (all classes) > 2x chance", acc_all > 2 * chance,
          f"{acc_all * 100:.2f}% (chance {chance * 100:.2f}%)")

    print("\n================ VALIDATION ================")
    for name, ok, detail in checks:
        print(f"[{'PASS' if ok else 'FAIL'}] {name}" + (f"  ->  {detail}" if detail else ""))
    print(f"[INFO] N={N}  C_total={C}  C_train={len(tr)}  C_test={len(te)}")
    print(f"[INFO] zero-shot acc, all {C} classes: {acc_all * 100:.2f}%")
    print(f"[INFO] zero-shot acc, {len(te)} unseen test classes only: {acc_te * 100:.2f}%")
    print(f"[INFO] mean template->prototype cosine: {cache['meta']['template_agreement']:.4f}")
    print(f"[INFO] mean off-diagonal prototype cosine: {off_diag.mean().item():.4f}")
    print(f"[INFO] train classes: {tr.tolist()}")
    print(f"[INFO] test  classes: {te.tolist()}")
    print(f"[INFO] test class names: {[cache['class_names'][i] for i in te.tolist()]}")
    print("============================================")
    failed = [n for n, ok, _ in checks if not ok]
    if failed:
        raise AssertionError(f"Validation failed: {failed}")


# --------------------------------------------------------------------------- #
def parse_args():
    p = argparse.ArgumentParser(description="Cache SigLIP image embeddings + text prototypes.")
    p.add_argument("--dataset", required=True, choices=sorted(BUILDERS))
    p.add_argument("--data_dir", default=None,
                   help="imagenet100: local root (train.X*/val.X/Labels.json). "
                        "eurosat/pets: torchvision download root. Not needed with --text_only.")
    p.add_argument("--out_path", required=True, help="Output .pt file.")
    p.add_argument("--text_only", action="store_true",
                   help="Re-encode ONLY the text prototypes (multi + single template) of an "
                        "existing cache and add them to it. No images are re-encoded (~1 min).")
    p.add_argument("--in_path", default=None,
                   help="Existing cache to patch with --text_only (default: --out_path). "
                        "Can be a read-only /kaggle/input path.")
    p.add_argument("--batch_size", type=int, default=256)
    p.add_argument("--num_workers", type=int, default=min(4, os.cpu_count() or 1))
    p.add_argument("--max_per_class", type=int, default=None,
                   help="Optional deterministic cap on images per class (faster caching).")
    p.add_argument("--num_test_classes", type=int, default=None,
                   help="Held-out unseen classes (default: imagenet100=20, eurosat=2, pets=7).")
    p.add_argument("--no_fp16", action="store_true", help="Disable fp16 autocast on GPU.")
    return p.parse_args()


def main():
    args = parse_args()
    from transformers import AutoModel, AutoProcessor

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_fp16
    print(f"Device: {device} | fp16 autocast: {use_amp} | model: {MODEL_NAME}")

    if args.text_only:
        in_path = args.in_path or args.out_path
        cache = torch.load(in_path, map_location="cpu", weights_only=False)
        processor = AutoProcessor.from_pretrained(MODEL_NAME)
        model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()
        protos, single, template_cos = encode_text_prototypes(
            model, processor.tokenizer, cache["class_names"], device, use_amp)
        drift = (protos - cache["text_prototypes"].float()).abs().max().item()
        print(f"Re-encoded {len(cache['class_names'])} classes; max |Δ| vs stored "
              f"multi-template prototypes = {drift:.2e} (should be ~1e-3 or less)")
        cache["text_prototypes"] = protos.float()
        cache["single_text_prototypes"] = single.float()
        cache["meta"]["template_agreement"] = template_cos
        os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
        torch.save(cache, args.out_path)
        print(f"Saved {args.out_path}")
        num_test = len(cache["test_classes"])
        validate(torch.load(args.out_path, map_location="cpu", weights_only=False), num_test)
        return

    if args.data_dir is None:
        raise SystemExit("--data_dir is required unless --text_only is set")
    samples, class_ids, class_names, sources = BUILDERS[args.dataset](args.data_dir, args.max_per_class)
    C = len(class_names)
    num_test = args.num_test_classes or DEFAULT_NUM_TEST_CLASSES[args.dataset]
    train_classes, test_classes = deterministic_class_split(C, num_test, SPLIT_SEED)
    print(f"Dataset {args.dataset}: {len(samples)} images, {C} classes "
          f"({len(train_classes)} train / {len(test_classes)} unseen test)")

    processor = AutoProcessor.from_pretrained(MODEL_NAME)
    model = AutoModel.from_pretrained(MODEL_NAME).to(device).eval()

    t0 = time.time()
    text_prototypes, single_text_prototypes, template_cos = encode_text_prototypes(
        model, processor.tokenizer, class_names, device, use_amp)
    assert text_prototypes.shape == (C, EMBED_DIM)

    loader = DataLoader(
        ImageListDataset(samples, sources),
        batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers,
        pin_memory=device.type == "cuda", collate_fn=SiglipCollate(processor.image_processor),
        persistent_workers=args.num_workers > 0,
    )
    image_features = encode_images(model, loader, len(samples), device, use_amp)
    image_labels = torch.tensor([s[1] for s in samples], dtype=torch.long)
    image_split = torch.tensor([s[2] for s in samples], dtype=torch.long)
    assert image_features.shape == (len(samples), EMBED_DIM)
    assert image_labels.shape == (len(samples),)
    elapsed = time.time() - t0

    cache = {
        "image_features": image_features.contiguous(),
        "image_labels": image_labels,
        "image_split": image_split,
        "text_prototypes": text_prototypes.float(),
        "single_text_prototypes": single_text_prototypes.float(),
        "class_names": class_names,
        "class_ids": class_ids,
        "train_classes": train_classes,
        "test_classes": test_classes,
        "templates": list(TEMPLATES),
        "logit_scale": float(model.logit_scale.exp().item()),
        "logit_bias": float(model.logit_bias.item()),
        "meta": {
            "model_name": MODEL_NAME,
            "dataset": args.dataset,
            "split_seed": SPLIT_SEED,
            "max_per_class": args.max_per_class,
            "fp16": use_amp,
            "template_agreement": template_cos,
            "image_refs": [s[0] if isinstance(s[0], str) else f"{s[2]}:{s[0]}" for s in samples],
            "encode_seconds": elapsed,
        },
    }

    os.makedirs(os.path.dirname(os.path.abspath(args.out_path)), exist_ok=True)
    torch.save(cache, args.out_path)
    size_mb = os.path.getsize(args.out_path) / 2 ** 20
    print(f"\nSaved {args.out_path} ({size_mb:.1f} MB) in {elapsed:.1f}s of encoding")

    # Validate what is actually on disk, not the in-memory copy.
    reloaded = torch.load(args.out_path, map_location="cpu", weights_only=False)
    assert torch.equal(reloaded["image_features"], cache["image_features"]), "reload mismatch"
    validate(reloaded, num_test)


if __name__ == "__main__":
    main()
