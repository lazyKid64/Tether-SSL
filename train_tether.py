"""
NOTE: exploratory prototype, kept for the record only. It is not used by the final
method (models/tether_v3.py, models/tether_v4.py) or by any reported result; see
README §2 for why this learned feature-transform approach was abandoned.

Tether-SSL episodic training on cached SigLIP .pt feature files.

Class splits (ImageNet-100):  70 train / 10 val / 20 test.
  * Training episodes use the 70 train classes.
  * Checkpoint selection uses fixed-seed episodes on the 10 val classes.
  * The 20 test classes are only touched by eval/benchmark_and_plot.py.

Kaggle commands (one per notebook cell):

  # smoke test (~2 min): checks speed, NaNs, and that loss falls below ln(C)
  !python -u train_tether.py --cache_path /kaggle/working/cache/imagenet100_siglip.pt \
      --ablation full --steps 300 --val_every 300 --val_episodes 50 --ckpt_dir /kaggle/working/ckpt_smoke

  !python -u train_tether.py --cache_path /kaggle/working/cache/imagenet100_siglip.pt --ablation full
  !python -u train_tether.py --cache_path /kaggle/working/cache/imagenet100_siglip.pt --ablation no_text_adapter
  !python -u train_tether.py --cache_path /kaggle/working/cache/imagenet100_siglip.pt --ablation unimodal_only

Requires: torch >= 2.3, tqdm.
"""

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR

try:
    from tqdm import tqdm
except ImportError:
    def tqdm(it, **_kw):
        return it

_ROOT = os.path.dirname(os.path.abspath(__file__))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

from data.episodes import EpisodicFeatureSampler, get_class_splits, stable_seed  # noqa: E402
from models.tether_ssl import TetherSSL, spectral_subspace_loss                 # noqa: E402

# ablation -> (use_text, use_text_adapter)
ABLATIONS = {
    "full": (True, True),
    "no_text_adapter": (True, False),
    "unimodal_only": (False, False),
}


# ======================================================================
# Helpers shared with eval/benchmark_and_plot.py
# ======================================================================
def ckpt_path_for(ckpt_dir, ablation):
    return Path(ckpt_dir) / f"tether_ssl_{ablation}_best.pt"


def load_checkpoint(path, device):
    """Rebuild a model exactly as it was trained. Returns (model, ckpt_dict)."""
    ckpt = torch.load(path, map_location=device, weights_only=False)
    model = TetherSSL(**ckpt["model_config"]).to(device)
    model.load_state_dict(ckpt["model_state_dict"])
    model.eval()
    return model, ckpt


def run_model(model, ep, use_text_adapter=True, return_aux=False):
    return model(ep.text_proto, ep.img_labeled, ep.y_labeled, ep.img_unlabeled,
                 use_text_adapter=use_text_adapter, return_aux=return_aux)


@torch.no_grad()
def evaluate_accuracy(model, sampler, seed, n_episodes, C, k, device,
                      use_text_adapter=True, use_amp=False, chunk=50):
    """Mean query accuracy over a fixed (seeded) set of episodes."""
    model.eval()
    sampler.reseed(seed)
    accs, left = [], n_episodes
    while left > 0:
        b = min(chunk, left)
        ep = sampler.sample_batch(b, C=C, k=k).to(device)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits = run_model(model, ep, use_text_adapter)
        accs.append((logits.argmax(-1) == ep.query_labels).float().mean(1).cpu())
        left -= b
    return torch.cat(accs).mean().item()


# ======================================================================
# Training
# ======================================================================
def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = device.type == "cuda" and not args.no_amp
    use_text, use_text_adapter = ABLATIONS[args.ablation]
    print(f"Device: {device} | AMP: {use_amp} | ablation: {args.ablation} "
          f"(use_text={use_text}, use_text_adapter={use_text_adapter})")

    k_choices, val_k = list(args.k_choices), list(args.val_k_shots)
    if not use_text:  # unimodal cannot do zero-shot
        k_choices = [k for k in k_choices if k > 0]
        val_k = [k for k in val_k if k > 0]
        print(f"  unimodal: k=0 removed -> k_choices={k_choices}, val_k_shots={val_k}")

    # ── data ──────────────────────────────────────────────────────────
    cache = torch.load(args.cache_path, map_location="cpu", weights_only=False)
    feats, labels = cache["image_features"].float(), cache["image_labels"]
    protos = cache["text_prototypes"].float()
    train_cls, val_cls, test_cls = get_class_splits(cache, args.n_val_classes, args.split_seed)
    print(f"Cache: {feats.shape[0]} images, {len(cache['class_names'])} classes | "
          f"split {len(train_cls)} train / {len(val_cls)} val / {len(test_cls)} test")
    assert not (set(train_cls) & set(val_cls)) and not (set(train_cls) & set(test_cls))

    train_sampler = EpisodicFeatureSampler(feats, labels, protos, train_cls,
                                           args.C_choices, k_choices, args.U, args.seed)
    val_sampler = EpisodicFeatureSampler(feats, labels, protos, val_cls, U=args.U)
    val_C = min(args.val_C, len(val_cls))

    # ── model ─────────────────────────────────────────────────────────
    torch.manual_seed(args.seed)
    model_config = dict(D=feats.shape[1], d_model=args.d_model, n_heads=args.n_heads,
                        n_layers_rep=args.n_layers_rep, phi_dim=args.phi_dim,
                        n_layers_sup=args.n_layers_sup, use_text=use_text)
    model = TetherSSL(**model_config).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in params):,}")

    optimizer = AdamW(params, lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        t = (step - args.warmup) / max(1, args.steps - args.warmup)
        floor = args.min_lr / args.lr
        return floor + (1 - floor) * 0.5 * (1 + math.cos(math.pi * min(1.0, t)))

    scheduler = LambdaLR(optimizer, lr_lambda)
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    log_path = ckpt_dir / f"train_log_{args.ablation}.json"
    best_path = ckpt_path_for(ckpt_dir, args.ablation)
    logs, best_val = [], -1.0

    def save(path, step, val_metrics):
        torch.save({
            "step": step,
            "ablation": args.ablation,
            "use_text_adapter": use_text_adapter,
            "model_config": model_config,
            "model_state_dict": model.state_dict(),
            "val_metrics": val_metrics,
            "splits": {"train": train_cls, "val": val_cls, "test": test_cls},
            "args": vars(args),
        }, path)

    # ── loop ──────────────────────────────────────────────────────────
    model.train()
    t0 = time.time()
    run = dict(loss=0.0, ce=0.0, spec=0.0, acc=0.0, n=0)
    bad_steps = 0
    pbar = tqdm(range(1, args.steps + 1), desc="Training", dynamic_ncols=True)
    for step in pbar:
        ep = train_sampler.sample_batch(args.batch_size).to(device)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=use_amp):
            logits, aux = run_model(model, ep, use_text_adapter, return_aux=True)
            ce = F.cross_entropy(logits.float().reshape(-1, ep.C), ep.query_labels.reshape(-1))
            loss = ce
            spec = torch.zeros((), device=device)
            if args.spectral_weight > 0:
                img = torch.cat([ep.img_labeled, ep.img_unlabeled], dim=1)
                k_eig = min(args.spectral_k, img.shape[1] - 1)
                phi_img = aux["phi"][:, aux["n_text"]:, :k_eig]
                spec = spectral_subspace_loss(phi_img, img, k_eig)
                loss = loss + args.spectral_weight * spec

        if not torch.isfinite(loss):
            bad_steps += 1
            print(f"\n[warn] non-finite loss at step {step} (C={ep.C}, k={ep.k}); skipped")
            if bad_steps > 50:
                raise RuntimeError("More than 50 non-finite losses; stopping. Try --no_amp.")
            scheduler.step()
            continue

        scaler.scale(loss).backward()
        scaler.unscale_(optimizer)
        nn.utils.clip_grad_norm_(params, max_norm=args.clip)
        scaler.step(optimizer)
        scaler.update()
        scheduler.step()

        with torch.no_grad():
            acc = (logits.argmax(-1) == ep.query_labels).float().mean().item()
        run["loss"] += loss.item(); run["ce"] += ce.item(); run["spec"] += spec.item()
        run["acc"] += acc; run["n"] += 1
        if step % 20 == 0:
            pbar.set_postfix(loss=f"{loss.item():.3f}", acc=f"{acc:.3f}", C=ep.C, k=ep.k,
                             lr=f"{scheduler.get_last_lr()[0]:.1e}")

        if step % args.val_every == 0 or step == args.steps:
            n = max(run["n"], 1)
            val = {}
            for k in val_k:
                val[f"val_acc_k{k}"] = evaluate_accuracy(
                    model, val_sampler, stable_seed("val", k), args.val_episodes,
                    val_C, k, device, use_text_adapter, use_amp)
            model.train()
            mean_val = sum(val.values()) / len(val)
            elapsed = time.time() - t0
            entry = {
                "step": step,
                "train_loss": round(run["loss"] / n, 5),
                "train_ce": round(run["ce"] / n, 5),
                "train_spectral": round(run["spec"] / n, 5),
                "train_acc": round(run["acc"] / n, 4),
                "lr": scheduler.get_last_lr()[0],
                "alpha_txt_sigmoid": round(model.text_confidence(), 4),
                "logit_scale": round(model.log_logit_scale.exp().item(), 3),
                "rbf_gamma_layer1": [round(g, 3) for g in model.tfrep.layers[0].log_gamma.exp().tolist()],
                **{k: round(v, 4) for k, v in val.items()},
                "mean_val_acc": round(mean_val, 4),
                "elapsed_min": round(elapsed / 60, 2),
                "steps_per_sec": round(step / elapsed, 2),
                "skipped_steps": bad_steps,
            }
            logs.append(entry)
            run = dict(loss=0.0, ce=0.0, spec=0.0, acc=0.0, n=0)
            print(f"\n[step {step}] loss={entry['train_loss']:.4f} ce={entry['train_ce']:.4f} "
                  f"spec={entry['train_spectral']:.4f} train_acc={entry['train_acc']:.3f} | "
                  + "  ".join(f"{k}={v*100:.2f}%" for k, v in val.items())
                  + f" | sigma(alpha)={entry['alpha_txt_sigmoid']:.3f} | {entry['steps_per_sec']} it/s")
            if mean_val > best_val:
                best_val = mean_val
                save(best_path, step, entry)
                print(f"  ✓ new best (mean val {mean_val*100:.2f}%) -> {best_path}")
            with open(log_path, "w") as f:
                json.dump(logs, f, indent=2)

    save(ckpt_dir / f"tether_ssl_{args.ablation}_last.pt", args.steps, logs[-1] if logs else {})
    print(f"\nDone: {args.steps} steps in {(time.time() - t0) / 60:.1f} min | "
          f"best mean val {best_val*100:.2f}% | {best_path} | log {log_path}")


def parse_args():
    p = argparse.ArgumentParser(description="Tether-SSL episodic training.")
    p.add_argument("--cache_path", required=True)
    p.add_argument("--ablation", choices=list(ABLATIONS), default="full")
    # episodes
    p.add_argument("--C_choices", type=int, nargs="+", default=[5, 10, 15])
    p.add_argument("--k_choices", type=int, nargs="+", default=[0, 1, 2, 4])
    p.add_argument("--U", type=int, default=80)
    p.add_argument("--batch_size", type=int, default=32)
    p.add_argument("--n_val_classes", type=int, default=10)
    p.add_argument("--split_seed", type=int, default=42)
    # model
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_layers_rep", type=int, default=3)
    p.add_argument("--phi_dim", type=int, default=64)
    p.add_argument("--n_layers_sup", type=int, default=2)
    p.add_argument("--spectral_weight", type=float, default=0.1,
                   help="Weight of the Laplacian-eigenvector auxiliary loss (0 = off)")
    p.add_argument("--spectral_k", type=int, default=8)
    # optimisation
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--min_lr", type=float, default=1e-6)
    p.add_argument("--weight_decay", type=float, default=1e-2)
    p.add_argument("--warmup", type=int, default=500)
    p.add_argument("--steps", type=int, default=15000)
    p.add_argument("--clip", type=float, default=1.0)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--no_amp", action="store_true")
    # validation
    p.add_argument("--val_every", type=int, default=1000)
    p.add_argument("--val_episodes", type=int, default=200)
    p.add_argument("--val_k_shots", type=int, nargs="+", default=[0, 1, 4])
    p.add_argument("--val_C", type=int, default=10)
    p.add_argument("--ckpt_dir", default="checkpoints")
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
