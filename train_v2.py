"""
NOTE: exploratory prototype, kept for the record only. It is not used by the final
method (models/tether_v3.py, models/tether_v4.py) or by any reported result; see
README §2 for why this learned feature-transform approach was abandoned.

Tether-SSL v2 training on the ImageNet-1k meta-training pool.

Training classes: 662 ImageNet-1k classes (overlap with every evaluation dataset
removed). Model selection: 50 held-out ImageNet-1k classes, with clean AND
degraded text, k in {0, 1, 4}. Evaluation datasets are never touched here.

Text-reliability augmentation (ablation `no_aug` turns it off): in each training
batch the text prior is made less reliable at random -
  * with prob p_single  use the single-template prototypes,
  * with prob p_noise   add noise of random strength to every text prototype,
  * with prob p_hard    draw look-alike classes (nearest neighbours in text space),
so zero-shot accuracy during training spans weak (EuroSAT-like) to strong
(Pets-like) priors, and the gate learns when to trust context.

    python -u train_v2.py --train_cache /kaggle/working/cache/imagenet1k_train_siglip.pt \
        --ablation full --seed 0 --ckpt_dir /kaggle/working/checkpoints

Ablations: full | no_aug | no_prior | no_adapter | unimodal
"""

import argparse
import json
import math
import os
import random
import sys
import time
from pathlib import Path

import torch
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

from data.episodes import EpisodicFeatureSampler, degrade_text, stable_seed   # noqa: E402
from models.tether_v2 import TetherV2                                        # noqa: E402

ABLATIONS = {
    #              use_text use_prior adapter  aug
    "full":        (True,   True,     True,    True),
    "no_aug":      (True,   True,     True,    False),
    "no_prior":    (True,   False,    True,    True),
    "no_adapter":  (True,   True,     False,   True),
    "unimodal":    (False,  False,    False,   False),
}


def ckpt_name(ablation, seed):
    return f"tether_v2_{ablation}_s{seed}_best.pt"


def load_v2(path, device):
    ck = torch.load(path, map_location=device, weights_only=False)
    model = TetherV2(**ck["model_config"]).to(device)
    model.load_state_dict(ck["model_state_dict"])
    model.eval()
    return model, ck


@torch.no_grad()
def validate(model, sampler, scale, use_text_adapter, ks, C, U, n_eps, device, amp, chunk=8):
    """(model, zero-shot, gate-fully-open) accuracy on fixed episodes,
    clean and degraded (sigma=1) text."""
    model.eval()
    out = {}
    for k in ks:
        for cond, sig in (("clean", 0.0), ("noisy", 1.0)):
            sampler.reseed(stable_seed("val", k, cond))
            g = torch.Generator().manual_seed(stable_seed("valnoise", k, cond))
            acc, zs, opn, left = [], [], [], n_eps
            while left > 0:
                b = min(chunk, left)
                ep = sampler.sample_batch(b, C=C, k=k, U=U).to(device)
                text = degrade_text(ep.text_proto, torch.full((b,), sig), g) if sig else ep.text_proto
                with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
                    logits, aux = model(text, ep.img_labeled, ep.y_labeled, ep.img_unlabeled,
                                        scale=scale, use_text_adapter=use_text_adapter, return_aux=True)
                acc.append((logits.float().argmax(-1) == ep.query_labels).float().mean(1).cpu())
                opn.append(((aux["z0"] + aux["corr"]).float().argmax(-1)
                            == ep.query_labels).float().mean(1).cpu())
                zs.append(((ep.img_unlabeled @ text.transpose(1, 2)).argmax(-1)
                           == ep.query_labels).float().mean(1).cpu())
                left -= b
            out[f"k{k}_{cond}"] = (torch.cat(acc).mean().item(), torch.cat(zs).mean().item(),
                                   torch.cat(opn).mean().item())
    model.train()
    return out


def train(args):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp = device.type == "cuda" and not args.no_amp
    use_text, use_prior, use_adapter, aug = ABLATIONS[args.ablation]
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    k_choices = [k for k in args.k_choices if use_text or k > 0]
    val_k = [k for k in args.val_k_shots if use_text or k > 0]
    print(f"Device {device} | AMP {amp} | ablation {args.ablation} (text={use_text}, "
          f"prior={use_prior}, adapter={use_adapter}, aug={aug}) | seed {args.seed}")

    cache = torch.load(args.train_cache, map_location="cpu", weights_only=False)
    feats, labels = cache["image_features"].float(), cache["image_labels"]
    protos = cache["text_prototypes"].float()
    single = cache.get("single_text_prototypes", protos).float().to(device)
    scale = float(cache.get("logit_scale", 100.0))
    train_cls = [int(c) for c in cache["train_classes"]]
    val_cls = [int(c) for c in cache["test_classes"]]
    assert not set(train_cls) & set(val_cls)
    print(f"Pool: {len(train_cls)} train classes, {len(val_cls)} validation classes, "
          f"{feats.shape[0]} images, logit scale {scale:.1f}")

    sampler = EpisodicFeatureSampler(feats, labels, protos, train_cls, args.C_choices, k_choices,
                                     U=max(args.U_choices), seed=args.seed,
                                     hard_prob=args.p_hard if aug else 0.0)
    val_sampler = EpisodicFeatureSampler(feats, labels, protos, val_cls, U=args.val_U)
    val_C = min(args.val_C, len(val_cls))

    model_config = dict(D=feats.shape[1], d_model=args.d_model, n_heads=args.n_heads,
                        n_layers_rep=args.n_layers_rep, phi_dim=args.phi_dim,
                        n_layers_sup=args.n_layers_sup, dropout=args.dropout,
                        use_text=use_text, use_prior=use_prior)
    model = TetherV2(**model_config).to(device)
    params = [p for p in model.parameters() if p.requires_grad]
    print(f"Trainable parameters: {sum(p.numel() for p in params):,}")
    gate_params = list(model.gate.parameters())
    gate_ids = {id(p) for p in gate_params}
    opt = AdamW([{"params": [p for p in params if id(p) not in gate_ids]},
                 {"params": gate_params, "lr": args.lr * args.gate_lr_mult, "weight_decay": 0.0}],
                lr=args.lr, weight_decay=args.weight_decay)

    def lr_lambda(step):
        if step < args.warmup:
            return (step + 1) / args.warmup
        t = min(1.0, (step - args.warmup) / max(1, args.steps - args.warmup))
        return 0.02 + 0.98 * 0.5 * (1 + math.cos(math.pi * t))

    sched = LambdaLR(opt, [lr_lambda, lr_lambda])
    scaler = torch.amp.GradScaler("cuda", enabled=amp)
    noise_gen = torch.Generator().manual_seed(args.seed)
    rng = random.Random(args.seed)

    ckpt_dir = Path(args.ckpt_dir)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    tag = f"{args.ablation}_s{args.seed}"
    log_path = ckpt_dir / f"train_log_v2_{tag}.json"
    best_path = ckpt_dir / ckpt_name(args.ablation, args.seed)
    logs, best, bad_vals, skipped = [], -1.0, 0, 0
    run = dict(loss=0.0, acc=0.0, zs=0.0, gate=0.0, n=0)

    def save(step, metrics):
        torch.save({"step": step, "ablation": args.ablation, "seed": args.seed,
                    "use_text_adapter": use_adapter, "model_config": model_config,
                    "model_state_dict": model.state_dict(), "val": metrics, "args": vars(args),
                    "logit_scale": scale}, best_path)

    def run_val(step):
        nonlocal best, bad_vals
        res = validate(model, val_sampler, scale, use_adapter, val_k, val_C, args.val_U,
                       args.val_episodes, device, amp)
        mean_acc = sum(v[0] for v in res.values()) / len(res)
        mean_gain = sum(v[0] - v[1] for v in res.values()) / len(res)
        n = max(run["n"], 1)
        entry = {"step": step, "train_loss": round(run["loss"] / n, 4),
                 "train_acc": round(run["acc"] / n, 4), "train_zs_acc": round(run["zs"] / n, 4),
                 "mean_gate": round(run["gate"] / n, 4),
                 **{f"val_{k}": round(v[0], 4) for k, v in res.items()},
                 **{f"zs_{k}": round(v[1], 4) for k, v in res.items()},
                 **{f"open_{k}": round(v[2], 4) for k, v in res.items()},
                 "mean_val_acc": round(mean_acc, 4), "mean_gain_over_zs": round(mean_gain, 4),
                 **{k: round(v, 4) for k, v in model.stats().items()},
                 "lr": sched.get_last_lr()[0], "elapsed_min": round((time.time() - t0) / 60, 2),
                 "skipped_steps": skipped}
        logs.append(entry)
        for key in run:
            run[key] = 0.0 if key != "n" else 0
        print(f"\n[step {step}] loss={entry['train_loss']:.3f} train_acc={entry['train_acc']:.3f} "
              f"(zs {entry['train_zs_acc']:.3f}) gate={entry['mean_gate']:.3f} | " +
              "  ".join(f"{k}={v[0]*100:.1f}/{v[1]*100:.1f}/{v[2]*100:.1f}" for k, v in res.items()) +
              f" | mean {mean_acc*100:.2f} (gain {mean_gain*100:+.2f})")
        if mean_acc > best:
            best, bad_vals = mean_acc, 0
            save(step, entry)
            print(f"  ✓ best -> {best_path}")
        else:
            bad_vals += 1
        with open(log_path, "w") as f:
            json.dump(logs, f, indent=2)

    t0 = time.time()
    model.train()
    run_val(0)                                   # step 0 = zero-shot for prior models
    pbar = tqdm(range(1, args.steps + 1), desc="Training", dynamic_ncols=True)
    for step in pbar:
        U = rng.choice(args.U_choices)
        ep = sampler.sample_batch(args.batch_size, U=U).to(device)
        text = ep.text_proto
        if aug:
            if rng.random() < args.p_single:
                text = single[ep.class_ids]
            sig = torch.where(torch.rand(args.batch_size, generator=noise_gen) < args.p_noise,
                              torch.rand(args.batch_size, generator=noise_gen) * args.noise_max,
                              torch.zeros(args.batch_size))
            text = degrade_text(text, sig, noise_gen)
        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=torch.float16, enabled=amp):
            logits, aux = model(text, ep.img_labeled, ep.y_labeled, ep.img_unlabeled, scale=scale,
                                use_text_adapter=use_adapter, return_aux=True)
            target = ep.query_labels.reshape(-1)
            loss = F.cross_entropy(logits.float().reshape(-1, ep.C), target,
                                   label_smoothing=args.label_smoothing)
            if use_prior and args.aux_weight > 0:
                # Train the correction branch directly, as if the gate were fully open.
                # Without this the branch gets ~0 gradient while the gate is ~0 (deadlock).
                full_open = aux["z0"] + aux["corr"]
                loss = loss + args.aux_weight * F.cross_entropy(
                    full_open.float().reshape(-1, ep.C), target, label_smoothing=args.label_smoothing)
        if not torch.isfinite(loss):
            skipped += 1
            sched.step()
            if skipped > 50:
                raise RuntimeError("too many non-finite losses; try --no_amp")
            continue
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        scaler.step(opt)
        scaler.update()
        sched.step()
        with torch.no_grad():
            run["loss"] += loss.item()
            run["acc"] += (logits.argmax(-1) == ep.query_labels).float().mean().item()
            run["zs"] += ((ep.img_unlabeled @ text.transpose(1, 2)).argmax(-1)
                          == ep.query_labels).float().mean().item()
            run["gate"] += aux["gate"].mean().item()
            run["n"] += 1
        if step % 20 == 0:
            pbar.set_postfix(loss=f"{loss.item():.3f}", C=ep.C, k=ep.k, U=U)
        if step % args.val_every == 0 or step == args.steps:
            run_val(step)
            if bad_vals >= args.patience:
                print(f"Early stop: no improvement in {args.patience} validations")
                break
    print(f"\nDone in {(time.time() - t0)/60:.1f} min | best mean val {best*100:.2f}% -> {best_path}")


def parse_args():
    p = argparse.ArgumentParser(description="Tether-SSL v2 training")
    p.add_argument("--train_cache", required=True)
    p.add_argument("--ablation", choices=list(ABLATIONS), default="full")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--ckpt_dir", default="checkpoints")
    # episodes
    p.add_argument("--C_choices", type=int, nargs="+", default=[10, 20, 50, 100])
    p.add_argument("--k_choices", type=int, nargs="+", default=[0, 1, 2, 4])
    p.add_argument("--U_choices", type=int, nargs="+", default=[100, 250, 500])
    p.add_argument("--batch_size", type=int, default=8)
    # text-reliability augmentation
    p.add_argument("--p_single", type=float, default=0.3)
    p.add_argument("--p_noise", type=float, default=0.6)
    p.add_argument("--noise_max", type=float, default=1.5)
    p.add_argument("--p_hard", type=float, default=0.5)
    # model
    p.add_argument("--d_model", type=int, default=256)
    p.add_argument("--n_heads", type=int, default=4)
    p.add_argument("--n_layers_rep", type=int, default=3)
    p.add_argument("--phi_dim", type=int, default=64)
    p.add_argument("--n_layers_sup", type=int, default=2)
    p.add_argument("--dropout", type=float, default=0.1)
    # optimisation
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--weight_decay", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--aux_weight", type=float, default=1.0,
                   help="Weight of the gate-open auxiliary loss CE(z0 + correction)")
    p.add_argument("--gate_lr_mult", type=float, default=10.0)
    p.add_argument("--label_smoothing", type=float, default=0.0,
                   help="0 by default: the zero-shot prior already sets the logit scale")
    p.add_argument("--no_amp", action="store_true")
    # validation / early stopping
    p.add_argument("--val_every", type=int, default=250)
    p.add_argument("--val_episodes", type=int, default=40)
    p.add_argument("--val_k_shots", type=int, nargs="+", default=[0, 1, 4])
    p.add_argument("--val_C", type=int, default=50)
    p.add_argument("--val_U", type=int, default=500)
    p.add_argument("--patience", type=int, default=6)
    return p.parse_args()


if __name__ == "__main__":
    train(parse_args())
