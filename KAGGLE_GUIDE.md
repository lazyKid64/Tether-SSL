# Tether-SSL — Kaggle Guide (v2, after the bug-fix pass)

> Free Kaggle T4. Your existing SigLIP caches are reused — **no image re-encoding needed**.
> Every time estimate below that says "measure" comes from the smoke test (Cell 4): do not trust guesses.

---

## Phase 0 — Get the code onto Kaggle

**Recommended:** push to GitHub (`git push`) and let Cell 1 clone `https://github.com/lazyKid64/Tether-SSL`.
Nothing to upload; every code change is just `git push` + re-run Cell 1.

**Fallback (no GitHub):** zip the project **without** git/cache folders:

```powershell
cd "c:\Users\Ishant Rajput\OneDrive\Desktop\ICL"
Remove-Item ICL_Semi.zip -ErrorAction SilentlyContinue
$items = Get-ChildItem ICL_Semi -Force | Where-Object { $_.Name -notin '.git','.pytest_cache','__pycache__','cache','checkpoints' }
Compress-Archive -Path $items.FullName -DestinationPath ICL_Semi.zip -Force
```

Upload: your `icl-semi-tether` dataset page → **New Version** → drop `ICL_Semi.zip`.

> The zip now has the project files at its top level, so Kaggle mounts them at
> `/kaggle/input/icl-semi-tether/` (possibly with an extra `ICL_Semi/` level — Cell 1 finds it either way).

## Phase 1 — Notebook settings

| Setting | Value |
|---|---|
| Accelerator | GPU T4 x2 (lets you train two ablations at once, Cell 5) — T4 x1 also works |
| Persistence | Files only |
| Internet | On |

Attached data: your cache dataset (see below). The code comes from GitHub, and
`imagenet100` is **not needed any more** once caches exist.

### Protect your caches (do this once)
Your caches from the first run should still be in `/kaggle/working/cache/` (Files-only persistence).
Turn them into a permanent dataset so a reset can't lose them:
**Save Version → Quick Save**, open the saved version's **Output** tab; if the `.pt` files are listed,
click **New Dataset** (name it e.g. `tether-siglip-cache`) and attach it to the notebook.
If they are *not* listed there, download the three `.pt` files from the file browser and upload them as a dataset.

---

## Phase 2 — Cells

### Cell 1 — Code + environment
```python
import glob, os, shutil
shutil.rmtree("/kaggle/working/ICL_Semi", ignore_errors=True)
%cd /kaggle/working
!git clone -q --depth 1 https://github.com/lazyKid64/Tether-SSL.git ICL_Semi
# Fallback if you uploaded the zip instead of using GitHub:
# src = os.path.dirname(glob.glob("/kaggle/input/icl-semi-tether/**/train_tether.py", recursive=True)[0])
# shutil.copytree(src, "/kaggle/working/ICL_Semi")
%cd /kaggle/working/ICL_Semi
!git log --oneline -1
!pip install -q sentencepiece          # do NOT reinstall transformers/torch
!python -c "import torch, transformers; print(torch.__version__, transformers.__version__, torch.cuda.device_count(), 'GPU(s)')"
```

### Cell 2 — Tests (must pass before any training)
```python
!python -m pytest tests -q
```
If anything fails, stop and paste the output to me.

### Cell 3 — Locate caches + add single-prompt prototypes (~1 min, text only)
```python
import glob, os
def find(name):
    hits = glob.glob(f"/kaggle/working/cache/{name}") + glob.glob(f"/kaggle/input/**/{name}", recursive=True)
    assert hits, f"{name} not found"
    return hits[0]

os.makedirs("/kaggle/working/cache", exist_ok=True)
for ds in ["imagenet100", "eurosat", "pets"]:
    src = find(f"{ds}_siglip.pt")
    !python -u data/cache_siglip.py --dataset {ds} --text_only --in_path {src} --out_path /kaggle/working/cache/{ds}_siglip.pt

CACHE = "/kaggle/working/cache"
```
Every validation line must say `[PASS]` (including `single_text_prototypes present`).
The class split (70 train / 10 val / 20 test) is now derived inside the training script — no re-caching.

> **Fresh start without caches?** Run the original caching commands first
> (`--dataset imagenet100 --data_dir /kaggle/input/imagenet100 ...`, then eurosat, pets) — the new
> script saves single-prompt prototypes automatically, so skip the `--text_only` step.

### Cell 4 — Smoke test (~2–3 min) — **read the numbers before continuing**
```python
!python -u train_tether.py --cache_path {CACHE}/imagenet100_siglip.pt --ablation full \
    --steps 300 --val_every 300 --val_episodes 50 --ckpt_dir /kaggle/working/ckpt_smoke
```
Check:
1. `it/s` in the summary line → full-run time ≈ `15000 / it_per_s` seconds (+ validation).
2. No `non-finite loss` warnings.
3. `ce` clearly below ln(10) ≈ 2.30, and `val_acc_k0` well above 10 % (chance).

### Cell 5 — Train full + no-adapter **in parallel** (T4 x2)
```python
os.makedirs("/kaggle/working/logs", exist_ok=True)
common = f"--cache_path {CACHE}/imagenet100_siglip.pt --ckpt_dir /kaggle/working/checkpoints"
!(CUDA_VISIBLE_DEVICES=0 python -u train_tether.py {common} --ablation full            > /kaggle/working/logs/full.log 2>&1 & \
  CUDA_VISIBLE_DEVICES=1 python -u train_tether.py {common} --ablation no_text_adapter > /kaggle/working/logs/no_text_adapter.log 2>&1 & \
  wait)
!tail -n 4 /kaggle/working/logs/full.log /kaggle/working/logs/no_text_adapter.log
```
(With T4 x1: run the two commands one after the other without `CUDA_VISIBLE_DEVICES`.)
Watch progress from another cell with `!tail -n 2 /kaggle/working/logs/*.log`.

### Cell 6 — Train the unimodal baseline
```python
!python -u train_tether.py {common} --ablation unimodal_only
```
It automatically drops k = 0 (a unimodal model cannot do zero-shot).

### Cell 7 — Training curves + σ(α_txt)
```python
import json, os
import matplotlib.pyplot as plt
os.makedirs("/kaggle/working/assets", exist_ok=True)
abls = ["full", "no_text_adapter", "unimodal_only"]
fig, axes = plt.subplots(1, 4, figsize=(22, 4.5))
for ax, abl in zip(axes, abls):
    p = f"/kaggle/working/checkpoints/train_log_{abl}.json"
    if not os.path.exists(p):
        continue
    logs = json.load(open(p)); steps = [e["step"] for e in logs]
    for k in (0, 1, 4):
        if f"val_acc_k{k}" in logs[0]:
            ax.plot(steps, [e[f"val_acc_k{k}"] * 100 for e in logs], marker="o", label=f"k={k}")
    ax.set_title(abl); ax.set_xlabel("step"); ax.set_ylabel("val acc (%)"); ax.grid(alpha=.3); ax.legend()
    best = max(logs, key=lambda e: e["mean_val_acc"])
    print(f"{abl:>16}: best mean val {best['mean_val_acc']*100:.2f}% @ step {best['step']}")
logs = json.load(open("/kaggle/working/checkpoints/train_log_full.json"))
axes[3].plot([e["step"] for e in logs], [e["alpha_txt_sigmoid"] for e in logs], marker="o")
axes[3].set_title("full: learned σ(α_txt)"); axes[3].set_xlabel("step"); axes[3].grid(alpha=.3)
plt.tight_layout(); plt.savefig("/kaggle/working/assets/training_curves.png", dpi=300, bbox_inches="tight"); plt.show()
```

### Cell 8 — Benchmark (all methods on identical episodes)
```python
!python -u eval/benchmark_and_plot.py \
    --cache_path {CACHE}/imagenet100_siglip.pt \
    --eurosat_cache {CACHE}/eurosat_siglip.pt \
    --pets_cache {CACHE}/pets_siglip.pt \
    --ckpt_dir /kaggle/working/checkpoints \
    --assets_dir /kaggle/working/assets --results_dir /kaggle/working/results
```
Produces `results/summary.md`, `results/results.json`, `results/failure_cases.json`,
`assets/unlabeled_scaling.png`, `assets/cross_modal_attention.png`.
Tip-Adapter's α/β are tuned on the 10 validation classes first (printed at the top).

### Cell 9 — Show results
```python
from IPython.display import display, Markdown, Image
display(Markdown(open("/kaggle/working/results/summary.md").read()))
display(Image("/kaggle/working/assets/unlabeled_scaling.png", width=900))
display(Image("/kaggle/working/assets/cross_modal_attention.png", width=650))
```

### Cell 10 — Failure cases
```python
import json
f = json.load(open("/kaggle/working/results/failure_cases.json"))
print("setting:", f["setting"])
print("\nMost confident errors:")
for e in f["top_confident_errors"]:
    print(f"  {e['true_class']:>22} -> {e['pred_class']:<22} p={e['p_pred']:.2f} "
          f"text-cos true/pred={e['cos_to_true_text']:.3f}/{e['cos_to_pred_text']:.3f}  {e['image']}")
print("\nMost common confusions:")
for c in f["most_common_confusions"]:
    print(f"  {c['true']:>22} -> {c['pred']:<22} x{c['count']}")
```

### Cell 11 — Package outputs (caches excluded — they are already a dataset)
```python
!cd /kaggle/working && tar czf tether_ssl_outputs.tar.gz checkpoints/*.pt checkpoints/*.json logs assets results
!ls -lh /kaggle/working/tether_ssl_outputs.tar.gz
```
Download from the **Output** tab. Extract locally:
```powershell
cd "c:\Users\Ishant Rajput\OneDrive\Desktop\ICL\ICL_Semi"
tar xzf "$HOME\Downloads\tether_ssl_outputs.tar.gz"
```

---

## Running unattended
An interactive session can be shut down when it is idle or the tab is closed. For long runs:
once the caches are a dataset, **Save Version → Save & Run All (Commit)**. That runs every cell in the
background (up to 12 h) without your browser; outputs appear in the version's Output tab.

## Troubleshooting

| Problem | Fix |
|---|---|
| Tests fail in Cell 2 | Don't train; send me the pytest output |
| `non-finite loss` repeatedly | Add `--no_amp` |
| CUDA OOM | `--batch_size 16` |
| `class X has N images, episode needs M` | Lower `--U` or the largest `--C_choices` value |
| Benchmark: `trained with a different class split` | Use the same `--n_val_classes/--split_seed` as training |
| Benchmark skips a method | That checkpoint file (`checkpoints/tether_ssl_<ablation>_best.pt`) is missing |
| Single-prompt row missing | Cell 3 (`--text_only`) was not run on the cache you passed |
| GPU quota exhausted | Resets weekly; check Settings → GPU |
