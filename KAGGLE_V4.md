# Kaggle guide: v4 Phase 2 (free tier only)

This run does three things:
1. caches SigLIP features for the 8 new datasets;
2. filters the training (SOURCE) classes against all 11 evaluation datasets;
3. re-runs v3 and every baseline on the 6 DEV datasets with the v4 harness (500 stored
   episodes per cell, k ∈ {0, 1, 2, 4, 8, 16}, paired statistics).

**Expected time:** about 3–4 h on the free GPU T4 ×2.

**FROZEN-TEST rule:** the five test datasets are only *cached* here. The code refuses to
evaluate them unless HEAD is tagged `v4-final` (`eval/guard.py`), and the caching step prints
no accuracy for them.

## Notebook settings
- **Accelerator:** GPU T4 ×2.
- **Internet:** On. Needed for `git clone` and to download the SigLIP weights.
- **Inputs (Datasets):** the 8 datasets attached in Phase 1:
  - `athota1/caltech101`
  - `rickyyyyyyy/torchvision-stanford-cars`
  - `seryouxblaster764/fgvc-aircraft`
  - `hiuphmnhtrung/sun397`
  - `pevogam/ucf101`
  - `melikechan/cifar100`
  - `meowmeowmeowmeowmeow/gtsrb-german-traffic-sign`
  - `watesoyan/omniglot`
- **Inputs (Notebooks → your work):**
  - `tether-v2-run`, for the v1–v3 caches. This is required.
  - `tether-v2-train`, for `checkpoints/tether_v3.pt`. If its output doesn't have the
    checkpoint, Cell 2 retrains v3 (about 10 min, same settings).
- **Do not** keep Kaggle's default starter cell (it walks every input file).

Run it with **Save Version → Save & Run All (Commit)**. A commit runs unattended and keeps
`/kaggle/working`; Quick Save does not keep it.

---

### Cell 1: code and tests
```python
%cd /kaggle/working
!rm -rf ICL_Semi && git clone -q https://github.com/lazyKid64/Tether-SSL.git ICL_Semi
%cd /kaggle/working/ICL_Semi
!git log --oneline -1
!python -m pytest tests -q 2>&1 | tail -3
```
**Expected:** all tests pass, ending with a line like `NN passed`.

### Cell 2: locate inputs (and retrain v3 only if its checkpoint is missing)
```python
import glob, os, subprocess
def first(*patterns):
    for pat in patterns:
        hits = sorted(glob.glob(pat))
        if hits:
            return hits[0]
    return None

OLD_CACHE = os.path.dirname(first("/kaggle/input/notebooks/*/*/cache/imagenet100_siglip.pt",
                                  "/kaggle/input/*/*/cache/imagenet100_siglip.pt") or "")
assert OLD_CACHE, "attach the tether-v2-run notebook output (it holds the v1-v3 caches)"
NEW_CACHE = "/kaggle/working/cache_v4"
os.makedirs(NEW_CACHE, exist_ok=True)
os.makedirs("/kaggle/working/logs", exist_ok=True)

SLUG = {"caltech101": "athota1/caltech101", "stanford_cars": "rickyyyyyyy/torchvision-stanford-cars",
        "fgvc_aircraft": "seryouxblaster764/fgvc-aircraft", "sun397": "hiuphmnhtrung/sun397",
        "ucf101": "pevogam/ucf101", "cifar100": "melikechan/cifar100",
        "gtsrb": "meowmeowmeowmeowmeow/gtsrb-german-traffic-sign", "omniglot": "watesoyan/omniglot"}
D = {k: f"/kaggle/input/datasets/{v}" for k, v in SLUG.items()}
missing = [k for k, v in D.items() if not os.path.isdir(v)]
assert not missing, f"attach these datasets: {missing}"

V3_CKPT = first("/kaggle/input/notebooks/*/*/checkpoints/tether_v3.pt", "/kaggle/input/*/*/checkpoints/tether_v3.pt")
if V3_CKPT is None:
    print("v3 checkpoint not found in the inputs -> retraining v3 with its original settings (~10 min)")
    V3_CKPT = "/kaggle/working/checkpoints/tether_v3.pt"
    subprocess.run(f"python -u train_v3.py --train_cache {OLD_CACHE}/imagenet1k_train_siglip.pt "
                   f"--out {V3_CKPT} > /kaggle/working/logs/train_v3.log 2>&1", shell=True, check=True)
print("old caches:", OLD_CACHE, sorted(os.listdir(OLD_CACHE)))
print("v3 checkpoint:", V3_CKPT)
```

### Cell 3: cache the 8 new datasets (two GPUs in parallel, ~45–75 min)
```python
def queue(datasets, gpu):
    cmd = " ; ".join(                    # one failing dataset does not stop the others
        f"python -u data/cache_siglip.py --dataset {d} --data_dir {D[d]} "
        f"--out_path {NEW_CACHE}/{d}_siglip.pt --num_workers 2 --batch_size 256 "
        f"> /kaggle/working/logs/cache_{d}.log 2>&1" for d in datasets)
    return subprocess.Popen(cmd, shell=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})

procs = [queue(["sun397", "caltech101", "cifar100", "omniglot"], 0),
         queue(["ucf101", "stanford_cars", "fgvc_aircraft", "gtsrb"], 1)]
print("exit codes:", [p.wait() for p in procs])
!grep -h -E "FAIL|Error|Saved|FROZEN-TEST" /kaggle/working/logs/cache_*.log
!ls -lh {NEW_CACHE}
```
**Expected:**
- exit codes `[0, 0]`;
- eight `Saved …` lines;
- no `FAIL`;
- for the five test datasets, the line `FROZEN-TEST dataset: zero-shot accuracy deliberately NOT computed`.

### Cell 4: SOURCE overlap filter against all 11 evaluation datasets (~2 min)
```python
!mkdir -p /kaggle/working/results
!python -u data/source_filter.py --cache_dirs {OLD_CACHE} {NEW_CACHE} --out /kaggle/working/results/source_keep.json
```
**Expected:** one `keep N / M` line per source (imagenet1k, cifar100, gtsrb, omniglot), each
followed by the list of removed classes.

### Cell 5: v3 + baselines on DEV with the v4 harness (two GPUs, ~2–3 h)
```python
common = (f"--cache_dir {OLD_CACHE} --ckpt {V3_CKPT} --out_dir /kaggle/working/results_dev "
          f"--episodes 500 --k 0 1 2 4 8 16 --no_report")
def shard(datasets, gpu, log):
    return subprocess.Popen(f"python -u eval/run_dev.py {common} --datasets {' '.join(datasets)} "
                            f"> /kaggle/working/logs/{log} 2>&1", shell=True,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
procs = [shard(["flowers", "eurosat", "imagenet100"], 0, "dev0.log"),
         shard(["food101", "dtd", "pets"], 1, "dev1.log")]
print("exit codes:", [p.wait() for p in procs])
!tail -n 8 /kaggle/working/logs/dev0.log /kaggle/working/logs/dev1.log
```

### Cell 6: report
```python
!python -u eval/run_dev.py --out_dir /kaggle/working/results_dev --report_only
!head -n 40 /kaggle/working/results_dev/dev_report.md
```

### Afterwards
From the version's **Output** tab, download:
- `results/source_keep.json`
- `results_dev/dev_report.md`
- `results_dev/dev_summary.json`
- the `logs/` folder

Send them to Claude. They get committed, and Phase 3 (the v4 controller) starts from them.

## Troubleshooting
- **A cache log ends with an error.** Fix the cause, then re-run Cell 3 with only that dataset.
  Finished caches are not affected.
- **Cell 5 stops part-way (time-out).** Re-run it. Every finished (dataset, k) cell is saved
  in `results_dev/raw/` and skipped, but only within the same session. A new commit starts
  empty unless you attach the previous version's output and copy `results_dev/` back first.
- **`FrozenTestLocked`.** This is the guard working. Nothing in Phase 2 evaluates a test
  dataset.

---

# Phase 3: the v4 controller (same notebook session, after Cell 6)

Run these cells in the **same session**, so `cache_v4/`, `checkpoints/`, `results/` and
`results_dev/raw/` from Phase 2 are still in `/kaggle/working`. Keep the tab open.
**Expected time:** about 3–5 h on the free T4 ×2. Almost all of it is Cell 10, which
recomputes every method and the rotating cross-validation on 500 episodes per DEV cell.

### Cell 7: update the code and run the tests
```python
%cd /kaggle/working/ICL_Semi
!git pull -q && git log --oneline -1
!python -m pytest tests -q 2>&1 | tail -3
```
**Expected:** all tests pass, including `tests/test_v4_phase3.py`.

### Cell 8: meta-training banks, 500 realistic episodes per SOURCE (two GPUs)
```python
SRC = {"imagenet1k": f"{OLD_CACHE}/imagenet1k_train_siglip.pt", "omniglot": f"{NEW_CACHE}/omniglot_siglip.pt",
       "cifar100": f"{NEW_CACHE}/cifar100_siglip.pt", "gtsrb": f"{NEW_CACHE}/gtsrb_siglip.pt"}
os.makedirs("/kaggle/working/banks", exist_ok=True)
def bank_queue(sources, gpu):
    cmd = " ; ".join(f"python -u build_bank_v4.py --source {s} --cache {SRC[s]} "
                     f"--keep /kaggle/working/results/source_keep.json --episodes 500 "
                     f"--out /kaggle/working/banks/{s}.pt > /kaggle/working/logs/bank_{s}.log 2>&1" for s in sources)
    return subprocess.Popen(cmd, shell=True, env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
procs = [bank_queue(["imagenet1k", "gtsrb"], 0), bank_queue(["omniglot", "cifar100"], 1)]
print("exit codes:", [p.wait() for p in procs])
!tail -n 2 /kaggle/working/logs/bank_*.log
```
**Expected:** four `✓ …/banks/<source>.pt: 500 episodes` lines.

### Cell 9: fit v4 with leave-one-source-out (sources only, ~20–40 min)
```python
!python -u fit_v4.py --banks /kaggle/working/banks/*.pt --out /kaggle/working/checkpoints/tether_v4.pt \
    --report /kaggle/working/results/v4_loso.md
!cat /kaggle/working/results/v4_loso.md
```

### Cell 10: add v4 and its ablations to the DEV results (two GPUs)
Reuses the Phase 2 episode banks and results; only the v4 rows are computed.
```python
common4 = (f"--cache_dir {OLD_CACHE} --ckpt {V3_CKPT} --ckpt_v4 /kaggle/working/checkpoints/tether_v4.pt "
           f"--out_dir /kaggle/working/results_dev --episodes 500 --k 0 1 2 4 8 16 --no_report")
def shard4(datasets, gpu, log):
    return subprocess.Popen(f"python -u eval/run_dev.py {common4} --datasets {' '.join(datasets)} "
                            f"> /kaggle/working/logs/{log} 2>&1", shell=True,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
procs = [shard4(["flowers", "eurosat", "imagenet100"], 0, "dev4_0.log"),
         shard4(["food101", "dtd", "pets"], 1, "dev4_1.log")]
print("exit codes:", [p.wait() for p in procs])
!python -u eval/run_dev.py --out_dir /kaggle/working/results_dev --report_only
!head -n 60 /kaggle/working/results_dev/dev_report.md
```

### Cell 11: package what must survive the session
```python
!cd /kaggle/working && zip -qr phase3_outputs.zip results results_dev/dev_report.md results_dev/dev_summary.json \
    results_dev/raw results_dev/run_meta.json checkpoints logs && ls -lh phase3_outputs.zip
!cd /kaggle/working && zip -qr cache_v4.zip cache_v4 && ls -lh cache_v4.zip
```
From the Output panel, download `phase3_outputs.zip`. Also download `cache_v4.zip` (~300 MB)
and upload it as a **private Kaggle dataset** named `tether-v4-cache`; it's free. The final
FROZEN-TEST run then needs no re-caching.
