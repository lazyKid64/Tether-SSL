# Kaggle guide: the one-time FROZEN-TEST run (free tier)

This is the **only** evaluation on Caltech101, StanfordCars, FGVCAircraft, SUN397 and UCF101.
`eval/run_final.py` refuses to run unless the code is checked out at the git tag `v4-final`.

## Notebook settings
- **Notebook:** a new one, named for example `tether-v4-final`.
- **Accelerator:** GPU T4 ×2. **Internet:** On.
- **Input:** your private dataset `tether-v4-cache` (the uploaded `cache_v4.zip`). Nothing else is needed: the
  v3 and v4 checkpoints are in the repository.
- **Do not** keep Kaggle's default starter cell.

## Step 1: pre-flight on `main` (tests only, no test-set access)
```python
%cd /kaggle/working
!rm -rf ICL_Semi && git clone -q https://github.com/lazyKid64/Tether-SSL.git ICL_Semi
%cd /kaggle/working/ICL_Semi
!git log --oneline -1
!python -m pytest tests -q 2>&1 | tail -3
```
Send the commit hash and the test summary to Claude. If every test passes, that exact commit is tagged
`v4-final` and pushed.

## Step 2: check out the tag (after it exists)
```python
%cd /kaggle/working/ICL_Semi
!git fetch -q --tags && git checkout -q v4-final && git describe --tags --exact-match && git status --short | head
import glob, os, subprocess
CACHE = os.path.dirname(sorted(glob.glob("/kaggle/input/**/sun397_siglip.pt", recursive=True))[0])
print("caches:", CACHE, sorted(os.listdir(CACHE)))
```
**Expected:** `v4-final`, no modified files, and all five FROZEN-TEST caches listed.

## Step 3: run (two GPUs; primary cells first, then secondary, then realistic)
```python
import os, subprocess
os.chdir("/kaggle/working/ICL_Semi")
os.makedirs("/kaggle/working/logs", exist_ok=True)
OUT = "/kaggle/working/results_final_v4"
def shard(datasets, gpu, log):
    cmd = " ; ".join(f"python -u eval/run_final.py --cache_dir {CACHE} --out_dir {OUT} --part {part} "
                     f"--datasets {' '.join(datasets)} --no_report" for part in ("primary", "secondary", "realistic"))
    return subprocess.Popen(f"( {cmd} ) > /kaggle/working/logs/{log} 2>&1", shell=True,
                            env={**os.environ, "CUDA_VISIBLE_DEVICES": str(gpu)})
procs = [shard(["sun397"], 0, "final0.log"),
         shard(["stanford_cars", "caltech101", "fgvc_aircraft", "ucf101"], 1, "final1.log")]
print("exit codes:", [p.wait() for p in procs])
!tail -n 5 /kaggle/working/logs/final0.log /kaggle/working/logs/final1.log
```
Progress: each finished cell prints one line in `logs/final0.log` / `final1.log`. If the session restarts,
run Step 2's first two lines again, then Step 3: finished cells are skipped.

## Step 4: report and download
```python
!python -u eval/run_final.py --out_dir /kaggle/working/results_final_v4 --report_only
!head -n 40 /kaggle/working/results_final_v4/final_report.md
!cd /kaggle/working && zip -qr final_outputs.zip results_final_v4/raw results_final_v4/final_report.md \
    results_final_v4/final_summary.json logs && ls -lh final_outputs.zip
```
Download `final_outputs.zip` and send it to Claude. The results are committed exactly as produced, whatever
they show.
