# Kaggle guides

This file described an early prototype and has been replaced. Use these instead:

| Goal | Guide |
|---|---|
| Cache features, meta-train the statistics controller, run the original benchmark | README §8 |
| New datasets, test-set guard, development re-measurement, evidence controller | [`KAGGLE_V4.md`](KAGGLE_V4.md) |
| The one-time pre-registered test on the five unseen datasets (already run) | [`KAGGLE_FINAL.md`](KAGGLE_FINAL.md) |

**Kaggle notes that apply to every guide:**
- **Use Save & Run All (Commit)** for long runs. Quick Save does not keep `/kaggle/working`,
  and interactive sessions restart when idle.
- **Delete the default starter cell.** It walks every input file.
- **Output under `/kaggle/working`** lives only as long as the session that wrote it.
  Download it, or upload it as a private dataset, before the session ends.
