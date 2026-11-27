# Tether-SSL: Language-Anchored In-Context Semi-Supervised Learning

Tether-SSL is a sophomore research project that extends
[In-Context Semi-Supervised Learning (IC-SSL)](https://arxiv.org/abs/2512.15934)
(Fan et al., ICLR 2026) from synthetic manifolds to real images with a frozen
vision-language model.

**Setting.** You have a frozen SigLIP encoder, the class names, k labelled images per
class (k = 0, 1, 2, 4) and up to 1000 unlabelled test images. The task is to label
the unlabelled images. Nothing is fine-tuned on the target dataset.

**Final method (v3).** Five parameter-free classifiers ("experts") run on the raw
SigLIP features of an episode. A ~1k-parameter controller then mixes their
predictions, using only statistics it can measure inside that episode. The
controller is trained once, on ImageNet-1k classes that do not overlap with any
evaluation dataset.

**Result in one line.** Averaged over 6 datasets, Tether v3 is the best method at
k = 2 (84.78%). It is within 0.1 of the best at k = 0 and k = 1, and 1.1 points
behind LP++ at k = 4. Every point of that gap comes from one remote-sensing dataset
(EuroSAT), where the controller trusts the wrong expert. Averaged over the
other five datasets, it beats every single expert at k ≥ 1.

> **v4 in progress.** The protocol for v4 (new controller, fresh test datasets, zero-cost) was
> pre-registered before any v4 code or result: see [`PREREGISTRATION.md`](PREREGISTRATION.md).
> Phase 2 (new datasets, test-set guard, paired-statistics harness) runs with [`KAGGLE_V4.md`](KAGGLE_V4.md).

---

## 1. Method (v3)

```
                    one episode (C classes, k shots/class, U unlabelled)
                                         │
             frozen SigLIP-base features (L2-normalised, cached once)
                                         │
     ┌──────────────┬──────────────┬─────┴────────┬──────────────┬──────────────┐
     │ zs           │ lp           │ tip          │ lpp          │ tc           │
     │ zero-shot    │ label prop.  │ Tip-Adapter  │ LP++ probe   │ TransCLIP-   │
     │ (text only)  │ text+shots+  │ (text+shots) │ from ZS init │ style GMM +  │
     │              │ queries graph│              │              │ Laplacian    │
     └──────┬───────┴──────┬───────┴──────┬───────┴──────┬───────┴──────┬───────┘
            │      log-probabilities  [U, C] from each expert           │
            └──────────────────────────────┬────────────────────────────┘
                                           │
     20 domain-free episode statistics ──► ExpertController (MLP 20→32→5)
     (k, C, U, ZS confidence/entropy,        softmax weights w ∈ Δ⁵
      agreement with ZS, accuracy on         + per-expert temperature
      the shots, 2-fold held-out-shot
      accuracy per expert)
                                           │
                        final logits = Σ_e w_e · log p_e   →  argmax
```

**Design choices and why we made them:**
- **No learned feature transform.** v1 and v2 both learned one, and neither
  transferred off ImageNet (see §4).
- **Experts come from the literature.** They are standard training-free CLIP
  adaptation methods: ZLaP-style label propagation (CVPR'24), Tip-Adapter (ECCV'22),
  LP++ (CVPR'24) and TransCLIP (NeurIPS'24). All are our own re-implementations. We
  did not copy TransCLIP's code because it is AGPL.
- **The controller sees only episode statistics,** never dataset identity. Following
  CLAP (CVPR'24), model selection uses only the support set. Held-out-shot accuracy
  follows the hold-one-shot-out idea. We also use agreement and confidence because
  K-shot cross-validation alone is noisy at k ≤ 4.
- **`RuleSelector` is the non-learned ablation:** "TransCLIP at k = 0; otherwise
  pick by held-out-shot accuracy". Its thresholds are tuned on the same ImageNet-1k
  validation classes.
- **Train/test separation.** The meta-training pool is ImageNet-1k (100 images per
  class). We removed 288 classes that overlap with any evaluation dataset:
  ImageNet-100 classes, dog and cat breeds, food classes, and classes whose name
  embeddings have cosine ≥ 0.9. That leaves 712 classes: 662 for training and 50 for
  validation. All hyper-parameters, the rule and the controller are fitted there.
  **No number below was tuned on evaluation data.**

Code: `models/tether_v3.py` (experts, features, controller, rule), `train_v3.py`,
`eval/run_v3.py`, `eval/baselines.py`.

---

## 2. Results

**Protocol.**
- Full-class episodes: all classes, U ≤ 1000 unlabelled *test* images, and k
  labelled *train* images per class.
- 50 episodes per cell, seeded so that every method sees identical episodes.
- Backbone: `google/siglip-base-patch16-224`.
- Numbers are top-1 accuracy (%), mean over the 50 episodes. Per-dataset tables
  with ± standard error are in [`results/final_results.md`](results/final_results.md).

### Average over 6 datasets (ImageNet-100, Oxford-Pets, EuroSAT, DTD, Flowers-102, Food-101)

| Method | k=0 | k=1 | k=2 | k=4 |
|---|---|---|---|---|
| Zero-Shot SigLIP | 79.90 | 79.87 | 79.86 | 79.88 |
| Label Propagation (ZLaP-style) | **81.32** | **83.08** | 84.43 | 86.58 |
| Tip-Adapter | 79.90 | 82.49 | 84.37 | 85.92 |
| LP++ (re-impl.) | 79.90 | 82.06 | 84.47 | **86.98** |
| TransCLIP (re-impl.) | 81.21 | 81.97 | 83.60 | 84.91 |
| Tether v3 (rule) | 81.21 | 82.01 | 84.67 | 86.93 |
| **Tether v3 (learned)** | 81.26 | 82.99 | **84.78** | 85.84 |
| *Upper bound: best expert per dataset* | *81.62* | *83.46* | *85.59* | *88.11* |
| *Upper bound: best expert per episode* | *82.13* | *84.09* | *85.93* | *88.37* |

The two upper-bound rows pick the best expert using test labels, so they are not
methods. They show how much a perfect selector could gain.

### Per dataset: Tether v3 (learned) minus the best single expert

| Dataset | k=0 | k=1 | k=2 | k=4 |
|---|---|---|---|---|
| ImageNet-100 | −0.20 | −0.12 | 0.00 | +0.03 |
| Oxford-Pets | −0.23 | **+0.16** | **+0.16** | **+0.32** |
| EuroSAT | 0.00 | −3.71 | −6.05 | −13.48 |
| DTD | −1.09 | **+1.07** | **+0.66** | −0.74 |
| Flowers-102 | +0.01 | −0.17 | **+0.18** | −0.13 |
| Food-101 | −0.65 | −0.05 | **+0.16** | **+0.39** |

**Main observations:**
- **Tether v3 matches or beats the best expert in 12 of 24 cells, and is within 0.25
  of it in 18 of 24.** The "best expert" changes from cell to cell: zero-shot on
  Pets and Food, label propagation on DTD and Flowers at low k, LP++ on EuroSAT. No
  fixed method wins everywhere.
- **Mixing can beat selecting.** On Pets at k = 4 (94.65 vs 94.57) and Food at k = 4
  (92.11 vs 91.87), Tether is above even the *per-episode oracle* that picks one
  expert with test labels. Combining log-probabilities corrects errors that no
  single expert avoids.
- **Strong-prior datasets are not hurt.** Several shot-based experts drop *below*
  zero-shot on Pets and Food (for example, LP++ at k = 1 on Food scores 89.31 vs ZS
  91.83). Tether stays at or above zero-shot there.
- **Excluding EuroSAT** (a post-hoc view, reported only for analysis): the 5-dataset
  averages are 89.31 / 90.34 / 91.10 at k = 1/2/4. The best single expert reaches
  88.68 / 89.23 / 90.31, and the *best-expert-per-dataset* upper bound is
  89.13 / 90.11 / 91.13.
- **The failure is EuroSAT.** At k = 4 Tether scores 59.53, while LP++ reaches 73.01
  and even the simple rule reaches 69.33. See §5.

Figures (`assets/`, produced by `eval/run_v3.py`):

![Average accuracy vs shots](assets/average_accuracy_vs_shots.png)
![Gain over zero-shot](assets/gain_over_zero_shot.png)
![Controller weights](assets/controller_weights.png)

### Validation (50 held-out ImageNet-1k classes, clean and noisy text)

| | zs | lp | tip | lpp | tc | rule | learned | oracle/episode |
|---|---|---|---|---|---|---|---|---|
| mean | 82.73 | 91.70 | 87.15 | 88.82 | 92.68 | 92.53 | **93.17** | 93.08 |

On validation, the learned controller beats every expert and the per-episode
oracle. Validation is still ImageNet-like, so it could not foresee the EuroSAT
failure. That is the main lesson of this project (§5).

---

## 3. Reproduce (Kaggle, 2×T4 or P100)

**1. Cache features once.** Each dataset produces one `.pt` file of L2-normalised
SigLIP image features plus text prototypes for each template:

```bash
python -u data/cache_siglip.py --dataset imagenet100 --data_dir <path> --out_path cache/imagenet100_siglip.pt
# repeat for: pets eurosat dtd flowers food101 (food101: --max_train_per_class 50)
python -u data/cache_siglip.py --dataset imagenet1k --data_dir <ILSVRC root> \
    --max_per_class 100 --exclude_overlap --cache_dir cache --out_path cache/imagenet1k_train_siglip.pt
```

**2. Tests (56 pass):**

```bash
python -m pytest tests -q
```

**3. Train the controller (~10 min).** Builds 1200 training and 200 validation
episodes, tunes the rule, and trains for 40 epochs:

```bash
python -u train_v3.py --train_cache cache/imagenet1k_train_siglip.pt --out checkpoints/tether_v3.pt
```

**4. Final benchmark (~9 min).** Writes `results_final/` and `assets/`:

```bash
python -u eval/run_v3.py --cache_dir cache --ckpt checkpoints/tether_v3.pt \
    --results_dir results_final --assets_dir assets
```

**5. Optional: Phase 1 baselines and hyper-parameter tuning** (on ImageNet-1k
validation only):

```bash
python -u eval/run_baselines.py --help
```

Kaggle notes:
- Use **Save & Run All** (a commit). Quick Save does not keep `/kaggle/working`.
- Delete the default starter cell. It walks the whole ImageNet input (about 1.4M
  files) and freezes the notebook.

---

## 4. How we got here: v1 → v2 → v3

| Version | Idea | What happened | Why it failed |
|---|---|---|---|
| **v1** | IC-SSL transformer, used directly: an RBF-kernel encoder (TF_rep) plus in-context label propagation (TF_sup), with text prototypes added as anchor tokens. | 93.65% vs zero-shot 98.90% on ImageNet episodes. | The model learned a feature map that memorised the training classes. Audit bugs made it worse: the sampler drew with replacement (shots leaked into queries), role embeddings drove cross-modal attention to ~1e-115, the Z_φ branch was dead, TF_sup had a 4-dim bottleneck, and model selection used the test classes. We fixed all of these; the gap remained. |
| **v2** | Residual form: logits = zero-shot + gate · correction, with a cosine-kernel head, text-reliability augmentation (single prompt, noisy text, look-alike classes) and a bounded per-query gate. | Correct on ImageNet, but on the other datasets the gate closed and it became zero-shot SigLIP. | Learned feature layers do not transfer across domains. Without the text prior, the correction branch alone scored 8% on Food-101 and 18% on DTD. The gate learned to switch the correction off, which is safe but useless. |
| **v3** | Learn nothing about features. Mix five training-free experts, controlled by domain-free episode statistics. | Best 6-dataset average at k = 2; on the 5 non-EuroSAT datasets its average beats every expert at k ≥ 1. | It fails on EuroSAT (see §5). |

Phase 1 (all baselines on identical episodes) is what motivated v3. Training-free
methods *do* transfer, but none wins everywhere. At k = 0 the headroom over zero-shot
is +3.7 on EuroSAT and DTD and +2.8 on Flowers, and about 0 on ImageNet, Pets and
Food.

---

## 5. Limitations (read this before citing a number)

- **EuroSAT (domain shift).** The controller gives TransCLIP weight 0.65–0.68 at every
  k ≥ 1. TransCLIP is the worst shot-based expert there: 57.86 vs LP++ 73.01 at k = 4.
  Training used natural ImageNet images. There, TransCLIP was the strongest
  validation expert (92.68), and its confidence and agreement statistics are
  trustworthy. On satellite images, zero-shot accuracy is 46% and those same
  statistics mislead. The held-out-shot accuracy features *do* flag the problem: the
  simple rule reaches 69.33 at k = 4. The learned controller under-weights them
  because they rarely mattered on ImageNet.
- **The controller adapts weakly.** Its weights move with k (more LP++ once shots
  exist) but barely across datasets: zs and tip are always ~0, and the mix is mostly
  lpp + tc. It behaves closer to a k-dependent fixed blend than a per-domain
  selector.
- **One backbone** (SigLIP-base), **6 datasets**, k ≤ 4. All baselines are our own
  re-implementations, tuned on ImageNet-1k validation. Their absolute numbers are not
  directly comparable to the papers' numbers.
- **Not fixed after seeing test results.** Obvious fixes would be: train on episodes
  with simulated domain shift (low zero-shot accuracy), or add a floor that defers to
  the held-out-shot winner when its margin is large. We did *not* apply any of them,
  because tuning after seeing EuroSAT would leak test information. They are listed as
  future work.

---

## 6. Repository layout

```
data/cache_siglip.py      feature caching, prompt templates, ImageNet-1k overlap filtering
data/episodes.py          episode samplers (leak-free), stable seeds, text degradation
eval/baselines.py         zero-shot, Tip-Adapter, LP++, label propagation, TransCLIP-style
eval/run_baselines.py     Phase 1/2 benchmark + hyper-parameter tuning on ImageNet-1k val
models/tether_v3.py       v3: experts, 20 episode features, ExpertController, RuleSelector
train_v3.py / eval/run_v3.py   v3 training and final benchmark
models/tether_ssl.py, train_tether.py, eval/benchmark_and_plot.py   v1 (kept for the record)
models/tether_v2.py, train_v2.py                                    v2 (kept for the record)
tests/                    56 unit + end-to-end tests
results/final_results.md  full v3 results with standard errors and controller weights
train_image.py, models/transformer_*.py, script/, config/   original IC-SSL code (unchanged)
```

The original IC-SSL experiments still run as described in the upstream repository,
[Jason-fan20/ICL_Semi](https://github.com/Jason-fan20/ICL_Semi), via `train_image.py`
and `script/`.

---

## 7. Credits

- **IC-SSL:** J. Fan, P. Rosu, A. T. Wang, M. Li, L. Carin, X. Cheng. *In-Context
  Semi-Supervised Learning.* ICLR 2026, arXiv:2512.15934. This repository is a fork
  of their code.
- **SigLIP:** Zhai et al., *Sigmoid Loss for Language Image Pre-Training*, ICCV 2023.
- **ZLaP:** Stojnić et al., *Label Propagation for Zero-shot Classification with
  Vision-Language Models*, CVPR 2024.
- **TransCLIP:** Zanella et al., *Boosting Vision-Language Models with
  Transduction*, NeurIPS 2024.
- **Tip-Adapter:** Zhang et al., ECCV 2022. **LP++:** Huang et al., CVPR 2024.
- **CLAP:** Silva-Rodríguez et al., *A Closer Look at the Few-Shot Adaptation of
  Large Vision-Language Models*, CVPR 2024.
