# Tether-SSL: Language-Anchored In-Context Semi-Supervised Learning

Tether-SSL builds on
[In-Context Semi-Supervised Learning (IC-SSL)](https://arxiv.org/abs/2512.15934)
(Fan et al., ICLR 2026) and moves it from synthetic manifolds to real image classification
with a frozen vision-language model. The class names act as language "tethers" that anchor
the unlabelled context.

---

## 1. Background: what IC-SSL set out to show

Most theory of in-context learning (ICL) assumes that every example in the prompt is
labelled. In practice, labels are often sparse or missing.

IC-SSL formalises the semi-supervised case. A Transformer receives a context that contains:
- a few labelled points;
- many unlabelled points.

It must then label new points. The paper shows that Transformers can use the
**unlabelled** part of the context to build a robust, context-dependent representation.
This makes predictions accurate even when labels are very scarce.

The original experiments use data drawn from low-dimensional manifolds:
- spheres;
- Swiss rolls;
- tori;
- cylinders;
- cones;
- product manifolds;
- image manifolds.

They train RBF-kernel Transformers that first learn a representation from the whole
context and then propagate labels through it. That code is still in this repository (§9).

## 2. What we did, and why

**The question.** Does the IC-SSL idea of using unlabelled context to classify with very
few labels hold on **real images at scale**?

In a real application, the unlabelled context does not arrive alone. A modern
vision-language model (VLM) also knows what the class *names* mean. Our setting therefore
places three kinds of context in front of the learner:

| Context | Role |
|---|---|
| **C class names** | language anchors: a zero-shot "label" for every class, which can be wrong |
| **k labelled images per class** (k = 0, 1, 2, 4) | the few labels of IC-SSL |
| **up to U = 1000 unlabelled test images** | the unlabelled context, which we classify |

The image encoder is frozen and nothing is fine-tuned on the target dataset. One such
problem is an **episode**.

**Why these choices:**
- **Unlabelled data plus language is the realistic regime.** Practitioners usually have
  class names and a pile of unlabelled images, but almost no labels.
- **Many existing methods already use part of this context, but none wins everywhere.**
  Our benchmark of five such methods on identical episodes showed:
  - zero-shot is best on Pets and Food-101;
  - label propagation is best on DTD and on Flowers at k = 1–2;
  - LP++ is best on EuroSAT;
  - without labels, label propagation and TransCLIP lead.

  Which one to trust is a **property of the context**. An in-context learner should be
  able to read that from the context.
- **Learned representations from one domain did not transfer.** We first meta-trained
  feature transforms on ImageNet episodes, in the spirit of IC-SSL's learned
  representation. They memorised the training domain:
  - with the text prior removed, the learned branch reached only 8% on Food-101 and 18%
    on DTD;
  - a residual gate learned to switch itself off.

  So Tether-SSL learns **nothing about features**. It learns which in-context *algorithm*
  to apply, and how strongly.
- **Free compute.** Everything runs on cached features on a single free Kaggle T4/P100.

**The method in one sentence.** Five training-free classifiers (experts) run on the raw
features of an episode, and a tiny controller (about 840 parameters) mixes their
predictions using only what it can measure in that same episode.

We built two controllers:
- **Statistics controller (§3.4–3.6).** It reads 20 episode statistics and is meta-trained
  on ImageNet-1k.
- **Evidence controller (§3.7).** Each expert's accuracy on held-out labelled shots sets its
  weight directly. It is meta-trained on four deliberately different source datasets.

**Result on five unseen datasets.** The evidence controller was frozen and tested on five
datasets that no design decision ever touched (§7). All nine pre-registered comparisons
were supported:
- **vs LP++:** +1.9 to +2.3 points;
- **vs held-out-shot selection:** +1.1 to +3.3;
- **vs zero-shot:** +3.3 to +5.7.

It never fell more than 2 points below the best expert in any cell.

---

## 3. Method

![Tether-SSL method flowchart](assets/method_flowchart.png)

### 3.1 Features and text prototypes
- **Backbone.** `google/siglip-base-patch16-224`, frozen. Features are computed once with
  fp16 autocast, L2-normalised, and stored as one `.pt` cache per dataset
  (`data/cache_siglip.py`).
- **Text prototypes.** For each class, every prompt template is encoded and normalised.
  The embeddings are averaged and re-normalised. Each dataset has its own set of 6
  templates, for example "a centered satellite photo of {}." for EuroSAT and "{} texture."
  for DTD. The single-prompt version (first template only) is stored too; training uses it
  as an augmentation.
- **Logit scale.** All experts use SigLIP's learned logit scale, s = exp(logit_scale) ≈ 117.3.

### 3.2 The five experts (`eval/baselines.py`, all re-implemented)

Notation: X is the [U, D] matrix of unlabelled features, T the [C, D] text prototypes,
S the [M, D] shot features, and Y_s the [M, C] one-hot shot labels.

| Expert | What it does | Hyper-parameters |
|---|---|---|
| **Zero-shot** | logits = s · X Tᵀ | none |
| **Tip-Adapter** (Zhang et al., ECCV'22) | s · X Tᵀ + α · exp(−β(1 − X Sᵀ)) Y_s; a training-free cache model | α = 10, β = 5.5 |
| **LP++** (Huang et al., CVPR'24) | Class weights W_c + α_c t_c. Starts exactly at zero-shot (W = 0, α = 1), then full-batch gradient descent on the shots' cross-entropy. Step sizes are 1/L from the Lipschitz constants of the loss: lr_W = M / (s² σ_max(S)²), lr_α = M / (s² max_c ‖S t_c‖²). Runs in fp32. | 1000 steps |
| **Label propagation** (ZLaP-style, Stojnić et al., CVPR'24) | A graph over text, shot and unlabelled nodes. Image–image edges come from a symmetric kNN graph with weight max(cos, 0)^γ. Each image also links to its top-3 zero-shot classes, with weight λ · p_zs. After symmetric normalisation, the closed-form solve Z = (I − αŜ)⁻¹ Y is done in fp64; Y is the identity on text nodes and one-hot on shots. | k = 5, γ = 3, λ = 1.0, α = 0.8 |
| **TransCLIP-style** (Zanella et al., NeurIPS'24) | Block-coordinate ascent on three terms: τ · Σ z_i · log 𝒩(x_i \| μ, diag σ²), plus the Laplacian Σ w_ij z_iᵀ z_j on a 3-NN graph, minus λ Σ KL(z_i ‖ ŷ_i^zs). Uses a shared diagonal variance. The shots' one-hot labels enter the class statistics. 10 outer × 5 inner iterations. Written from the paper; the official AGPL code is not used. | τ = 0.1, λ = 1.0 |

All hyper-parameters were chosen once, by grid search on 50 held-out ImageNet-1k classes
(`GRIDS` in `eval/baselines.py`). They are identical on every evaluation dataset.

**Common logit scale.** Zero-shot, Tip-Adapter and LP++ already return logits. Label
propagation scores (about 0 to 1) are multiplied by s. TransCLIP returns probabilities,
which are converted with a log.

### 3.3 Twenty episode statistics (`models/tether_v3.py: episode_features`)

None of these reveals the dataset, the class identities or any test label. They are all
invariant to permuting the classes; a unit test checks this.

| # | Statistic | Meaning |
|---|---|---|
| 1–4 | `is_k0`, k/4, log C / 5, log U / 7 | size of the episode |
| 5–6 | mean zero-shot max-probability, mean normalised zero-shot entropy | how confident the language prior is |
| 7–10 | agreement of label propagation, Tip-Adapter, LP++ and TransCLIP with zero-shot (share of identical argmax) | how much each expert departs from the prior |
| 11–12 | `has_shots`; zero-shot accuracy *on the shots* | is the language prior right on the labelled images? |
| 13–14 | label propagation and TransCLIP run **without** shot labels (shots treated as extra unlabelled points): their accuracy on the shots minus zero-shot's | does transduction help in this domain? |
| 15 | `cv_avail` (every class has ≥ 2 shots) | |
| 16–19 | 2-fold held-out-shot accuracy of label propagation, Tip-Adapter, LP++ and TransCLIP, each minus zero-shot's. Shots alternate between folds within each class; the held-out half is added as unlabelled queries. | which expert generalises on *this* episode |
| 20 | zero-shot held-out-shot accuracy | |

### 3.4 Controller (`ExpertController`)
- **Architecture.** w = softmax(MLP(f)), where MLP is Linear(20, 32) → GELU → Linear(32, 5).
  The last layer is zero-initialised, so training starts from a uniform mixture.
- **Temperatures.** There is one learned temperature exp(θ_e) per expert, initialised to 1.
- **Prediction.** The weighted sum of per-expert log-probabilities, renormalised, as in the
  diagram above.
- **Size.** 842 trainable parameters.

### 3.5 Rule selector (non-learned ablation, `RuleSelector`)
- **k = 0:** a fixed expert.
- **k = 1:** zero-shot if its accuracy on the shots is at least a threshold; otherwise a
  fixed shot expert.
- **k ≥ 2:** the expert with the best held-out-shot gain over zero-shot, or zero-shot if
  no expert gains.

All three choices were tuned on the same ImageNet-1k validation episodes. The result is
TransCLIP at k = 0, threshold 0.95, and TransCLIP at k = 1.

### 3.6 Meta-training (`train_v3.py`)

**Pool.** ImageNet-1k, 100 training images per class. We removed every class that
overlaps an evaluation dataset, 288 classes in total:
- indices 151–268 (dog breeds) and 281–285 (cats), because of Oxford-Pets;
- indices 923–969 (dishes, fruit, vegetables), because of Food-101;
- indices 985 (daisy) and 986 (yellow lady's slipper), because of Flowers-102;
- all ImageNet-100 classes;
- every class whose SigLIP name embedding has cosine ≥ 0.9 with any evaluation class name.

That leaves 712 classes: **662 for training and 50 for validation**. Two duplicated
ImageNet names (crane, maillot) were disambiguated so that every prototype is distinct.

**Training episodes.** 1200 episodes, with:
- C ∈ {10, 20, 50, 100};
- k ∈ {0, 1, 2, 4};
- U ∈ {100, 300}, balanced across classes.

**Text augmentation.** This makes zero-shot accuracy range from strong to weak:
- the single prompt, with probability 0.25;
- noisy prototypes t' = normalize(t + σu), with σ ~ U(0, 1.5) and probability 0.5;
- look-alike class sets with probability 0.5: an anchor class plus classes drawn from its
  3C nearest text neighbours.

The five experts and the 20 statistics are computed once per episode and cached. Training
then only touches the controller.

**Optimisation.**
- Loss: negative log-likelihood of the mixed prediction on the unlabelled images.
- Adam, learning rate 3 · 10⁻³, weight decay 10⁻⁴.
- 16 episodes per step, 40 epochs.
- We keep the epoch with the best validation mean.

**Validation.** The 50 held-out classes, with C = 50, U = 300 and k ∈ {0, 1, 2, 4}. Text is
either clean or noisy (σ = 1.0). There are 25 episodes per setting, 200 in total.

**Cost.** Building the episode bank takes 8.8 min and training under a minute, on a T4.

### 3.7 Evidence controller (`models/tether_v4.py`, `build_bank_v4.py`, `fit_v4.py`)

On EuroSAT the statistics controller failed: it kept trusting TransCLIP, even though the
held-out-shot statistics pointed to LP++ (§6). The evidence controller makes that evidence
impossible to ignore.

**1. Held-out evidence for every shot.**
- The shots are split into F = min(k, 4) folds. Each fold is held out once, and every
  expert runs on the remaining shots.
- The held-out shots are added as **unlabelled** points, so transductive experts never see
  their labels.
- With k shots per class, every one of the M = kC shots is scored once per expert.

**2. Shrinkage.** Few-shot accuracy estimates are noisy, so each one is pulled toward a
prior:
- p̃_e = (correct_e + m·μ_e) / (n + m);
- μ_e is the expert's average accuracy on source episodes with similar k and similar
  zero-shot reliability.

**3. Weights led by the evidence.**
- w = softmax( β · (p̃_e − p̃_default) · √(n + m) + g(statistics, evidence) ).
- β > 0. g is a small MLP whose output starts at zero, so at initialisation the weights
  come from the evidence alone.
- Each expert also has a learned temperature.
- The default expert is LP++ for k ≥ 2 and zero-shot for k ≤ 1.
- Optional extras: a paired **trust gate** for the transductive experts and a **fallback**
  to the default expert.

**4. Diverse meta-training.** 500 realistic episodes from each of four sources:
- ImageNet-1k, CIFAR-100, GTSRB (traffic signs) and Omniglot (handwritten characters,
  where zero-shot reaches only 15%);
- every class that overlaps any of the 11 evaluation datasets is removed
  (`data/source_filter.py`);
- episodes vary C ∈ {5…100}, k ∈ {0…16} and U ∈ {16…1000};
- queries are balanced, Dirichlet-imbalanced, or drawn from only 25% of the classes;
- the text is clean, single-prompt, noisy, or **shuffled** (a wrong prior).

**5. Choosing settings by leave-one-source-out.** m and the gate/fallback settings were
chosen by fitting on three sources and scoring on the fourth. The choice was m = 20, with
the gate and the fallback **off**: neither helped on held-out sources.

**Leave-one-source-out accuracy** (%, each column scored on a source not used for fitting):

| Method | CIFAR-100 | GTSRB | ImageNet | Omniglot | mean | worst |
|---|---|---|---|---|---|---|
| best single expert of the training sources | 76.83 | 62.71 | 89.52 | 59.43 | 72.12 | 59.43 |
| uniform mixture | 76.81 | 63.08 | 88.55 | 73.48 | 75.48 | 63.08 |
| held-out-shot selection (CV-argmax) | 78.01 | 63.43 | 90.09 | 69.74 | 75.32 | 63.43 |
| fixed weights fitted on the other sources | 78.24 | 66.05 | **90.91** | 72.95 | 77.04 | 66.05 |
| **evidence controller** | **80.04** | **66.14** | 90.83 | **73.64** | **77.66** | **66.14** |

---

## 4. Evaluation protocol (`eval/run_v3.py`)

**Datasets.**

| Dataset | C | Shots drawn from | Unlabelled images drawn from |
|---|---|---|---|
| ImageNet-100 (20 held-out classes) | 20 | train | val |
| Oxford-Pets | 37 | trainval | test |
| EuroSAT | 10 | seeded 60 % per class | remaining 40 % |
| DTD (partition 1) | 47 | train + val | test |
| Flowers-102 | 102 | train + val | test |
| Food-101 | 101 | train (50 per class) | test |

**Episodes.**
- Full-class protocol: every class appears in every episode.
- k shots per class come from the train split, and U = 1000 unlabelled images are sampled
  uniformly from the test split, so classes keep their natural balance.
- 50 episodes per (dataset, k). Seeds are fixed, so **every method sees identical
  episodes**.
- ± is 1.96 · SD / √50 over episodes.

**No tuning on evaluation data.** All expert hyper-parameters, the controller and the rule
were fixed on ImageNet-1k classes before any evaluation dataset was used.

**Upper bounds.** These rows use test labels to pick an expert, so they are not methods.
They show how much a perfect selector could gain.

---

## 5. Results

These are the statistics controller's results under its original protocol: 50 episodes per
cell, k ≤ 4. §7 re-measures both controllers with 500 paired episodes and then tests them
on five unseen datasets.

### 5.1 Average over the six datasets (top-1 accuracy, %)

| Method | k=0 | k=1 | k=2 | k=4 |
|---|---|---|---|---|
| Zero-shot SigLIP | 79.90 | 79.87 | 79.86 | 79.88 |
| Label propagation | **81.32** | **83.08** | 84.43 | 86.58 |
| Tip-Adapter | 79.90 | 82.49 | 84.37 | 85.92 |
| LP++ | 79.90 | 82.06 | 84.47 | **86.98** |
| TransCLIP-style | 81.21 | 81.97 | 83.60 | 84.91 |
| Tether-SSL (rule) | 81.21 | 82.01 | 84.67 | 86.93 |
| **Tether-SSL (learned)** | 81.26 | 82.99 | **84.78** | 85.84 |
| *Upper bound: best expert per dataset* | *81.62* | *83.46* | *85.59* | *88.11* |
| *Upper bound: best expert per episode* | *82.13* | *84.09* | *85.93* | *88.37* |

![Average accuracy vs shots](assets/average_accuracy_vs_shots.png)

**Summary.**
- At k = 2, Tether-SSL has the best average of every method.
- At k = 0 and k = 1, it is within 0.1 of the best single expert.
- At k = 4, it is 1.1 points behind LP++. That gap comes entirely from EuroSAT (§6).

### 5.2 Per dataset: Tether-SSL (learned) minus the best single expert

![Gain over the best single expert](assets/gain_over_best_expert.png)

The "best single expert" changes from cell to cell, which is the reason to learn a
selector. Tether-SSL:
- **matches or beats** that expert in 12 of 24 cells, and is within 0.25 points in 18 of 24;
- **beats even the per-episode oracle**, which picks one expert per episode using test
  labels, on Oxford-Pets at k = 4 (94.65 vs 94.57) and Food-101 at k = 4 (92.11 vs 91.87).
  Combining log-probabilities fixes errors that no single expert avoids;
- **is not hurt by noisy shots on strong-prior datasets.** On Pets and Food, every
  shot-based expert falls below zero-shot at some k. For example, LP++ at k = 1 on Food
  scores 89.31 against zero-shot's 91.83. Once shots exist (k ≥ 1), Tether-SSL is above
  zero-shot or within 0.05 of it on both datasets.

**Excluding EuroSAT.** This analysis was done after seeing the results.

| k = 1 / 2 / 4 | Average over the other 5 datasets |
|---|---|
| Tether-SSL | 89.31 / 90.34 / 91.10 |
| Best single expert | 88.68 / 89.23 / 90.31 |
| Best-expert-per-dataset upper bound | 89.13 / 90.11 / 91.13 |

Full per-dataset tables with ± are in [`results/final_results.md`](results/final_results.md).

### 5.3 Validation (50 held-out ImageNet-1k classes, clean and noisy text)

| zero-shot | label prop. | Tip-Adapter | LP++ | TransCLIP | rule | **learned** | oracle per episode |
|---|---|---|---|---|---|---|---|
| 82.73 | 91.70 | 87.15 | 88.82 | 92.68 | 92.53 | **93.17** | 93.08 |

### 5.4 What the controller learned

![Controller weights](assets/controller_weights.png)

**Where the weight goes.**
- The controller has learned to ignore zero-shot and Tip-Adapter.
- At k = 0 it relies on TransCLIP.
- Once shots exist, it moves weight toward LP++, more so on datasets where the language
  prior is reliable (Food-101 0.79, Flowers 0.71).

---

## 6. Limitations

- **Domain shift (EuroSAT).** Satellite images are far from ImageNet, and zero-shot reaches
  only 46%. Tether-SSL scores 59.53 at k = 4, against 73.01 for LP++ and 69.33 for the
  simple rule.
  - **What goes wrong.** The controller keeps 0.65–0.68 of the weight on TransCLIP, the
    weakest shot-based expert there (57.86).
  - **Why.** On ImageNet validation, TransCLIP was the best expert, and its confidence and
    agreement statistics were trustworthy. On satellite images those signals mislead.
  - **What still works.** The held-out-shot statistics do point to LP++, which is why the
    rule does better. The learned controller under-weights them because they rarely
    decided anything on ImageNet.
- **Weak adaptation across datasets.** The weights change with k much more than with the
  dataset. In practice the controller is closer to a k-dependent blend than to a
  per-domain selector. ImageNet-only meta-training cannot show it a domain where the
  language prior fails.
- **Scope.** One backbone (SigLIP-base), six datasets, and k ≤ 4. All baselines are our
  own re-implementations with one shared set of hyper-parameters, so absolute numbers are
  not directly comparable to the original papers.
- **No post-hoc tuning of the statistics controller.** The fix (the evidence controller,
  §3.7) was designed after this failure. It was then tested only under the pre-registered
  protocol of §7, on datasets that played no part in its design.
  - **On EuroSAT:** 74.80 at k = 4, vs 60.84 for the statistics controller. That number is
    in-sample, because EuroSAT motivated the design.
- **Evidence controller vs statistics controller on unseen datasets.** The evidence
  controller does not beat the statistics controller on average on the five unseen
  datasets (§7.3). Its advantage is robustness when the language prior misleads, and none
  of the five shows a EuroSAT-like failure.
- **Generalisation across datasets.** The confidence intervals in §7 resample episodes
  within each dataset, so they are conditional on these five datasets. With five datasets,
  a dataset-level test cannot reach p < 0.06, so claims about *new* datasets rest on the
  consistency of the results, not on the p-values.

---

## 7. Pre-registered evaluation on five unseen datasets

We inspected the six datasets of §5 while analysing the statistics controller's EuroSAT
failure, so from then on they serve only as **development** data.

**What was fixed in advance.** Before any of the following was evaluated,
[`PREREGISTRATION.md`](PREREGISTRATION.md) fixed:
- the hypotheses and the statistics;
- the baselines;
- the data roles;
- every later design choice, logged with its date.

**The data roles.**

| Role | Datasets |
|---|---|
| Meta-training sources | ImageNet-1k, CIFAR-100, GTSRB, Omniglot |
| Development | the six datasets of §5 |
| **Final test, run once** | **Caltech101, StanfordCars, FGVCAircraft, SUN397, UCF101** |

**Enforcement.** `eval/guard.py` refuses to evaluate a test dataset unless the code is
checked out at the git tag `v4-final`. That tag was placed on the commit whose full test
suite had passed, and the run used that commit.

**Protocol.**
- **Episodes:** stored episode indices, identical for every method.
- **Primary cells:** k ∈ {1, 2, 4}, with 500 episodes each.
- **Secondary cells:** k ∈ {0, 8, 16} and five "realistic" settings, with 200 episodes each.
- **Statistics:** paired, dataset-stratified bootstrap with 10,000 resamples, and Holm
  correction over the nine primary tests.

**Raw per-episode results:**
- `results/final_v4/` (test);
- `results/dev/` (development);
- `results/v4_loso.md` (leave-one-source-out).

### 7.1 Development datasets, re-measured (in-sample)

Accuracy (%), averaged over the six datasets, with 500 paired episodes per cell:

| Method | k=0 | k=1 | k=2 | k=4 | k=8 | k=16 |
|---|---|---|---|---|---|---|
| Zero-shot | 79.84 | 79.84 | 79.84 | 79.82 | 79.84 | 79.86 |
| LP++ | 79.84 | 82.08 | 84.70 | 86.92 | 88.56 | 89.51 |
| Uniform mixture | **81.64** | **84.07** | 85.68 | 87.46 | 89.10 | 90.32 |
| Held-out-shot selection (CV-argmax) | 79.84 | 79.84 | 84.72 | 87.01 | 89.16 | 90.53 |
| Statistics controller | 81.13 | 83.37 | 84.76 | 86.08 | 87.30 | 88.53 |
| **Evidence controller** | 81.44 | 83.87 | **86.34** | **88.57** | **90.19** | **90.97** |

Two cases stand out:
- **EuroSAT, k = 4:** the statistics controller scores 60.84, LP++ 72.50, and the evidence
  controller **74.80**.
- **DTD, k = 4:** the statistics controller scores 73.44, LP++ 74.34, and the evidence
  controller **75.70**.

Full tables: [`results/dev/dev_report.md`](results/dev/dev_report.md).

### 7.2 Primary hypotheses on the unseen datasets

| Pre-registered hypothesis | k = 1 | k = 2 | k = 4 |
|---|---|---|---|
| **H1:** evidence controller > LP++ | +1.94 ✓ | +1.95 ✓ | +2.34 ✓ |
| **H2:** evidence controller > held-out-shot selection | +3.33 ✓ | +1.14 ✓ | +1.10 ✓ |
| **H3:** evidence controller > zero-shot | +3.33 ✓ | +4.44 ✓ | +5.71 ✓ |
| **H4:** never > 2 points below the best expert of a cell | holds in all 30 cells | | |

**Strength of the result.**
- Every primary difference has a Holm-adjusted p of 0.0018, and every 95% CI excludes 0.
- The evidence controller beats LP++, Tip-Adapter and zero-shot in **30 of 30** cells, and
  label propagation in 29 of 30 (1 tie).

![Pre-registered test on five unseen datasets](assets/frozen_test_accuracy.png)

### 7.3 Secondary results on the unseen datasets

Accuracy (%), averaged over the five datasets:

| Method | k=0 | k=1 | k=2 | k=4 | k=8 | k=16 |
|---|---|---|---|---|---|---|
| Zero-shot | 75.43 | 75.48 | 75.49 | 75.49 | 75.49 | 75.48 |
| LP++ | 75.43 | 76.87 | 77.98 | 78.86 | 79.38 | 79.63 |
| TransCLIP-style | 77.18 | 78.44 | 79.28 | 80.69 | 82.24 | 83.36 |
| Uniform mixture | **77.51** | 78.87 | 79.85 | 81.15 | 82.34 | 83.47 |
| Held-out-shot selection | 75.43 | 75.48 | 78.79 | 80.10 | 81.63 | 82.80 |
| Statistics controller | 77.26 | **79.10** | **80.21** | **81.52** | **82.80** | 83.73 |
| **Evidence controller** | 77.47 | 78.81 | 79.93 | 81.20 | 82.58 | **83.87** |
| *Oracle: best expert per episode* | *77.58* | *78.71* | *79.58* | *80.91* | *82.35* | *83.45* |

**How to read this, honestly:**
- **Both controllers beat every single expert.** From k = 1 on, they also beat the oracle
  that picks one expert per episode using test labels, because mixing fixes errors that no
  single expert avoids.
- **The statistics controller is slightly ahead on average at k = 1–8,** by 0.2–0.3
  points. Head to head it wins 20 of the 30 (dataset, k) cells, the evidence controller
  wins 9, and 1 is a tie. None of
  these five datasets has a EuroSAT-like failure, so its TransCLIP-leaning blend pays off
  here. The largest gap is UCF101 (−1.5 at k = 4), where TransCLIP is strong.
- **The evidence controller is ahead** at k = 0 and k = 16, on FGVCAircraft at every k
  (the hardest dataset, with zero-shot at 44%), and in the class-subset setting below.
- **The evidence controller's value** is that it holds up when the language prior
  misleads: it gained 14 points on EuroSAT in development. On average, on natural images,
  it is not more accurate than the statistics controller.

**Realistic settings** (k = 4, 200 episodes, mean over the five datasets, %):

| Setting | Evidence ctrl. | Statistics ctrl. | Uniform | TransCLIP | LP++ |
|---|---|---|---|---|---|
| Dirichlet(2) class imbalance | 80.97 | **81.20** | 80.80 | 80.31 | 78.77 |
| only 25% of classes present | **80.31** | 79.87 | 79.03 | 78.28 | 78.87 |
| U = 16 unlabelled images | 80.90 | 80.54 | 80.19 | **81.11** | 78.62 |
| U = 64 | 80.81 | 80.84 | 80.24 | **80.97** | 78.68 |
| U = 256 | 80.94 | **81.04** | 80.45 | 80.81 | 78.90 |

Full report: [`results/final_v4/final_report.md`](results/final_v4/final_report.md).

### 7.4 What changed from the plan

These deviations are all logged in the pre-registration before the test run:
- **Planned extra experts and a second backbone were dropped.**
- **Secondary cells use 200 episodes instead of 500,** to fit the free GPU quota.
- **Leave-one-source-out switched the gate and fallback off,** by the pre-registered
  selection rule.

The test run was interrupted once by a Kaggle session restart. It resumed from the saved
per-cell results, using the same tag and the same stored episodes.

---

## 8. Reproduce (free Kaggle GPU)

```bash
git clone https://github.com/lazyKid64/Tether-SSL.git && cd Tether-SSL
python -m pytest tests -q                      # unit + end-to-end tests
```

**1. Cache features.** Run once per dataset; it validates every cache after saving.

```bash
# ImageNet-100 from a local folder (train.X*/val.X/Labels.json)
python -u data/cache_siglip.py --dataset imagenet100 --data_dir <imagenet100> --out_path cache/imagenet100_siglip.pt
# torchvision downloads
for d in eurosat pets dtd flowers food101; do
  python -u data/cache_siglip.py --dataset $d --data_dir tv_data --out_path cache/${d}_siglip.pt
done
# meta-training pool: run AFTER the evaluation caches exist (overlap filter reads their class names)
python -u data/cache_siglip.py --dataset imagenet1k --max_per_class 100 --exclude_overlap \
    --out_path cache/imagenet1k_train_siglip.pt
```

**2. Hyper-parameters of the experts** (optional; the tuned values are the defaults).
Grid search on ImageNet-1k validation:

```bash
python -u eval/run_baselines.py --help
```

**3. Meta-train the controller and tune the rule.** About 10 min on a T4.

```bash
python -u train_v3.py --train_cache cache/imagenet1k_train_siglip.pt --out checkpoints/tether.pt
```

**4. Benchmark and figures.**

```bash
python -u eval/run_v3.py --cache_dir cache --ckpt checkpoints/tether.pt \
    --results_dir results_final --assets_dir assets_raw
python eval/plot_results.py --results results/final_results.md --assets assets
```

**Evidence controller and the pre-registered evaluation.** These are the Kaggle cells in
[`KAGGLE_V4.md`](KAGGLE_V4.md) and [`KAGGLE_FINAL.md`](KAGGLE_FINAL.md):

```bash
python -u data/source_filter.py --cache_dirs cache cache_v4 --out results/source_keep.json
python -u build_bank_v4.py --source cifar100 --cache cache_v4/cifar100_siglip.pt \
    --keep results/source_keep.json --episodes 500 --out banks/cifar100.pt     # x 4 sources
python -u fit_v4.py --banks banks/*.pt --out checkpoints/tether_v4.pt --report results/v4_loso.md
python -u eval/run_dev.py --cache_dir cache --ckpt checkpoints/tether_v3.pt \
    --ckpt_v4 checkpoints/tether_v4.pt --out_dir results/dev                      # development
git checkout v4-final && python -u eval/run_final.py --cache_dir cache_v4 \
    --out_dir results/final_v4                                                    # test, once
```

**Kaggle notes.**
- Use **Save & Run All** (a commit) so that `/kaggle/working` is kept.
- Delete the default starter cell, which walks every input file.

---

## 9. Repository layout

```
data/cache_siglip.py        SigLIP feature caching, prompt templates, ImageNet-1k overlap filter
data/builders_v4.py         loaders for Caltech101, Cars, Aircraft, SUN397, UCF101, CIFAR-100, GTSRB, Omniglot
data/episodes.py            leak-free episode samplers, stable seeds, text degradation
data/source_filter.py       removes meta-training classes that overlap any evaluation dataset
eval/baselines.py           the five experts + hyper-parameter grids
eval/run_baselines.py       benchmark of the experts; grid search on ImageNet-1k validation
models/tether_v3.py         experts wrapper, 20 episode statistics, ExpertController, RuleSelector
train_v3.py                 meta-training of the controller and the rule
eval/run_v3.py              benchmark on identical episodes, report, raw figures
eval/plot_results.py        README figures from results/final_results.md
models/tether_v4.py         evidence controller: rotating held-out evidence, prior, gate, fallback
data/builders_v4.py, source_episodes.py   new datasets; realistic multi-source episodes
build_bank_v4.py, fit_v4.py episode banks per source; leave-one-source-out fitting
eval/guard.py, harness.py   test-set lock; stored episodes, paired bootstrap, Holm, ranks
eval/run_dev.py, run_final.py   development re-measurement; the one-time unseen-dataset test
checkpoints/                the exact statistics (tether_v3.pt) and evidence (tether_v4.pt) controllers
tests/                      unit and end-to-end tests
results/final_results.md    statistics controller, original protocol (§5)
results/dev/, results/final_v4/, results/v4_loso.md   pre-registered evaluation (§7), raw per-episode data
```

**Code from the original IC-SSL release.** These files are unchanged:
- `train_image.py`, `train_icl.py`, `train_lap.py`, `train_pe.py`
- `models/transformer_*.py`, `models/icl.py`, `models/joint_model*.py`,
  `models/small_transformer_model.py`, `models/training.py`
- the manifold generators in `data/`
- `script/` and `config/`

To run those experiments, see the upstream repository,
[Jason-fan20/ICL_Semi](https://github.com/Jason-fan20/ICL_Semi).

**Exploratory prototypes.** The learned feature-transform models mentioned in §2 are no
longer on `main`, because no reported result uses them. They remain in the git history,
for example at the tag `v4-final`:
- `models/tether_ssl.py` and `models/tether_v2.py`;
- `train_tether.py` and `train_v2.py`;
- `eval/benchmark_and_plot.py`.

**Kaggle guides.** [`KAGGLE_GUIDE.md`](KAGGLE_GUIDE.md) lists which guide to use for each
step.

---

## 10. Credits

- **IC-SSL:** J. Fan, P. Rosu, A. T. Wang, M. Li, L. Carin, X. Cheng. *In-Context
  Semi-Supervised Learning.* ICLR 2026, arXiv:2512.15934. This repository is a fork of
  their code.
- **SigLIP:** X. Zhai, B. Mustafa, A. Kolesnikov, L. Beyer. *Sigmoid Loss for Language
  Image Pre-Training.* ICCV 2023.
- **ZLaP:** V. Stojnić, Y. Kalantidis, G. Tolias. *Label Propagation for Zero-shot
  Classification with Vision-Language Models.* CVPR 2024.
- **TransCLIP:** M. Zanella, B. Gérin, I. Ben Ayed. *Boosting Vision-Language Models with
  Transduction.* NeurIPS 2024.
- **Tip-Adapter:** R. Zhang et al. ECCV 2022.
- **LP++:** Y. Huang et al. CVPR 2024.
- **CLAP:** J. Silva-Rodríguez, S. Hajimiri, I. Ben Ayed, J. Dolz. *A Closer Look at the
  Few-Shot Adaptation of Large Vision-Language Models.* CVPR 2024. Our support-set-only
  model-selection principle follows this work.
