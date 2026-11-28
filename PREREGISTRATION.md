# Tether-SSL v4: pre-registration

**Status:** frozen at this commit. Git records the commit hash and timestamp, and
that record is the proof that this protocol was written **before**:
- any v4 code existed;
- any feature of a FROZEN-TEST dataset was cached;
- any FROZEN-TEST result was seen.

Any later change to this file must be a new commit with a dated entry in §9
explaining why. The original text stays visible in git history.

---

## 1. Why v4 exists

v3 results are in [`results/final_results.md`](results/final_results.md) and the README.

- **Averages.** Over 6 datasets, the learned controller was within noise of the best
  single expert at k = 0, 1 and 2, and 1.1 points below it at k = 4.
- **EuroSAT failure.** At k = 4 it scored 59.53, against 73.01 for LP++ and 69.33
  for the simple held-out-shot rule. The controller gives TransCLIP about 0.67 of
  the weight on every dataset.
- **Diagnosis.** It was meta-trained only on ImageNet episodes, so it learned an
  ImageNet prior and never learned when to stop trusting transduction.

We inspected all 6 v3 datasets while diagnosing this failure. They therefore can no
longer give an unbiased estimate of performance.

## 2. Data roles

| Role | Datasets | Allowed use |
|---|---|---|
| **SOURCE** (meta-training) | ImageNet-1k (overlap-filtered), CIFAR-100, GTSRB, plus any of Omniglot / QuickDraw / Fungi that is freely available on Kaggle or HuggingFace | Training the controller. Choosing its settings by leave-one-source-out (LOSO). |
| **DEV** | ImageNet-100 subset, Oxford-Pets, EuroSAT, DTD, Flowers-102, Food-101 (the v3 six) | Design decisions, ablations and keeping or dropping experts. **DEV numbers are in-sample and will be labelled that way.** |
| **FROZEN-TEST** | Caltech101, StanfordCars, FGVCAircraft, SUN397, UCF101 (middle frame of each video, as in CoOp) | **One** final evaluation run (§7). Nothing is tuned or inspected on them before that run. |

**Rules for FROZEN-TEST:**
1. Use the official test split, or the CoOp `split_zhou_*` split where one exists,
   with all classes.
2. If a dataset cannot be obtained free of charge, drop it **before** caching any
   FROZEN-TEST feature, and record the reason in §9. Do not add a replacement
   after seeing anything.
3. Features may be cached early, but no logits, accuracies or predictions may be
   computed on them until §7.
4. The evaluation code must refuse to run on FROZEN-TEST unless HEAD carries the git
   tag `v4-final`. This guard is implemented in Phase 2.

**Rules for overlap removal:**
- Re-run class-overlap removal against **all 11** DEV and FROZEN-TEST datasets. A
  SOURCE class is removed if its name-embedding cosine is ≥ 0.9 with any DEV or
  FROZEN-TEST class, or if it falls in a hand-listed overlap range (as in v3).
- Commit the removed-class lists.

**Freezing the SOURCE list:**
- The final SOURCE list is frozen in a follow-up commit, before any controller
  training.
- SOURCE datasets may be chosen only by availability and cost, never by looking at
  DEV or FROZEN-TEST results.

## 3. Methods compared

**Experts (all training-free, on frozen features):**
- zero-shot;
- label propagation, ZLaP-style, and ECALP-style if added;
- Tip-Adapter;
- LP++;
- TransCLIP-style;
- GDA (k ≥ 2);
- ProKeR;
- anchored transduction, StatA-style.

**Backbones:**
- SigLIP-base-patch16-224 (primary);
- EVA02-B-16 as an optional second expert family. A second backbone is chosen by
  DEV and SOURCE evidence only, never by published numbers on FROZEN-TEST datasets.

**Tether v4** is the controller described in the v4 plan. Its components:
1. Rotating hold-one-shot-per-class cross-validation (CV) evidence for every
   expert.
2. Shrinkage of those estimates toward a prior learned on SOURCE.
3. Weights `w = softmax(β · evidence + g(stats))`, with β > 0 and a small learned g.
4. A trust gate: a transductive expert gets weight only if it beats the best
   inductive expert on paired held-out shots.
5. A fallback to the default expert: LP++ for k ≥ 2, zero-shot for k ≤ 1.

**Required baselines (all run on identical episodes):**
- each expert alone;
- a uniform mixture;
- the best single expert chosen on SOURCE validation;
- the best fixed weights chosen on SOURCE validation;
- **CV-argmax** (the expert with the best held-out-shot accuracy, no learning);
- the v3 rule;
- v3 learned.

**Upper bounds (reported, not methods):**
- best expert per dataset;
- best expert per episode.

## 4. Protocol
- **Episodes.** Full-class episodes with U ≤ 1000 unlabelled test images and k
  labelled train images per class, for k ∈ {0, 1, 2, 4, 8, 16}.
- **Number of episodes.** 500 per (dataset, k) cell. Episode indices come from
  `stable_seed("v4", dataset, k)`, are saved to disk, and are shared by every method.
- **Controller seeds.** Meta-training uses controller seeds 0, 1 and 2. We report the
  mean over seeds and the spread across seeds.
- **Secondary realistic settings**, reported separately and never used to tune
  anything:
  - Dirichlet(α = 2) class imbalance in the unlabelled set;
  - only a subset of classes present (at most 25% of C);
  - U ∈ {16, 64, 256}.
- **Prompts.** Prompt templates are fixed per dataset before caching. A FROZEN-TEST
  dataset uses the CoOp / CLIP template for it, with no editing.

## 5. Hypotheses and primary analysis

**Primary comparison family** (on FROZEN-TEST, pooled over its 5 datasets, at
k ∈ {1, 2, 4}):
- **H1:** Tether v4 > LP++ (the strongest single expert at k = 4 in v3).
- **H2:** Tether v4 > CV-argmax. This tests whether meta-learning adds anything.
- **H3:** Tether v4 > zero-shot.

**Test procedure:**
- **Paired test.** For each comparison, run a two-sided paired test on per-episode
  accuracy differences. Use a paired bootstrap with 10,000 resamples, stratified by
  dataset.
- **Correction.** Apply Holm correction over the 9 primary tests (3 hypotheses × 3
  values of k), at α = 0.05.

**Safety hypothesis H4** (the EuroSAT lesson):
- In no FROZEN-TEST (dataset, k ≥ 1) cell is Tether v4 more than 2.0 points below
  the best single expert of that cell.
- Every violation is reported by name.

**Secondary analyses** (not corrected, reported in full):
- per-cell results with 95% paired confidence intervals;
- win/tie/loss counts, where a tie means the paired CI contains 0;
- average rank;
- a Friedman test across methods;
- k = 0, 8 and 16;
- the realistic settings;
- ablations;
- controller weights.

## 6. What will be reported regardless of outcome
- All primary and secondary results, including null and negative ones.
- The v3 results, and the v3 EuroSAT failure.
- DEV results, labelled in-sample.
- Compute used: GPU type and wall-clock time.
- Every deviation from this document, listed in §9.

## 7. Final run procedure
1. Freeze the code: all tests pass, then `git tag v4-final` and push the tag.
2. Run the FROZEN-TEST evaluation once, from that tag, with the pre-registered
   settings.
3. Commit the raw outputs (JSON with per-episode accuracies) unchanged.
4. Any change after this run creates **v4.1**. From then on, the FROZEN-TEST datasets
   count as DEV for v4.1, and v4.1 needs a new untouched test set before it can make
   any claim.

## 8. Zero-cost constraint
Every phase must run at **no monetary cost**:
- **Compute:** the Kaggle free tier only (GPU T4 ×2 or P100, about 30 GPU hours per
  week). No paid cloud, no Colab Pro.
- **Data:** freely downloadable datasets from Kaggle, HuggingFace or the official
  sites.
- **Models:** open checkpoints only (SigLIP from HuggingFace; EVA02 via `open_clip`).
- **Prompts:** no paid LLM APIs. Prompt variety comes from fixed templates and from
  random-descriptor averaging (WaffleCLIP-style), which needs no LLM.
- **Hosting:** GitHub free tier.
- **If a step would cost money, it is dropped and recorded in §9.**

## 9. Deviation log
| Date | Change | Reason | Made before or after any FROZEN-TEST result? |
|---|---|---|---|
| 2026-11-27 | **Concrete splits fixed.** StanfordCars: official `cars_test` + `cars_test_annos_withlabels.mat` (196 classes). FGVCAircraft: official `images_variant_test.txt`, 100 variants. SUN397: official partition 01 (`Training_01` / `Testing_01`, 50/50 per class, 397 classes). Caltech101: the CoOp split file is not available offline, so we use a seeded per-class split (`stable_seed("v4-split", "caltech101")`, 50% train / 20% val / 30% test), 100 classes with `BACKGROUND_Google` and `Faces_easy` removed (as in CoOp). | Make the splits concrete from the Kaggle copies. | Before (no FROZEN-TEST feature cached yet). |
| 2026-11-28 | **Final configuration and FROZEN-TEST run plan (fixed before any FROZEN-TEST result).** (1) Phase 4 is dropped. No GDA, ProKeR or StatA-style experts and no second backbone are added before the final run. The final experts are the five already evaluated (zero-shot, label propagation, Tip-Adapter, LP++, TransCLIP-style) on SigLIP-base. Any later addition will be a separately labelled follow-up. (2) Tether v4 is the LOSO-selected controller committed as `checkpoints/tether_v4.pt` (m = 20, gate and fallback off), compared against v3 (`checkpoints/tether_v3.pt`). (3) To fit the free-tier GPU budget (§8), episode counts are: primary cells k ∈ {1, 2, 4} at 500 episodes per (dataset, k), unchanged; secondary k ∈ {0, 8, 16} at 200 episodes; realistic settings at k = 4 with 200 episodes each (Dirichlet(2) queries with U ≤ 1000; a 25%-of-classes subset with U ≤ 1000; natural queries with U ∈ {16, 64, 256}). Seeds: `stable_seed("v4", dataset, k)` and `stable_seed("v4-real", dataset, setting)`. (4) Primary verdicts as §5: per (hypothesis, k), 'supported' if the pooled difference is > 0 and its Holm-adjusted p < 0.05. H4 is checked on every main cell with k ≥ 1. (5) The evaluation code is `eval/run_final.py`, run from the tag `v4-final` placed on the commit whose full test suite has passed on Kaggle. | Freeze before the one-time test. | Before (no FROZEN-TEST logit, accuracy or prediction computed yet). |
| 2026-11-28 | **LOSO result and two added DEV diagnostics.** Leave-one-source-out chose m = 20 with the trust gate and the fallback switched off. Every gate setting scored the same on the sources (77.66%, the tie went to the first grid entry), and the fallback lowered accuracy, so the pre-registered selection rule applied unchanged. Because the gate was motivated by EuroSAT, the DEV report also shows two diagnostics, the gate forced on (z 1.0, cap 0.2, h 0.5) and the fallback forced on (delta 0.03). They are reported only. The primary v4 method stays the one LOSO selected, and nothing was changed after seeing any DEV v4 result. | Transparency about the mechanisms LOSO turned off. | Before (no v4 DEV result yet). |
| 2026-11-28 | **v4 controller made concrete (Phase 3 code, before any v4 result exists).** Evidence: rotating hold-out over the shots with F = min(k, 4) folds (fold = within-class rank mod F; held-out shots are appended as unlabelled queries), so all M shots are scored once per expert. Shrinkage p~ = (correct + m·mu) / (n + m), where mu comes from a prior table fitted on SOURCE episodes (query accuracy per expert), grouped by k ∈ {0}, {1}, {≥2} and by zero-shot-reliability bins with edges 0.3 / 0.5 / 0.7 / 0.85 / 0.95 (mean zero-shot max-probability at k = 0, zero-shot accuracy on the shots at k ≥ 1). Weights: softmax(beta·(p~ − p~_default)·sqrt(n + m) + g(15 statistics, evidence)), with beta = softplus (init 2), g an MLP 20→16→5 with a zero-initialised output and L2 weight 1e-3, plus per-expert temperatures. Trained by NLL on queries with Adam (lr 3e-3, 15 epochs, 16 episodes per step). Gate: paired z = (b − c) / sqrt(b + c + 1) of each transductive expert against the best inductive expert (by p~) on the same held-out shots, plus label-marginal entropy ≥ h_min; on failure the weight is capped at w_cap and the excess goes to the default expert; at k = 0 the prior decides. Fallback: output the default expert if the mixture's held-out-shot accuracy is more than delta below the default's. Leave-one-source-out grids: m ∈ {0, 5, 20, 80}; z_gate ∈ {off, −0.5, 0, 1, 2}; w_cap ∈ {0, 0.2}; h_min ∈ {0, 0.5}; delta ∈ {off, 0, 0.03}. The selection criterion is mean held-out-source accuracy, each source weighted equally; ties go to the smaller m, then the earlier grid entry. Source episodes: 500 per source. C ∈ {5, 10, 20, 50, 100} capped by the number of classes; k ∈ {0, 1, 2, 4, 8, 16} capped by the available shots; U ∈ {16, 64, 256, 1000}. Queries are natural 40% / Dirichlet(α = 1) 40% / subset of ceil(25% of C) classes 20%. Text is multi 40% / single 15% / noise σ ∈ [0.3, 1.5] 25% / shuffled names (20–60% of classes) 20%. Look-alike class sets with probability 0.3. DEV ablations: v4 without the gate, without the fallback, and without both. | Make §3 concrete before running it. | Before (no v4 result on any dataset yet). |
| 2026-11-27 | **Caching caps (Phase 2 code, before any caching).** FROZEN-TEST: at most 32 TRAIN-split (shot-pool) images per class are cached, chosen with `stable_seed("v4-cap", dataset, class)`; the TEST split is cached whole. Shots never exceed k = 16, so this only saves encoding time. SOURCE: CIFAR-100 and GTSRB keep 60 train + 40 test images per class (seeded); Omniglot keeps all 20 drawings per character (12 / 8). FROZEN-TEST prompts are the single CoOp template of each dataset (§4). DEV re-evaluation of v3 uses episode banks seeded with `stable_seed("v4", dataset, k)`. | Implementation detail fixed in code before use. | Before. |
| 2026-11-27 | **UCF101:** full dataset (13,320 videos, 101 classes, Kaggle `pevogam/ucf101`). Official split 1 (`trainlist01` / `testlist01`). Each video is represented by its middle frame, as in CoOp. Class names come from `classInd.txt`, with CamelCase split into words. A first Kaggle copy (`abdallahwagih/ucf101-videos`) was rejected because it is a small subset (818 videos); no image or feature of it was used. | Make the split concrete. | Before (no FROZEN-TEST feature cached). |
| 2026-11-27 | **SOURCE datasets attached:** CIFAR-100 (official train), GTSRB (official `Train/`, 43 classes), Omniglot (`images_background` only, alphabets as episodes), ImageNet-1k (existing overlap-filtered cache, re-filtered against all 11 DEV + FROZEN-TEST). | Availability on Kaggle, free. | Before. |
