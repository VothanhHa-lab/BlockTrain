# Preregistration — Study 4: participant-level cross-validation, stronger baselines and a revised flat-run rule

**Status:** DRAFT. Not yet approved. `study4_cv.py run` refuses to start until the corresponding author has approved this file and frozen it with `python study4_cv.py freeze`, which writes its SHA-256 hash to `PREREG_study4_cv.sha256`. After freezing, the run refuses to start if this file changes.

**Date of draft:** 13 December 2026
**Data set:** LifeSnaps v4 (public, CC BY 4.0), converted with `lifesnaps_to_blocktrain.py` (unchanged).

## 1. Why this study is run (disclosed)

Studies 2 and 3 used one participant split with 11 test participants, and Study 3 reused the test participants of Study 2. The journal asks for at least 30 participants per group, and the comparators were simple. Study 4 therefore asks whether the main findings hold when every one of the 71 participants is used as a test participant exactly once, and when the hybrid monitor is compared with a deep ensemble and an autoencoder. It also tests one revision of the flat-run rule that was motivated by the loss of specificity in Study 3. All of this was designed after Studies 1–3 had been run, which the manuscript will state.

## 2. What is new and what is not

- **New:** six participant-level folds that together cover all 71 participants as test participants, new model seeds (401–406, and ensemble members described below), new window samples and fault draws, and three detectors that have never been computed on any data (ENS, AE, HYBRID_nz).
- **Not new:** the participants themselves, the 11 participants of the earlier test set (now spread over the folds), the training corruptions, the four unseen faults and their injection code.

## 3. Unchanged from Studies 2 and 3

Data preparation, 3-min grid, windows (T = 60), training corruptions (value noise 0.6, missing block 0.4), sample sizes per fold (20 000 training, 2 000 validation and 4 000 test windows), the CNN–BiGRU model with additive attention, training (Adam 1e-3, L2 1e-4, batch 32, at most 100 epochs, patience 10), MC dropout with K = 10 and the four unseen faults with exactly the same code (`unseen_faults.apply_fault`).

## 4. Participant folds

Participants are sorted by identifier and permuted with `numpy.random.default_rng(4000)`. The permutation is cut into six consecutive groups of 12, 12, 12, 12, 12 and 11 participants. In fold f (f = 0, …, 5) group f is the test group. From the remaining participants, 11 with at least 500 valid windows are drawn as validation participants with `default_rng(SeedSequence([4000, f]))`, and the rest are training participants. The model seed of fold f is 401 + f.

## 5. Detectors

All detectors are fitted on training and validation data of the fold only. Nothing is fitted on test participants or on unseen faults.

1. **det**, **mc**, **UE**, **RULES**, **FLAT** and **HYBRID** exactly as in Studies 2 and 3.
2. **ENS (new comparator):** a deep ensemble of M = 5 CNN–BiGRU models with the same architecture and training, the first being the det model and the other four trained with seeds 1000·(401 + f) + m, m = 1, …, 4. The score is the mean of the five deterministic probabilities.
3. **UE_ens (secondary):** a logistic model on [logit of the ENS mean, log of the variance of the five probabilities], fitted on the validation windows as UE was in Study 2. It asks whether ensemble uncertainty, rather than MC dropout uncertainty, adds information.
4. **AE (new comparator, unsupervised):** a convolutional autoencoder (Conv1D 32 and 16 filters, kernel 5, ReLU, two max-pooling steps of 2 and the mirror decoder) that takes the 8 input features and reconstructs the 4 standardised values. It is trained only on clean training windows (the training windows before corruption), with the squared error counted only on observed values, Adam 1e-3, batch 64, at most 50 epochs and early stopping with patience 5 on clean validation windows. The score is the largest, over the four channels, of the mean squared reconstruction error over the observed values of the channel.
5. **HYBRID_nz (revised flat-run rule):** for each channel, the longest run of identical consecutive observed values that are not zero, divided by T. Each channel is calibrated on the clean validation windows by the share of clean windows with a strictly smaller run, so that a run length shared by most clean windows (for example a run of one) receives a low score. The channel scores are combined by their maximum, and this maximum is calibrated again in the same way on the clean validation windows (FLAT_nz). HYBRID_nz = max(ECDF_det(det), FLAT_nz). The aim is to ignore natural runs of zero steps and zero distance, which Study 3 suggested as the main cause of false alarms.

No other detector, combination rule, threshold or setting is tried on these folds.

## 6. Endpoints, hypotheses and decision rule

**Primary endpoint:** per-fold test AUROC averaged over the four unseen faults.

**Decision rule:** method A is better than B only if (i) the mean over the six folds of A − B is > 0, (ii) A is better in all six folds (exact one-sided Wilcoxon signed-rank p = 1/64 = 0.016), and (iii) the 95% participant-level bootstrap confidence interval of the fold-averaged difference lies above zero. The bootstrap resamples participants with replacement within each fold (2 000 replicates, models held fixed, seed 4000).

| ID | Type | Hypothesis |
|---|---|---|
| H4 | primary | HYBRID is better than det on the primary endpoint (replication of H3 over all 71 participants) |
| H5 | primary | HYBRID is better than ENS on the primary endpoint |
| H6 | primary | HYBRID is better than AE on the primary endpoint |
| H7 | secondary | UE is better than det on the primary endpoint (replication of H1) |
| H8 | secondary | UE_ens is better than ENS on the primary endpoint |
| H9 | secondary | HYBRID_nz is better than HYBRID on the primary endpoint |
| H10 | secondary | At the fixed thresholds below, the false-alarm rate of HYBRID_nz on clean test windows is lower than that of HYBRID in all six folds |

The manuscript may state that the hybrid monitor generalises over participants only if H4 is met, and that it is better than the stronger comparators only for those of H5 and H6 that are met. Failed hypotheses are reported as negative results.

**Fixed thresholds (secondary):** det and ENS flag a window when the score is at least 0.5. HYBRID and HYBRID_nz flag a window when the score is at least 0.95. For each, sensitivity, specificity and the false-alarm rate on clean test windows are reported per fold and pooled, together with the positive predictive value at assumed prevalences of 1%, 5% and 10%.

## 7. Reporting

All six folds, all detectors, all five test sets (seen corruptions and the four unseen faults), AUROC and AUPRC are reported whatever the outcome. A fold is re-run only after a crash, which would be reported.

## 8. Files

`study4_cv.py` (freeze / run / aggregate / smoke). Outputs stay on the authors' computer under `runs_lifesnaps/study4_cv/` because the per-window scores carry participant codes: `fold<f>/log.json`, `fold<f>/scores_<test>.csv`, `study4_per_fold.csv`, `study4_thresholds.csv` and `study4_decisions.txt`.
