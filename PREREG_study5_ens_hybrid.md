# Preregistration — Study 5: calibrated flat-run rule combined with a deep ensemble

**Status:** APPROVED by the corresponding author (Vo Thanh Ha) on 14 December 2026, before any Study 5 result was produced (only a 1-epoch smoke test had been run). Frozen with `python3 study5_ens_hybrid.py freeze`, which writes its SHA-256 hash to `PREREG_study5_ens_hybrid.sha256`. After freezing, the run refuses to start if this file changes.

**Date of draft:** 14 December 2026
**Data set:** LifeSnaps v4 (public, CC BY 4.0), converted with `lifesnaps_to_blocktrain.py` (unchanged).

## 1. Origin of the idea (disclosed)

The idea comes from the results of Study 4 (`PREREG_study4_cv.md`, hash baf3961b…031719). In Study 4 the hybrid monitor (HYBRID, built on a single detector) was better than the single detector in every fold (H4 met) but not better than a deep ensemble of five detectors (H5 not met, 4 of 6 folds). The ensemble was the strongest detector on drift, spike and floor faults but, like the single detector, weak on stuck values (AUROC 0.706), whereas the flat-run component was strong on stuck values. Study 5 therefore tests the same calibrated-maximum combination with the ensemble in place of the single detector. The idea was formed after seeing the Study 4 results, which the manuscript will state.

## 2. What is new and what is not

- **New:** a new assignment of participants to folds (permutation seed 5000), new model seeds (501–506 and the ensemble members described below), new window samples and fault draws, and two detectors that have never been computed on any data (HYBRID_ens, HYBRID_ens_nz).
- **Not new:** the 71 participants, who were all test participants in Study 4. No other LifeSnaps participants are available. This is a limitation and will be reported as such. The training corruptions, the four unseen faults and their injection code, the detector architecture and its training are unchanged.

## 3. Unchanged from Study 4

Data preparation, 3-min grid, windows (T = 60), training corruptions (value noise 0.6, missing block 0.4), sample sizes per fold (20 000 training, 2 000 validation and 4 000 test windows), the CNN–BiGRU model with additive attention, training (Adam 1e-3, L2 1e-4, batch 32, at most 100 epochs, patience 10), the ensemble size (M = 5), the four unseen faults (`unseen_faults.apply_fault`), the FLAT and FLAT_nz components (`hybrid_monitor.flat_score_fn` and `study4_cv.flat_nz_runs` with strict-inequality calibration), the decision rule and the bootstrap.

## 4. Participant folds

Participants are sorted by identifier and permuted with `numpy.random.default_rng(5000)`. The permutation is cut into six consecutive groups of 12, 12, 12, 12, 12 and 11 participants. In fold f (f = 0, …, 5) group f is the test group. From the remaining participants, 11 with at least 500 valid windows are drawn as validation participants with `default_rng(SeedSequence([5000, f]))`, and the rest are training participants. The model seed of fold f is 501 + f, and ensemble member m (m = 1, …, 4) uses seed 1000·(501 + f) + m.

## 5. Detectors

All detectors are fitted on training and validation data of the fold only. Nothing is fitted on test participants or on unseen faults.

1. **det:** the deterministic probability of the first ensemble member.
2. **ENS:** the mean of the five deterministic probabilities.
3. **HYBRID:** max(ECDF_det(det), ECDF_flat(FLAT)), exactly as in Studies 3 and 4.
4. **HYBRID_ens (proposed):** max(ECDF_ens(ENS), ECDF_flat(FLAT)), where ECDF_ens is the empirical cumulative distribution function of ENS on the clean validation windows. No weight, threshold or other parameter is fitted.
5. **HYBRID_ens_nz (secondary):** max(ECDF_ens(ENS), FLAT_nz), with FLAT_nz as in Study 4.

No other detector, combination rule, threshold or setting is tried on these folds.

## 6. Endpoints, hypotheses and decision rule

**Primary endpoint:** per-fold test AUROC averaged over the four unseen faults.

**Decision rule (as in Study 4):** method A is better than B only if (i) the mean over the six folds of A − B is > 0, (ii) A is better in all six folds (exact one-sided Wilcoxon signed-rank p = 1/64 = 0.016), and (iii) the 95% participant-level bootstrap confidence interval of the fold-averaged difference lies above zero (participants resampled within folds, 2 000 replicates, models held fixed, seed 5000).

| ID | Type | Hypothesis |
|---|---|---|
| H11 | primary | HYBRID_ens is better than ENS on the primary endpoint |
| H12 | primary | HYBRID_ens is better than HYBRID on the primary endpoint |
| H13 | secondary | HYBRID_ens is better than ENS on stuck faults alone |
| H14 | secondary (cost) | On seen corruptions, HYBRID_ens is not worse than ENS by more than 0.01 AUROC: mean(HYBRID_ens − ENS) > −0.01 |
| H15 | secondary | HYBRID_ens_nz is better than HYBRID_ens on the primary endpoint |

The manuscript may call HYBRID_ens a better method than the ensemble only if H11 is met, and better than the single-detector hybrid only if H12 is met. Failed hypotheses are reported as negative results.

**Fixed thresholds (secondary):** det and ENS flag a window when the score is at least 0.5. HYBRID, HYBRID_ens and HYBRID_ens_nz flag a window when the score is at least 0.95. For each, sensitivity, specificity and the false-alarm rate on clean test windows are reported per fold and pooled, together with the positive predictive value at assumed prevalences of 1%, 5% and 10%.

## 7. Reporting

All six folds, all five detectors, all five test sets (seen corruptions and the four unseen faults), AUROC and AUPRC are reported whatever the outcome. A fold is re-run only after a crash, which would be reported.

## 8. Files

`study5_ens_hybrid.py` (freeze / run / aggregate / smoke). Outputs stay on the authors' computer under `runs_lifesnaps/study5_ens_hybrid/` because the per-window scores carry participant codes: `fold<f>/log.json`, `fold<f>/scores_<test>.csv`, `fold<f>/val_clean_scores.csv`, `study5_per_fold.csv`, `study5_thresholds.csv` and `study5_decisions.txt`.
