# Preregistration — Study 3: a hybrid monitor (deep detector + flat-run rule) for unseen faults

**Status:** APPROVED verbatim by the corresponding author on 13 December 2026, before any run of this experiment. The file is frozen; its SHA-256 hash is written into `hybrid_monitor.py`, which refuses to run if the file changes.

**Date of draft:** 13 December 2026
**Data set:** LifeSnaps v4 (public, CC BY 4.0), converted with `lifesnaps_to_blocktrain.py` (unchanged).

## 1. Origin of the idea (disclosed)

The idea comes from the results of the preregistered Study 2 (seeds 201–205, `PREREG_unseen_faults.md`): on LifeSnaps the deep detectors were clearly better than simple rules on drift, spike and floor faults, but worse than a rule-based detector on stuck values (det 0.704 vs RULES 0.724). The hybrid below was designed **after** seeing those results. It is therefore tested here on new seeds, with the combination rule, hypotheses and decision rule fixed in advance. The manuscript will state this origin.

## 2. What is new in this test and what is not

- **New:** model seeds (301–305), new training/validation/test window samples, new corruption and fault draws, and a method (HYBRID) that has never been computed on any data.
- **Not new:** the participants. The participant split is the same as in Studies 1–2 (70/15/15, split seed 2026), so the 11 test participants are the same people. No other LifeSnaps participants are available. This is a limitation and will be reported as such.

## 3. Unchanged from Study 2

Data preparation, 3-min grid, windows (T = 60), participant split, training corruptions (value noise 0.6, missing block 0.4), sample sizes (20 000 / 2 000 / 4 000 windows per seed), model (CNN–BiGRU with additive attention), training (Adam 1e-3, L2 1e-4, batch 32, ≤100 epochs, patience 10), and the four unseen faults (stuck, drift, spike, floor) with exactly the same injection code (`unseen_faults.apply_fault`).

## 4. Detectors

All are fitted on training/validation data only; nothing is fitted on test data or on unseen faults.

1. **det** — deterministic model probability (dropout off).
2. **FLAT** — for each channel, the longest run of identical consecutive observed values divided by T (the first RULES feature, `unseen_faults.window_features` column 4·j); each channel standardised with the mean and standard deviation over the **clean (label 0) validation windows**; the score is the maximum over the four channels.
3. **RULES** — exactly as in Study 2 (16 features, standardised on clean validation windows, maximum).
4. **HYBRID (proposed)** — each component score is turned into a calibrated "how unusual is this compared with clean data" value by its empirical cumulative distribution function on the clean validation windows:

   HYBRID = max( ECDF_det(det score), ECDF_flat(FLAT score) ),

   where ECDF_x(s) = (number of clean validation windows with score ≤ s) / (number of clean validation windows). No weights, thresholds or other parameters are fitted, and the rule is fixed here. Ties in HYBRID are left as they are (AUROC handles ties).

## 5. Endpoints, hypotheses and decision rule

**Primary endpoint:** per-seed test AUROC averaged over the four unseen faults (same as Study 2).

**Decision rule (same as Study 2):** method A is better than B only if the mean over the five seeds of (A − B) is > 0 **and** A is better in all 5 seeds (equivalent to exact one-sided Wilcoxon signed-rank p = 0.031 with five seeds). The p-value is reported for every comparison.

| ID | Type | Hypothesis |
|---|---|---|
| H3 | primary | HYBRID is better than det on the primary endpoint |
| H3b | primary (claim of a winning method) | HYBRID is better than RULES on the primary endpoint |
| H3c | secondary | HYBRID is better than det on stuck faults alone |
| H3d | secondary (cost) | On seen corruptions, HYBRID is not worse than det by more than 0.01 AUROC: mean(HYBRID − det) > −0.01 |
| — | secondary | FLAT − RULES and FLAT − det on stuck faults (descriptive) |

The paper may call HYBRID a better method only if **both H3 and H3b** are met. If H3 or H3b fails, the result is reported as a negative result in the same way as Studies 1–2.

## 6. Reporting

All five seeds, all four detectors, all five test sets (seen + four unseen faults), AUROC and AUPRC, are reported, whatever the outcome. No seed is dropped or re-run except after a crash, which would be reported. No other combination rule (weights, sum, product, learned combiner) is tried on these seeds; any such variant would need a new preregistration on new data.

## 7. Files

`hybrid_monitor.py` (run / aggregate / smoke), runner `CHAY_HYBRID.command`. Outputs: `runs_lifesnaps/hybrid_monitor/seed<s>/log.json`, `scores_<test>.csv` (stay on the authors' computer; they contain participant codes), `hybrid_per_seed.csv`, `hybrid_decisions.txt`.
