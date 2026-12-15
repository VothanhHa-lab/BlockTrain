POST HOC analysis (NOT preregistered): sensitivity of each detector at the SAME false-alarm rate.

Motivation: the preregistered fixed thresholds (0.5 for det/ENS, 0.95 for the hybrids) put the
detectors at different false-alarm rates (ENS ~2.8 %, HYBRID_ens ~13.5 % in Study 5), so their
sensitivities are not directly comparable. This script reuses the saved test scores only
(no retraining, no change to any model or score).

Operating point: for each fold and test set, sensitivity (TPR) is read off the empirical ROC curve
of the test windows at a target false-positive rate alpha, with linear interpolation between ROC
vertices (equivalent to randomised tie-breaking at the threshold). This matches the FPR on the
TEST negatives, i.e. it is an oracle operating point that describes ranking quality at low FPR;
it is not a deployable threshold. The clean (y=0) test windows are identical across the five
test sets of a fold, so the same negatives define the FPR for every fault type.

Summary: mean over folds of the per-fold value. 95 % CI: participant-cluster bootstrap within each
fold (resample test participants with replacement), recompute everything, average over folds;
percentile interval. Paired differences use the same bootstrap resamples.
PPV at prevalence pi: pi*TPR / (pi*TPR + (1-pi)*alpha).

Usage (in the code folder):
  python3 posthoc_matched_fpr.py            # Study 5 and Study 4
Output: runs_lifesnaps/posthoc_matched_fpr/{study5,study4}_matched_fpr.csv, *_paired.csv, README.txt

N_BOOT=2000, seed=20261215, alphas=[0.01, 0.028, 0.05, 0.1]
alpha=0.028 was chosen post hoc because it is the pooled false-alarm rate of ENS at its preregistered threshold 0.5 in Study 5.
