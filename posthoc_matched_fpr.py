#!/usr/bin/env python3
"""POST HOC analysis (NOT preregistered): sensitivity of each detector at the SAME false-alarm rate.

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
"""
import os, sys, numpy as np, pandas as pd

ROOT = os.path.dirname(os.path.abspath(__file__))
RUNS = os.path.join(ROOT, "runs_lifesnaps")
OUT = os.path.join(RUNS, "posthoc_matched_fpr")
TESTS = ["seen", "stuck", "drift", "spike", "floor"]
UNSEEN = ["stuck", "drift", "spike", "floor"]
ALPHAS = [0.01, 0.028, 0.05, 0.10]
PIS = [0.01, 0.05, 0.10]
N_BOOT = int(os.environ.get("N_BOOT", 2000))
SEED = 20261215
STUDIES = {
    "study5": dict(dir="study5_ens_hybrid", det=["det", "ENS", "HYBRID", "HYBRID_ens", "HYBRID_ens_nz"],
                   pairs=[("HYBRID_ens", "ENS"), ("HYBRID_ens_nz", "ENS"), ("HYBRID_ens", "HYBRID")]),
    "study4": dict(dir="study4_cv", det=["det", "ENS", "FLAT", "HYBRID", "HYBRID_nz"],
                   pairs=[("HYBRID", "ENS"), ("HYBRID_nz", "ENS"), ("HYBRID", "det")]),
}


def tpr_at_fpr(neg, pos, alphas):
    """TPR on the empirical ROC curve at each FPR in alphas (linear interpolation, ties handled)."""
    thr = np.unique(np.concatenate([neg, pos]))[::-1]
    neg_s, pos_s = np.sort(neg), np.sort(pos)
    # fraction strictly above / at-or-above each unique threshold, walking from high to low
    fpr = np.concatenate([[0.0], (len(neg_s) - np.searchsorted(neg_s, thr, side="left")) / len(neg_s)])
    tpr = np.concatenate([[0.0], (len(pos_s) - np.searchsorted(pos_s, thr, side="left")) / len(pos_s)])
    # walk the ROC path in order: at an FPR vertex take the top of its vertical segment; between
    # vertices interpolate from the top of the left vertex to the first (lowest) point of the right one
    alphas = np.atleast_1d(np.asarray(alphas, float))
    i = np.clip(np.searchsorted(fpr, alphas, side="right") - 1, 0, len(fpr) - 1)
    out = tpr[i].astype(float)
    j = np.minimum(i + 1, len(fpr) - 1)
    m = (fpr[i] < alphas) & (j > i)
    out[m] = tpr[i][m] + (tpr[j][m] - tpr[i][m]) * (alphas[m] - fpr[i][m]) / (fpr[j][m] - fpr[i][m])
    return out


def load(study):
    d = os.path.join(RUNS, STUDIES[study]["dir"])
    folds = sorted(int(f[4:]) for f in os.listdir(d) if f.startswith("fold") and os.path.exists(os.path.join(d, f, "DONE")))
    S = {f: {t: pd.read_csv(os.path.join(d, f"fold{f}", f"scores_{t}.csv")) for t in TESTS} for f in folds}
    for f in folds:  # sanity: same labels/participants and identical clean scores across test sets
        base = S[f]["seen"]
        for t in TESTS[1:]:
            assert (S[f][t].y_true.values == base.y_true.values).all()
            assert (S[f][t].participant.values == base.participant.values).all()
            n = base.y_true.values == 0
            for k in STUDIES[study]["det"]:
                assert np.allclose(S[f][t][k].values[n], base[k].values[n]), (study, f, t, k)
    return folds, S


def stats(S, folds, dets, idx=None):
    """array [fold, test, det, alpha] of TPR (idx: dict fold -> row indices, None = all rows)."""
    R = np.empty((len(folds), len(TESTS), len(dets), len(ALPHAS)))
    for fi, f in enumerate(folds):
        for ti, t in enumerate(TESTS):
            df = S[f][t]
            ii = slice(None) if idx is None else idx[f]
            y = df.y_true.values[ii]
            for di, k in enumerate(dets):
                s = df[k].values[ii]
                R[fi, ti, di] = tpr_at_fpr(s[y == 0], s[y == 1], ALPHAS)
    return R


def run(study):
    cfg = STUDIES[study]; dets = cfg["det"]
    folds, S = load(study)
    print(f"{study}: folds {folds}", flush=True)
    point = stats(S, folds, dets)                       # [fold, test, det, alpha]
    rng = np.random.default_rng(SEED)
    parts = {f: S[f]["seen"].participant.unique() for f in folds}
    rows_of = {f: {p: np.nonzero(S[f]["seen"].participant.values == p)[0] for p in parts[f]} for f in folds}
    boot = np.empty((N_BOOT,) + point.shape[1:])        # fold-mean per bootstrap
    for b in range(N_BOOT):
        idx = {f: np.concatenate([rows_of[f][p] for p in rng.choice(parts[f], len(parts[f]), replace=True)]) for f in folds}
        boot[b] = stats(S, folds, dets, idx).mean(0)
        if (b + 1) % 200 == 0:
            print(f"  bootstrap {b + 1}/{N_BOOT}", flush=True)
    tests_all = TESTS + ["unseen_mean"]
    def with_unseen(A, ax):  # append mean over the 4 unseen faults along test axis
        u = [TESTS.index(t) for t in UNSEEN]
        return np.concatenate([A, A.take(u, axis=ax).mean(axis=ax, keepdims=True)], axis=ax)
    P, B = with_unseen(point, 1), with_unseen(boot, 1)
    rows = []
    for ti, t in enumerate(tests_all):
        for di, k in enumerate(dets):
            for ai, a in enumerate(ALPHAS):
                v = P[:, ti, di, ai]; lo, hi = np.percentile(B[:, ti, di, ai], [2.5, 97.5])
                r = dict(study=study, test=t, detector=k, target_fpr=a, sensitivity_mean=v.mean(),
                         ci_lo=lo, ci_hi=hi, sens_min_fold=v.min(), sens_max_fold=v.max(), n_folds=len(folds))
                for pi in PIS:
                    r[f"ppv_{int(pi * 100)}pct"] = pi * v.mean() / (pi * v.mean() + (1 - pi) * a)
                rows.append(r)
    pd.DataFrame(rows).to_csv(os.path.join(OUT, f"{study}_matched_fpr.csv"), index=False, float_format="%.4f")
    prow = []
    for A, Bn in cfg["pairs"]:
        ia, ib = dets.index(A), dets.index(Bn)
        for ti, t in enumerate(tests_all):
            for ai, a in enumerate(ALPHAS):
                d = P[:, ti, ia, ai] - P[:, ti, ib, ai]; db = B[:, ti, ia, ai] - B[:, ti, ib, ai]
                lo, hi = np.percentile(db, [2.5, 97.5])
                prow.append(dict(study=study, comparison=f"{A} - {Bn}", test=t, target_fpr=a, diff_mean=d.mean(),
                                 ci_lo=lo, ci_hi=hi, n_folds_better=int((d > 0).sum()), n_folds_worse=int((d < 0).sum()),
                                 n_folds=len(folds)))
    pd.DataFrame(prow).to_csv(os.path.join(OUT, f"{study}_paired.csv"), index=False, float_format="%.4f")
    print(f"{study}: done", flush=True)


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    with open(os.path.join(OUT, "README.txt"), "w") as fh:
        fh.write(__doc__ + f"\nN_BOOT={N_BOOT}, seed={SEED}, alphas={ALPHAS}\n"
                 "alpha=0.028 was chosen post hoc because it is the pooled false-alarm rate of ENS at its "
                 "preregistered threshold 0.5 in Study 5.\n")
    for s in (sys.argv[1:] or ["study5", "study4"]):
        run(s)
