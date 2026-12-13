"""Leave-one-participant-out (LOPO) evaluation for BlockTrain.

Reuses every step of pipeline.py (3-min grid, masks, train-only preprocessing, controlled corruption,
CNN-BiGRU-Attention, MC dropout + U-Attention). Only the participant split changes:

  fold i : test = participant i ; val = 2 of the remaining participants ; train = the other 10.

For each fold one CNN-BiGRU-Attention model is trained (seed fixed), then the SAME weights are scored three ways
on the held-out participant, exactly as in the ablation of the main study:
  V0  deterministic (dropout off)
  V2  MC dropout K=10, u=0           (MC averaging only)
  V3  MC dropout K=10 + U-Attention  (BlockTrain)
Thresholds are chosen on the fold's validation participants (max F1) and then fixed.

Usage (from the folder that holds pipeline.py; the raw CSV must be in input/):
  python lopo.py run                 # all 13 folds, resumable (a finished fold is skipped)
  python lopo.py run --folds 0 1 2   # only some folds
  python lopo.py aggregate           # summary tables after the folds are done
Outputs: runs/lopo/fold<i>_<pid>/ (predictions, fold_log.json) and runs/lopo/lopo_per_fold.csv,
runs/lopo/lopo_summary.csv, runs/lopo/lopo_paired.csv.
"""
import os, json, time, argparse
import numpy as np
import pandas as pd

import pipeline as P

OUT = os.path.join(P.RUNS_DIR, "lopo")
VARIANTS = ["V0_deterministic", "V2_mc_u0", "V3_blocktrain"]
METRICS = ["auroc", "auprc", "f1", "brier", "nll", "ece"]
MIN_VAL_WINDOWS = 2000      # same rule as the main split for validation participants


def fold_split(data, i, rng_seed=P.SPLIT_RNG_SEED):
    """Test = participant i (sorted order). Validation = 2 other participants drawn with a fixed RNG among those
    with >= MIN_VAL_WINDOWS valid windows; train = the remaining 10."""
    pids = data["pids"]
    test = [pids[i]]
    rest = [p for p in pids if p != pids[i]]
    elig = [p for p in rest if len(data["valid_starts"][p]) >= MIN_VAL_WINDOWS]
    rng = np.random.default_rng(np.random.SeedSequence([rng_seed, i]))
    val = sorted(rng.choice(elig, size=2, replace=False).tolist())
    train = [p for p in rest if p not in val]
    return dict(train=train, val=val, test=test)


def make_fold(seed, ps, data, n_train, n_val, n_test):
    pre = P.Preprocessor().fit(data, ps["train"])
    out = dict(pre=pre)
    for j, (name, n) in enumerate([("train", n_train), ("val", n_val), ("test", n_test)]):
        avail = int(sum(len(data["valid_starts"][p]) for p in ps[name]))
        n_use = min(n, avail)                       # small participants: use every valid window
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), j]))
        X, y, meta, steps = P._sample_split(data, ps[name], n_use, rng, pre)
        out["X_" + name], out["y_" + name], out["meta_" + name] = X, y, meta
        out["n_" + name] = n_use
    return out


def run_fold(i, a, data):
    pid = data["pids"][i]
    fd = os.path.join(OUT, f"fold{i:02d}_{P.short(pid)}")
    if os.path.exists(os.path.join(fd, "FOLD_DONE")) and not a.redo:
        print(f"fold {i} ({P.short(pid)}) already done, skipping", flush=True)
        return
    os.makedirs(fd, exist_ok=True)
    t0 = time.time()
    ps = fold_split(data, i)
    S = make_fold(a.seed, ps, data, a.n_train, a.n_val, a.n_test)
    P.tf.keras.utils.set_random_seed(int(a.seed))
    m = P.build_model("cnn_bigru_att")
    tl = P.train_model(m, S["X_train"], S["y_train"], S["X_val"], S["y_val"], batch=a.batch,
                       epochs=a.epochs, patience=a.patience, verbose=2)
    log = dict(fold=i, test_participant=P.short(pid), seed=a.seed,
               split={k: [P.short(p) for p in v] for k, v in ps.items()},
               n={k: S["n_" + k] for k in ["train", "val", "test"]},
               test_anomaly_counts=S["meta_test"]["anomaly_type"].value_counts().to_dict(),
               train=dict(epochs_run=tl["epochs_run"], best_epoch=tl["best_epoch"],
                          best_val_loss=tl["best_val_loss"], train_seconds=tl["train_seconds"]),
               metrics={})
    for v in VARIANTS:
        res = {}
        for sp in ["val", "test"]:
            if v == "V0_deterministic":
                res[sp] = dict(prob=P.predict_deterministic(m, S["X_" + sp]))
            else:
                res[sp] = P.mc_uattention_predict(m, S["X_" + sp], K=a.K, use_u=(v == "V3_blocktrain"),
                                                  seed=1000 * a.seed + i)
        thr = P.best_threshold(S["y_val"], res["val"]["prob"])
        log["metrics"][v] = P.metrics(S["y_test"], res["test"]["prob"], thr)
        P._save_preds(os.path.join(fd, f"preds_{v}_test.csv"), S["meta_test"], res["test"]["prob"],
                      res["test"].get("var"), res["test"].get("entropy"), thr)
    log["fold_seconds"] = time.time() - t0
    with open(os.path.join(fd, "fold_log.json"), "w") as f:
        json.dump(log, f, indent=1, default=float)
    open(os.path.join(fd, "FOLD_DONE"), "w").close()
    print(f"fold {i} ({P.short(pid)}) n_test={S['n_test']} "
          + " ".join(f"{v}:AUROC={log['metrics'][v]['auroc']:.4f}" for v in VARIANTS)
          + f"  {log['fold_seconds']:.0f}s", flush=True)


def cmd_run(a):
    data = P.load_data()
    os.makedirs(OUT, exist_ok=True)
    folds = a.folds if a.folds else list(range(len(data["pids"])))
    with open(os.path.join(OUT, "LOPO_PROTOCOL.json"), "w") as f:
        json.dump(dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), tensorflow=P.tf.__version__,
                       seed=a.seed, n_train=a.n_train, n_val=a.n_val, n_test=a.n_test, batch=a.batch,
                       epochs=a.epochs, patience=a.patience, K=a.K, min_val_windows=MIN_VAL_WINDOWS,
                       participants=[P.short(p) for p in data["pids"]],
                       valid_windows={P.short(p): int(len(data["valid_starts"][p])) for p in data["pids"]}),
                  f, indent=1)
    for i in folds:
        run_fold(i, a, data)
    print("LOPO folds finished; now run: python lopo.py aggregate", flush=True)


def cmd_aggregate(a):
    from scipy.stats import wilcoxon
    rows = []
    for fd in sorted(os.listdir(OUT)):
        p = os.path.join(OUT, fd, "fold_log.json")
        if not os.path.exists(p):
            continue
        lg = json.load(open(p))
        for v in VARIANTS:
            r = dict(fold=lg["fold"], test_participant=lg["test_participant"], n_test=lg["n"]["test"], variant=v)
            r.update({k: lg["metrics"][v][k] for k in METRICS})
            rows.append(r)
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "lopo_per_fold.csv"), index=False)
    n_folds = df["fold"].nunique()
    summ = df.groupby("variant")[METRICS].agg(["mean", "std", "median", "min", "max"])
    summ.to_csv(os.path.join(OUT, "lopo_summary.csv"))
    # paired comparisons across folds (same weights, same held-out participant)
    wide = df.pivot(index="fold", columns="variant", values=METRICS)
    prow = []
    for a_, b_ in [("V3_blocktrain", "V0_deterministic"), ("V3_blocktrain", "V2_mc_u0"), ("V2_mc_u0", "V0_deterministic")]:
        for mtr in METRICS:
            d = (wide[(mtr, a_)] - wide[(mtr, b_)]).dropna()
            better = (d > 0).sum() if mtr in ("auroc", "auprc", "f1") else (d < 0).sum()
            try:
                pval = float(wilcoxon(d).pvalue) if len(d) >= 5 and (d != 0).any() else np.nan
            except ValueError:
                pval = np.nan
            prow.append(dict(comparison=f"{a_} - {b_}", metric=mtr, n_folds=len(d), mean_diff=d.mean(),
                             median_diff=d.median(), n_folds_first_better=int(better), wilcoxon_p=pval))
    pd.DataFrame(prow).to_csv(os.path.join(OUT, "lopo_paired.csv"), index=False)
    print(f"{n_folds} folds aggregated")
    print(summ.xs("mean", axis=1, level=1).round(4).to_string())
    print(pd.DataFrame(prow).query("metric=='auroc'").round(4).to_string(index=False))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "aggregate"])
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--n_train", type=int, default=P.N_TRAIN_DEFAULT)
    ap.add_argument("--n_val", type=int, default=P.N_VAL_DEFAULT)
    ap.add_argument("--n_test", type=int, default=P.N_TEST_DEFAULT)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--K", type=int, default=P.MC_K)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "aggregate": cmd_aggregate}[a.cmd](a)
