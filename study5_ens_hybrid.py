#!/usr/bin/env python3
"""Study 5 (preregistered): calibrated flat-run rule combined with a deep ensemble (HYBRID_ens).
Read PREREG_study5_ens_hybrid.md first.

Dung (trong thu muc code):
  python3 study5_ens_hybrid.py freeze                        # SAU KHI tac gia lien he duyet PREREG: ghi ma bam
  BT_DATASET=lifesnaps python3 study5_ens_hybrid.py smoke    # chay thu nho (khong phai ket qua)
  BT_DATASET=lifesnaps python3 study5_ens_hybrid.py run      # 6 fold, chay tiep duoc neu bi ngat
  BT_DATASET=lifesnaps python3 study5_ens_hybrid.py aggregate
Ket qua: runs_lifesnaps/study5_ens_hybrid/fold<f>/log.json, scores_<test>.csv, val_clean_scores.csv;
study5_per_fold.csv, study5_thresholds.csv, study5_decisions.txt
"""
import argparse, hashlib, json, os, time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score

import pipeline as P
import unseen_faults as U      # sample_raw, apply_fault, window_features (khong sua)
import hybrid_monitor as H     # ecdf_fit, flat_score_fn (khong sua)
import study4_cv as S4         # flat_nz_runs, ecdf_strict (khong sua)

tf = P.tf
N_FOLDS = 6
FOLD_RNG = 5000
SEED0 = 501
N_VAL_PARTICIPANTS = 11
MIN_VAL_WIN = 500
M_ENS = 5
FAULTS = U.FAULTS
TESTS = ["seen"] + FAULTS
DETECTORS = ["det", "ENS", "HYBRID", "HYBRID_ens", "HYBRID_ens_nz"]
THRESH = {"det": 0.5, "ENS": 0.5, "HYBRID": 0.95, "HYBRID_ens": 0.95, "HYBRID_ens_nz": 0.95}
PREREG = os.path.join(P.ROOT, "PREREG_study5_ens_hybrid.md")
PREREG_SHA_FILE = os.path.join(P.ROOT, "PREREG_study5_ens_hybrid.sha256")
OUT = os.path.join(P.RUNS_DIR, "study5_ens_hybrid")


def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def check_prereg():
    if not os.path.exists(PREREG_SHA_FILE):
        raise SystemExit("PREREG_study5_ens_hybrid.md chua duoc duyet va dong bang (chua co .sha256). Dung lai.")
    want = open(PREREG_SHA_FILE).read().split()[0]
    h = sha256(PREREG)
    if h != want:
        raise SystemExit(f"PREREG_study5_ens_hybrid.md da bi thay doi (sha256 {h}, da dang ky {want}); dung lai.")
    if "**Status:** DRAFT" in open(PREREG, encoding="utf-8").read():
        raise SystemExit("PREREG_study5_ens_hybrid.md van ghi 'Status: DRAFT'. Dung lai.")
    return want


def cmd_freeze(a):
    if "**Status:** DRAFT" in open(PREREG, encoding="utf-8").read():
        raise SystemExit("Hay sua dong '**Status:** DRAFT ...' thanh APPROVED truoc khi freeze.")
    if os.path.exists(PREREG_SHA_FILE) and not a.redo:
        raise SystemExit("Da co PREREG_study5_ens_hybrid.sha256. Khong dong bang lai.")
    if os.path.isdir(OUT) and any(f.startswith("fold") for f in os.listdir(OUT)):
        raise SystemExit("Da co ket qua fold: khong duoc dong bang lai sau khi da chay.")
    h = sha256(PREREG)
    open(PREREG_SHA_FILE, "w").write(f"{h}  PREREG_study5_ens_hybrid.md\n")
    print(f"Da dong bang: sha256 {h}")


def make_folds(data):
    pids = sorted(data["pids"])
    perm = np.random.default_rng(FOLD_RNG).permutation(len(pids))
    folds = []
    for f, g in enumerate(np.array_split(perm, N_FOLDS)):
        test = sorted(pids[i] for i in g)
        rest = [p for p in pids if p not in test]
        elig = [p for p in rest if len(data["valid_starts"][p]) >= MIN_VAL_WIN]
        rng = np.random.default_rng(np.random.SeedSequence([FOLD_RNG, f]))
        n_val = min(N_VAL_PARTICIPANTS, max(1, len(elig) // 3))
        val = sorted(rng.choice(elig, size=n_val, replace=False).tolist())
        folds.append(dict(train=[p for p in rest if p not in val], val=val, test=test))
    return folds


def run_fold(f, a, data, folds):
    d = os.path.join(OUT, f"fold{f}")
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, "DONE")) and not a.redo:
        print(f"fold{f}: da xong", flush=True); return
    t0 = time.time()
    seed = SEED0 + f
    ps = folds[f]
    pre = P.Preprocessor().fit(data, ps["train"])
    S = {}
    for i, (name, n) in enumerate([("train", a.n_train), ("val", a.n_val), ("test", a.n_test)]):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), i]))
        avail = int(sum(len(data["valid_starts"][p]) for p in ps[name]))
        S[name] = U.sample_raw(data, ps[name], min(n, avail), rng, pre, corrupt=True)
    Xraw_te, Xseen_te, y_te, part_te = S["test"]
    tests = {"seen": Xseen_te}
    nchg = {}
    for fi, kind in enumerate(FAULTS):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 100 + fi]))
        Xf = Xraw_te.copy(); ch = []
        for k in np.nonzero(y_te == 1)[0]:
            Xf[k], c = U.apply_fault(Xraw_te[k], kind, rng, pre); ch.append(c)
        tests[kind] = Xf
        nchg[kind] = dict(mean=float(np.mean(ch)), n_zero=int(np.sum(np.array(ch) == 0)))
    Xtr, Xva = pre.transform(S["train"][1]), pre.transform(S["val"][1])
    ytr, yva = S["train"][2], S["val"][2]
    clean = yva == 0
    members, train_logs = [], []
    for mi in range(M_ENS):
        s = seed if mi == 0 else 1000 * seed + mi
        tf.keras.utils.set_random_seed(int(s))
        m = P.build_model("cnn_bigru_att")
        tl = P.train_model(m, Xtr, ytr, Xva, yva, batch=a.batch, epochs=a.epochs, patience=a.patience)
        members.append(m)
        train_logs.append(dict(seed=int(s), **{k: v for k, v in tl.items() if k not in ("loss", "val_loss")}))
        print(f"fold{f} member{mi} trained ({tl['train_seconds']:.0f}s)", flush=True)
    # thanh phan hieu chuan tren cua so SACH cua tap kiem dinh
    Fva = U.window_features(S["val"][1], pre)
    flat = H.flat_score_fn(Fva[clean])
    ens_va = np.stack([P.predict_deterministic(m, Xva) for m in members], 0)
    det_va, ensm_va = ens_va[0], ens_va.mean(0)
    E_det = H.ecdf_fit(det_va[clean])
    E_ens = H.ecdf_fit(ensm_va[clean])
    E_flat = H.ecdf_fit(flat(Fva[clean]))
    Rva = S4.flat_nz_runs(S["val"][1])[clean]
    E_ch = [S4.ecdf_strict(Rva[:, j]) for j in range(4)]
    nz_inner = lambda R: np.max(np.stack([E_ch[j](R[:, j]) for j in range(4)], 1), 1)
    E_nz = S4.ecdf_strict(nz_inner(Rva))
    pd.DataFrame(dict(det=det_va[clean], ENS=ensm_va[clean], FLAT=flat(Fva[clean]))).to_csv(
        os.path.join(d, "val_clean_scores.csv"), index=False)

    log = dict(fold=f, seed=seed, prereg_sha256=a.prereg_sha, dataset=P.DATASET,
               participants=dict(train=len(ps["train"]), val=len(ps["val"]), test=len(ps["test"])),
               train=train_logs, n=dict(train=len(ytr), val=len(yva), val_clean=int(clean.sum()), test=len(y_te)),
               faults_changed=nchg, auroc={}, auprc={}, thresholds={})
    for tname, Xt in tests.items():
        X = pre.transform(Xt)
        F = U.window_features(Xt, pre)
        ens = np.stack([P.predict_deterministic(m, X) for m in members], 0)
        s_det, s_ens, s_flat = ens[0], ens.mean(0), flat(F)
        fnz = E_nz(nz_inner(S4.flat_nz_runs(Xt)))
        sc = dict(det=s_det, ENS=s_ens,
                  HYBRID=np.maximum(E_det(s_det), E_flat(s_flat)),
                  HYBRID_ens=np.maximum(E_ens(s_ens), E_flat(s_flat)),
                  HYBRID_ens_nz=np.maximum(E_ens(s_ens), fnz))
        pd.DataFrame(dict(y_true=y_te.astype(int), participant=part_te, FLAT=s_flat, **sc)).to_csv(
            os.path.join(d, f"scores_{tname}.csv"), index=False)
        log["auroc"][tname] = {k: float(roc_auc_score(y_te, v)) for k, v in sc.items()}
        log["auprc"][tname] = {k: float(average_precision_score(y_te, v)) for k, v in sc.items()}
        th = {}
        for k, thr in THRESH.items():
            flag = sc[k] >= thr
            th[k] = dict(tp=int((flag & (y_te == 1)).sum()), fn=int((~flag & (y_te == 1)).sum()),
                         fp=int((flag & (y_te == 0)).sum()), tn=int((~flag & (y_te == 0)).sum()))
        log["thresholds"][tname] = th
        print(f"fold{f} {tname:6s} " + " ".join(f"{k}={v:.4f}" for k, v in log["auroc"][tname].items()), flush=True)
    log["seconds"] = time.time() - t0
    json.dump(log, open(os.path.join(d, "log.json"), "w"), indent=1, default=float)
    open(os.path.join(d, "DONE"), "w").close()
    print(f"fold{f} xong ({log['seconds']:.0f}s)", flush=True)


def cmd_run(a):
    a.prereg_sha = check_prereg()
    data = P.load_data(csv=a.csv)
    folds = make_folds(data)
    os.makedirs(OUT, exist_ok=True)
    json.dump([{k: [P.short(p) for p in v] for k, v in fd.items()} for fd in folds],
              open(os.path.join(OUT, "folds.json"), "w"), indent=1)
    for f in (a.folds if a.folds is not None else range(N_FOLDS)):
        run_fold(f, a, data, folds)
    cmd_aggregate(a)


def decide6(diff, ci):
    diff = np.asarray(diff)
    p = float(wilcoxon(diff, alternative="greater").pvalue) if np.any(diff != 0) else 1.0
    return dict(mean_diff=float(diff.mean()), n_better=int((diff > 0).sum()), n=len(diff), p_one_sided=p,
                ci_lo=ci[0], ci_hi=ci[1],
                passed=bool(len(diff) == N_FOLDS and diff.mean() > 0 and (diff > 0).all() and ci[0] > 0))


def bootstrap_ci(A, B, folds_done, tests, n_boot=2000, seed=FOLD_RNG):
    rng = np.random.default_rng(seed)
    S = {f: {t: pd.read_csv(os.path.join(OUT, f"fold{f}", f"scores_{t}.csv")) for t in tests} for f in folds_done}
    parts = {f: S[f][tests[0]].participant.unique() for f in folds_done}
    idx = {f: {p: np.nonzero(S[f][tests[0]].participant.values == p)[0] for p in parts[f]} for f in folds_done}
    out = []
    for _ in range(n_boot):
        vals = []
        for f in folds_done:
            ii = np.concatenate([idx[f][p] for p in rng.choice(parts[f], size=len(parts[f]), replace=True)])
            dt = []
            for t in tests:
                y = S[f][t].y_true.values[ii]
                if y.min() == y.max():
                    continue
                dt.append(roc_auc_score(y, S[f][t][A].values[ii]) - roc_auc_score(y, S[f][t][B].values[ii]))
            vals.append(np.mean(dt))
        out.append(np.mean(vals))
    return float(np.percentile(out, 2.5)), float(np.percentile(out, 97.5))


def cmd_aggregate(a):
    rows, trows, done = [], [], []
    for f in range(N_FOLDS):
        fn = os.path.join(OUT, f"fold{f}", "log.json")
        if not os.path.exists(fn):
            continue
        done.append(f)
        L = json.load(open(fn))
        for t in TESTS:
            for k in DETECTORS:
                rows.append(dict(fold=f, test=t, detector=k, auroc=L["auroc"][t][k], auprc=L["auprc"][t][k]))
            for k, c in L["thresholds"][t].items():
                trows.append(dict(fold=f, test=t, detector=k, **c))
    df = pd.DataFrame(rows)
    if df.empty:
        print("Chua co ket qua."); return
    df.to_csv(os.path.join(OUT, "study5_per_fold.csv"), index=False)
    T = pd.DataFrame(trows)
    pooled = T.groupby(["test", "detector"])[["tp", "fn", "fp", "tn"]].sum().reset_index()
    pooled["sensitivity"] = pooled.tp / (pooled.tp + pooled.fn)
    pooled["specificity"] = pooled.tn / (pooled.tn + pooled.fp)
    pooled["false_alarm"] = 1 - pooled.specificity
    for pi in (0.01, 0.05, 0.10):
        pooled[f"ppv_{int(pi * 100)}pct"] = pi * pooled.sensitivity / (pi * pooled.sensitivity + (1 - pi) * pooled.false_alarm)
    pooled.to_csv(os.path.join(OUT, "study5_thresholds.csv"), index=False)
    unseen = df[df.test.isin(FAULTS)].groupby(["fold", "detector"]).auroc.mean().unstack()
    by = lambda t: df[df.test == t].pivot(index="fold", columns="detector", values="auroc")
    stuck, seen = by("stuck"), by("seen")
    txt = [f"Bo du lieu: {P.DATASET}; fold co ket qua: {done}"]
    with pd.option_context("display.width", 220, "display.max_columns", 20, "display.float_format", "{:.4f}".format):
        txt += ["\nAUROC trung binh qua fold (cot = bo kiem tra):", str(df.pivot_table(index="detector", columns="test", values="auroc")),
                "\nCHI SO CHINH: AUROC trung binh 4 loi chua gap, theo fold:", str(unseen),
                "\nNguong co dinh, gop cac fold:", pooled.to_string(index=False, float_format="{:.4f}".format)]
    full = len(done) == N_FOLDS
    res = []
    for h, A, B, tab, tests in [("H11", "HYBRID_ens", "ENS", unseen, FAULTS), ("H12", "HYBRID_ens", "HYBRID", unseen, FAULTS),
                                ("H13 (phu, stuck)", "HYBRID_ens", "ENS", stuck, ["stuck"]),
                                ("H15 (phu)", "HYBRID_ens_nz", "HYBRID_ens", unseen, FAULTS)]:
        ci = bootstrap_ci(A, B, done, tests, n_boot=a.n_boot) if full else (np.nan, np.nan)
        res.append(dict(hypothesis=h, comparison=f"{A} - {B}", **decide6((tab[A] - tab[B]).values, ci)))
    R = pd.DataFrame(res)
    d_seen = (seen["HYBRID_ens"] - seen["ENS"]).values
    txt += ["\nQUYET DINH THEO QUY TAC DA DANG KY (mean>0, 6/6 fold, CI bootstrap > 0):",
            R.to_string(index=False, float_format="{:.4f}".format),
            f"\nH14 (phu, loi da gap, HYBRID_ens - ENS > -0.01): mean = {d_seen.mean():+.4f} -> {'DAT' if d_seen.mean() > -0.01 else 'KHONG DAT'}"]
    if not full:
        txt.append(f"\nCANH BAO: moi co {len(done)} fold; quy tac can {N_FOLDS} fold.")
    out = "\n".join(txt)
    open(os.path.join(OUT, "study5_decisions.txt"), "w").write(out)
    print(out)


def cmd_smoke(a):
    global OUT, M_ENS
    OUT = os.path.join(P.RUNS_DIR, "smoke_study5")
    a.n_train, a.n_val, a.n_test, a.epochs, a.redo, a.prereg_sha, a.n_boot = 400, 200, 200, 1, True, "smoke", 20
    M_ENS = 2
    data = P.load_data(csv=a.csv)
    run_fold(0, a, data, make_folds(data))
    cmd_aggregate(a)
    print("bootstrap thu (fold 0):", bootstrap_ci("HYBRID_ens", "ENS", [0], FAULTS, n_boot=20))
    print("smoke ok (fold 0, 1 epoch: so lieu nay KHONG dung cho bai bao)")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["freeze", "run", "aggregate", "smoke"])
    ap.add_argument("--csv", default=P.CSV)
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--n_train", type=int, default=P.N_TRAIN_DEFAULT)
    ap.add_argument("--n_val", type=int, default=P.N_VAL_DEFAULT)
    ap.add_argument("--n_test", type=int, default=P.N_TEST_DEFAULT)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    {"freeze": cmd_freeze, "run": cmd_run, "aggregate": cmd_aggregate, "smoke": cmd_smoke}[a.cmd](a)
