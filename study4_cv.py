#!/usr/bin/env python3
"""Study 4 (preregistered): participant-level 6-fold cross-validation over all 71 LifeSnaps participants,
with a deep ensemble (ENS), an autoencoder (AE) and a revised flat-run rule (HYBRID_nz).
Read PREREG_study4_cv.md first.

Dung (trong thu muc code):
  python3 study4_cv.py freeze                                # SAU KHI tac gia lien he duyet PREREG: ghi ma bam
  BT_DATASET=lifesnaps python3 study4_cv.py smoke            # chay thu nho (khong phai ket qua)
  BT_DATASET=lifesnaps python3 study4_cv.py run              # 6 fold, chay tiep duoc neu bi ngat
  BT_DATASET=lifesnaps python3 study4_cv.py aggregate        # bang tong hop + quyet dinh theo quy tac da dang ky
Ket qua: runs_lifesnaps/study4_cv/fold<f>/log.json, scores_<test>.csv; study4_per_fold.csv,
study4_thresholds.csv, study4_decisions.txt
"""
import argparse, hashlib, json, os, time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.metrics import roc_auc_score, average_precision_score

import pipeline as P
import unseen_faults as U      # sample_raw, apply_fault, window_features, mc_pass, ue_features, fit_lr (khong sua)
import hybrid_monitor as H     # ecdf_fit, flat_score_fn (khong sua)

tf = P.tf
N_FOLDS = 6
FOLD_RNG = 4000
N_VAL_PARTICIPANTS = 11
MIN_VAL_WIN = 500
M_ENS = 5
FAULTS = U.FAULTS
TESTS = ["seen"] + FAULTS
DETECTORS = ["det", "mc", "UE", "RULES", "FLAT", "HYBRID", "ENS", "UE_ens", "AE", "FLAT_nz", "HYBRID_nz"]
THRESH = {"det": 0.5, "ENS": 0.5, "HYBRID": 0.95, "HYBRID_nz": 0.95}
PREREG = os.path.join(P.ROOT, "PREREG_study4_cv.md")
PREREG_SHA_FILE = os.path.join(P.ROOT, "PREREG_study4_cv.sha256")
OUT = os.path.join(P.RUNS_DIR, "study4_cv")


# ------------------------------------------------------------------ dang ky truoc
def sha256(path):
    return hashlib.sha256(open(path, "rb").read()).hexdigest()


def check_prereg():
    if not os.path.exists(PREREG_SHA_FILE):
        raise SystemExit("PREREG_study4_cv.md chua duoc duyet va dong bang (chua co PREREG_study4_cv.sha256). Dung lai.")
    want = open(PREREG_SHA_FILE).read().split()[0]
    h = sha256(PREREG)
    if h != want:
        raise SystemExit(f"PREREG_study4_cv.md da bi thay doi (sha256 {h}, da dang ky {want}); dung lai.")
    txt = open(PREREG, encoding="utf-8").read()
    if "**Status:** DRAFT" in txt:
        raise SystemExit("PREREG_study4_cv.md van ghi 'Status: DRAFT'. Sua dong Status thanh APPROVED roi freeze lai.")
    return want


def cmd_freeze(a):
    txt = open(PREREG, encoding="utf-8").read()
    if "**Status:** DRAFT" in txt:
        raise SystemExit("Hay sua dong '**Status:** DRAFT ...' thanh '**Status:** APPROVED by the corresponding author on <ngay>, "
                         "before any run of this experiment.' truoc khi freeze.")
    if os.path.exists(PREREG_SHA_FILE) and not a.redo:
        raise SystemExit("Da co PREREG_study4_cv.sha256. Khong dong bang lai (dung --redo chi khi chua chay fold nao).")
    if os.path.isdir(OUT) and any(f.startswith("fold") for f in os.listdir(OUT)):
        raise SystemExit("Da co ket qua fold trong runs_*/study4_cv: khong duoc dong bang lai sau khi da chay.")
    h = sha256(PREREG)
    open(PREREG_SHA_FILE, "w").write(f"{h}  PREREG_study4_cv.md\n")
    print(f"Da dong bang: sha256 {h}. Hay commit ca PREREG_study4_cv.md va PREREG_study4_cv.sha256 TRUOC khi chay.")


# ------------------------------------------------------------------ chia fold theo nguoi
def make_folds(data):
    pids = sorted(data["pids"])
    perm = np.random.default_rng(FOLD_RNG).permutation(len(pids))
    groups = np.array_split(perm, N_FOLDS)   # 71 -> 12,12,12,12,12,11
    folds = []
    for f, g in enumerate(groups):
        test = sorted(pids[i] for i in g)
        rest = [p for p in pids if p not in test]
        elig = [p for p in rest if len(data["valid_starts"][p]) >= MIN_VAL_WIN]
        rng = np.random.default_rng(np.random.SeedSequence([FOLD_RNG, f]))
        n_val = min(N_VAL_PARTICIPANTS, max(1, len(elig) // 3))
        val = sorted(rng.choice(elig, size=n_val, replace=False).tolist())
        train = [p for p in rest if p not in val]
        folds.append(dict(train=train, val=val, test=test))
    return folds


# ------------------------------------------------------------------ cac bo phat hien moi
def ecdf_strict(ref):
    """Ti le cua so sach co diem NHO HON HAN s. Cac gia tri trung voi muc pho bien (vi du chuoi dai 1/T)
    nhan diem thap, nen khong bi coi la bat thuong (PREREG muc 5, HYBRID_nz)."""
    r = np.sort(np.asarray(ref, np.float64))
    return lambda s: np.searchsorted(r, np.asarray(s, np.float64), side="left") / len(r)


def flat_nz_runs(Xc):
    """Moi kenh: do dai chuoi dai nhat cac gia tri quan sat GIONG NHAU LIEN TIEP va KHAC 0, chia T. [n,4]"""
    n = len(Xc)
    R = np.zeros((n, 4), np.float64)
    for i in range(n):
        for j in range(4):
            ov = Xc[i, :, j][np.isfinite(Xc[i, :, j])]
            best, run, prev = 0, 0, None
            for v in ov:
                if abs(v) <= 1e-9:
                    run, prev = 0, None
                    continue
                run = run + 1 if (prev is not None and abs(v - prev) <= 1e-9) else 1
                prev = v
                best = max(best, run)
            R[i, j] = best / P.T
    return R


def build_ae(window=P.T, n_feat=8):
    L = tf.keras.layers
    inp = tf.keras.Input(shape=(window, n_feat))
    h = L.Conv1D(32, 5, padding="same", activation="relu")(inp)
    h = L.MaxPooling1D(2, padding="same")(h)                       # 60 -> 30
    h = L.Conv1D(16, 5, padding="same", activation="relu")(h)
    h = L.MaxPooling1D(2, padding="same")(h)                       # 30 -> 15
    h = L.Conv1D(16, 5, padding="same", activation="relu")(h)
    h = L.UpSampling1D(2)(h)                                       # 15 -> 30
    h = L.Conv1D(32, 5, padding="same", activation="relu")(h)
    h = L.UpSampling1D(2)(h)                                       # 30 -> 60
    out = L.Conv1D(4, 5, padding="same")(h)
    return tf.keras.Model(inp, out, name="ae")


def masked_mse(y, yhat):
    """y = [z(4), mask(4)] ; sai so chi tren gia tri quan sat."""
    z, m = y[..., :4], y[..., 4:]
    return tf.reduce_sum(m * tf.square(z - yhat)) / (tf.reduce_sum(m) + 1e-6)


def train_ae(Xtr, Xva, seed, epochs=50, patience=5):
    tf.keras.utils.set_random_seed(int(seed))
    ae = build_ae()
    ae.compile(optimizer=tf.keras.optimizers.Adam(1e-3), loss=masked_mse)
    cb = [tf.keras.callbacks.EarlyStopping(monitor="val_loss", patience=patience, restore_best_weights=True)]
    h = ae.fit(Xtr, Xtr, validation_data=(Xva, Xva), batch_size=64, epochs=epochs, callbacks=cb, verbose=0, shuffle=True)
    return ae, dict(epochs_run=len(h.history["loss"]), best_val_loss=float(np.min(h.history["val_loss"])))


def ae_score(ae, X):
    rec = ae.predict(X, batch_size=1024, verbose=0)
    z, m = X[..., :4], X[..., 4:]
    err = m * (z - rec) ** 2
    per_ch = err.sum(1) / np.maximum(m.sum(1), 1.0)               # [n,4]
    per_ch[m.sum(1) == 0] = 0.0
    return per_ch.max(1).astype(np.float64)


# ------------------------------------------------------------------ mot fold
def run_fold(f, a, data, folds):
    d = os.path.join(OUT, f"fold{f}")
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, "DONE")) and not a.redo:
        print(f"fold{f}: da xong", flush=True); return
    t0 = time.time()
    seed = 401 + f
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
    # ensemble: thanh vien 0 la mo hinh det
    members, train_logs = [], []
    for mi in range(M_ENS):
        s = seed if mi == 0 else 1000 * seed + mi
        tf.keras.utils.set_random_seed(int(s))
        m = P.build_model("cnn_bigru_att")
        tl = P.train_model(m, Xtr, ytr, Xva, yva, batch=a.batch, epochs=a.epochs, patience=a.patience)
        members.append(m)
        train_logs.append(dict(seed=int(s), **{k: v for k, v in tl.items() if k not in ("loss", "val_loss")}))
        print(f"fold{f} member{mi} trained ({tl['train_seconds']:.0f}s)", flush=True)
    det_m = members[0]
    # autoencoder: chi cua so sach (truoc khi gay loi)
    ae, ae_log = train_ae(pre.transform(S["train"][0]), pre.transform(S["val"][0][clean]), seed + 50000,
                          epochs=a.ae_epochs)
    # cac thanh phan khop tren train/val
    rv = U.mc_pass(det_m, Xva, seed)
    ue = U.fit_lr(U.ue_features(rv), yva)
    Fva = U.window_features(S["val"][1], pre)
    clean_va = Fva[clean]
    mu16, sd16 = clean_va[:, :16].mean(0), clean_va[:, :16].std(0) + 1e-9
    rules = lambda F: np.max((F[:, :16] - mu16) / sd16, 1)
    flat = H.flat_score_fn(clean_va)
    det_va = P.predict_deterministic(det_m, Xva)
    E_det = H.ecdf_fit(det_va[clean])
    E_flat = H.ecdf_fit(flat(clean_va))
    ens_va = np.stack([P.predict_deterministic(m, Xva) for m in members], 0)
    ens_feat = lambda E: np.stack([np.log(np.clip(E.mean(0), 1e-6, 1 - 1e-6) / (1 - np.clip(E.mean(0), 1e-6, 1 - 1e-6))),
                                   np.log(E.var(0, ddof=1) + 1e-8)], 1)
    ue_ens = U.fit_lr(ens_feat(ens_va), yva)
    Rva = flat_nz_runs(S["val"][1])[clean]
    E_ch = [ecdf_strict(Rva[:, j]) for j in range(4)]
    flat_nz_inner = lambda R: np.max(np.stack([E_ch[j](R[:, j]) for j in range(4)], 1), 1)
    E_nz = ecdf_strict(flat_nz_inner(Rva))

    log = dict(fold=f, seed=seed, prereg_sha256=a.prereg_sha, dataset=P.DATASET,
               participants=dict(train=len(ps["train"]), val=len(ps["val"]), test=len(ps["test"]),
                                 test_ids=[P.short(p) for p in ps["test"]]),
               train=train_logs, ae=ae_log,
               n=dict(train=len(ytr), val=len(yva), val_clean=int(clean.sum()), test=len(y_te)),
               faults_changed=nchg, auroc={}, auprc={}, thresholds={})
    for tname, Xt in tests.items():
        X = pre.transform(Xt)
        F = U.window_features(Xt, pre)
        r = U.mc_pass(det_m, X, seed)
        ens = np.stack([P.predict_deterministic(m, X) for m in members], 0)
        s_det = ens[0]
        s_flat = flat(F)
        fnz = E_nz(flat_nz_inner(flat_nz_runs(Xt)))
        sc = dict(det=s_det, mc=r["mc"], UE=ue(U.ue_features(r)), RULES=rules(F), FLAT=s_flat,
                  HYBRID=np.maximum(E_det(s_det), E_flat(s_flat)), ENS=ens.mean(0), UE_ens=ue_ens(ens_feat(ens)),
                  AE=ae_score(ae, X), FLAT_nz=fnz, HYBRID_nz=np.maximum(E_det(s_det), fnz))
        pd.DataFrame(dict(y_true=y_te.astype(int), participant=part_te, **sc)).to_csv(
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


# ------------------------------------------------------------------ tong hop va quyet dinh
def decide6(diff, ci):
    diff = np.asarray(diff)
    p = float(wilcoxon(diff, alternative="greater").pvalue) if np.any(diff != 0) else 1.0
    return dict(mean_diff=float(diff.mean()), n_better=int((diff > 0).sum()), n=len(diff), p_one_sided=p,
                ci_lo=ci[0], ci_hi=ci[1],
                passed=bool(len(diff) == N_FOLDS and diff.mean() > 0 and (diff > 0).all() and ci[0] > 0))


def load_scores(f, t):
    return pd.read_csv(os.path.join(OUT, f"fold{f}", f"scores_{t}.csv"))


def bootstrap_ci(A, B, folds_done, tests, n_boot=2000, seed=FOLD_RNG):
    """CI 95% cua hieu (A-B) trung binh qua fold va qua cac bo kiem tra; lay mau lai nguoi TRONG moi fold."""
    rng = np.random.default_rng(seed)
    S = {f: {t: load_scores(f, t) for t in tests} for f in folds_done}
    parts = {f: S[f][tests[0]].participant.unique() for f in folds_done}
    idx = {f: {p: np.nonzero(S[f][tests[0]].participant.values == p)[0] for p in parts[f]} for f in folds_done}
    out = []
    for _ in range(n_boot):
        vals = []
        for f in folds_done:
            pick = rng.choice(parts[f], size=len(parts[f]), replace=True)
            ii = np.concatenate([idx[f][p] for p in pick])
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
    rows, trows = [], []
    done = []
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
    df.to_csv(os.path.join(OUT, "study4_per_fold.csv"), index=False)
    T = pd.DataFrame(trows)
    pooled = T.groupby(["test", "detector"])[["tp", "fn", "fp", "tn"]].sum().reset_index()
    pooled["sensitivity"] = pooled.tp / (pooled.tp + pooled.fn)
    pooled["specificity"] = pooled.tn / (pooled.tn + pooled.fp)
    pooled["false_alarm"] = 1 - pooled.specificity
    for pi in (0.01, 0.05, 0.10):
        pooled[f"ppv_{int(pi * 100)}pct"] = pi * pooled.sensitivity / (pi * pooled.sensitivity + (1 - pi) * pooled.false_alarm)
    pooled.to_csv(os.path.join(OUT, "study4_thresholds.csv"), index=False)

    unseen = df[df.test.isin(FAULTS)].groupby(["fold", "detector"]).auroc.mean().unstack()
    txt = [f"Bo du lieu: {P.DATASET}; fold co ket qua: {done}"]
    with pd.option_context("display.width", 220, "display.float_format", "{:.4f}".format):
        txt += ["\nAUROC trung binh qua fold (cot = bo kiem tra):", str(df.pivot_table(index="detector", columns="test", values="auroc")),
                "\nCHI SO CHINH: AUROC trung binh 4 loi chua gap, theo fold:", str(unseen),
                "\nNguong co dinh, gop cac fold:", pooled.to_string(index=False, float_format="{:.4f}".format)]
    res = []
    for h, A, B in [("H4", "HYBRID", "det"), ("H5", "HYBRID", "ENS"), ("H6", "HYBRID", "AE"),
                    ("H7 (phu)", "UE", "det"), ("H8 (phu)", "UE_ens", "ENS"), ("H9 (phu)", "HYBRID_nz", "HYBRID")]:
        ci = bootstrap_ci(A, B, done, FAULTS, n_boot=a.n_boot) if len(done) == N_FOLDS else (np.nan, np.nan)
        res.append(dict(hypothesis=h, comparison=f"{A} - {B}", **decide6((unseen[A] - unseen[B]).values, ci)))
    R = pd.DataFrame(res)
    clean_fa = T[T.test == "seen"].assign(fa=lambda x: x.fp / (x.fp + x.tn)).pivot(index="fold", columns="detector", values="fa")
    h10 = bool(len(clean_fa) == N_FOLDS and (clean_fa["HYBRID_nz"] < clean_fa["HYBRID"]).all())
    txt += ["\nQUYET DINH THEO QUY TAC DA DANG KY (mean>0, 6/6 fold, CI bootstrap > 0):",
            R.to_string(index=False, float_format="{:.4f}".format),
            "\nTi le bao dong gia tren cua so sach, theo fold:", clean_fa.to_string(float_format="{:.4f}".format),
            f"H10 (phu, HYBRID_nz bao dong gia it hon HYBRID o 6/6 fold): {'DAT' if h10 else 'KHONG DAT'}"]
    if len(done) < N_FOLDS:
        txt.append(f"\nCANH BAO: moi co {len(done)} fold; quy tac can {N_FOLDS} fold.")
    out = "\n".join(txt)
    open(os.path.join(OUT, "study4_decisions.txt"), "w").write(out)
    print(out)


def cmd_smoke(a):
    """Chay thu nho de kiem tra code (KHONG phai ket qua, ghi vao thu muc rieng, khong can PREREG)."""
    global OUT, M_ENS
    OUT = os.path.join(P.RUNS_DIR, "smoke_study4")
    a.n_train, a.n_val, a.n_test, a.epochs, a.ae_epochs, a.redo, a.prereg_sha = 400, 200, 200, 1, 1, True, "smoke"
    M_ENS = 2
    data = P.load_data(csv=a.csv)
    folds = make_folds(data)
    run_fold(0, a, data, folds)
    a.n_boot = 20
    cmd_aggregate(a)
    print("bootstrap thu (fold 0):", bootstrap_ci("HYBRID", "det", [0], FAULTS, n_boot=20))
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
    ap.add_argument("--ae_epochs", type=int, default=50)
    ap.add_argument("--n_boot", type=int, default=2000)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    {"freeze": cmd_freeze, "run": cmd_run, "aggregate": cmd_aggregate, "smoke": cmd_smoke}[a.cmd](a)
