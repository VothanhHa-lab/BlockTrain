#!/usr/bin/env python3
"""Thi nghiem da dang ky truoc: PREREG_unseen_faults.md (doc tep do truoc khi doc code nay).

Phat hien cac loai loi cam bien CHUA GAP khi huan luyen (stuck, drift, spike, floor) bang:
det, mc, uatt (U-Attention goc), UE (do bat dinh lam bang chung, de xuat), UE-var, RULES, IF, FEAT-LR.

Dung:
  BT_DATASET=lifesnaps python unseen_faults.py run        # 5 seed 201..205
  BT_DATASET=lifesnaps python unseen_faults.py aggregate  # bang tong hop + kiem dinh theo quy tac da dang ky
  python unseen_faults.py run / aggregate                  # bo Garmin (nhan rong)
  ... smoke --csv <tep>                                    # chay thu nho
Ket qua: <RUNS_DIR>/unseen_faults/seed<s>/scores_<test>.csv, log.json; unseen_summary.csv, unseen_decisions.txt
"""
import argparse, hashlib, json, os, time
import numpy as np
import pandas as pd
from scipy.stats import wilcoxon
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, average_precision_score
from sklearn.preprocessing import StandardScaler

import pipeline as P

tf = P.tf
SEEDS = [201, 202, 203, 204, 205]
FAULTS = ["stuck", "drift", "spike", "floor"]
TESTS = ["seen"] + FAULTS
DETECTORS = ["det", "mc", "uatt", "UE", "UE_var", "RULES", "IF", "FEAT_LR"]
K = 10
PREREG = os.path.join(P.ROOT, "PREREG_unseen_faults.md")
PREREG_SHA = "d1cf77ef69730c5db4fd3945732cf83e4940cbadb5fc013f179bf06a3f7a4090"
OUT = os.path.join(P.RUNS_DIR, "unseen_faults")


# ------------------------------------------------------------------ du lieu
def sample_raw(data, pids, n, rng, pre, corrupt=True):
    """Giong pipeline._sample_split (cung thu tu goi rng) nhung tra ca cua so tho.
    Tra ve: Xraw_clean [n,T,4], Xc [n,T,4] (da gay loi cu neu corrupt), y, participant ids."""
    pool = np.concatenate([np.stack([np.full(len(data["valid_starts"][p]), i),
                                     data["valid_starts"][p]], 1) for i, p in enumerate(pids)], 0)
    idx = rng.choice(len(pool), size=n, replace=False)
    sel = pool[idx]
    y = np.zeros(n, np.int8)
    y[rng.permutation(n)[: n // 2]] = 1
    Xraw = np.empty((n, P.T, 4), np.float32)
    for k, (pi, s) in enumerate(sel):
        Xraw[k] = data["grid"][pids[pi]][s:s + P.T]
    Xc = Xraw.copy()
    if corrupt:
        for k in range(n):
            if y[k] == 1:
                Xc[k], _ = P.corrupt_window(Xraw[k], rng, pre)
    part = np.array([P.short(pids[pi]) for pi in sel[:, 0]])
    return Xraw, Xc, y, part


def apply_fault(x, kind, rng, pre):
    """Mot loi chua gap tren mot cua so tho x [T,4] (PREREG muc 3). Tra (x_moi, so_gia_tri_doi)."""
    obs = np.isfinite(x)
    cand = np.nonzero(obs.sum(0) >= P.MIN_OBS_CORRUPT)[0]
    best = (x.copy(), 0)
    for _ in range(50):
        z = x.copy()
        ch = int(rng.choice(cand))
        L = int(rng.integers(P.SEG_MIN, P.SEG_MAX + 1))
        s = int(rng.integers(0, P.T - L + 1))
        seg = np.arange(s, s + L)
        o = seg[obs[seg, ch]]
        if len(o) == 0:
            continue
        lo, hi, sd = pre.raw_min[ch], pre.raw_max[ch], pre.raw_sd[ch]
        if kind == "stuck":
            z[o, ch] = z[o[0], ch]
        elif kind == "drift":
            sg = 1.0 if rng.random() < 0.5 else -1.0
            ramp = np.linspace(0.0, sg * 2.0 * sd, L)
            z[o, ch] = np.clip(z[o, ch] + ramp[o - s], lo, hi)
        elif kind == "spike":
            k = min(3, len(o))
            pick = rng.choice(o, size=k, replace=False)
            sg = np.where(rng.random(k) < 0.5, 1.0, -1.0)
            z[pick, ch] = np.clip(z[pick, ch] + sg * 4.0 * sd, lo, hi)
        elif kind == "floor":
            z[o, ch] = lo
        else:
            raise ValueError(kind)
        nchg = int(np.sum(np.abs(z[o, ch] - x[o, ch]) > 1e-9))
        if nchg > 0:
            return z, nchg
    return best


# ------------------------------------------------------------------ dac trung cho RULES / IF / FEAT-LR
def window_features(Xc, pre):
    """24 dac trung moi cua so tu gia tri tho quan sat duoc: [16 RULES] + [4 mean, 4 sd]."""
    n = len(Xc)
    F = np.zeros((n, 24), np.float64)
    for i in range(n):
        for j in range(4):
            v = Xc[i, :, j]
            m = np.isfinite(v)
            ov = v[m]
            sd = pre.raw_sd[j] if pre.raw_sd[j] > 0 else 1.0
            if len(ov) >= 2:
                eq = np.abs(np.diff(ov)) <= 1e-9
                run, best = 1, 1
                for e in eq:
                    run = run + 1 if e else 1
                    best = max(best, run)
                maxd = np.max(np.abs(np.diff(ov))) / sd
            else:
                best, maxd = len(ov), 0.0
            maxz = np.max(np.abs(ov - pre.mean[j])) / sd if len(ov) else 0.0
            F[i, 4 * j:4 * j + 4] = [best / P.T, maxd, maxz, 1.0 - m.mean()]
            F[i, 16 + j] = (np.mean(ov) - pre.mean[j]) / sd if len(ov) else 0.0
            F[i, 20 + j] = np.std(ov) / sd if len(ov) else 0.0
    return F


# ------------------------------------------------------------------ MC mot lan, tra ve moi thu can
def mc_pass(model, X, seed, batch=500):
    tf.random.set_seed(int(7000 + seed))
    P.set_mc(model, True)
    rep = tf.keras.Model(model.input, model.get_layer("feature_fusion").output)
    att = model.get_layer("attention")
    hd, hdrop, hout = model.get_layer("head_dense"), model.get_layer("head_dropout"), model.get_layer("probability")
    out = {k: [] for k in ["mc", "uatt", "ent", "pvar", "vmean", "vmax"]}
    for i in range(0, len(X), batch):
        xb = tf.constant(X[i:i + batch])
        zs = tf.stack([rep(xb, training=False) for _ in range(K)], 0)
        zbar = tf.reduce_mean(zs, 0)
        v = tf.reduce_sum(tf.reduce_sum((zs - zbar[None]) ** 2, -1), 0) / (K - 1)       # [B,T]
        u = (v - tf.reduce_min(v, 1, keepdims=True)) / (tf.reduce_max(v, 1, keepdims=True) - tf.reduce_min(v, 1, keepdims=True) + P.EPS)
        alpha = att.scores(zbar)
        res = {}
        for name, a in [("mc", alpha), ("uatt", alpha * (1.0 - u))]:
            ah = a / (tf.reduce_sum(a, 1, keepdims=True) + P.EPS)
            c = tf.reduce_sum(zbar * ah[..., None], 1)
            ps = tf.stack([hout(hdrop(hd(c), training=False)) for _ in range(K)], 0)[..., 0]
            res[name] = ps
        ps = res["mc"]
        pbar = tf.reduce_mean(ps, 0)
        pc = tf.clip_by_value(pbar, P.EPS, 1 - P.EPS)
        out["mc"].append(pbar.numpy())
        out["uatt"].append(tf.reduce_mean(res["uatt"], 0).numpy())
        out["ent"].append((-(pc * tf.math.log(pc) + (1 - pc) * tf.math.log(1 - pc))).numpy())
        out["pvar"].append((tf.reduce_sum((ps - pbar[None]) ** 2, 0) / (K - 1)).numpy())
        out["vmean"].append(tf.reduce_mean(v, 1).numpy())
        out["vmax"].append(tf.reduce_max(v, 1).numpy())
    P.set_mc(model, False)
    return {k: np.concatenate(v).astype(np.float64) for k, v in out.items()}


def ue_features(r):
    p = np.clip(r["mc"], 1e-6, 1 - 1e-6)
    return np.stack([np.log(p / (1 - p)), np.log(r["vmean"] + 1e-8), np.log(r["vmax"] + 1e-8),
                     r["ent"], np.log(r["pvar"] + 1e-8)], 1)


def fit_lr(Xf, y):
    sc = StandardScaler().fit(Xf)
    lr = LogisticRegression(C=1.0, solver="lbfgs", max_iter=1000).fit(sc.transform(Xf), y)
    return lambda Z: lr.predict_proba(sc.transform(Z))[:, 1]


# ------------------------------------------------------------------ mot seed
def run_seed(seed, a, data):
    d = os.path.join(OUT, f"seed{seed}")
    os.makedirs(d, exist_ok=True)
    if os.path.exists(os.path.join(d, "DONE")) and not a.redo:
        print(f"seed{seed}: da xong", flush=True); return
    t0 = time.time()
    ps = P.make_participant_split(data)
    pre = P.Preprocessor().fit(data, ps["train"])
    S = {}
    for i, (name, n) in enumerate([("train", a.n_train), ("val", a.n_val), ("test", a.n_test)]):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), i]))
        S[name] = sample_raw(data, ps[name], n, rng, pre, corrupt=True)
    # bo kiem tra: cung cua so goc, cung nhan; nua nhan 1 duoc gay tung loai loi
    Xraw_te, Xseen_te, y_te, part_te = S["test"]
    tests = {"seen": Xseen_te}
    nchg = {}
    for fi, kind in enumerate(FAULTS):
        rng = np.random.default_rng(np.random.SeedSequence([int(seed), 100 + fi]))
        Xf = Xraw_te.copy(); ch = []
        for k in np.nonzero(y_te == 1)[0]:
            Xf[k], c = apply_fault(Xraw_te[k], kind, rng, pre); ch.append(c)
        tests[kind] = Xf
        nchg[kind] = dict(mean=float(np.mean(ch)), n_zero=int(np.sum(np.array(ch) == 0)))
    # mo hinh
    tf.keras.utils.set_random_seed(int(seed))
    m = P.build_model("cnn_bigru_att")
    Xtr, Xva = pre.transform(S["train"][1]), pre.transform(S["val"][1])
    ytr, yva = S["train"][2], S["val"][2]
    tl = P.train_model(m, Xtr, ytr, Xva, yva, batch=a.batch, epochs=a.epochs, patience=a.patience)
    # bo phat hien fit tren train/val
    rv = mc_pass(m, Xva, seed)
    ue = fit_lr(ue_features(rv), yva)
    Fva = window_features(S["val"][1], pre)
    clean_va = Fva[yva == 0, :16]
    mu, sdv = clean_va.mean(0), clean_va.std(0) + 1e-9
    rules = lambda F: np.max((F[:, :16] - mu) / sdv, 1)
    trc = np.nonzero(ytr == 0)[0][:10000]
    Ftr = window_features(S["train"][1][trc], pre)
    iforest = IsolationForest(n_estimators=200, random_state=int(seed)).fit(Ftr)
    flr = fit_lr(Fva, yva)
    log = dict(seed=seed, prereg_sha256=PREREG_SHA, dataset=P.DATASET, train=tl and {k: v for k, v in tl.items() if k not in ("loss", "val_loss")},
               n=dict(train=len(ytr), val=len(yva), test=len(y_te)), faults_changed=nchg, auroc={}, auprc={})
    for tname, Xt in tests.items():
        X = pre.transform(Xt)
        r = mc_pass(m, X, seed)
        F = window_features(Xt, pre)
        sc = dict(det=P.predict_deterministic(m, X), mc=r["mc"], uatt=r["uatt"], UE=ue(ue_features(r)),
                  UE_var=np.log(r["vmean"] + 1e-8), RULES=rules(F), IF=-iforest.score_samples(F), FEAT_LR=flr(F))
        df = pd.DataFrame(dict(y_true=y_te.astype(int), participant=part_te, **sc))
        df.to_csv(os.path.join(d, f"scores_{tname}.csv"), index=False)
        log["auroc"][tname] = {k: float(roc_auc_score(y_te, v)) for k, v in sc.items()}
        log["auprc"][tname] = {k: float(average_precision_score(y_te, v)) for k, v in sc.items()}
        print(f"seed{seed} {tname:6s} " + " ".join(f"{k}={v:.4f}" for k, v in log["auroc"][tname].items()), flush=True)
    log["seconds"] = time.time() - t0
    json.dump(log, open(os.path.join(d, "log.json"), "w"), indent=1, default=float)
    open(os.path.join(d, "DONE"), "w").close()
    print(f"seed{seed} xong ({log['seconds']:.0f}s)", flush=True)


def check_prereg():
    h = hashlib.sha256(open(PREREG, "rb").read()).hexdigest()
    if h != PREREG_SHA:
        raise SystemExit(f"PREREG_unseen_faults.md da bi thay doi (sha256 {h}); dung lai.")


def cmd_run(a):
    check_prereg()
    data = P.load_data(csv=a.csv)
    os.makedirs(OUT, exist_ok=True)
    for s in (a.seeds or SEEDS):
        run_seed(s, a, data)


def decide(diff):
    """Quy tac PREREG muc 5: mean > 0 va tot hon o 5/5 seed; p Wilcoxon chinh xac mot phia."""
    diff = np.asarray(diff)
    p = float(wilcoxon(diff, alternative="greater").pvalue) if np.any(diff != 0) else 1.0
    return dict(mean_diff=float(diff.mean()), n_better=int((diff > 0).sum()), n=len(diff), p_one_sided=p,
                passed=bool(len(diff) == 5 and diff.mean() > 0 and (diff > 0).all()))


def cmd_aggregate(a):
    rows = []
    for s in SEEDS:
        f = os.path.join(OUT, f"seed{s}", "log.json")
        if not os.path.exists(f):
            continue
        L = json.load(open(f))
        for t in TESTS:
            for k in DETECTORS:
                rows.append(dict(seed=s, test=t, detector=k, auroc=L["auroc"][t][k], auprc=L["auprc"][t][k]))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(OUT, "unseen_per_seed.csv"), index=False)
    unseen = df[df.test.isin(FAULTS)].groupby(["seed", "detector"]).auroc.mean().unstack()
    tab = df.groupby(["test", "detector"]).auroc.agg(["mean", "std"]).unstack(0)
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        txt = [f"Bo du lieu: {P.DATASET}; seed co ket qua: {sorted(df.seed.unique().tolist())}",
               "\nAUROC trung binh (cot = bo kiem tra):", str(df.pivot_table(index="detector", columns="test", values="auroc")),
               "\nCHI SO CHINH: AUROC trung binh 4 loi chua gap, theo seed:", str(unseen),
               "\nTrung binh:", str(unseen.mean().sort_values(ascending=False))]
    comps = [("H1", "UE", "det"), ("H1b", "UE", "RULES"), ("H1b", "UE", "IF"), ("H1b", "UE", "FEAT_LR"), ("H2", "uatt", "mc"),
             ("phu", "UE", "mc"), ("phu", "UE_var", "det")]
    res = []
    for h, A, B in comps:
        r = decide((unseen[A] - unseen[B]).values)
        res.append(dict(hypothesis=h, comparison=f"{A} - {B}", **r))
    R = pd.DataFrame(res)
    txt += ["\nQUYET DINH THEO QUY TAC DA DANG KY (mean>0 va 5/5 seed):", R.to_string(index=False, float_format="{:.4f}".format)]
    h1 = R[R.hypothesis == "H1"].passed.all(); h1b = R[R.hypothesis == "H1b"].passed.all()
    h2_ok = not R[R.hypothesis == "H2"].passed.all()
    txt += [f"\nH1 (UE > det): {'DAT' if h1 else 'KHONG DAT'}",
            f"H1b (UE > RULES, IF, FEAT-LR): {'DAT' if h1b else 'KHONG DAT'}",
            f"H2 (uatt khong hon mc): {'DUNG' if h2_ok else 'SAI'}"]
    if len(unseen) < 5:
        txt.append(f"\nCANH BAO: moi co {len(unseen)} seed; quy tac can 5 seed.")
    out = "\n".join(txt)
    open(os.path.join(OUT, "unseen_decisions.txt"), "w").write(out)
    print(out)


def cmd_smoke(a):
    global SEEDS, OUT
    OUT = os.path.join(P.RUNS_DIR, "smoke_unseen")
    a.n_train, a.n_val, a.n_test, a.epochs = 400, 200, 200, 1
    data = P.load_data(csv=a.csv)
    SEEDS = [201]
    a.redo = True
    run_seed(201, a, data)
    cmd_aggregate(a)
    print("smoke ok")


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "aggregate", "smoke"])
    ap.add_argument("--csv", default=P.CSV)
    ap.add_argument("--seeds", type=int, nargs="*")
    ap.add_argument("--n_train", type=int, default=P.N_TRAIN_DEFAULT)
    ap.add_argument("--n_val", type=int, default=P.N_VAL_DEFAULT)
    ap.add_argument("--n_test", type=int, default=P.N_TEST_DEFAULT)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--redo", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "aggregate": cmd_aggregate, "smoke": cmd_smoke}[a.cmd](a)
