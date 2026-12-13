#!/usr/bin/env python3
"""Study 3 (preregistered): hybrid monitor = max(ECDF_det, ECDF_flat). Read PREREG_hybrid_monitor.md first.

Dung (trong thu muc code):
  BT_DATASET=lifesnaps python3 hybrid_monitor.py smoke       # chay thu nho, 1 epoch, ghi vao smoke_hybrid
  BT_DATASET=lifesnaps python3 hybrid_monitor.py run         # 5 seed 301..305
  BT_DATASET=lifesnaps python3 hybrid_monitor.py aggregate   # bang tong hop + quyet dinh theo quy tac da dang ky
Ket qua: runs_lifesnaps/hybrid_monitor/seed<s>/log.json, scores_<test>.csv; hybrid_per_seed.csv; hybrid_decisions.txt
"""
import argparse, hashlib, json, os, time
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score, average_precision_score

import pipeline as P
import unseen_faults as U     # dung lai sample_raw, apply_fault, window_features, decide (khong sua)

tf = P.tf
SEEDS = [301, 302, 303, 304, 305]
FAULTS = U.FAULTS
TESTS = ["seen"] + FAULTS
DETECTORS = ["det", "FLAT", "RULES", "HYBRID"]
PREREG = os.path.join(P.ROOT, "PREREG_hybrid_monitor.md")
PREREG_SHA = "745ecb27d794d201540cce4385ff0be2203c1a5a88dce1f9548bee3526e0a878"
OUT = os.path.join(P.RUNS_DIR, "hybrid_monitor")


def check_prereg():
    h = hashlib.sha256(open(PREREG, "rb").read()).hexdigest()
    if PREREG_SHA.startswith("__"):
        raise SystemExit("Ban dang ky chua duoc phe duyet/dong bang (PREREG_SHA chua dien). Dung lai.")
    if h != PREREG_SHA:
        raise SystemExit(f"PREREG_hybrid_monitor.md da bi thay doi (sha256 {h}); dung lai.")


def ecdf_fit(ref):
    """ECDF tren cac cua so SACH cua tap kiem dinh (PREREG muc 4)."""
    r = np.sort(np.asarray(ref, np.float64))
    return lambda s: np.searchsorted(r, np.asarray(s, np.float64), side="right") / len(r)


def flat_score_fn(F_clean_val):
    """FLAT: max qua 4 kenh cua do dai chuoi phang (cot 4*j), chuan hoa tren cua so sach cua tap kiem dinh."""
    cols = [0, 4, 8, 12]
    mu = F_clean_val[:, cols].mean(0)
    sd = F_clean_val[:, cols].std(0) + 1e-9
    return lambda F: np.max((F[:, cols] - mu) / sd, 1)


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
        S[name] = U.sample_raw(data, ps[name], n, rng, pre, corrupt=True)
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
    # mo hinh (giong Study 2)
    tf.keras.utils.set_random_seed(int(seed))
    m = P.build_model("cnn_bigru_att")
    Xtr, Xva = pre.transform(S["train"][1]), pre.transform(S["val"][1])
    ytr, yva = S["train"][2], S["val"][2]
    tl = P.train_model(m, Xtr, ytr, Xva, yva, batch=a.batch, epochs=a.epochs, patience=a.patience)
    # cac thanh phan chi khop tren cua so SACH cua tap kiem dinh
    Fva = U.window_features(S["val"][1], pre)
    clean = yva == 0
    clean_va = Fva[clean]
    mu16, sd16 = clean_va[:, :16].mean(0), clean_va[:, :16].std(0) + 1e-9
    rules = lambda F: np.max((F[:, :16] - mu16) / sd16, 1)
    flat = flat_score_fn(clean_va)
    det_va = P.predict_deterministic(m, Xva)
    E_det = ecdf_fit(det_va[clean])
    E_flat = ecdf_fit(flat(clean_va))
    log = dict(seed=seed, prereg_sha256=PREREG_SHA, dataset=P.DATASET,
               train=tl and {k: v for k, v in tl.items() if k not in ("loss", "val_loss")},
               n=dict(train=len(ytr), val=len(yva), val_clean=int(clean.sum()), test=len(y_te)),
               faults_changed=nchg, auroc={}, auprc={})
    for tname, Xt in tests.items():
        X = pre.transform(Xt)
        F = U.window_features(Xt, pre)
        s_det = P.predict_deterministic(m, X)
        s_flat = flat(F)
        sc = dict(det=s_det, FLAT=s_flat, RULES=rules(F), HYBRID=np.maximum(E_det(s_det), E_flat(s_flat)))
        pd.DataFrame(dict(y_true=y_te.astype(int), participant=part_te, **sc)).to_csv(
            os.path.join(d, f"scores_{tname}.csv"), index=False)
        log["auroc"][tname] = {k: float(roc_auc_score(y_te, v)) for k, v in sc.items()}
        log["auprc"][tname] = {k: float(average_precision_score(y_te, v)) for k, v in sc.items()}
        print(f"seed{seed} {tname:6s} " + " ".join(f"{k}={v:.4f}" for k, v in log["auroc"][tname].items()), flush=True)
    log["seconds"] = time.time() - t0
    json.dump(log, open(os.path.join(d, "log.json"), "w"), indent=1, default=float)
    open(os.path.join(d, "DONE"), "w").close()
    print(f"seed{seed} xong ({log['seconds']:.0f}s)", flush=True)


def cmd_run(a):
    check_prereg()
    data = P.load_data(csv=a.csv)
    os.makedirs(OUT, exist_ok=True)
    for s in (a.seeds or SEEDS):
        run_seed(s, a, data)
    cmd_aggregate(a)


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
    if df.empty:
        print("Chua co ket qua."); return
    df.to_csv(os.path.join(OUT, "hybrid_per_seed.csv"), index=False)
    unseen = df[df.test.isin(FAULTS)].groupby(["seed", "detector"]).auroc.mean().unstack()
    by = lambda t: df[df.test == t].pivot(index="seed", columns="detector", values="auroc")
    stuck, seen = by("stuck"), by("seen")
    txt = [f"Bo du lieu: {P.DATASET}; seed co ket qua: {sorted(df.seed.unique().tolist())}"]
    with pd.option_context("display.width", 200, "display.float_format", "{:.4f}".format):
        txt += ["\nAUROC trung binh (cot = bo kiem tra):", str(df.pivot_table(index="detector", columns="test", values="auroc")),
                "\nCHI SO CHINH: AUROC trung binh 4 loi chua gap, theo seed:", str(unseen)]
    res = []
    for h, A, B, tab in [("H3", "HYBRID", "det", unseen), ("H3b", "HYBRID", "RULES", unseen),
                         ("H3c (stuck)", "HYBRID", "det", stuck),
                         ("phu (stuck)", "FLAT", "RULES", stuck), ("phu (stuck)", "FLAT", "det", stuck)]:
        res.append(dict(hypothesis=h, comparison=f"{A} - {B}", **U.decide((tab[A] - tab[B]).values)))
    R = pd.DataFrame(res)
    d_seen = (seen["HYBRID"] - seen["det"]).values
    h3 = bool(R.iloc[0].passed); h3b = bool(R.iloc[1].passed)
    txt += ["\nQUYET DINH THEO QUY TAC DA DANG KY (mean>0 va 5/5 seed):", R.to_string(index=False, float_format="{:.4f}".format),
            f"\nH3  (HYBRID > det, chi so chinh): {'DAT' if h3 else 'KHONG DAT'}",
            f"H3b (HYBRID > RULES, chi so chinh): {'DAT' if h3b else 'KHONG DAT'}",
            f"H3c (HYBRID > det, loi ket): {'DAT' if bool(R.iloc[2].passed) else 'KHONG DAT'}",
            f"H3d (loi da gap, HYBRID - det > -0.01): mean = {d_seen.mean():+.4f} -> {'DAT' if d_seen.mean() > -0.01 else 'KHONG DAT'}",
            f"\nKET LUAN: {'HYBRID la phuong phap tot hon (H3 va H3b deu dat)' if (h3 and h3b) else 'Khong du dieu kien goi HYBRID la phuong phap tot hon -> bao cao ket qua am'}"]
    if len(unseen) < 5:
        txt.append(f"\nCANH BAO: moi co {len(unseen)} seed; quy tac can 5 seed.")
    out = "\n".join(txt)
    open(os.path.join(OUT, "hybrid_decisions.txt"), "w").write(out)
    print(out)


def cmd_smoke(a):
    """Chay thu nho de kiem tra code (KHONG phai ket qua; ghi vao thu muc rieng, khong can PREREG_SHA)."""
    global OUT, SEEDS
    OUT = os.path.join(P.RUNS_DIR, "smoke_hybrid")
    a.n_train, a.n_val, a.n_test, a.epochs, a.redo = 400, 200, 200, 1, True
    SEEDS = [999]
    data = P.load_data(csv=a.csv)
    run_seed(999, a, data)
    print("smoke ok (seed 999, 1 epoch: so lieu nay KHONG dung cho bai bao)")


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
