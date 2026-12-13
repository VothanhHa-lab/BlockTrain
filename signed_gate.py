"""Bài 1 – thử nghiệm xác nhận: cổng U-Attention có dấu (khuếch đại thay vì triệt tiêu).

Bối cảnh trung thực: trong bản 03/11, U-Attention dạng triệt tiêu, alpha~ = alpha (1 - u), làm GIẢM AUROC
ở cả 5 seed. Kiểm tra cơ chế cho thấy attention đã học đã dồn vào chính các bước bị làm hỏng, nên việc
giảm trọng số các bước biến thiên mạnh đã bỏ đi bằng chứng. Giả thuyết mới, rút ra TỪ kết quả đó:

  H2: với bài toán phát hiện dữ liệu hỏng, độ biến thiên MC của biểu diễn nên KHUẾCH ĐẠI attention:
      alpha~ = alpha * exp(gamma * u),  gamma > 0.

Vì H2 được đặt ra sau khi đã thấy kết quả trên tập test cũ, phép thử xác nhận phải dùng dữ liệu mới:
  * gamma chọn trên tập VALIDATION trong lưới {-4,-2,-1,-0.5,0,0.5,1,2,4} (gamma = -1 gần với bản cũ;
    gamma = 0 là MC trung bình thường), rồi cố định;
  * chạy lại 5 seed với cửa sổ và nhiễu mới (seed 101–105, khác seed 11–55 của bản cũ);
  * và LOPO 13 fold (mỗi người làm tập test một lần).
Mọi gamma trong lưới đều được ghi kết quả test để báo cáo minh bạch, không chỉ gamma tốt nhất.

Cách chạy (thư mục có pipeline.py; CSV trong input/):
  python signed_gate.py run  --mode seeds            # 5 seed mới, chia người 9/2/2 như bài
  python signed_gate.py run  --mode lopo             # 13 fold LOPO
  python signed_gate.py aggregate --mode seeds
  python signed_gate.py aggregate --mode lopo
  python signed_gate.py smoke                        # chạy thử nhanh
Kết quả: runs/signed_<mode>/<unit>/log.json, preds_test.csv; sau aggregate: signed_<mode>_summary.csv,
signed_<mode>_paired.csv, signed_<mode>_gamma_grid.csv.
"""
import os, json, time, argparse
import numpy as np
import pandas as pd

import pipeline as P
import pipeline_b as B          # dùng lại hàm mc_all (một lần lấy mẫu K, chấm nhiều cổng)
import lopo as L                # dùng lại cách chia người LOPO
import e2e_uatt as E            # U-Attention huấn luyện đầu-cuối (cách 1 và 2)

tf = P.tf
GAMMAS = [-4.0, -2.0, -1.0, -0.5, 0.5, 1.0, 2.0, 4.0]     # gamma = 0 là mc_u0
NEW_SEEDS = [101, 102, 103, 104, 105]
METRICS = ["auroc", "auprc", "f1", "brier", "nll", "ece"]


def gate_preds(mc, gammas):
    """mc_all dùng alpha*exp(-b*u); ở đây gamma = -b."""
    out = {"gamma_0": mc["mc_u0"]}
    for g in gammas:
        out[f"gamma_{g:g}"] = mc[f"soft_{-g}"]
    return out


def evaluate_unit(name, S, a, out_dir, seed):
    os.makedirs(out_dir, exist_ok=True)
    if os.path.exists(os.path.join(out_dir, "DONE")) and not a.redo:
        print(f"{name} already done", flush=True)
        return
    t0 = time.time()
    tf.keras.utils.set_random_seed(int(seed))
    m = P.build_model("cnn_bigru_att")
    tl = P.train_model(m, S["X_train"], S["y_train"], S["X_val"], S["y_val"], batch=a.batch, epochs=a.epochs,
                       patience=a.patience, verbose=0)
    res = {}
    for sp in ["val", "test"]:
        X = S["X_" + sp]
        r = {"det": (P.predict_deterministic(m, X), None)}
        mc = B.mc_all(m, X, a.K, [-g for g in GAMMAS], seed=5000 + seed)
        r["uatt_hard"] = mc["uatt"]                     # alpha(1-u): bản cũ (BlockTrain)
        r.update(gate_preds(mc, GAMMAS))
        res[sp] = r
    e2e_info = {}
    for gate in (a.e2e_gates or []):
        tf.keras.utils.set_random_seed(int(seed))
        me = E.build(gate, k_train=a.k_train)
        tle = E.train(me, S["X_train"], S["y_train"], S["X_val"], S["y_val"], batch=a.batch, epochs=a.epochs,
                      patience=a.patience)
        e2e_info[gate] = {k: v for k, v in tle.items() if k not in ("loss", "val_loss")}
        for sp in ["val", "test"]:
            res[sp][f"e2e_{gate}_det"] = (E.predict_det(me, S["X_" + sp]), None)
            res[sp][f"e2e_{gate}_mc"] = E.predict_mc(me, S["X_" + sp], K=a.K, seed=6000 + seed)
        print(f"  e2e[{gate}] epochs={tle['epochs_run']} gamma={tle['gamma']:+.3f} {tle['train_seconds']:.0f}s", flush=True)
    yv, yt = S["y_val"].astype(int), S["y_test"].astype(int)
    # chọn gamma trên validation theo AUROC (tie -> gamma nhỏ nhất về trị tuyệt đối)
    cand = ["gamma_0"] + [f"gamma_{g:g}" for g in GAMMAS]
    val_auc = {k: P.metrics(yv, res["val"][k][0], 0.5)["auroc"] for k in cand}
    best = max(cand, key=lambda k: (round(val_auc[k], 6), -abs(float(k.split("_")[1]))))
    res["val"]["signed_sel"] = res["val"][best]
    res["test"]["signed_sel"] = res["test"][best]
    log = dict(unit=name, seed=seed, n={sp: int(len(S["y_" + sp])) for sp in ["train", "val", "test"]},
               train={k: v for k, v in tl.items() if k not in ("loss", "val_loss")},
               gamma_selected=float(best.split("_")[1]), val_auroc=val_auc, e2e=e2e_info, metrics={})
    df = pd.DataFrame(dict(y_true=yt))
    if "meta_test" in S and isinstance(S["meta_test"], pd.DataFrame) and "anomaly_type" in S["meta_test"]:
        df["anomaly_type"] = S["meta_test"]["anomaly_type"].values
    for k in res["test"]:
        thr = P.best_threshold(yv, res["val"][k][0])
        log["metrics"][k] = P.metrics(yt, res["test"][k][0], thr)
        df["p_" + k] = res["test"][k][0]
    df.to_csv(os.path.join(out_dir, "preds_test.csv"), index=False)
    log["seconds"] = time.time() - t0
    json.dump(log, open(os.path.join(out_dir, "log.json"), "w"), indent=1, default=float)
    open(os.path.join(out_dir, "DONE"), "w").close()
    print(f"{name}: gamma*={log['gamma_selected']:+g} AUROC det={log['metrics']['det']['auroc']:.4f} "
          f"mc={log['metrics']['gamma_0']['auroc']:.4f} hard={log['metrics']['uatt_hard']['auroc']:.4f} "
          f"signed={log['metrics']['signed_sel']['auroc']:.4f} "
          + " ".join(f"{k}={v['auroc']:.4f}" for k, v in log['metrics'].items() if k.startswith('e2e'))
          + f" ({log['seconds']:.0f}s)", flush=True)


def cmd_run(a):
    data = P.load_data(csv=a.csv)
    root = os.path.join(P.RUNS_DIR, f"signed_{a.mode}")
    os.makedirs(root, exist_ok=True)
    json.dump(dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), mode=a.mode, gammas=GAMMAS, K=a.K,
                   seeds=NEW_SEEDS, epochs=a.epochs, patience=a.patience, batch=a.batch,
                   n=[a.n_train, a.n_val, a.n_test], tensorflow=tf.__version__),
              open(os.path.join(root, "PROTOCOL_SIGNED.json"), "w"), indent=1)
    if a.mode == "seeds":
        for s in (a.units or NEW_SEEDS):
            S = P.make_split(s, a.n_train, a.n_val, a.n_test, data=data)
            evaluate_unit(f"seed{s}", S, a, os.path.join(root, f"seed{s}"), s)
    else:
        for i in (a.units or range(len(data["pids"]))):
            ps = L.fold_split(data, i)
            S = L.make_fold(NEW_SEEDS[0], ps, data, a.n_train, a.n_val, a.n_test)
            evaluate_unit(f"fold{i:02d}_{P.short(data['pids'][i])}", S, a,
                          os.path.join(root, f"fold{i:02d}_{P.short(data['pids'][i])}"), NEW_SEEDS[0] + 1000 * i)


def cmd_aggregate(a):
    from scipy.stats import wilcoxon
    root = os.path.join(P.RUNS_DIR, f"signed_{a.mode}")
    rows, sel = [], []
    for u in sorted(os.listdir(root)):
        p = os.path.join(root, u, "log.json")
        if not os.path.exists(p):
            continue
        lg = json.load(open(p))
        sel.append(dict(unit=u, gamma_selected=lg["gamma_selected"], n_test=lg["n"]["test"],
                        gamma_learned=lg.get("e2e", {}).get("learn", {}).get("gamma", np.nan)))
        for v, mm in lg["metrics"].items():
            rows.append(dict(unit=u, variant=v, **{k: mm[k] for k in METRICS}))
    df = pd.DataFrame(rows)
    out = f"signed_{a.mode}"
    df.to_csv(os.path.join(root, out + "_per_unit.csv"), index=False)
    summ = df.groupby("variant")[METRICS].agg(["mean", "std"])
    summ.to_csv(os.path.join(root, out + "_summary.csv"))
    grid = df[df.variant.str.startswith("gamma_")].groupby("variant")["auroc"].agg(["mean", "std"])
    grid.to_csv(os.path.join(root, out + "_gamma_grid.csv"))
    pd.DataFrame(sel).to_csv(os.path.join(root, out + "_gamma_selected.csv"), index=False)
    w = df.pivot(index="unit", columns="variant", values="auroc")
    prow = []
    pairs = [("signed_sel", "gamma_0"), ("signed_sel", "det"), ("signed_sel", "uatt_hard"),
             ("gamma_0", "det"), ("uatt_hard", "gamma_0"),
             ("e2e_learn_mc", "e2e_u0_mc"), ("e2e_learn_mc", "gamma_0"), ("e2e_learn_mc", "det"),
             ("e2e_hard_mc", "e2e_u0_mc"), ("e2e_u0_mc", "gamma_0")]
    for x, y in [p for p in pairs if p[0] in set(df.variant) and p[1] in set(df.variant)]:
        for mtr in METRICS:
            wm = df.pivot(index="unit", columns="variant", values=mtr)
            d = (wm[x] - wm[y]).dropna()
            better = int((d > 0).sum() if mtr in ("auroc", "auprc", "f1") else (d < 0).sum())
            try:
                pv = float(wilcoxon(d).pvalue) if len(d) >= 5 and (d != 0).any() else np.nan
            except ValueError:
                pv = np.nan
            prow.append(dict(comparison=f"{x} - {y}", metric=mtr, n=len(d), mean_diff=d.mean(), sd_diff=d.std(),
                             n_first_better=better, wilcoxon_p=pv))
    pr = pd.DataFrame(prow)
    pr.to_csv(os.path.join(root, out + "_paired.csv"), index=False)
    pd.set_option("display.width", 200)
    print(summ.xs("mean", axis=1, level=1).round(4).to_string())
    print("\nAUROC theo gamma (mean, sd):\n" + grid.round(4).to_string())
    print("\ngamma chọn trên validation:", pd.DataFrame(sel)["gamma_selected"].value_counts().to_dict())
    print("gamma học được (e2e learn):", pd.DataFrame(sel)["gamma_learned"].round(3).tolist())
    print("\n" + pr[pr.metric.isin(["auroc", "brier"])].round(4).to_string(index=False))


def cmd_smoke(a):
    a.n_train, a.n_val, a.n_test, a.epochs, a.patience, a.K, a.redo = 600, 300, 300, 2, 1, 3, True
    a.e2e_gates = ["u0", "learn", "hard"]
    data = P.load_data(csv=a.csv)
    root = os.path.join(P.RUNS_DIR, "smoke_signed")
    S = P.make_split(NEW_SEEDS[0], a.n_train, a.n_val, a.n_test, data=data)
    evaluate_unit("smoke_seed", S, a, os.path.join(root, "seed"), NEW_SEEDS[0])
    ps = L.fold_split(data, 0)
    S = L.make_fold(NEW_SEEDS[0], ps, data, a.n_train, a.n_val, a.n_test)
    evaluate_unit("smoke_fold", S, a, os.path.join(root, "fold"), NEW_SEEDS[0])
    print("smoke ok", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "aggregate", "smoke"])
    ap.add_argument("--mode", choices=["seeds", "lopo"], default="seeds")
    ap.add_argument("--csv", default=P.CSV)
    ap.add_argument("--units", type=int, nargs="*")
    ap.add_argument("--n_train", type=int, default=P.N_TRAIN_DEFAULT)
    ap.add_argument("--n_val", type=int, default=P.N_VAL_DEFAULT)
    ap.add_argument("--n_test", type=int, default=P.N_TEST_DEFAULT)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--K", type=int, default=P.MC_K)
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--e2e_gates", nargs="*", default=["u0", "learn"],
                    help="mô hình huấn luyện đầu-cuối: u0 (đối chứng), learn (gamma học), hard (U-Attention gốc)")
    ap.add_argument("--k_train", type=int, default=3)
    a = ap.parse_args()
    {"run": cmd_run, "aggregate": cmd_aggregate, "smoke": cmd_smoke}[a.cmd](a)
