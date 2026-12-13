"""Hướng B – BlockTrain trên mục tiêu dự báo thật, dữ liệu đầu vào bị hỏng có kiểm soát.

Câu hỏi: khi cửa sổ đầu vào càng bị hỏng nhiều, U-Attention có giữ hiệu năng tốt hơn attention thường không?

Mục tiêu (nhãn lấy từ H bước 3 phút NGAY SAU cửa sổ đầu vào, không bao giờ bị làm hỏng):
  stress : phân loại "trung bình stress_level trong H bước tới > 50"       (mặc định H = 20, tức 1 giờ)
  energy : hồi quy "trung bình energy_level trong H bước tới" (thang 0–100) (mặc định H = 60, tức 3 giờ)
Một cửa sổ có nhãn khi đầu vào hợp lệ như pipeline.py và kênh mục tiêu có >= 3 giá trị quan sát trong H bước.

Chia người: leave-one-participant-out. Người có < MIN_TEST cửa sổ có nhãn không làm fold kiểm tra
(72fbf08f không có nhãn nào). Mỗi fold: test = 1 người; val = 2 người khác có >= 2000 cửa sổ có nhãn
(chọn bằng RNG cố định); train = những người còn lại.

Làm hỏng dữ liệu: dùng nguyên corrupt_window() của pipeline.py (value noise p=0.6 / missing block p=0.4,
một kênh, một đoạn 10–30 bước, đơn vị gốc, trước khi điền thiếu và chuẩn hoá).
  Huấn luyện: 50 % cửa sổ train và val bị làm hỏng (tăng cường dữ liệu).
  Kiểm tra: cùng các cửa sổ test, làm hỏng một tỉ lệ rho ∈ {0, 0.25, 0.5, 0.75} (RNG cố định, lồng nhau:
  cửa sổ hỏng ở rho nhỏ cũng hỏng ở rho lớn).

Các phương án, cùng một bộ trọng số CNN–BiGRU–Attention trừ ensemble và persistence:
  persist  : giữ nguyên giá trị quan sát cuối của kênh mục tiêu trong cửa sổ đầu vào (đã hỏng nếu có)
  det      : CNN–BiGRU–Attention tất định (dropout tắt)
  mc_u0    : MC dropout K lần, u = 0 (chỉ lấy trung bình MC)
  uatt     : MC dropout + U-Attention, alpha~ = alpha (1 - u)                   (BlockTrain)
  soft     : MC dropout + cổng mềm alpha~ = alpha exp(-beta u), beta chọn trên val trong {0.5, 1, 2, 4}
  ens      : deep ensemble gồm mô hình chính + (ensemble-1) mô hình huấn luyện thêm với seed khác (nếu --ensemble >= 2)
Ngưỡng phân loại (F1) và beta chọn trên val ở rho = 0.5 rồi cố định.

Cách chạy (trong thư mục có pipeline.py; CSV gốc trong input/ hoặc chỉ ra bằng --csv):
  python pipeline_b.py run --task stress               # 12 fold, chạy tiếp được nếu dừng giữa chừng
  python pipeline_b.py run --task energy
  python pipeline_b.py run --task stress --ensemble 3  # thêm deep ensemble (gấp khoảng 3 lần thời gian)
  python pipeline_b.py aggregate --task stress
  python pipeline_b.py smoke --task stress             # chạy thử rất nhanh 1 fold, mẫu nhỏ
Kết quả: runs/b_<task>/fold<i>_<pid>/fold_log.json, preds_rho*.csv; sau aggregate: b_<task>_per_fold.csv,
b_<task>_summary.csv, b_<task>_paired.csv.
"""
import os, json, time, argparse
import numpy as np
import pandas as pd

import pipeline as P
tf = P.tf

TASKS = {
    "stress": dict(channel=1, H=20, kind="cls", thr=50.0),
    "energy": dict(channel=2, H=60, kind="reg", scale=100.0),
}
MIN_LAB = 3
MIN_TEST = 200
MIN_VAL = 2000
RHOS = [0.0, 0.25, 0.5, 0.75]
TRAIN_RHO = 0.5
BETAS = [0.5, 1.0, 2.0, 4.0]
VARIANTS = ["persist", "det", "mc_u0", "uatt", "soft", "ens"]


# ------------------------------------------------------------------ data
def label_starts(grid, task):
    """Start s of windows whose input is valid (pipeline rule) and whose target horizon has a label."""
    cfg = TASKS[task]
    H, ch = cfg["H"], cfg["channel"]
    n = grid.shape[0]
    vs = P._valid_starts(grid)
    vs = vs[vs + P.T + H <= n]
    if len(vs) == 0:
        return vs, np.zeros(0)
    obs = np.isfinite(grid[:, ch])
    cs = np.concatenate([[0], np.cumsum(obs)])
    vsum = np.concatenate([[0.0], np.cumsum(np.nan_to_num(grid[:, ch]))])
    a, b = vs + P.T, vs + P.T + H
    cnt = cs[b] - cs[a]
    keep = cnt >= MIN_LAB
    mean = (vsum[b] - vsum[a])[keep] / cnt[keep]
    return vs[keep], mean


def make_labels(data, task):
    out = {}
    for p in data["pids"]:
        s, m = label_starts(data["grid"][p], task)
        out[p] = (s, m)
    return out


def target_from_mean(m, task):
    cfg = TASKS[task]
    if cfg["kind"] == "cls":
        return (m > cfg["thr"]).astype(np.float32)
    return (m / cfg["scale"]).astype(np.float32)        # energy 0–100 -> 0–1


def fold_split(data, labs, i_test):
    pids = data["pids"]
    test = [pids[i_test]]
    rest = [p for p in pids if p != pids[i_test] and len(labs[p][0]) > 0]
    elig = [p for p in rest if len(labs[p][0]) >= MIN_VAL]
    rng = np.random.default_rng(np.random.SeedSequence([P.SPLIT_RNG_SEED, 7, i_test]))
    val = sorted(rng.choice(elig, size=2, replace=False).tolist())
    train = [p for p in rest if p not in val]
    return dict(train=train, val=val, test=test)


def sample_windows(data, labs, pids, n, rng):
    pool = np.concatenate([np.stack([np.full(len(labs[p][0]), k), np.arange(len(labs[p][0]))], 1)
                           for k, p in enumerate(pids)], 0)
    n = min(n, len(pool))
    sel = pool[rng.choice(len(pool), size=n, replace=False)]
    Xraw = np.empty((n, P.T, 4), np.float32)
    mean = np.empty(n)
    starts = np.empty(n, np.int64)
    who = []
    for k, (pk, j) in enumerate(sel):
        p = pids[pk]
        s = labs[p][0][j]
        Xraw[k] = data["grid"][p][s:s + P.T]
        mean[k] = labs[p][1][j]
        starts[k] = s
        who.append(P.short(p))
    return Xraw, mean, starts, who


def corrupt_fraction(Xraw, rho, rng, pre, order=None):
    """Corrupt the first round(rho*n) windows of a fixed random order (nested across rho)."""
    n = len(Xraw)
    if order is None:
        order = rng.permutation(n)
    k = int(round(rho * n))
    Xc = Xraw.copy()
    flag = np.zeros(n, bool)
    types = np.array(["clean"] * n, dtype=object)
    for idx, w in enumerate(order):
        r = np.random.default_rng(np.random.SeedSequence([12345, int(w)]))
        if idx < k:
            Xc[w], info = P.corrupt_window(Xraw[w], r, pre)
            flag[w] = True
            types[w] = info["type"]
    return Xc, flag, types


def persistence(Xc_raw, task, fallback):
    ch = TASKS[task]["channel"]
    v = Xc_raw[:, :, ch]
    last = np.full(len(v), np.nan)
    for i in range(len(v)):
        o = np.nonzero(np.isfinite(v[i]))[0]
        if len(o):
            last[i] = v[i, o[-1]]
    last = np.where(np.isfinite(last), last, fallback)
    cfg = TASKS[task]
    return np.clip(last / 100.0, 0, 1) if cfg["kind"] == "cls" else last / cfg["scale"]


# ------------------------------------------------------------------ model
def build(task, lr=P.LR):
    kind = TASKS[task]["kind"]
    inp = tf.keras.Input(shape=(P.T, 8), name="input")
    z = tf.keras.layers.Concatenate(axis=-1, name="feature_fusion")([P._cnn_branch(inp), P._gru_branch(inp)])
    c, _ = P.TemporalAttention(P.WIDTH, name="attention")(z)
    h = tf.keras.layers.Dense(P.WIDTH, activation="relu", kernel_regularizer=P._reg(), name="head_dense")(c)
    h = P.MCDropout(P.DROPOUT, name="head_dropout")(h)
    out = tf.keras.layers.Dense(1, activation="sigmoid", name="probability")(h)   # energy scaled to [0,1]
    m = tf.keras.Model(inp, out, name=f"b_{task}")
    loss = tf.keras.losses.BinaryCrossentropy() if kind == "cls" else tf.keras.losses.MeanSquaredError()
    m.compile(optimizer=tf.keras.optimizers.Adam(lr), loss=loss)
    return m


def mc_all(model, X, K, betas, seed, batch=None):
    """One set of K stochastic representations per batch; scored with u=0, hard U-Attention and soft gates.
    Returns dict name -> (mean, var) over the K head passes."""
    batch = batch or max(100, int(10000 // K))
    tf.random.set_seed(int(seed))
    P.set_mc(model, True)
    rep = tf.keras.Model(model.input, model.get_layer("feature_fusion").output)
    att = model.get_layer("attention")
    hd, hdrop, hout = model.get_layer("head_dense"), model.get_layer("head_dropout"), model.get_layer("probability")
    names = ["mc_u0", "uatt"] + [f"soft_{b}" for b in betas]
    acc = {k: ([], []) for k in names}
    for i in range(0, len(X), batch):
        xb = tf.constant(X[i:i + batch])
        zs = tf.stack([rep(xb, training=False) for _ in range(K)], 0)
        zbar = tf.reduce_mean(zs, 0)
        u_raw = tf.reduce_sum(tf.reduce_sum((zs - zbar[None]) ** 2, -1), 0) / (K - 1)
        umin = tf.reduce_min(u_raw, 1, keepdims=True)
        umax = tf.reduce_max(u_raw, 1, keepdims=True)
        u = (u_raw - umin) / (umax - umin + P.EPS)
        alpha = att.scores(zbar)
        gates = {"mc_u0": alpha, "uatt": alpha * (1.0 - u)}
        for b in betas:
            gates[f"soft_{b}"] = alpha * tf.exp(-b * u)
        for k, g in gates.items():
            ah = g / (tf.reduce_sum(g, 1, keepdims=True) + P.EPS)
            c = tf.reduce_sum(zbar * ah[..., None], 1)
            ps = tf.stack([hout(hdrop(hd(c), training=False)) for _ in range(K)], 0)[..., 0]
            pbar = tf.reduce_mean(ps, 0)
            acc[k][0].append(pbar.numpy())
            acc[k][1].append((tf.reduce_sum((ps - pbar[None]) ** 2, 0) / (K - 1)).numpy())
    P.set_mc(model, False)
    return {k: (np.concatenate(v[0]).astype(np.float64), np.concatenate(v[1]).astype(np.float64)) for k, v in acc.items()}


# ------------------------------------------------------------------ metrics
def score(task, y, p, thr=None):
    y = np.asarray(y, float); p = np.asarray(p, float)
    if TASKS[task]["kind"] == "cls":
        r = P.metrics(y.astype(int), p, thr if thr is not None else 0.5)
        return {k: r[k] for k in ["auroc", "auprc", "f1", "brier", "nll", "ece"]}
    s = TASKS[task]["scale"]
    err = (p - y) * s
    return dict(mae=float(np.mean(np.abs(err))), rmse=float(np.sqrt(np.mean(err ** 2))))


def primary(task):
    return "auroc" if TASKS[task]["kind"] == "cls" else "mae"


def higher_better(metric):
    return metric in ("auroc", "auprc", "f1", "skill")


# ------------------------------------------------------------------ one fold
def run_fold(i, a, data, labs, out_root):
    task = a.task
    pid = data["pids"][i]
    fd = os.path.join(out_root, f"fold{i:02d}_{P.short(pid)}")
    if os.path.exists(os.path.join(fd, "FOLD_DONE")) and not a.redo:
        print(f"[{task}] fold {i} ({P.short(pid)}) already done", flush=True)
        return
    os.makedirs(fd, exist_ok=True)
    t0 = time.time()
    ps = fold_split(data, labs, i)
    pre = P.Preprocessor().fit(data, ps["train"])
    S = {}
    for j, (sp, n) in enumerate([("train", a.n_train), ("val", a.n_val), ("test", a.n_test)]):
        rng = np.random.default_rng(np.random.SeedSequence([a.seed, 100 + i, j]))
        Xraw, mean, starts, who = sample_windows(data, labs, ps[sp], n, rng)
        S[sp] = dict(Xraw=Xraw, y=target_from_mean(mean, task), mean=mean, starts=starts, who=who,
                     order=rng.permutation(len(Xraw)))
    # training data: 50 % corrupted (augmentation); validation the same
    for sp in ["train", "val"]:
        Xc, _, _ = corrupt_fraction(S[sp]["Xraw"], TRAIN_RHO, None, pre, S[sp]["order"])
        S[sp]["X"] = pre.transform(Xc)
    ytr, yva = S["train"]["y"], S["val"]["y"]
    fallback = float(np.nanmedian(np.concatenate([data["grid"][p][:, TASKS[task]["channel"]] for p in ps["train"]])))

    models = []
    for e in range(max(1, a.ensemble)):
        tf.keras.utils.set_random_seed(int(a.seed + 1000 * e))
        m = build(task)
        tl = P.train_model(m, S["train"]["X"], ytr, S["val"]["X"], yva, batch=a.batch, epochs=a.epochs,
                           patience=a.patience, verbose=2 if a.verbose else 0)
        models.append((m, tl))
        print(f"[{task}] fold {i} model {e}: epochs={tl['epochs_run']} best={tl['best_epoch']} "
              f"val_loss={tl['best_val_loss']:.4f} {tl['train_seconds']:.0f}s", flush=True)
    main = models[0][0]

    # validation at rho = 0.5: thresholds and beta
    Xv = S["val"]["X"]
    pv = {"det": P.predict_deterministic(main, Xv)}
    mcv = mc_all(main, Xv, a.K, BETAS, seed=7000 + i)
    pv["mc_u0"], pv["uatt"] = mcv["mc_u0"][0], mcv["uatt"][0]
    pm = primary(task)
    sc_b = {b: score(task, yva, mcv[f"soft_{b}"][0], 0.5)[pm] for b in BETAS}
    beta = (max if higher_better(pm) else min)(sc_b, key=sc_b.get)
    pv["soft"] = mcv[f"soft_{beta}"][0]
    Xv_raw_c, _, _ = corrupt_fraction(S["val"]["Xraw"], TRAIN_RHO, None, pre, S["val"]["order"])
    pv["persist"] = persistence(Xv_raw_c, task, fallback)
    if len(models) > 1:
        pv["ens"] = np.mean([P.predict_deterministic(mm, Xv) for mm, _ in models], 0)
    thr = {k: (P.best_threshold(yva.astype(int), v) if TASKS[task]["kind"] == "cls" else None) for k, v in pv.items()}

    log = dict(task=task, fold=i, test_participant=P.short(pid), seed=a.seed, K=a.K, ensemble=len(models),
               split={k: [P.short(p) for p in v] for k, v in ps.items()},
               n={sp: int(len(S[sp]["y"])) for sp in S}, test_positive_rate=float(S["test"]["y"].mean())
               if TASKS[task]["kind"] == "cls" else None,
               beta_selected=beta, beta_val_scores=sc_b, thresholds=thr,
               train=[{k: v for k, v in tl.items() if k not in ("loss", "val_loss")} for _, tl in models],
               metrics={})
    yte = S["test"]["y"]
    for rho in RHOS:
        Xc_raw, flag, types = corrupt_fraction(S["test"]["Xraw"], rho, None, pre, S["test"]["order"])
        Xt = pre.transform(Xc_raw)
        pt = {"persist": persistence(Xc_raw, task, fallback), "det": P.predict_deterministic(main, Xt)}
        mct = mc_all(main, Xt, a.K, [beta], seed=9000 + i)
        pt["mc_u0"], pt["uatt"], pt["soft"] = mct["mc_u0"][0], mct["uatt"][0], mct[f"soft_{beta}"][0]
        var = {"mc_u0": mct["mc_u0"][1], "uatt": mct["uatt"][1], "soft": mct[f"soft_{beta}"][1]}
        if len(models) > 1:
            ens = np.stack([P.predict_deterministic(mm, Xt) for mm, _ in models], 0)
            pt["ens"], var["ens"] = ens.mean(0), ens.var(0, ddof=1)
        mrho = {}
        for k, v in pt.items():
            mrho[k] = score(task, yte, v, thr.get(k))
        if TASKS[task]["kind"] == "reg":
            base = mrho["persist"]["mae"]
            for k in mrho:
                mrho[k]["skill"] = 1.0 - mrho[k]["mae"] / base if base > 0 else np.nan
        log["metrics"][str(rho)] = mrho
        df = pd.DataFrame(dict(participant=S["test"]["who"], window_start=S["test"]["starts"], y=yte,
                               target_mean=S["test"]["mean"], corrupted=flag, corruption_type=types))
        for k, v in pt.items():
            df["pred_" + k] = v
        for k, v in var.items():
            df["var_" + k] = v
        df.to_csv(os.path.join(fd, f"preds_rho{rho:.2f}.csv"), index=False)
        print(f"[{task}] fold {i} ({P.short(pid)}) rho={rho:.2f} "
              + " ".join(f"{k}:{mrho[k][pm]:.4f}" for k in pt), flush=True)
    log["fold_seconds"] = time.time() - t0
    with open(os.path.join(fd, "fold_log.json"), "w") as f:
        json.dump(log, f, indent=1, default=float)
    open(os.path.join(fd, "FOLD_DONE"), "w").close()


def test_folds(data, labs):
    return [i for i, p in enumerate(data["pids"]) if len(labs[p][0]) >= MIN_TEST]


def cmd_run(a):
    data = P.load_data(csv=a.csv)
    labs = make_labels(data, a.task)
    out_root = os.path.join(P.RUNS_DIR, f"b_{a.task}")
    os.makedirs(out_root, exist_ok=True)
    folds = a.folds if a.folds else test_folds(data, labs)
    with open(os.path.join(out_root, "PROTOCOL_B.json"), "w") as f:
        json.dump(dict(created=time.strftime("%Y-%m-%d %H:%M:%S"), tensorflow=tf.__version__, task=a.task,
                       target=TASKS[a.task], min_lab=MIN_LAB, min_test=MIN_TEST, min_val=MIN_VAL, rhos=RHOS,
                       train_rho=TRAIN_RHO, betas=BETAS, seed=a.seed, K=a.K, ensemble=a.ensemble,
                       n_train=a.n_train, n_val=a.n_val, n_test=a.n_test, batch=a.batch, epochs=a.epochs,
                       patience=a.patience,
                       labelled_windows={P.short(p): int(len(labs[p][0])) for p in data["pids"]},
                       test_folds=[P.short(data["pids"][i]) for i in folds]), f, indent=1)
    for i in folds:
        run_fold(i, a, data, labs, out_root)
    print(f"[{a.task}] done; now: python pipeline_b.py aggregate --task {a.task}", flush=True)


def cmd_aggregate(a):
    from scipy.stats import wilcoxon
    out_root = os.path.join(P.RUNS_DIR, f"b_{a.task}")
    rows = []
    for fd in sorted(os.listdir(out_root)):
        p = os.path.join(out_root, fd, "fold_log.json")
        if not os.path.exists(p):
            continue
        lg = json.load(open(p))
        for rho, mm in lg["metrics"].items():
            for v, r in mm.items():
                rows.append(dict(fold=lg["fold"], test_participant=lg["test_participant"], n_test=lg["n"]["test"],
                                 rho=float(rho), variant=v, **r))
    df = pd.DataFrame(rows)
    df.to_csv(os.path.join(out_root, f"b_{a.task}_per_fold.csv"), index=False)
    mets = [c for c in df.columns if c not in ("fold", "test_participant", "n_test", "rho", "variant")]
    summ = df.groupby(["rho", "variant"])[mets].agg(["mean", "std", "median"])
    summ.to_csv(os.path.join(out_root, f"b_{a.task}_summary.csv"))
    pm = primary(a.task)
    prow = []
    for rho in sorted(df["rho"].unique()):
        w = df[df.rho == rho].pivot(index="fold", columns="variant", values=pm)
        for x, y in [("uatt", "det"), ("uatt", "mc_u0"), ("soft", "mc_u0"), ("mc_u0", "det"), ("uatt", "ens"),
                     ("det", "persist")]:
            if x not in w or y not in w:
                continue
            d = (w[x] - w[y]).dropna()
            better = int((d > 0).sum() if higher_better(pm) else (d < 0).sum())
            try:
                pv = float(wilcoxon(d).pvalue) if len(d) >= 5 and (d != 0).any() else np.nan
            except ValueError:
                pv = np.nan
            prow.append(dict(rho=rho, comparison=f"{x} - {y}", metric=pm, n_folds=len(d), mean_diff=d.mean(),
                             median_diff=d.median(), n_folds_first_better=better, wilcoxon_p=pv))
    pr = pd.DataFrame(prow)
    pr.to_csv(os.path.join(out_root, f"b_{a.task}_paired.csv"), index=False)
    # degradation: drop of the primary metric from rho=0 to rho=0.75, per fold
    w0 = df[df.rho == 0.0].pivot(index="fold", columns="variant", values=pm)
    w3 = df[df.rho == max(RHOS)].pivot(index="fold", columns="variant", values=pm)
    deg = (w3 - w0)
    deg.to_csv(os.path.join(out_root, f"b_{a.task}_degradation_per_fold.csv"))
    pd.set_option("display.width", 200)
    print(df.groupby(["rho", "variant"])[pm].mean().unstack().round(4).to_string())
    print("\nchange from rho=0 to rho=%.2f (mean over folds):" % max(RHOS))
    print(deg.mean().round(4).to_string())
    print()
    print(pr.round(4).to_string(index=False))


def cmd_smoke(a):
    a.n_train, a.n_val, a.n_test, a.epochs, a.patience, a.K = 600, 300, 300, 2, 1, 3
    data = P.load_data(csv=a.csv)
    labs = make_labels(data, a.task)
    folds = test_folds(data, labs)
    out_root = os.path.join(P.RUNS_DIR, f"smoke_b_{a.task}")
    os.makedirs(out_root, exist_ok=True)
    a.redo = True
    for i in (a.folds or folds[:1]):
        run_fold(i, a, data, labs, out_root)
    print("smoke ok", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["run", "aggregate", "smoke"])
    ap.add_argument("--task", choices=list(TASKS), required=True)
    ap.add_argument("--csv", default=P.CSV)
    ap.add_argument("--folds", type=int, nargs="*")
    ap.add_argument("--seed", type=int, default=11)
    ap.add_argument("--n_train", type=int, default=20000)
    ap.add_argument("--n_val", type=int, default=2000)
    ap.add_argument("--n_test", type=int, default=4000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--patience", type=int, default=10)
    ap.add_argument("--K", type=int, default=P.MC_K)
    ap.add_argument("--ensemble", type=int, default=0, help="0 = no ensemble; >= 2 = deep ensemble size")
    ap.add_argument("--redo", action="store_true")
    ap.add_argument("--verbose", action="store_true")
    a = ap.parse_args()
    {"run": cmd_run, "aggregate": cmd_aggregate, "smoke": cmd_smoke}[a.cmd](a)
