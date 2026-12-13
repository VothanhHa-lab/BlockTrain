"""Vẽ hình và bảng so sánh các phương án sau khi chạy signed_gate.py.

  python ve_so_sanh.py --mode seeds      # đọc runs/signed_seeds/*/log.json
  python ve_so_sanh.py --mode lopo       # đọc runs/signed_lopo/*/log.json
Kết quả (trong runs/signed_<mode>/):
  so_sanh_<mode>.csv  : mean ± SD từng chỉ số, từng phương án
  so_sanh_<mode>.pdf/.png : (a) AUROC từng phương án, điểm = từng seed/fold, nối cặp;
                            (b) Brier; (c) gamma học được và gamma chọn trên validation
"""
import os, json, glob, argparse
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = os.path.dirname(os.path.abspath(__file__))
ORDER = [("det", "Mô hình gốc\n(tất định)"), ("gamma_0", "MC trung bình\n(u = 0)"),
         ("uatt_hard", "U-Attention cũ\n(suy luận)"), ("signed_sel", "Cổng có dấu\n(γ chọn val)"),
         ("e2e_u0_mc", "Đầu-cuối,\nkhông dùng u"), ("e2e_learn_mc", "Đầu-cuối,\nγ học được"),
         ("e2e_hard_mc", "Đầu-cuối,\nα(1−u)")]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["seeds", "lopo"], default="seeds")
    a = ap.parse_args()
    root = os.path.join(ROOT, "runs", f"signed_{a.mode}")
    logs = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(root, "*", "log.json")))]
    if not logs:
        raise SystemExit(f"Chưa có kết quả trong {root}")
    rows = []
    for lg in logs:
        for v, m in lg["metrics"].items():
            rows.append(dict(unit=lg["unit"], variant=v, **m))
    df = pd.DataFrame(rows)
    keep = [k for k, _ in ORDER if k in set(df.variant)]
    lab = dict(ORDER)
    mets = ["auroc", "auprc", "f1", "brier", "nll", "ece"]
    tab = df[df.variant.isin(keep)].groupby("variant")[mets].agg(["mean", "std"]).reindex(keep)
    out = pd.DataFrame({m: [f"{tab.loc[k, (m, 'mean')]:.4f} ± {tab.loc[k, (m, 'std')]:.4f}" for k in keep] for m in mets},
                       index=[lab[k].replace("\n", " ") for k in keep])
    out.index.name = f"phương án (n = {len(logs)} {'seed' if a.mode == 'seeds' else 'fold'})"
    out.to_csv(os.path.join(root, f"so_sanh_{a.mode}.csv"))
    print(out.to_string())

    plt.rcParams.update({"font.size": 10, "axes.linewidth": 1.2})
    fig, ax = plt.subplots(1, 3, figsize=(15, 4.6), gridspec_kw=dict(width_ratios=[3, 3, 1.4]))
    for j, (mtr, ttl) in enumerate([("auroc", "(a) AUROC trên tập test (cao hơn là tốt)"),
                                    ("brier", "(b) Brier score (thấp hơn là tốt)")]):
        w = df.pivot(index="unit", columns="variant", values=mtr)[keep]
        x = np.arange(len(keep))
        for _, r in w.iterrows():
            ax[j].plot(x, r.values, color="0.75", lw=0.8, zorder=1)
        ax[j].scatter(np.repeat(x, len(w)), w.values.T.ravel(), s=14, color="0.35", zorder=2)
        ax[j].errorbar(x, w.mean().values, yerr=w.std().values, fmt="s", color="black", ms=6, capsize=4, lw=1.5, zorder=3)
        ax[j].set_xticks(x); ax[j].set_xticklabels([lab[k] for k in keep], fontsize=8)
        ax[j].set_title(ttl, fontsize=10); ax[j].grid(axis="y", alpha=0.3)
    g_sel = [lg["gamma_selected"] for lg in logs]
    g_learn = [lg.get("e2e", {}).get("learn", {}).get("gamma", np.nan) for lg in logs]
    ax[2].scatter(np.zeros(len(g_sel)) + np.random.default_rng(0).uniform(-.08, .08, len(g_sel)), g_sel, color="0.3", s=18)
    ax[2].scatter(np.ones(len(g_learn)) + np.random.default_rng(1).uniform(-.08, .08, len(g_learn)), g_learn, color="black", marker="^", s=22)
    ax[2].axhline(0, color="0.5", lw=1, ls="--")
    ax[2].set_xticks([0, 1]); ax[2].set_xticklabels(["γ chọn\ntrên val", "γ học\nđầu-cuối"], fontsize=8)
    ax[2].set_title("(c) γ > 0: khuếch đại,\nγ < 0: triệt tiêu", fontsize=10); ax[2].set_xlim(-.5, 1.5)
    fig.suptitle(f"So sánh trên {len(logs)} {'seed mới' if a.mode == 'seeds' else 'fold LOPO'}; đường xám nối cùng một seed/fold",
                 fontsize=10)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(os.path.join(root, f"so_sanh_{a.mode}.{ext}"), dpi=300)
    print("Đã ghi:", os.path.join(root, f"so_sanh_{a.mode}.png"))


if __name__ == "__main__":
    main()
