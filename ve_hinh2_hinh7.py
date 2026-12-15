#!/usr/bin/env python3
"""Redraw Figure 2 (detector architecture) and Figure 7 (Study 3 paired AUROC difference HYBRID - det).

Figure 7 is computed from runs_lifesnaps/hybrid_monitor/hybrid_per_seed.csv (output of hybrid_monitor.py,
unchanged); the plotted values are also written to figures_v25/fig7_source.csv.
Figure 2 is a schematic; its layer sizes were checked against pipeline.py (WIDTH=64, Conv1D k=3 and k=5,
BiGRU, DROPOUT=0.30, MC_K=10, T=60).

Usage (in the code folder):  python3 ve_hinh2_hinh7.py
Output: figures_v25/fig2.pdf, fig2.png, fig7.pdf, fig7.png, fig7_source.csv
"""
import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Rectangle

ROOT = os.path.dirname(os.path.abspath(__file__))
OUT = os.path.join(ROOT, "figures_v25")
CM = 1 / 2.54
plt.rcParams.update({
    "font.family": "sans-serif", "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
    "mathtext.fontset": "custom", "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
    "mathtext.bf": "Arial:bold", "mathtext.sf": "Arial",
    "font.size": 8, "axes.labelsize": 9, "xtick.labelsize": 8, "ytick.labelsize": 8, "legend.fontsize": 8,
    "axes.linewidth": 0.6, "xtick.major.width": 0.6, "ytick.major.width": 0.6,
    "pdf.fonttype": 42, "ps.fonttype": 42, "savefig.dpi": 600,
})
BLUE = "#0072B2"   # Okabe-Ito blue, readable in greyscale as a dark tone


def save(fig, name):
    fig.savefig(os.path.join(OUT, name + ".pdf"), bbox_inches="tight", pad_inches=0.02)
    fig.savefig(os.path.join(OUT, name + ".png"), bbox_inches="tight", pad_inches=0.02, dpi=600)
    plt.close(fig)


# ---------------------------------------------------------------- Figure 7
def fig7():
    df = pd.read_csv(os.path.join(ROOT, "runs_lifesnaps", "hybrid_monitor", "hybrid_per_seed.csv"))
    w = df.pivot_table(index=["seed", "test"], columns="detector", values="auroc").reset_index()
    w["diff"] = w["HYBRID"] - w["det"]
    tests = ["seen", "stuck", "drift", "spike", "floor"]
    labels = ["Seen\ncorruptions", "Stuck\nvalue", "Drift", "Spike", "Floor\nsaturation"]
    D = w.pivot(index="seed", columns="test", values="diff")[tests]
    seeds = list(D.index)
    assert seeds == [301, 302, 303, 304, 305], seeds
    m, lo, hi = D.mean(), D.min(), D.max()
    src = pd.DataFrame({"test": tests, "mean": m.values, "min": lo.values, "max": hi.values,
                        **{f"seed{s}": D.loc[s].values for s in seeds}})
    src.to_csv(os.path.join(OUT, "fig7_source.csv"), index=False, float_format="%.5f")

    x = np.arange(len(tests))
    fig, ax = plt.subplots(figsize=(14 * CM, 6.2 * CM))
    ax.axhline(0, color="black", lw=0.7, ls=(0, (1, 1.5)), zorder=1)
    for i, s in enumerate(seeds):
        ax.plot(x, D.loc[s].values, color="0.55", lw=0.7, ls="--", marker="o", ms=2.5, mfc="white",
                mew=0.6, zorder=2, label="Single seed (301–305)" if i == 0 else None)
    ax.errorbar(x, m.values, yerr=[m.values - lo.values, hi.values - m.values], color=BLUE, lw=1.8,
                marker="D", ms=5, capsize=3, capthick=1, elinewidth=1, zorder=3, label="Mean over seeds (min–max)")
    for xi, v, l, h in zip(x, m.values, lo.values, hi.values):
        y = h + 0.012 if v >= 0 else l - 0.012
        ax.text(xi, y, f"{v:+.3f}".replace("-", "−"), ha="center", va="bottom" if v >= 0 else "top",
                fontsize=8, color=BLUE, bbox=dict(fc="white", ec="none", pad=0.6))
    ax.set_xticks(x, labels)
    ax.set_xlim(-0.4, len(tests) - 0.6)
    ax.set_ylim(-0.08, 0.20)
    ax.set_ylabel("AUROC difference,\nHYBRID − det (–)")
    ax.yaxis.grid(True, color="0.88", lw=0.5)
    ax.set_axisbelow(True)
    for sp in ("top", "right"):
        ax.spines[sp].set_visible(False)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False, handlelength=2.4)
    save(fig, "fig7")
    return src


# ---------------------------------------------------------------- Figure 2
def fig2():
    W, H = 10.5, 15.4                     # cm, drawn at print size (0.62 textwidth)
    fig = plt.figure(figsize=(W * CM, H * CM))
    ax = fig.add_axes([0, 0, 1, 1]); ax.set_xlim(0, W); ax.set_ylim(0, H); ax.axis("off")
    LW = 0.9

    def box(x, y, w, h, title, lines, dashed=False):
        ax.add_patch(FancyBboxPatch((x, y), w, h, boxstyle="round,pad=0,rounding_size=0.15",
                                    fc="white", ec="black", lw=LW, ls=(0, (4, 2)) if dashed else "-", zorder=2))
        n = len(lines) + 1
        step = h / (n + 0.4)
        ax.text(x + w / 2, y + h - 0.7 * step, title, ha="center", va="center", fontsize=8.5,
                fontweight="bold", zorder=3)
        for i, t in enumerate(lines):
            ax.text(x + w / 2, y + h - (1.7 + i) * step, t, ha="center", va="center", fontsize=8, zorder=3)
        return dict(x=x, y=y, w=w, h=h)

    def arrow(p, q, dashed=False):
        ax.add_patch(FancyArrowPatch(p, q, arrowstyle="-|>", mutation_scale=7, lw=LW, color="black",
                                     ls=(0, (4, 2)) if dashed else "-", shrinkA=0, shrinkB=0, zorder=1))

    top = lambda b, f=0.5: (b["x"] + f * b["w"], b["y"] + b["h"])
    bot = lambda b, f=0.5: (b["x"] + f * b["w"], b["y"])
    L, R, CW, FW, G = 0.25, 5.45, 4.8, 9.0, 0.75     # left x, right x, column width, full width, full-box x
    b_in = box(G, 13.85, FW, 1.35, "Input window",
               [r"$\mathbf{X}=(\mathbf{x}_1,\ldots,\mathbf{x}_T)$, $T=60$",
                r"$\mathbf{x}_t\in\mathbb{R}^8$: 4 channels + 4 masks"])
    b_cnn = box(L, 11.95, CW, 1.45, "Convolutional branch",
                [r"2 × Conv1D, 64 filters", r"$k=3$ and $k=5$, ReLU + BN", r"$\mathbf{c}_t\in\mathbb{R}^{64}$"])
    b_gru = box(R, 11.95, CW, 1.45, "Recurrent branch",
                ["BiGRU, 64 units per direction", "BN", r"$\mathbf{q}_t\in\mathbb{R}^{128}$"])
    b_fus = box(G, 10.25, FW, 1.25, "Dropout and fusion",
                [r"dropout $\rho=0.3$ on each branch",
                 r"$\mathbf{z}_t=[\mathcal{D}(\mathbf{c}_t);\mathcal{D}(\mathbf{q}_t)]\in\mathbb{R}^{192}$"])
    ax.add_patch(Rectangle((0.08, 0.08), W - 0.16, 9.72, fc="none", ec="black", lw=0.7, ls=(0, (1, 1.5)), zorder=0))
    b_mc = box(G, 8.4, FW, 0.95, r"MC dropout, $K=10$ passes",
               [r"mean $\bar{\mathbf{z}}_t$ and variance $v_t$ of $\mathbf{z}_t^{(k)}$"], dashed=True)
    b_att = box(L, 6.65, CW, 1.2, "Additive attention",
                [r"$e_t=\mathbf{v}^{\top}\tanh(\mathbf{W}_a\bar{\mathbf{z}}_t+\mathbf{b}_a)$",
                 r"$\alpha_t=\mathrm{softmax}_t(e_t)$"])
    b_unc = box(R, 6.65, CW, 1.2, "Uncertainty",
                [r"$u_t$: min–max scaling of $v_t$", r"$u_t\in[0,1]$ within the window"], dashed=True)
    b_ua = box(G, 4.5, FW, 1.55, "U-Attention",
               [r"$\tilde{\alpha}_t\propto\alpha_t(1-u_t)$", r"(det and mc use $\alpha_t$)",
                r"$\mathbf{s}=\Sigma_t\,\tilde{\alpha}_t\bar{\mathbf{z}}_t$"], dashed=True)
    b_head = box(G, 2.75, FW, 1.25, "Output head",
                 [r"Dense 64, ReLU → dropout → sigmoid", r"window probability $p$"])
    b_det = box(L, 1.0, CW, 1.25, "Detector score",
                [r"det: $p$", r"mc, U-Attention: $\bar{p}$"])
    b_uf = box(R, 1.0, CW, 1.25, "Uncertainty features",
               [r"$\mathrm{Var}(p^{(k)})$, $H(\bar{p})$, $v_t$", "(used by UE)"], dashed=True)
    ax.text(W - 0.2, 0.32, "MC inference only (dropout on at test time)", ha="right", va="center",
            fontsize=7.5, style="italic")
    arrow(bot(b_in, 0.3), top(b_cnn)); arrow(bot(b_in, 0.7), top(b_gru))
    arrow(bot(b_cnn), top(b_fus, 0.35)); arrow(bot(b_gru), top(b_fus, 0.65))
    arrow(bot(b_fus), top(b_mc))
    arrow(bot(b_mc, 0.35), top(b_att)); arrow(bot(b_mc, 0.65), top(b_unc), dashed=True)
    arrow(bot(b_att), top(b_ua, 0.35)); arrow(bot(b_unc), top(b_ua, 0.65), dashed=True)
    arrow(bot(b_ua), top(b_head))
    arrow(bot(b_head, 0.35), top(b_det)); arrow(bot(b_head, 0.65), top(b_uf), dashed=True)
    save(fig, "fig2")


if __name__ == "__main__":
    os.makedirs(OUT, exist_ok=True)
    print(fig7().to_string(index=False, float_format="{:.4f}".format))
    fig2()
    print("Da ghi:", sorted(os.listdir(OUT)))
