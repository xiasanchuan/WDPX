#!/usr/bin/env python3
"""
Redraws the allocation maps (Fig. 3 of the paper) and the SB benchmark (Fig. 7 of the paper) for
the IEEE Access version from the existing results; no new runs.

  python make_figs_v3.py --out paper_out
Writes paper_out/analysis_v2/fig4_map_v3.png and fig5_sb_v3.png.

Fig. 4: one row, four panels on instance reg_10000_s1: naive allocation (independent of kappa),
        efficient allocation (best found by any method) at kappa = 0.5 and 1, exclusion allocation.
Fig. 5: 3 x 3 panels (rows N, columns kappa), common log axis; a gap of exactly 0 is drawn as a
        marker labelled "0" at the bottom of the axis, a missing method as "n/a".
"""
import argparse
import os

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402

from analyze_paper import bnum, ms  # noqa: E402
from analyze_v2 import D2, SB_COLS, econ_T  # noqa: E402


def fig4(X, A, n=10000, s=1):
    D = X.D
    T = econ_T(D, n)
    I = X.inst(n, s)
    ri = D.one(n=n, s=s, form="border", kappa=0.5, method="ignore", budget=T)
    rx = D.one(n=n, s=s, form="border", kappa=0.5, method="exclude", budget=T)
    s_naive, s_ex = D.sel(ri), D.sel(rx)
    _, s_05, _ = X.best(n, s, 0.5)
    _, s_10, _ = X.best(n, s, 1.0)
    W0 = I.wsum(s_naive)

    def f(sel, k):
        return (I.wsum(sel) - k * I.L1(sel)) / W0

    inst = I.inst
    M = inst["n_items_real"]
    Lg = int(np.ceil(np.sqrt(M)))
    ptr, items = inst["ptr"], inst["items"]
    perm = np.random.default_rng(0).permutation(len(inst["w"]))

    def grid(sel):
        g = np.full(Lg * Lg, np.nan)
        for b in sel:
            its = items[ptr[b]:ptr[b + 1]]
            g[its[its < M]] = perm[b] % 20
        return g.reshape(Lg, Lg)

    panels = [("(a) Naive (ignore)", s_naive, f"welfare/$W_0$: {f(s_naive, 0.5):.2f} ($\\kappa$=0.5), "
               f"{f(s_naive, 1.0):.2f} ($\\kappa$=1)"),
              ("(b) Efficient, $\\kappa$ = 0.5", s_05, f"welfare/$W_0$: {f(s_05, 0.5):.2f}"),
              ("(c) Efficient, $\\kappa$ = 1", s_10, f"welfare/$W_0$: {f(s_10, 1.0):.2f}"),
              ("(d) Exclusion", s_ex, f"welfare/$W_0$: {f(s_ex, 0.0):.2f} (any $\\kappa$)")]
    fig, axs = plt.subplots(1, 4, figsize=(12, 3.9))
    cmap = plt.get_cmap("tab20").copy()
    cmap.set_bad("white")
    for ax, (title, sel, wl) in zip(axs, panels):
        ax.imshow(np.ma.masked_invalid(grid(sel)), cmap=cmap, interpolation="nearest")
        ax.set_xticks([])
        ax.set_yticks([])
        ax.grid(False)
        ax.set_title(f"{title}\n{len(sel)} winners, {100 * I.unsold(sel):.1f}% unsold\n{wl}", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(A, "fig4_map_v3.png"), dpi=300, bbox_inches="tight", pad_inches=0.05)
    plt.close(fig)


def fig5(X, A, Tsel=300.0):
    D = X.D
    keys = sorted({(r["n"], r["kappa"]) for r in D.R if r["s"] == 1 and r["method"] in ("dsb_raw", "sa_raw")})
    data = {}
    for n, k in keys:
        best = D.best[(n, 1, "border", k)]
        gm = {}
        for m, _ in SB_COLS:
            rs = [r for r in D.find(n=n, s=1, form="border", kappa=k, method=m) if r["ok"]]
            if m not in ("dsb_raw", "sa_raw", "cpsat", "gurobi"):
                rs = [r for r in rs if bnum(r["budget"]) == Tsel]
            if rs:
                gm[m] = ms([100 * (best - r["obj"]) / best for r in rs])
        data[(n, k)] = gm
    plot_sb(data, sorted({n for n, _ in keys}), sorted({k for _, k in keys}), A)


def plot_sb(data, ns, ks, A):
    """data[(n, kappa)][method] = (mean gap %, sd); writes fig5_sb_v3.png."""
    group = {"dsb_raw": 0, "sa_raw": 0, "cpsat": 1, "gurobi": 1, "dsb_qils": 2, "sa_qils": 2,
             "ignore": 3, "ignore_qils": 3}
    gcol = ["#F4B183", "#0072B2", "#D55E00", "#009E73"]
    glab = ["GPU raw", "General-purpose", "GPU + GISP-ILS", "Problem-specific"]
    lo, hi = 1e-2, 60.0
    zero_tol = 1e-6
    fig, axs = plt.subplots(len(ns), len(ks), figsize=(7.16, 2.2 * len(ns) + 0.6), sharey=True,
                            squeeze=False)
    xs = np.arange(len(SB_COLS))
    for i, n in enumerate(ns):
        for j, k in enumerate(ks):
            ax = axs[i][j]
            gm = data.get((n, k), {})
            for x, (m, _) in zip(xs, SB_COLS):
                c = gcol[group[m]]
                if m not in gm or gm[m][0] is None:
                    ax.text(x, lo * 1.25, "n/a", ha="center", va="bottom", fontsize=5.5, rotation=90,
                            color="0.4")
                    continue
                mu, sd = gm[m][0], gm[m][1] or 0.0
                if mu <= zero_tol:
                    ax.plot([x], [lo * 1.25], marker="v", color=c, ms=5, clip_on=False)
                    ax.text(x, lo * 1.9, "0", ha="center", va="bottom", fontsize=6)
                    continue
                ax.bar(x, mu, color=c, width=0.75)
                if sd > 0:
                    ax.errorbar(x, mu, yerr=[[max(0.0, min(sd, mu - lo * 1.01))], [sd]], color="k", lw=0.7,
                                capsize=1.5)
            ax.set_yscale("log")
            ax.set_ylim(lo, hi)
            ax.set_xticks(xs)
            if i == len(ns) - 1:
                ax.set_xticklabels([lab for _, lab in SB_COLS], rotation=65, ha="right", fontsize=6)
            else:
                ax.set_xticklabels([])
            ax.tick_params(axis="y", labelsize=6.5)
            ax.set_title(f"N = {n:,}, $\\kappa$ = {k:g}", fontsize=7.5)
            ax.grid(True, axis="y", alpha=0.3)
            ax.grid(False, axis="x")
        axs[i][0].set_ylabel("gap to best known (%)", fontsize=7)
    fig.legend(handles=[Patch(color=c, label=l) for c, l in zip(gcol, glab)], loc="upper center",
               ncol=4, fontsize=7, frameon=False)
    fig.tight_layout(rect=(0, 0, 1, 0.96))
    fig.savefig(os.path.join(A, "fig5_sb_v3.png"), dpi=300)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper_out")
    a = ap.parse_args()
    X = D2(a.out)
    A = os.path.join(a.out, "analysis_v2")
    os.makedirs(A, exist_ok=True)
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 8, "axes.grid": False})
    fig4(X, A)
    fig5(X, A)
    print("wrote", os.path.join(A, "fig4_map_v3.png"), "and", os.path.join(A, "fig5_sb_v3.png"))


if __name__ == "__main__":
    main()
