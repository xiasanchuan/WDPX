#!/usr/bin/env python3
"""
Tables + figures for the IEEE Access version (run automatically at the end of run_v2.py).

  python analyze_v2.py --out paper_out
Writes paper_out/analysis_v2/: tables_v2.md, econ_v2.csv, fig1_price_v2.png, fig2_noise_v2.png,
fig3_alloc_v2.png, fig_struct.png, fig5_sb_v2.png, fig6_mip_v2.png

Conventions
  "efficient" allocation = best allocation found for (instance, kappa) by ANY method (two-phase,
  exclusion start, misspecified runs, MIP, GPU solvers, extra seeds/budgets).
  Prices are relative to it, structure statistics are computed on it.
  Interference L(A) is reported at kappa = 1 units:  f_kappa(A) = w(A) - kappa * L(A).
Sections
  1 main table (Table 1)       price, overstatement, structure ratios, unsold cells, HHI
  2 policy (Table 3)           ignore / exclude / model, crossover kappa
  3 who is displaced (Table 2) + noise floor (independent runs) + individual instability
  4 checks of Propositions 2 and 4, calibration statistics (P_b/|S_b|, soft neighbours)
  5 budget sensitivity, 6 market structure, 7 exact / MIQP, 8 scale, 9 SB with seeds, 10 dSB steps
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import Counter, defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from analyze_paper import Data, bnum, fmt, ms  # noqa: E402
from wdpx_common import load_ext, load_instance  # noqa: E402

# colour-blind-safe categorical order (Okabe-Ito), assigned in fixed order, never cycled
COL = ["#0072B2", "#E69F00", "#009E73", "#CC79A7", "#56B4E9", "#D55E00", "#000000"]
plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 11, "axes.labelsize": 12, "legend.fontsize": 9,
                     "xtick.labelsize": 10, "ytick.labelsize": 10, "lines.linewidth": 2,
                     "lines.markersize": 6, "axes.grid": True, "grid.alpha": 0.3})
KAPPAS = [0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0]
EXACT = ("gurobi", "cpsat", "gurobi_miqp")


# ============================================================================ instance cache
class Inst:
    """Instance-derived arrays and allocation statistics."""

    def __init__(self, inst_path, ext_path):
        inst = load_instance(inst_path)
        self.inst = inst
        self.w = inst["w"]
        self.N = N = len(self.w)
        self.M = M = inst["n_items_real"]
        ptr, items = inst["ptr"], inst["items"]
        self.bid_of = np.repeat(np.arange(N, dtype=np.int64), np.diff(ptr))
        self.items = items
        self.real = items < M
        self.size = np.bincount(self.bid_of[self.real], minlength=N).astype(float)
        z = np.load(ext_path, allow_pickle=False)
        self.perim = np.maximum(z["perim"].astype(float), 1.0)
        self.ext_meta = json.loads(str(z["meta"]))
        self.Cs1 = load_ext(ext_path, inst, 1.0, "border")["Cs"]

    def x(self, sel):
        x = np.zeros(self.N)
        x[np.asarray(sel, dtype=np.int64)] = 1.0
        return x

    def L1(self, sel):
        x = self.x(sel)
        return 0.5 * float(x @ (self.Cs1 @ x))

    def wsum(self, sel):
        return float(self.w[np.asarray(sel, dtype=np.int64)].sum())

    def r_b(self, sel):
        sel = np.asarray(sel, dtype=np.int64)
        return (self.Cs1 @ self.x(sel))[sel] / self.w[sel]

    def unsold(self, sel):
        m = np.zeros(self.N, bool)
        m[np.asarray(sel, dtype=np.int64)] = True
        cov = np.zeros(self.M, bool)
        cov[self.items[self.real & m[self.bid_of]]] = True
        return 1.0 - cov.mean()

    def bundle(self, sel):
        s = self.size[np.asarray(sel, dtype=np.int64)]
        return float(s.mean()) if len(s) else 0.0

    def hhi(self, sel):
        s = self.size[np.asarray(sel, dtype=np.int64)]
        if s.sum() <= 0:
            return 0.0
        sh = s / s.sum()
        return float(1e4 * (sh ** 2).sum())


def overlap(a, b):
    a, b = set(np.asarray(a).tolist()), set(np.asarray(b).tolist())
    return len(a & b) / max(1, len(a))


def raw_seed(r):
    m = re.search(r"_raw_r(\d+)", os.path.basename(r["_json"]))
    return int(m.group(1)) if m else 0


class D2:
    """Main result tree (paper_out) with per-(n, s, kappa) best allocations."""

    def __init__(self, out):
        self.D = D = Data(out)
        self.out = out
        for r in D.R:
            if r["method"].endswith("_raw"):
                r["seed"] = raw_seed(r)
        self._inst = {}
        self._best = {}

    def inst(self, n, s):
        if (n, s) not in self._inst:
            self._inst[(n, s)] = Inst(os.path.join(self.out, "inst", f"reg_{n}_s{s}.npz"),
                                      os.path.join(self.out, "ext", f"reg_{n}_s{s}_border.npz"))
        return self._inst[(n, s)]

    def best(self, n, s, k):
        """(obj, sel, method) of the best feasible result with a selection on disk."""
        key = (n, s, k)
        if key not in self._best:
            cand = sorted([r for r in self.D.find(n=n, s=s, form="border", kappa=k) if r["ok"]],
                          key=lambda r: -r["obj"])
            out = (None, None, None)
            for r in cand:
                sel = self.D.sel(r)
                if sel is not None:
                    out = (r["obj"], sel, r["method"])
                    break
            self._best[key] = out
        return self._best[key]

    def one(self, **kw):
        return self.D.one(**kw)


def econ_T(D, n):
    bud = [bnum(r["budget"]) for r in D.R if r["n"] == n and r["method"] == "ignore" and r["s"] >= 2]
    return max(set(bud), key=bud.count) if bud else None


# ============================================================================ 1-4 economics
def economics(X, A, L):
    D = X.D
    rows, per = [], defaultdict(dict)          # per[(n, s)][k] = dict of metrics
    for n in (10000, 100000):
        T = econ_T(D, n)
        if T is None:
            continue
        for s in range(1, 6):
            if not os.path.exists(os.path.join(X.out, "inst", f"reg_{n}_s{s}.npz")):
                continue
            I = None
            for k in KAPPAS:
                ri = D.one(n=n, s=s, form="border", kappa=k, method="ignore", budget=T)
                fb, sb, mb = X.best(n, s, k)
                if ri is None or fb is None:
                    continue
                si = D.sel(ri)
                if si is None:
                    continue
                I = I or X.inst(n, s)
                W0, L0 = I.wsum(si), I.L1(si)
                fn = W0 - k * L0
                ex = D.one(n=n, s=s, form="border", kappa=k, method="exclude", budget=T)
                rb = I.r_b(si)
                m = dict(price=100 * (fb - fn) / fb, rho=L0 / W0, W0=W0, V_over_W0=fb / W0,
                         naive_over_W0=fn / W0, overstate=100 * k * L0 / fn if fn > 0 else None,
                         winners=len(sb) / len(si), nominal=I.wsum(sb) / W0,
                         bundle=I.bundle(sb) / I.bundle(si), unsold_naive=100 * I.unsold(si),
                         unsold_eff=100 * I.unsold(sb), hhi_naive=I.hhi(si), hhi_eff=I.hhi(sb),
                         dropped=100 * (1 - overlap(si, sb)), unstable=100 * float((k * rb > 1).mean()),
                         L_eff=I.L1(sb), w_eff=I.wsum(sb), best_method=mb)
                if ex is not None:
                    m.update(ex_over_W0=ex["obj"] / W0, price_ex=100 * (fb - ex["obj"]) / fb,
                             unsold_ex=100 * I.unsold(D.sel(ex)) if D.sel(ex) is not None else None,
                             cross=(1 - ex["obj"] / W0) / (L0 / W0))
                drop = ~np.isin(si, sb)
                if drop.any() and (~drop).any():
                    wpi = I.w[si] / np.maximum(I.size[si], 1)
                    for nm, arr in (("bundle", I.size[si]), ("wpi", wpi), ("r", rb)):
                        m[f"drop_{nm}"], m[f"keep_{nm}"] = float(arr[drop].mean()), float(arr[~drop].mean())
                per[(n, s)][k] = m
        for k in KAPPAS:
            ms_ = [per[(n, s)][k] for s in range(1, 6) if k in per.get((n, s), {})]
            if not ms_:
                continue
            row = dict(N=n, kappa=k, n_inst=len(ms_))
            for key in sorted(set().union(*ms_) - {"best_method"}):
                vals = [m.get(key) for m in ms_ if m.get(key) is not None]
                row[key + "_mean"], row[key + "_sd"] = ms(vals)
            row["best_methods"] = dict(Counter(m["best_method"] for m in ms_))
            rows.append(row)
    if not rows:
        L.append("## Economics: no data\n")
        return per, rows
    with open(os.path.join(A, "econ_v2.csv"), "w", newline="") as fo:
        keys = sorted({k for r in rows for k in r})
        wr = csv.DictWriter(fo, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)
    g = lambda r, k, nd=2: fmt(r.get(k + "_mean"), r.get(k + "_sd"), nd)  # noqa: E731
    g1 = lambda r, k, nd=2: fmt(r.get(k + "_mean"), None, nd)            # noqa: E731

    L += ["## 1. Main table (Table 1): efficient = best found by any method", "",
          "| N | kappa | inst | price of ignoring % | overstatement % | winners eff/naive | "
          "nominal eff/naive | bundle eff/naive | unsold naive % | unsold eff % | HHI naive | HHI eff | "
          "rho | best found by |", "|" + "---|" * 14]
    for r in rows:
        L.append(f"| {r['N']} | {r['kappa']:g} | {r['n_inst']} | {g(r, 'price')} | {g1(r, 'overstate', 1)} | "
                 f"{g1(r, 'winners')} | {g1(r, 'nominal')} | {g1(r, 'bundle')} | {g1(r, 'unsold_naive', 1)} | "
                 f"{g1(r, 'unsold_eff', 1)} | {g1(r, 'hhi_naive', 1)} | {g1(r, 'hhi_eff', 1)} | "
                 f"{g(r, 'rho', 3)} | {r['best_methods']} |")
    L += ["", "HHI = Herfindahl-Hirschman index of cell shares among winners (x 1e4); each bidder wins "
              "at most one bid, so winners = operators.", ""]

    L += ["## 2. Policy rules (Table 3): price relative to the efficient allocation, %", "",
          "| N | kappa | ignore | exclude | w(A_ex)/W0 | crossover kappa (exclude beats ignore above) | "
          "unsold exclusion % |", "|---|---|---|---|---|---|---|"]
    for r in rows:
        L.append(f"| {r['N']} | {r['kappa']:g} | {g(r, 'price')} | {g(r, 'price_ex')} | {g(r, 'ex_over_W0', 3)} | "
                 f"{g(r, 'cross', 3)} | {g1(r, 'unsold_ex', 1)} |")
    L.append("")

    L += ["## 3. Who is displaced (Table 2, N = 1e5, efficient = best found)", "",
          "| kappa | displaced % | individually unstable % | bundle displaced / retained | "
          "value per cell displaced / retained | r_b displaced / retained |", "|---|---|---|---|---|---|"]
    for r in rows:
        if r["N"] != 100000 or r.get("drop_bundle_mean") is None:
            continue
        L.append(f"| {r['kappa']:g} | {g(r, 'dropped', 1)} | {g1(r, 'unstable', 1)} | "
                 + " | ".join(f"{r['drop_' + nm + '_mean']:.3g} / {r['keep_' + nm + '_mean']:.3g}"
                              for nm in ("bundle", "wpi", "r")) + " |")
    L.append("")
    return per, rows


def noise(X, L):
    """Run-to-run displacement between independent runs (seed 0 vs seed 1), N = 1e5."""
    D = X.D
    out = {}
    L += ["### 3b. Noise floor: share of winners that differ between two independent runs (%)", "",
          "| kappa | naive vs naive (CHILS seeds 0/1) | two-phase vs two-phase (seeds 0/1) | "
          "naive across kappas (seed 0, same problem) | displaced (naive vs efficient) |",
          "|---|---|---|---|---|"]
    n, T = 100000, 300
    nn, cross = [], []
    for s in range(1, 6):
        a0 = D.one(n=n, s=s, form="border", kappa=0.1, method="ignore", budget=T)
        a1 = [r for r in D.find(n=n, s=s, form="border", kappa=0.1, method="ignore", budget=T)
              if r["ok"] and r["seed"] == 1]
        if a0 and a1 and D.sel(a0) is not None and D.sel(a1[0]) is not None:
            nn.append(100 * (1 - overlap(D.sel(a0), D.sel(a1[0]))))
        sels = [D.sel(r) for k in KAPPAS for r in [D.one(n=n, s=s, form="border", kappa=k,
                                                           method="ignore", budget=T)] if r]
        sels = [x for x in sels if x is not None]
        for i in range(len(sels)):
            for j in range(i + 1, len(sels)):
                cross.append(100 * (1 - overlap(sels[i], sels[j])))
    for k in (0.1, 0.2, 0.3, 0.5):
        tt, dd = [], []
        for s in range(1, 6):
            r0 = [r for r in D.find(n=n, s=s, form="border", kappa=k, method="ignore_qils", budget=T)
                  if r["ok"] and r["seed"] == 0]
            r1 = [r for r in D.find(n=n, s=s, form="border", kappa=k, method="ignore_qils", budget=T)
                  if r["ok"] and r["seed"] == 1]
            if r0 and r1 and D.sel(r0[0]) is not None and D.sel(r1[0]) is not None:
                tt.append(100 * (1 - overlap(D.sel(r0[0]), D.sel(r1[0]))))
            ri = D.one(n=n, s=s, form="border", kappa=k, method="ignore", budget=T)
            fb, sb, _ = X.best(n, s, k)
            if ri is not None and sb is not None and D.sel(ri) is not None:
                dd.append(100 * (1 - overlap(D.sel(ri), sb)))
        out[k] = ms(tt)
        L.append(f"| {k:g} | {fmt(*ms(nn), nd=1)} | {fmt(*ms(tt), nd=1)} | {fmt(*ms(cross), nd=1)} | "
                 f"{fmt(*ms(dd), nd=1)} |")
    L += ["", "Two-phase vs two-phase is the noise floor for the displaced share at the same kappa. "
              "'Naive across kappas' compares seed-0 CHILS runs of the identical problem; ~0 means "
              "CHILS is effectively deterministic there.", ""]
    return out


def misspec_diagnostic(D, L):
    # Stored objective components also cover runs with no saved winner vector.
    L += ["### 4b. Proposition 4 diagnostic on heuristic allocations (N = 100000)", "",
          "| true kappa | factor | loss (%) | right side (%) | within right side |",
          "|---|---|---|---|---|"]
    agg = defaultdict(lambda: defaultdict(list))
    n = 100000

    def add(r, kt, fac):
        feasible = [x for x in D.find(n=n, s=r["s"], form="border", kappa=kt) if x["ok"]]
        if not feasible:
            return
        b = max(feasible, key=lambda x: x["obj"])
        score = r["obj_eval"] if fac else r["obj"]
        best = b["obj"]
        if score > best + 1e-6:
            raise ValueError("True-strength reference is dominated by " + r["inst"])
        exposure_diff = r["ext_loss"]/r["kappa"] - b["ext_loss"]/kt
        kh = r["kappa"] if fac else 0.0
        agg[kt][fac].append((100*(best-score)/best, 100*abs(kh-kt)*abs(exposure_diff)/best))

    for kt in (0.3, 0.5, 0.8):
        for seed in range(1,6):
            ri = D.one(n=n, s=seed, form="border", kappa=kt, method="ignore", budget=300, seed=0)
            if ri is not None:
                add(ri, kt, 0.0)
            if seed <= 3:
                for fac in (0.5, 0.75, 1.25, 1.5):
                    r = D.one(n=n, s=seed, form="border", kappa=round(kt*fac,6),
                              method=f"misspec_t{kt:g}", budget=300, seed=0)
                    if r is not None and r.get("obj_eval") is not None:
                        add(r, kt, fac)
    for kt in sorted(agg):
        for fac in sorted(agg[kt]):
            v = agg[kt][fac]
            loss, bnd = [x[0] for x in v], [x[1] for x in v]
            held = sum(x[0] <= x[1] + 1e-9 for x in v)
            L.append(f"| {kt:g} | {fac:g} | {fmt(*ms(loss), nd=3)} | {fmt(*ms(bnd), nd=3)} | {held}/{len(v)} |")
    L += ["", "This comparison uses heuristic allocations and excludes factor 1. "
              "It does not certify optimality.", ""]


def checks(X, per, L):
    D = X.D
    # Proposition 2: L(A_k) and w(A_k) non-increasing in k (exact for optimal allocations)
    L += ["## 4. Checks and calibration statistics", "", "### 4a. Proposition 2 on the best-found allocations", ""]
    nv, tot, worst = 0, 0, 0.0
    for (n, s), d in per.items():
        ks = sorted(d)
        for k1, k2 in zip(ks, ks[1:]):
            for key in ("L_eff", "w_eff"):
                tot += 1
                a, b = d[k1][key], d[k2][key]
                if b > a * (1 + 1e-9):
                    nv += 1
                    worst = max(worst, (b - a) / a)
    L += [f"{nv} violations of monotonicity out of {tot} adjacent-kappa comparisons "
          f"(largest relative violation {100 * worst:.3f}%).", ""]
    misspec_diagnostic(D, L)
    # calibration: P_b/|S_b| and soft neighbours
    L += ["### 4c. Calibration statistics (kappa ~ delta * P_b/|S_b|)", "",
          "| N | soft neighbours per bid | mean perimeter (all bids) | P/|S| naive winners mean | median | "
          "mean bundle naive winners | delta for kappa=0.2 | delta for kappa=0.5 |", "|---|---|---|---|---|---|---|---|"]
    for n in (10000, 100000):
        T = econ_T(D, n)
        if T is None:
            continue
        sn, pm, ratio, bund = [], [], [], []
        for s in range(1, 6):
            ri = D.one(n=n, s=s, form="border", kappa=0.5, method="ignore", budget=T)
            if ri is None or D.sel(ri) is None:
                continue
            I = X.inst(n, s)
            si = D.sel(ri)
            sn.append(I.ext_meta["soft_pairs_per_bid"])
            pm.append(I.ext_meta["mean_perimeter"])
            ratio.append(I.perim[si] / np.maximum(I.size[si], 1))
            bund.append(I.bundle(si))
        if not ratio:
            continue
        rr = np.concatenate(ratio)
        med = float(np.median(rr))
        L.append(f"| {n} | {np.mean(sn):.1f} | {np.mean(pm):.2f} | {rr.mean():.3f} | {med:.3f} | "
                 f"{np.mean(bund):.2f} | {0.2 / med:.3f} | {0.5 / med:.3f} |")
    L += ["", "delta = depth of the coordination zone in cell widths implied by kappa for the median "
              "naive winner.", ""]


def fig_main(per, rows, noise_floor, A):
    if not rows:
        return
    # Fig 1: price (left) and realized welfare relative to W0 (right)
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4))
    for i, n in enumerate((10000, 100000)):
        rs = [r for r in rows if r["N"] == n and r.get("price_mean") is not None]
        if rs:
            axs[0].errorbar([r["kappa"] for r in rs], [r["price_mean"] for r in rs],
                            yerr=[r["price_sd"] for r in rs], marker="o", capsize=3, color=COL[i],
                            label=f"N = {n:,}")
    axs[0].set_xlabel("interference strength κ")
    axs[0].set_ylabel("price of ignoring interference (%)")
    axs[0].legend()
    rs = [r for r in rows if r["N"] == 100000]
    if rs:
        ks = [r["kappa"] for r in rs]
        for j, (key, lab, mk) in enumerate((("V_over_W0", "efficient, V(κ)/W₀", "o"),
                                            ("naive_over_W0", "ignore (naive), 1 − ρκ", "s"),
                                            ("ex_over_W0", "exclude (no neighboring winners)", "^"))):
            ys = [r.get(key + "_mean") for r in rs]
            if all(y is None for y in ys):
                continue
            axs[1].errorbar(ks, [np.nan if y is None else y for y in ys],
                            yerr=[r.get(key + "_sd") or 0 for r in rs], marker=mk, capsize=3,
                            color=COL[j], label=lab)
        axs[1].set_xlabel("interference strength κ")
        axs[1].set_ylabel("realized welfare / W₀  (N = 100,000)")
        axs[1].set_ylim(bottom=0)
        axs[1].legend()
    fig.tight_layout()
    fig.savefig(os.path.join(A, "fig1_price_v2.png"), dpi=300)
    plt.close(fig)

    # Fig 2 (appendix): displaced share vs individual instability vs noise floor (N = 1e5)
    fig, ax = plt.subplots(figsize=(5.8, 4))
    rs = [r for r in rows if r["N"] == 100000 and r.get("dropped_mean") is not None]
    if rs:
        ks = [r["kappa"] for r in rs]
        ax.errorbar(ks, [r["dropped_mean"] for r in rs], yerr=[r["dropped_sd"] for r in rs], marker="o",
                    capsize=3, color=COL[0], label="displaced (naive vs efficient)")
        ax.plot(ks, [r["unstable_mean"] for r in rs], marker="s", color=COL[1],
                label="individually unstable ($\\kappa r_b>1$)")
        nk = sorted(k for k, v in noise_floor.items() if v[0] is not None)
        if nk:
            ax.errorbar(nk, [noise_floor[k][0] for k in nk], yerr=[noise_floor[k][1] for k in nk],
                        marker="^", capsize=3, color=COL[2], ls="--",
                        label="run-to-run variation")
    ax.set_xlabel("interference strength κ")
    ax.set_ylabel("share of naive winners (%)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(os.path.join(A, "fig2_noise_v2.png"), dpi=300)
    plt.close(fig)

    # Fig 3: structure of the efficient allocation
    fig, axs = plt.subplots(1, 3, figsize=(13, 3.9))
    for i, n in enumerate((10000, 100000)):
        rs = [r for r in rows if r["N"] == n]
        if not rs:
            continue
        ks = [r["kappa"] for r in rs]
        for ax, key in ((axs[0], "winners"), (axs[1], "nominal")):
            ax.errorbar(ks, [r.get(key + "_mean") for r in rs], yerr=[r.get(key + "_sd") or 0 for r in rs],
                        marker="o", capsize=3, color=COL[i], label=f"N = {n:,}")
        axs[2].plot(ks, [r.get("unsold_eff_mean") for r in rs], marker="o", color=COL[i],
                    label=f"efficient, N = {n:,}")
        axs[2].plot(ks, [r.get("unsold_naive_mean") for r in rs], marker="x", ls="--", color=COL[i],
                    label=f"naive, N = {n:,}")
    axs[0].set_ylabel("winners: efficient / naive")
    axs[1].set_ylabel("nominal value w(A): efficient / naive")
    axs[2].set_ylabel("unsold cells (%)")
    for ax in axs:
        ax.set_xlabel("interference strength κ")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(A, "fig3_alloc_v2.png"), dpi=300)
    plt.close(fig)


# ============================================================================ 5 budget
def budget(X, L):
    D = X.D
    n = 100000
    Ts = (75, 150, 300, 1200)
    L += ["## 5. Budget sensitivity (N = 1e5, instances 1-3)", "",
          "Ignore and the two-phase method run separately at each budget. Price: (max(f_two(T), f_naive(T)) - f_naive(T)) / max(...). "
          "Gap = two-phase at T vs best found by any method.", "",
          "| kappa | " + " | ".join(f"price @ {T:g} s" for T in Ts) + " | " +
          " | ".join(f"gap @ {T:g} s" for T in Ts) + " |", "|---|" + "---|" * (2 * len(Ts))]
    for k in (0.3, 0.5, 1.0):
        pr, gp = defaultdict(list), defaultdict(list)
        for s in (1, 2, 3):
            fb = D.best.get((n, s, "border", k))
            for T in Ts:
                ri = D.one(n=n, s=s, form="border", kappa=k, method="ignore", budget=T, seed=0)
                rt = D.one(n=n, s=s, form="border", kappa=k, method="ignore_qils", budget=T, seed=0)
                if ri and rt:
                    top = max(ri["obj"], rt["obj"])
                    pr[T].append(100 * (top - ri["obj"]) / top)
                    if fb:
                        gp[T].append(100 * (fb - rt["obj"]) / fb)
        L.append(f"| {k:g} | " + " | ".join(fmt(*ms(pr[T]), nd=2) for T in Ts) + " | " +
                 " | ".join(fmt(*ms(gp[T]), nd=3) for T in Ts) + " |")
    L.append("")


# ============================================================================ 6 market structure
def struct_label(v):
    """'M0.2_p0.85' -> legend label with the item-to-bid ratio M/N and the growth probability p."""
    m = re.match(r"M([\d.]+)_p([\d.]+)$", v)
    if not m:
        return v
    lab = f"$M/N={float(m.group(1)):g}$, $p={float(m.group(2)):g}$"
    return lab + (" (default)" if v == "M0.2_p0.85" else "")


def plot_struct(order, mean_curves, A):
    """mean_curves[v] = [(kappa, mean rho*kappa, mean price %)] sorted by kappa; writes fig_struct.png."""
    fig, axs = plt.subplots(1, 2, figsize=(10.5, 4))
    for i, v in enumerate(order[:len(COL)]):
        ks = [k for k, _, _ in mean_curves[v]]
        xs = [x for _, x, _ in mean_curves[v]]
        ps = [p for _, _, p in mean_curves[v]]
        axs[0].plot(ks, ps, marker="o", color=COL[i], label=struct_label(v))
        axs[1].plot(xs, ps, marker="o", color=COL[i], label=struct_label(v))
    axs[0].set_xlabel("interference strength κ")
    axs[1].set_xlabel("ρκ (border share of the naive allocation × κ)")
    for ax in axs:
        ax.set_ylabel("price of ignoring interference (%)")
        ax.legend(fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(A, "fig_struct.png"), dpi=300)
    plt.close(fig)


def structure(out, A, L):
    root = os.path.join(out, "struct")
    fns = glob.glob(os.path.join(root, "res", "*.json"))
    if not fns:
        return
    R = defaultdict(list)
    for fn in fns:
        try:
            r = json.load(open(fn))
        except Exception:
            continue
        if r.get("obj") is None or not r.get("feasible_cpu_check", True):
            continue
        r["_sel"] = fn[:-5] + "_sel.npz"
        R[r["inst"]].append(r)
    var_of = lambda tag: re.match(r"reg_\d+_s\d+_(.+)$", tag).group(1)  # noqa: E731
    res = defaultdict(lambda: defaultdict(list))        # var -> metric -> list
    curves = defaultdict(list)                          # var -> list of (rho*kappa, price) points
    for tag, rs in R.items():
        naive = [r for r in rs if r["method"] == "ignore"]
        if not naive or not os.path.exists(naive[0]["_sel"]):
            continue
        I = Inst(os.path.join(root, "inst", f"{tag}.npz"), os.path.join(root, "ext", f"{tag}_border.npz"))
        si = np.load(naive[0]["_sel"])["sel"]
        W0, L0 = I.wsum(si), I.L1(si)
        rho = L0 / W0
        v = var_of(tag)
        res[v]["rho"].append(rho)
        res[v]["bundle"].append(I.bundle(si))
        res[v]["unsold"].append(100 * I.unsold(si))
        for k in KAPPAS:
            fk = [r["obj"] for r in rs if r["method"] != "ignore" and float(r["kappa"]) == k]
            fn = W0 - k * L0
            if not fk:
                continue
            fb = max(fk + [fn])
            p = 100 * (fb - fn) / fb
            res[v][f"price_{k:g}"].append(p)
            ex = [r["obj"] for r in rs if r["method"] == "exclude" and float(r["kappa"]) == k]
            if ex:
                res[v][f"pex_{k:g}"].append(100 * (fb - ex[0]) / fb)
            curves[v].append((rho * k, p, k))
    if not res:
        return
    order = sorted(res, key=lambda v: (v != "M0.2_p0.85", v))
    L += ["## 6. Market structure (N = 1e4, 3 instances each; M = items/bid ratio, p = bundle growth "
          "probability; M0.2_p0.85 = paper default)", "",
          "| variant | rho | mean bundle naive | unsold naive % | " +
          " | ".join(f"price κ={k:g}" for k in KAPPAS) + " |", "|---|---|---|---|" + "---|" * len(KAPPAS)]
    for v in order:
        d = res[v]
        L.append(f"| {v} | {fmt(*ms(d['rho']), nd=3)} | {fmt(ms(d['bundle'])[0], nd=2)} | "
                 f"{fmt(ms(d['unsold'])[0], nd=1)} | " +
                 " | ".join(fmt(*ms(d.get(f'price_{k:g}', [])), nd=2) for k in KAPPAS) + " |")
    L += ["", "| variant | " + " | ".join(f"exclude κ={k:g}" for k in KAPPAS) + " |",
          "|---|" + "---|" * len(KAPPAS)]
    for v in order:
        L.append(f"| {v} | " + " | ".join(fmt(ms(res[v].get(f'pex_{k:g}', []))[0], nd=2) for k in KAPPAS) + " |")
    L.append("")
    mean_curves = {}
    for v in order:
        by_k = defaultdict(list)
        for x, p, k in curves[v]:
            by_k[k].append((x, p))
        mean_curves[v] = [(k, float(np.mean([x for x, _ in by_k[k]])), float(np.mean([p for _, p in by_k[k]])))
                          for k in sorted(by_k)]
    plot_struct(order, mean_curves, A)


# ============================================================================ 7 exact
def exact(X, L):
    D = X.D
    keys = sorted({(r["n"], r["kappa"]) for r in D.R if r["n"] <= 2000 and r["method"] in EXACT})
    if not keys:
        return
    L += ["## 7. Solution quality vs exact (gaps % relative to the proven optimum if any exact run is "
          "optimal, otherwise to the best upper bound of all exact runs)", "",
          "| N | kappa | inst | certified | mean time to optimum s | two-phase | exclusion start | "
          "best heuristic | naive | best known vs bound | Gurobi lin incumbent | Gurobi MIQP incumbent |",
          "|" + "---|" * 12]
    for n, k in keys:
        acc = defaultdict(list)
        insts = sorted({r["s"] for r in D.R if r["n"] == n and r["kappa"] == k and r["method"] in EXACT})
        ncert, topt = 0, []
        for s in insts:
            ex = [r for r in D.find(n=n, s=s, form="border", kappa=k) if r["method"] in EXACT]
            opt = [r for r in ex if r.get("optimal") and r.get("obj") is not None]
            if opt:
                ub = max(r["obj"] for r in opt)
                ncert += 1
                topt.append(min(r.get("time_total") or np.nan for r in opt))
            else:
                bnds = [r["bound"] for r in ex if r.get("bound") is not None and np.isfinite(r["bound"])]
                if not bnds:
                    continue
                ub = min(bnds)
            fb = D.best.get((n, s, "border", k))

            def gap(method):
                h = [x["obj"] for x in D.find(n=n, s=s, form="border", kappa=k, method=method) if x["ok"]]
                return 100 * (ub - max(h)) / ub if h else None
            heur = [gap(m) for m in ("ignore_qils", "exclude_qils")]
            for key, v in (("two", heur[0]), ("exq", heur[1]), ("naive", gap("ignore")),
                           ("lin", gap("gurobi")), ("miqp", gap("gurobi_miqp"))):
                if v is not None:
                    acc[key].append(v)
            hv = [v for v in heur if v is not None]
            if hv:
                acc["bestheur"].append(min(hv))
            if fb is not None:
                acc["known"].append(100 * (ub - fb) / ub)
        L.append(f"| {n} | {k:g} | {len(insts)} | {ncert}/{len(insts)} | {fmt(ms(topt)[0], nd=0)} | "
                 + " | ".join(fmt(*ms(acc[x]), nd=3) for x in ("two", "exq", "bestheur", "naive", "known",
                                                               "lin", "miqp")) + " |")
    L.append("")


def mip_fig(X, A):
    D = X.D
    rs = [r for r in D.R if r["method"] == "gurobi" and r["s"] == 1 and r["n"] >= 10000 and r["kappa"] > 0
          and r.get("traj")]
    if not rs:
        return
    rs.sort(key=lambda r: (r["n"], r["kappa"]))
    fig, axs = plt.subplots(1, len(rs), figsize=(4.3 * len(rs), 3.8), squeeze=False)
    for ax, r in zip(axs[0], rs):
        best = D.best[(r["n"], 1, "border", r["kappa"])]
        tr = np.array(r["traj"], dtype=float)
        ax.step(tr[:, 0], tr[:, 1] / best, where="post", color=COL[0], label="Gurobi incumbent")
        lo = min(0.6, float(np.min(tr[:, 1] / best)))
        note = None
        bt = np.array(r.get("bound_traj") or [], dtype=float)
        if bt.size:
            br = bt[:, 2] / best
            fin = np.isfinite(br)
            if fin.any() and br[fin].min() < 1.5:
                ax.plot(bt[fin, 0], br[fin], color=COL[1], label="Gurobi upper bound")
            else:
                note = "bound off scale" + (f" (≥ {br[fin].min():.2f}× best)" if fin.any() else "")
        else:
            note = "no bound within the time limit"
        for j, m in enumerate(("ignore", "ignore_qils")):
            h = [x for x in D.find(n=r["n"], s=1, form="border", kappa=r["kappa"], method=m) if x["ok"]]
            if h:
                ax.axhline(max(x["obj"] for x in h) / best, color=COL[2 + j], ls="--",
                           label="naive (CHILS)" if m == "ignore" else "two-phase")
        if note:
            ax.text(0.03, 0.04, note, transform=ax.transAxes, fontsize=8)
        ax.set_ylim(max(0.0, lo - 0.05), 1.5 if any(l.get_label() == "Gurobi upper bound"
                                                      for l in ax.get_lines()) else 1.05)
        ax.set_title(f"N = {r['n']:,}, κ = {r['kappa']:g}", fontsize=10)
        ax.set_xlabel("time (s)")
    axs[0][0].set_ylabel("objective / best known")
    axs[0][0].legend(fontsize=7, loc="center right")
    fig.tight_layout()
    fig.savefig(os.path.join(A, "fig6_mip_v2.png"), dpi=300)
    plt.close(fig)


# ============================================================================ 8 scale
def scale(X, L):
    D = X.D
    rs = [r for r in D.R if r["n"] >= 1000000 and r["ok"]]
    if not rs:
        return
    L += ["## 8. Scalability (N = 1e6)", "",
          "| kappa | method | budget s | f | vs naive % | winners | setup s |", "|---|---|---|---|---|---|---|"]
    for k in sorted({r["kappa"] for r in rs}):
        naive = [r for r in rs if r["kappa"] == k and r["method"] == "ignore"]
        f0 = max((r["obj"] for r in naive), default=None)
        for r in sorted([r for r in rs if r["kappa"] == k], key=lambda r: (r["method"], r["seed"])):
            g = None if f0 is None else 100 * (r["obj"] - f0) / f0
            L.append(f"| {k:g} | {r['method']} | {r['budget']} | {r['obj']:,.0f} | {fmt(g, nd=3)} | "
                     f"{r.get('n_sel')} | {fmt(r.get('setup_s'), nd=1)} |")
    L.append("")


# ============================================================================ 9 SB with seeds
SB_COLS = [("dsb_raw", "dSB raw"), ("sa_raw", "SA raw"), ("cpsat", "CP-SAT"), ("gurobi", "Gurobi"),
           ("dsb_qils", "dSB+ILS"), ("sa_qils", "SA+ILS"), ("ignore", "Naive (CHILS)"),
           ("ignore_qils", "Two-phase")]


def sb(X, A, L):
    D = X.D
    keys = sorted({(r["n"], r["kappa"]) for r in D.R if r["s"] == 1 and r["method"] in ("dsb_raw", "sa_raw")})
    if not keys:
        return
    for Tsel in (300.0, 60.0):
        L += [f"## 9. SB benchmark, instance 1, mean ± sd over seeds of the gap to best known (%); "
              f"heuristics / polish at {Tsel:g} s, Gurobi 1800 s, CP-SAT 600 s", "",
              "| N | kappa | " + " | ".join(lab for _, lab in SB_COLS) + " | seeds |",
              "|---|---|" + "---|" * (len(SB_COLS) + 1)]
        figdata = []
        for n, k in keys:
            best = D.best[(n, 1, "border", k)]
            cells, gm, nseed = [], {}, set()
            for m, _ in SB_COLS:
                rs = [r for r in D.find(n=n, s=1, form="border", kappa=k, method=m) if r["ok"]]
                if m not in ("dsb_raw", "sa_raw", "cpsat", "gurobi"):
                    rs = [r for r in rs if bnum(r["budget"]) == Tsel]
                g = [100 * (best - r["obj"]) / best for r in rs]
                nseed |= {r["seed"] for r in rs}
                mm, sd = ms(g)
                if m.endswith("_raw") and rs:
                    tt = ms([r.get("t_best_cfg") for r in rs])[0]
                    cells.append(fmt(mm, sd, 2) + f" ({tt:.1f} s)")
                else:
                    cells.append(fmt(mm, sd, 3))
                gm[m] = (mm, sd)
            figdata.append((n, k, gm))
            L.append(f"| {n:,} | {k:g} | " + " | ".join(cells) + f" | {len(nseed)} |")
        L.append("")
        if Tsel == 300.0:
            fig, axs = plt.subplots(1, len(figdata), figsize=(2.9 * len(figdata), 4), squeeze=False)
            for ax, (n, k, gm) in zip(axs[0], figdata):
                ms_ = [m for m, _ in SB_COLS if gm.get(m, (None,))[0] is not None]
                ax.bar(range(len(ms_)), [max(gm[m][0], 1e-3) for m in ms_],
                       yerr=[gm[m][1] or 0 for m in ms_], capsize=2,
                       color=[COL[5] if m.startswith("dsb") else COL[2] if m in ("ignore", "ignore_qils")
                              else COL[0] for m in ms_])
                ax.set_yscale("log")
                ax.set_xticks(range(len(ms_)))
                ax.set_xticklabels([dict(SB_COLS)[m] for m in ms_], rotation=60, fontsize=7, ha="right")
                ax.set_title(f"N = {n:,}, κ = {k:g}", fontsize=9)
            axs[0][0].set_ylabel("gap to best known (%)")
            fig.tight_layout()
            fig.savefig(os.path.join(A, "fig5_sb_v2.png"), dpi=300)
            plt.close(fig)


def steps(X, L):
    root = os.path.join(X.out, "steps", "res")
    fns = glob.glob(os.path.join(root, "*.json"))
    if not fns:
        return
    D = X.D
    L += ["## 10. dSB / SA with more steps (N = 1e5, instance 1; gap to best known %)", "",
          "| kappa | algo | steps (best config) | raw gap long | raw gap standard | polished gap long (300 s) | "
          "polished gap standard (300 s, seed 0) |", "|---|---|---|---|---|---|---|"]
    rs = []
    for fn in fns:
        try:
            r = json.load(open(fn))
        except Exception:
            continue
        rs.append(r)
    for k in sorted({float(r["kappa"]) for r in rs}):
        best = D.best[(100000, 1, "border", k)]
        for algo in ("dsb", "sa"):
            raw = [r for r in rs if float(r["kappa"]) == k and r["method"] == f"{algo}_raw"]
            pol = [r for r in rs if float(r["kappa"]) == k and r["method"] == f"{algo}_qils"]
            sraw = [r for r in D.find(n=100000, s=1, form="border", kappa=k, method=f"{algo}_raw")
                    if r["ok"] and r["seed"] == 0]
            spol = [r for r in D.find(n=100000, s=1, form="border", kappa=k, method=f"{algo}_qils", budget=300)
                    if r["ok"] and r["seed"] == 0]
            g = lambda xs: None if not xs else 100 * (best - max(x["obj"] for x in xs)) / best  # noqa: E731
            st = raw[0]["best_cfg"].get("steps") if raw else None
            L.append(f"| {k:g} | {algo} | {st} | {fmt(g(raw), nd=2)} | {fmt(g(sraw), nd=2)} | "
                     f"{fmt(g(pol), nd=3)} | {fmt(g(spol), nd=3)} |")
    L.append("")


# ============================================================================ 11 VCG payments
def vcg(out, L):
    fns = glob.glob(os.path.join(out, "vcg", "*.json"))
    R = []
    for fn in fns:
        try:
            r = json.load(open(fn))
        except Exception:
            continue
        if "rule" not in r or "vcg_revenue" not in r:
            continue
        r["_pay"] = fn[:-5] + "_pay.npz"
        r["var"] = "exact" if r["mode"] == "exact" else f"local d={r['d']} t={r['t_loc']:g}"
        R.append(r)
    if not R:
        return
    idx = {(r["inst"], r["kappa"], r["var"], r["rule"]): r for r in R}
    rules = ("ignore", "exclude", "model")

    def table(rows_sel, title, extra_cols=False):
        keys = sorted({(r["N"], r["kappa"], r["var"]) for r in rows_sel})
        L.extend([title, "",
                  "| N | kappa | method | rule | inst | winners | pay-as-bid / W0 | VCG revenue / W0 | "
                  "VCG / pay-as-bid | realized welfare / W0 | VCG revenue vs ignore rule | "
                  "p < imposed | IR viol. | local improvements" + (" | MIP not optimal" if extra_cols else "")
                  + " |", "|" + "---|" * (14 + int(extra_cols))])
        for n, k, var in keys:
            for rule in rules:
                acc, insts, flags = defaultdict(list), 0, Counter()
                for r in rows_sel:
                    if (r["N"], r["kappa"], r["var"], r["rule"]) != (n, k, var, rule):
                        continue
                    base = idx.get((r["inst"], k, var, "ignore"))
                    if base is None:
                        continue
                    W0 = base["payasbid"]
                    insts += 1
                    acc["win"].append(r["n_winners"])
                    acc["pab"].append(r["payasbid"] / W0)
                    acc["vcg"].append(r["vcg_revenue"] / W0)
                    acc["ratio"].append(r["vcg_over_payasbid"])
                    acc["wel"].append(r["welfare_true"] / W0)
                    if base["vcg_revenue"] > 0:
                        acc["vsign"].append(r["vcg_revenue"] / base["vcg_revenue"])
                    for f in ("n_below_imposed", "n_ir_violations", "n_local_improve", "n_not_optimal"):
                        flags[f] += r.get(f, 0) or 0
                if not insts:
                    continue
                L.append(f"| {n:,} | {k:g} | {var} | {rule} | {insts} | {fmt(ms(acc['win'])[0], nd=0)} | "
                         f"{fmt(*ms(acc['pab']), nd=3)} | {fmt(*ms(acc['vcg']), nd=3)} | {fmt(*ms(acc['ratio']), nd=3)} | "
                         f"{fmt(*ms(acc['wel']), nd=3)} | {fmt(*ms(acc['vsign']), nd=3)} | "
                         f"{flags['n_below_imposed']} | {flags['n_ir_violations']} | {flags['n_local_improve']}"
                         + (f" | {flags['n_not_optimal']}" if extra_cols else "") + " |")
        L.append("")

    L += ["## 11. VCG payments under the three allocation rules", "",
          "W0 = nominal value of the naive (ignore-rule) allocation of the same instance. Payments are "
          "computed under each rule's own welfare model; realized welfare is at the true kappa. "
          "'p < imposed' and 'IR viol.' count winners violating p_i >= interference imposed by i and "
          "u_i - p_i >= 0 (both hold exactly for optimal solutions). 'local improvements' = windows in "
          "which re-optimizing WITH bidder i beat the allocation (allocation not locally optimal).", ""]
    table([r for r in R if r["N"] >= 10000 and r["var"] == "local d=3 t=0.2"],
          "### 11a. Large instances (local window re-optimization, d = 3, 0.2 s)")
    table([r for r in R if r["mode"] == "exact"], "### 11b. Small instances, exact (Gurobi)", extra_cols=True)

    # validation: local estimate vs exact on identical allocations
    L += ["### 11c. Validation of the local estimate on the exact allocations (N <= 300)", "",
          "| N | kappa | rule | local variant | inst | revenue error local vs exact % | "
          "mean abs payment error / mean payment % | max abs payment error / mean payment % |",
          "|---|---|---|---|---|---|---|---|"]
    small_local = sorted({r["var"] for r in R if r["mode"] == "local" and r["N"] <= 2000})
    keys = sorted({(r["N"], r["kappa"], r["rule"], v) for r in R if r["mode"] == "exact" for v in small_local})
    for n, k, rule, lvar in keys:
        rev, mae, mx = [], [], []
        for r in R:
            if (r["N"], r["kappa"], r["rule"], r["mode"]) != (n, k, rule, "exact"):
                continue
            loc = idx.get((r["inst"], k, lvar, rule))
            if loc is None or not (os.path.exists(r["_pay"]) and os.path.exists(loc["_pay"])):
                continue
            if r["vcg_revenue"] > 0:
                rev.append(100 * (loc["vcg_revenue"] - r["vcg_revenue"]) / r["vcg_revenue"])
            pe, pl = np.load(r["_pay"]), np.load(loc["_pay"])
            de = dict(zip(pe["bid"].tolist(), pe["p"].tolist()))
            dl = dict(zip(pl["bid"].tolist(), pl["p"].tolist()))
            common = sorted(set(de) & set(dl))
            if not common:
                continue
            err = np.array([abs(dl[b] - de[b]) for b in common])
            mp = max(np.mean([abs(de[b]) for b in common]), 1e-12)
            mae.append(100 * err.mean() / mp)
            mx.append(100 * err.max() / mp)
        if rev or mae:
            L.append(f"| {n} | {k:g} | {rule} | {lvar} | {len(mae)} | {fmt(*ms(rev), nd=2)} | "
                     f"{fmt(*ms(mae), nd=2)} | {fmt(ms(mx)[0], nd=1)} |")
    L.append("")
    table([r for r in R if r["N"] == 10000 and r["kappa"] == 0.5 and r["mode"] == "local"],
          "### 11e. Window-size convergence of the local estimate (N = 1e4, kappa = 0.5, all variants)")

    # sensitivity of the local estimate (window radius, ILS time)
    sens = [r for r in R if r["N"] == 10000 and r["kappa"] == 0.5 and r["rule"] == "model"
            and r["mode"] == "local" and r["inst"].endswith("_s1")]
    if len(sens) > 1:
        ref = next((r for r in sens if r["var"] == "local d=3 t=0.2"), None)
        L += ["### 11d. Sensitivity of the local estimate (N = 1e4, instance 1, kappa = 0.5, model rule)", "",
              "| variant | VCG revenue | vs d=3, 0.2 s % | mean window size | time s |", "|---|---|---|---|---|"]
        for r in sorted(sens, key=lambda r: (r["d"], r["t_loc"])):
            rel = None if ref is None else 100 * (r["vcg_revenue"] - ref["vcg_revenue"]) / ref["vcg_revenue"]
            L.append(f"| {r['var']} | {r['vcg_revenue']:,.1f} | {fmt(rel, nd=3)} | {r['mean_cand']:.0f} | "
                     f"{r['time_total']:.0f} |")
        L.append("")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper_out")
    a = ap.parse_args()
    X = D2(a.out)
    A = os.path.join(a.out, "analysis_v2")
    os.makedirs(A, exist_ok=True)
    L = ["# WDP-X — tables for the IEEE Access version", "", f"{len(X.D.R)} result files (main tree).", ""]
    per, rows = economics(X, A, L)
    nf = noise(X, L)
    checks(X, per, L)
    fig_main(per, rows, nf, A)
    budget(X, L)
    structure(a.out, A, L)
    exact(X, L)
    mip_fig(X, A)
    scale(X, L)
    sb(X, A, L)
    steps(X, L)
    vcg(a.out, L)
    with open(os.path.join(A, "tables_v2.md"), "w") as fo:
        fo.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
