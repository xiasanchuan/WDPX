#!/usr/bin/env python3
"""
Tables + figures for the paper from paper_out/res (run automatically at the end of run_paper.py).

  python analyze_paper.py --out paper_out
Writes paper_out/analysis/: paper_tables.md, *.csv, fig1_price.png, fig2_theory.png,
fig3_alloc.png, fig4_map.png, fig5_sb.png, fig6_mip.png, fig7_misspec.png

Economics
  price of ignoring = (best known f - f(CHILS ignoring externalities)) / best known f
  allocation        = winners, nominal welfare w(S), unsold real items, overlap with naive winners
  theory            = for the naive allocation S, r_b = sum_{b' in S} c_bb'(kappa=1) / w_b.
                      Dropping b alone improves f iff kappa * r_b > 1, so
                      F(kappa) = share of naive winners with r_b > 1/kappa  (local instability)
                      kappa* = 1 / mean(r_b)
"""
import argparse
import csv
import glob
import json
import os
import re
from collections import defaultdict

import matplotlib
import numpy as np

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from wdpx_common import load_ext, load_instance  # noqa: E402

# One font for every figure, whatever the machine (DejaVu Sans ships with matplotlib).
plt.rcParams["font.family"] = "DejaVu Sans"
MISSPEC_COL = ["#0072B2", "#E69F00", "#009E73", "#CC79A7"]      # Okabe-Ito, as in analyze_v2
MISSPEC_STYLE = {"font.family": "DejaVu Sans", "font.size": 10, "axes.labelsize": 10,
                 "legend.fontsize": 10, "xtick.labelsize": 10, "ytick.labelsize": 10,
                 "lines.linewidth": 1.5, "lines.markersize": 6, "axes.grid": False}

LABEL = {"ignore": "CHILS (ignores externalities)", "ignore_qils": "Two-phase (CHILS -> GISP-ILS)",
         "greedy_qils": "Greedy -> GISP-ILS", "dsb_raw": "dSB (GPU, raw)", "sa_raw": "SA (GPU, raw)",
         "dsb_qils": "dSB -> GISP-ILS", "sa_qils": "SA -> GISP-ILS", "gurobi": "Gurobi",
         "cpsat": "CP-SAT"}
EXACT = ("gurobi", "cpsat", "gurobi_miqp")


def ms(xs):
    xs = [x for x in xs if x is not None and np.isfinite(x)]
    if not xs:
        return None, None
    return float(np.mean(xs)), (float(np.std(xs, ddof=1)) if len(xs) > 1 else 0.0)


def fmt(m, s=None, nd=2):
    if m is None:
        return "–"
    return f"{m:.{nd}f}" + (f" ± {s:.{nd}f}" if s is not None else "")


def bnum(b):
    try:
        return float(b)
    except (TypeError, ValueError):
        return -1.0


class Data:
    def __init__(self, out):
        self.out = out
        self.R = []
        for fn in glob.glob(os.path.join(out, "res", "*.json")):
            try:
                r = json.load(open(fn))
            except Exception:
                continue
            if "method" not in r or "kappa" not in r:
                continue
            m = re.match(r"reg_(\d+)_s(\d+)", r["inst"])
            if not m:
                continue
            r["n"], r["s"] = int(m.group(1)), int(m.group(2))
            r["form"] = r.get("ext_form", "border")
            r["seed"] = r.get("seed", 0)
            r["kappa"] = float(r["kappa"])
            r["_json"] = fn
            r["ok"] = r.get("obj") is not None and r.get("feasible_cpu_check", True)
            self.R.append(r)
        self.best = defaultdict(lambda: -np.inf)
        for r in self.R:
            if r["ok"]:
                k = (r["n"], r["s"], r["form"], r["kappa"])
                self.best[k] = max(self.best[k], r["obj"])
        self._inst, self._ext = {}, {}

    def sel(self, r):
        fn = r["_json"]
        if fn.endswith("_raw.json"):
            p = os.path.join(self.out, "work", os.path.basename(fn).replace("_raw.json", "_best.npz"))
        else:
            p = fn[:-5] + "_sel.npz"
        return np.load(p)["sel"] if os.path.exists(p) else None

    def inst(self, n, s):
        if (n, s) not in self._inst:
            self._inst[(n, s)] = load_instance(os.path.join(self.out, "inst", f"reg_{n}_s{s}.npz"))
        return self._inst[(n, s)]

    def ext1(self, n, s, form="border"):
        if (n, s, form) not in self._ext:
            p = os.path.join(self.out, "ext", f"reg_{n}_s{s}_border.npz")
            self._ext[(n, s, form)] = load_ext(p, self.inst(n, s), 1.0, form)["Cs"]
        return self._ext[(n, s, form)]

    def find(self, **kw):
        out = []
        for r in self.R:
            if all((bnum(r[k]) == bnum(v) if k == "budget" else r.get(k) == v) for k, v in kw.items()):
                out.append(r)
        return out

    def one(self, **kw):
        rs = [r for r in self.find(**kw) if r["ok"]]
        rs.sort(key=lambda r: r["seed"])
        return rs[0] if rs else None


def alloc_metrics(inst, sel):
    ptr, items, M = inst["ptr"], inst["items"], inst["n_items_real"]
    sizes, cov = [], np.zeros(M, bool)
    for b in sel:
        its = items[ptr[b]:ptr[b + 1]]
        its = its[its < M]
        cov[its] = True
        sizes.append(len(its))
    return dict(unsold=1.0 - cov.mean(), mean_bundle=float(np.mean(sizes)) if sizes else 0.0)


def overlap(a, b):
    a, b = set(np.asarray(a).tolist()), set(np.asarray(b).tolist())
    return len(a & b) / max(1, len(a))


# ============================================================================ economics
def econ(D, A, L):
    sizes = sorted({r["n"] for r in D.R if r["method"] == "ignore" and r["s"] >= 2 and r["form"] == "border"
                    and 10000 <= r["n"] < 1000000})
    if not sizes:
        L.append("## Economics: no multi-instance data yet\n")
        return {}
    rows, theory = [], {}
    for n in sizes:
        bud = [bnum(r["budget"]) for r in D.R if r["n"] == n and r["method"] == "ignore" and r["s"] >= 2]
        T = max(set(bud), key=bud.count)
        kappas = sorted({r["kappa"] for r in D.R if r["n"] == n and r["method"] == "ignore"
                         and bnum(r["budget"]) == T and r["form"] == "border" and r["kappa"] > 0})
        insts = sorted({r["s"] for r in D.R if r["n"] == n and r["method"] == "ignore" and bnum(r["budget"]) == T})
        # theory from the naive allocation of each instance
        rr = []
        for s in insts:
            ri = next((D.one(n=n, s=s, form="border", kappa=k, method="ignore", budget=T) for k in kappas
                       if D.one(n=n, s=s, form="border", kappa=k, method="ignore", budget=T)), None)
            if ri is None:
                continue
            sel = D.sel(ri)
            if sel is None:
                continue
            inst = D.inst(n, s)
            x = np.zeros(len(inst["w"]))
            x[sel] = 1.0
            P1 = D.ext1(n, s) @ x
            rr.append(P1[sel] / inst["w"][sel])
        if rr:
            r_all = np.concatenate(rr)
            theory[n] = dict(r=r_all, kstar=1.0 / r_all.mean(), r_mean=float(r_all.mean()),
                             r_med=float(np.median(r_all)))
        for k in kappas:
            acc = defaultdict(list)
            for s in insts:
                ri = D.one(n=n, s=s, form="border", kappa=k, method="ignore", budget=T)
                rt = D.one(n=n, s=s, form="border", kappa=k, method="ignore_qils", budget=T)
                if ri is None or rt is None:
                    continue
                best = D.best[(n, s, "border", k)]
                acc["price"].append(100 * (best - ri["obj"]) / best)
                acc["gain_two"].append(100 * (rt["obj"] - ri["obj"]) / ri["obj"])
                acc["winners_ratio"].append(rt["n_sel"] / ri["n_sel"])
                acc["welfare_ratio"].append(rt["welfare_w"] / ri["welfare_w"])
                acc["loss_ratio_naive"].append(ri["ext_loss"] / (k * ri["welfare_w"]))
                acc["naive_overstatement"].append(100 * ri["ext_loss"] / ri["obj"])
                si, st = D.sel(ri), D.sel(rt)
                if si is not None and st is not None:
                    inst = D.inst(n, s)
                    mi, mt = alloc_metrics(inst, si), alloc_metrics(inst, st)
                    acc["unsold_naive"].append(100 * mi["unsold"])
                    acc["unsold_two"].append(100 * mt["unsold"])
                    acc["bundle_naive"].append(mi["mean_bundle"])
                    acc["bundle_two"].append(mt["mean_bundle"])
                    acc["dropped"].append(100 * (1 - overlap(si, st)))
                    # who loses: naive winners that are not in the two-phase allocation
                    drop = ~np.isin(si, st)
                    ptr, items, M = inst["ptr"], inst["items"], inst["n_items_real"]
                    sz = np.array([int(np.sum(items[ptr[b]:ptr[b + 1]] < M)) for b in si])
                    wv = inst["w"][si]
                    xs = np.zeros(len(inst["w"]))
                    xs[si] = 1.0
                    rb = (D.ext1(n, s) @ xs)[si] / wv
                    if drop.any() and (~drop).any():
                        for nm, arr in (("bundle", sz.astype(float)), ("value", wv),
                                        ("wpi", wv / np.maximum(sz, 1)), ("r", rb)):
                            acc[f"drop_{nm}"].append(float(arr[drop].mean()))
                            acc[f"keep_{nm}"].append(float(arr[~drop].mean()))
            row = dict(N=n, kappa=k, T=T, n_inst=len(acc["price"]))
            for key, v in acc.items():
                row[key + "_mean"], row[key + "_sd"] = ms(v)
            if n in theory:
                row["pred_unstable"] = 100 * float((k * theory[n]["r"] > 1).mean())
            rows.append(row)
    keys = sorted({k for r in rows for k in r})
    with open(os.path.join(A, "econ.csv"), "w", newline="") as fo:
        wr = csv.DictWriter(fo, fieldnames=keys)
        wr.writeheader()
        wr.writerows(rows)

    L += ["## Economics: price of ignoring externalities (mean ± sd over instances)", ""]
    for n, t in theory.items():
        L.append(f"N={n}: naive allocation r_b = incident externality / value at kappa=1: mean "
                 f"{t['r_mean']:.3f}, median {t['r_med']:.3f}  ->  kappa* = 1/mean = {t['kstar']:.3f}")
    L += ["", "w(S) = sum of winning bids = auctioneer revenue under pay-as-bid; 'naive overstatement' = "
          "externality loss of the naive allocation relative to its realized welfare.",
          "", "| N | kappa | inst | price of ignoring % | naive overstatement % | winners two/naive | "
          "w(S) (pay-as-bid revenue) two/naive | unsold naive % | unsold two % | bundle naive | bundle two | "
          "naive winners dropped % | predicted unstable % | loss/(kappa w) naive |",
          "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for r in rows:
        g = lambda k, nd=2: fmt(r.get(k + "_mean"), r.get(k + "_sd"), nd)  # noqa: E731
        L.append(f"| {r['N']} | {r['kappa']:g} | {r['n_inst']} | {g('price', 3)} | {g('naive_overstatement')} | "
                 f"{g('winners_ratio', 3)} | {g('welfare_ratio', 3)} | {g('unsold_naive')} | "
                 f"{g('unsold_two')} | {g('bundle_naive')} | {g('bundle_two')} | {g('dropped')} | "
                 f"{fmt(r.get('pred_unstable'))} | {g('loss_ratio_naive', 3)} |")
    L += ["", "### Who loses: naive winners dropped vs kept by the two-phase allocation "
              "(mean over instances of group means)", "",
          "| N | kappa | bundle size dropped / kept | bid value dropped / kept | value per item dropped / kept | "
          "r_b dropped / kept |", "|---|---|---|---|---|---|"]
    for r in rows:
        if r.get("drop_bundle_mean") is None:
            continue
        L.append(f"| {r['N']} | {r['kappa']:g} | "
                 + " | ".join(f"{r['drop_' + nm + '_mean']:.3g} / {r['keep_' + nm + '_mean']:.3g}"
                              for nm in ("bundle", "value", "wpi", "r")) + " |")
    L.append("")

    # figures
    fig, ax = plt.subplots(figsize=(5.5, 4))
    for n in sizes:
        rs = [r for r in rows if r["N"] == n and r.get("price_mean") is not None]
        if not rs:
            continue
        ax.errorbar([r["kappa"] for r in rs], [r["price_mean"] for r in rs],
                    yerr=[r["price_sd"] for r in rs], marker="o", capsize=3, label=f"N = {n:,}")
    for n, t in theory.items():
        ax.axvline(t["kstar"], ls="--", lw=1, color="gray")
    ax.set_xlabel("externality strength κ")
    ax.set_ylabel("price of ignoring externalities (%)")
    ax.legend()
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(A, "fig1_price.png"), dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(5.5, 4))
    kg = np.linspace(0.05, 1.2, 200)
    for i, n in enumerate(sizes):
        rs = [r for r in rows if r["N"] == n and r.get("dropped_mean") is not None]
        if rs:
            ax.errorbar([r["kappa"] for r in rs], [r["dropped_mean"] for r in rs],
                        yerr=[r["dropped_sd"] for r in rs], marker="o", ls="", capsize=3, color=f"C{i}",
                        label=f"observed, N = {n:,}")
        if n in theory:
            ax.plot(kg, [100 * (k * theory[n]["r"] > 1).mean() for k in kg], color=f"C{i}",
                    label=f"predicted (single-drop instability), N = {n:,}")
    ax.set_xlabel("externality strength κ")
    ax.set_ylabel("naive winners not in the two-phase allocation (%)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(A, "fig2_theory.png"), dpi=200)
    plt.close(fig)

    fig, axs = plt.subplots(1, 3, figsize=(13, 3.8))
    for i, n in enumerate(sizes):
        rs = [r for r in rows if r["N"] == n]
        ks = [r["kappa"] for r in rs]
        for ax, key, lab in ((axs[0], "winners_ratio", "winners: two-phase / naive"),
                             (axs[1], "welfare_ratio", "nominal w(S): two-phase / naive")):
            ax.errorbar(ks, [r.get(key + "_mean") for r in rs], yerr=[r.get(key + "_sd") or 0 for r in rs],
                        marker="o", capsize=3, color=f"C{i}", label=f"N = {n:,}")
            ax.set_ylabel(lab)
        axs[2].plot(ks, [r.get("unsold_two_mean") for r in rs], marker="o", color=f"C{i}",
                    label=f"two-phase, N = {n:,}")
        axs[2].plot(ks, [r.get("unsold_naive_mean") for r in rs], marker="x", ls="--", color=f"C{i}",
                    label=f"naive, N = {n:,}")
    axs[2].set_ylabel("unsold items (%)")
    for ax in axs:
        ax.set_xlabel("κ")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(A, "fig3_alloc.png"), dpi=200)
    plt.close(fig)
    return theory


def alloc_map(D, A):
    n = min({r["n"] for r in D.R if r["s"] == 1 and r["n"] >= 10000 and r["method"] == "ignore"},
            default=None)
    if n is None:
        return
    ks = sorted({r["kappa"] for r in D.R if r["n"] == n and r["s"] == 1 and r["form"] == "border"
                 and r["method"] == "ignore_qils" and r["kappa"] >= 0.4})
    ks = [k for k in ks if k in (0.5, 1.0)] or ks[-2:]
    if not ks:
        return
    inst = D.inst(n, 1)
    M = inst["n_items_real"]
    Lg = int(np.ceil(np.sqrt(M)))
    ptr, items = inst["ptr"], inst["items"]
    rng = np.random.default_rng(0)
    perm = rng.permutation(len(inst["w"]))

    def grid(sel):
        g = np.full(Lg * Lg, np.nan)
        for b in sel:
            its = items[ptr[b]:ptr[b + 1]]
            g[its[its < M]] = perm[b] % 20
        return g.reshape(Lg, Lg)

    fig, axs = plt.subplots(len(ks), 2, figsize=(9, 4.5 * len(ks)), squeeze=False)
    cmap = plt.get_cmap("tab20").copy()
    cmap.set_bad("white")
    for i, k in enumerate(ks):
        for j, m in enumerate(("ignore", "ignore_qils")):
            rs = sorted([r for r in D.find(n=n, s=1, form="border", kappa=k, method=m) if r["ok"]],
                        key=lambda r: (-bnum(r["budget"]), r["seed"]))
            ax = axs[i][j]
            ax.set_xticks([])
            ax.set_yticks([])
            if not rs:
                continue
            sel = D.sel(rs[0])
            if sel is None:
                continue
            ax.imshow(np.ma.masked_invalid(grid(sel)), cmap=cmap, interpolation="nearest")
            unsold = 100 * alloc_metrics(inst, sel)["unsold"]
            ax.set_title(f"{LABEL[m].split(' (')[0]}, κ = {k:g}\n{len(sel)} winners, {unsold:.1f}% unsold, "
                         f"f = {rs[0]['obj']:,.0f}", fontsize=9)
    fig.tight_layout()
    fig.savefig(os.path.join(A, "fig4_map.png"), dpi=200)
    plt.close(fig)


# ============================================================================ misspecification
def plot_misspec(stats, A):
    """stats = [(true kappa, {factor: (mean loss %, sd)})]; writes fig7_misspec.png."""
    with plt.rc_context(MISSPEC_STYLE):
        fig, ax = plt.subplots(figsize=(5.5, 4))
        for i, (kt, d) in enumerate(stats):
            xs = sorted(d)
            ax.errorbar(xs, [d[f][0] for f in xs], yerr=[d[f][1] for f in xs], marker="o", capsize=3,
                        label=f"true κ = {kt:g}", color=MISSPEC_COL[i % len(MISSPEC_COL)])
        ax.set_xlabel("assumed κ / true κ  (0 = interference ignored)")
        ax.set_ylabel("welfare loss vs best known (%)")
        ax.set_yscale("symlog", linthresh=0.1)
        ax.grid(alpha=0.3)
        ax.legend()
        fig.tight_layout()
        fig.savefig(os.path.join(A, "fig7_misspec.png"), dpi=300)
        plt.close(fig)


def misspec(D, A, L):
    rs = [r for r in D.R if r["method"].startswith("misspec_t") and r["ok"] and r.get("obj_eval") is not None]
    if not rs:
        return
    kt_of = lambda r: float(r["method"][len("misspec_t"):])  # noqa: E731
    n = 100000
    out = []
    for kt in sorted({kt_of(r) for r in rs}):
        facs = defaultdict(list)
        for s in sorted({r["s"] for r in rs if kt_of(r) == kt}):
            mine = [r for r in rs if r["s"] == s and kt_of(r) == kt]
            best = max([D.best[(n, s, "border", kt)]] + [r["obj_eval"] for r in mine])
            ri = D.one(n=n, s=s, form="border", kappa=kt, method="ignore", budget=300)
            rt = D.one(n=n, s=s, form="border", kappa=kt, method="ignore_qils", budget=300)
            if ri:
                facs[0.0].append(100 * (best - ri["obj"]) / best)
            if rt:
                facs[1.0].append(100 * (best - rt["obj"]) / best)
            for r in mine:
                facs[round(r["kappa"] / kt, 3)].append(100 * (best - r["obj_eval"]) / best)
        out.append((kt, facs))
    allf = sorted({f for _, facs in out for f in facs})
    L += ["## Misspecified interference: solve with kappa_hat = factor x kappa, evaluate at the true kappa "
          "(welfare loss vs best known %, mean ± sd over instances; factor 0 = ignoring)", "",
          "| true kappa | " + " | ".join(f"factor {f:g}" for f in allf) + " |",
          "|---|" + "---|" * len(allf)]
    for kt, facs in out:
        L.append(f"| {kt:g} | " + " | ".join(fmt(*ms(facs.get(f, [])), nd=3) for f in allf) + " |")
    plot_misspec([(kt, {f: ms(facs[f]) for f in allf if facs.get(f)}) for kt, facs in out], A)
    L.append("")


# ============================================================================ quality vs exact
def exact(D, L):
    rs = [r for r in D.R if r["n"] <= 2000 and r["method"] in EXACT]
    if not rs:
        return
    L += ["## Solution quality vs exact (small instances)", "",
          "| N | kappa | inst | MIP optimal | MIP time s (mean) | two-phase gap to optimum/bound % | "
          "CHILS-ignoring gap % | bound gap of MIP incumbent % |", "|---|---|---|---|---|---|---|---|"]
    keys = sorted({(r["n"], r["kappa"]) for r in rs})
    for n, k in keys:
        acc = defaultdict(list)
        nopt = 0
        sub = [r for r in rs if r["n"] == n and r["kappa"] == k]
        for r in sub:
            ub = r["obj"] if r.get("optimal") else r.get("bound")
            nopt += bool(r.get("optimal"))
            acc["time"].append(r.get("time_total"))
            if r.get("obj") is not None and r.get("bound"):
                acc["mipgap"].append(100 * (r["bound"] - r["obj"]) / r["bound"])
            for m, key in (("ignore_qils", "two"), ("ignore", "ign")):
                h = [x for x in D.find(n=n, s=r["s"], form=r["form"], kappa=k, method=m) if x["ok"]]
                if h and ub:
                    acc[key].append(100 * (ub - max(x["obj"] for x in h)) / ub)
        L.append(f"| {n} | {k:g} | {len(sub)} | {nopt}/{len(sub)} | {fmt(ms(acc['time'])[0], nd=0)} | "
                 f"{fmt(*ms(acc['two']), nd=3)} | {fmt(*ms(acc['ign']), nd=3)} | {fmt(*ms(acc['mipgap']), nd=3)} |")
    L.append("")


# ============================================================================ ILS variants
def ils(D, L):
    rs = [r for r in D.R if r["method"].startswith("ils_m") and r["ok"]]
    if not rs:
        return
    best = defaultdict(float)
    for r in rs:
        best[r["kappa"]] = max(best[r["kappa"]], r["obj"])
    L += ["## GISP-ILS perturbation variants (f / best of all variants, mean ± sd over seeds)", "",
          "| variant | " + " | ".join(f"kappa {k:g}" for k in sorted(best)) + " | mean |",
          "|---|" + "---|" * (len(best) + 1)]
    labs = sorted({r["method"] for r in rs})
    score = {}
    for lab in labs:
        cells, allv = [], []
        for k in sorted(best):
            v = [100 * r["obj"] / best[k] for r in rs if r["method"] == lab and r["kappa"] == k]
            allv += v
            cells.append(fmt(*ms(v), nd=3))
        score[lab] = ms(allv)[0]
        L.append(f"| {lab} | " + " | ".join(cells) + f" | {fmt(score[lab], nd=3)} |")
    L += ["", f"selected variant (used by all two-phase / polish runs with --pert auto): "
              f"**{max(score, key=score.get)}**  (m = mode: 0 random insert, 1 local insert, "
              f"2 local destroy, 3 mix; k = vertices per perturbation)", ""]


# ============================================================================ robustness / scale
def robust(D, L):
    rs = [r for r in D.R if r["form"] == "flat"]
    if not rs:
        return
    L += ["## Robustness: externality form (N = 1e5)", "",
          "| form | kappa | inst | price of ignoring % | winners two/naive |", "|---|---|---|---|---|"]
    for form in ("border", "flat"):
        for k in sorted({r["kappa"] for r in rs}):
            pr, wr = [], []
            for s in sorted({r["s"] for r in rs}):
                ri = D.one(n=100000, s=s, form=form, kappa=k, method="ignore", budget=300)
                rt = D.one(n=100000, s=s, form=form, kappa=k, method="ignore_qils", budget=300)
                if ri and rt:
                    best = D.best[(100000, s, form, k)]
                    pr.append(100 * (best - ri["obj"]) / best)
                    wr.append(rt["n_sel"] / ri["n_sel"])
            L.append(f"| {form} | {k:g} | {len(pr)} | {fmt(*ms(pr), nd=3)} | {fmt(*ms(wr), nd=3)} |")
    L.append("")


def scale(D, L):
    rs = [r for r in D.R if r["n"] >= 1000000]
    if not rs:
        return
    L += ["## Scalability (N = 1e6)", "",
          "| kappa | method | budget s | f | winners | time s | setup s |", "|---|---|---|---|---|---|---|"]
    for r in sorted(rs, key=lambda r: (r["kappa"], r["method"])):
        L.append(f"| {r['kappa']:g} | {LABEL.get(r['method'], r['method'])} | {r['budget']} | "
                 f"{fmt(r.get('obj'), nd=0)} | {r.get('n_sel')} | {fmt(r.get('time_total'), nd=1)} | "
                 f"{fmt(r.get('setup_s'), nd=1)} |")
    L.append("")


# ============================================================================ SB benchmark
SB_ORDER = ["dsb_raw", "sa_raw", "cpsat", "gurobi", "dsb_qils", "sa_qils", "ignore", "ignore_qils"]


def sb(D, A, L):
    rs = [r for r in D.R if r["s"] == 1 and r["form"] == "border" and r["method"] in ("dsb_raw", "sa_raw")]
    if not rs:
        return
    keys = sorted({(r["n"], r["kappa"]) for r in rs})
    L += ["## Physics-inspired GPU solvers vs baselines (gap to best known %, instance s1)", "",
          "Raw dSB / SA times are those of the best single configuration (SB-favourable); "
          "polished runs get budget minus that time.", ""]
    verdict = []
    fig, axs = plt.subplots(1, len(keys), figsize=(3.2 * len(keys), 4), squeeze=False)
    for ki, (n, k) in enumerate(keys):
        best = D.best[(n, 1, "border", k)]
        Tmax = max([bnum(r["budget"]) for r in D.find(n=n, s=1, form="border", kappa=k, method="ignore")] + [-1])
        L += [f"### N = {n:,}, kappa = {k:g}" + (" (plain WDP)" if k == 0 else ""), "",
              "| method | budget s | f | gap to best % | time s |", "|---|---|---|---|---|"]
        gaps = {}
        for m in SB_ORDER:
            for r in sorted([x for x in D.find(n=n, s=1, form="border", kappa=k, method=m) if x["ok"]],
                            key=lambda x: bnum(x["budget"])):
                gap = 100 * (best - r["obj"]) / best
                L.append(f"| {LABEL[m]} | {r['budget']} | {r['obj']:,.1f} | {gap:.3f} | "
                         f"{fmt(r.get('time_total'), nd=1)} |")
                if m in ("dsb_raw", "sa_raw", "cpsat", "gurobi") or bnum(r["budget"]) == Tmax:
                    gaps[m] = gap
        L.append("")
        weak = [gaps[m] for m in ("sa_qils", "cpsat", "gurobi") if m in gaps]
        strong = [gaps[m] for m in ("ignore", "ignore_qils") if m in gaps]
        if "dsb_qils" in gaps:
            verdict.append((n, k, gaps["dsb_qils"], min(weak) if weak else None,
                            min(strong) if strong else None, gaps.get("dsb_raw"),
                            min([gaps[m] for m in ("sa_raw", "cpsat", "gurobi") if m in gaps] or [None])
                            if any(m in gaps for m in ("sa_raw", "cpsat", "gurobi")) else None))
        ax = axs[0][ki]
        ms_ = [m for m in SB_ORDER if m in gaps]
        ax.bar(range(len(ms_)), [max(gaps[m], 1e-3) for m in ms_],
               color=["C3" if m.startswith("dsb") else "C7" if m in ("ignore", "ignore_qils") else "C0" for m in ms_])
        ax.set_yscale("log")
        ax.set_xticks(range(len(ms_)))
        ax.set_xticklabels([m.replace("_", "\n") for m in ms_], fontsize=7)
        ax.set_title(f"N={n:,}, κ={k:g}", fontsize=9)
        ax.set_ylabel("gap to best known (%)" if ki == 0 else "")
        ax.grid(alpha=0.3, axis="y")
    fig.tight_layout()
    fig.savefig(os.path.join(A, "fig5_sb.png"), dpi=200)
    plt.close(fig)
    if verdict:
        L += ["### Does the conclusion depend on the baseline?", "",
              "| N | kappa | dSB→ILS gap % | best of {SA→ILS, CP-SAT, Gurobi} % | best of {CHILS, two-phase} % | "
              "dSB raw % | best of {SA raw, CP-SAT, Gurobi} % | SB-paper-style verdict | with strong baselines |",
              "|---|---|---|---|---|---|---|---|---|"]
        for n, k, d, wk, stg, draw, wraw in verdict:
            v1 = "–" if wk is None else ("dSB wins" if d < wk else "dSB loses")
            v2 = "–" if stg is None else ("dSB wins" if d < stg else "dSB loses")
            L.append(f"| {n:,} | {k:g} | {d:.3f} | {fmt(wk, nd=3)} | {fmt(stg, nd=3)} | {fmt(draw, nd=3)} | "
                     f"{fmt(wraw, nd=3)} | {v1} | {v2} |")
        L.append("")


def mip_fig(D, A):
    rs = [r for r in D.R if r["method"] == "gurobi" and r["s"] == 1 and r["n"] >= 10000 and r["kappa"] > 0
          and r.get("traj")]
    if not rs:
        return
    rs.sort(key=lambda r: (r["n"], r["kappa"]))
    fig, axs = plt.subplots(1, len(rs), figsize=(4.2 * len(rs), 3.6), squeeze=False)
    for ax, r in zip(axs[0], rs):
        tr = np.array(r["traj"])
        ax.step(tr[:, 0], tr[:, 1], where="post", label="Gurobi incumbent")
        if r.get("bound_traj"):
            bt = np.array(r["bound_traj"])
            ax.plot(bt[:, 0], bt[:, 2], label="Gurobi bound")
        for m, c in (("ignore", "C2"), ("ignore_qils", "C3")):
            h = [x for x in D.find(n=r["n"], s=1, form="border", kappa=r["kappa"], method=m) if x["ok"]]
            if h:
                ax.axhline(max(x["obj"] for x in h), color=c, ls="--", label=LABEL[m])
        top = max([np.max(tr[:, 1])] + [D.best[(r["n"], 1, "border", r["kappa"])]])
        ax.set_ylim(top * 0.8, top * 1.3)
        ax.set_title(f"N={r['n']:,}, κ={r['kappa']:g}", fontsize=9)
        ax.set_xlabel("time (s)")
        ax.grid(alpha=0.3)
    axs[0][0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(os.path.join(A, "fig6_mip.png"), dpi=200)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper_out")
    ap.add_argument("--pilot", default=None, help="unused; kept for a uniform call signature")
    a = ap.parse_args()
    D = Data(a.out)
    A = os.path.join(a.out, "analysis")
    os.makedirs(A, exist_ok=True)
    L = ["# WDP with spatial interference externalities — paper tables", "",
         f"{len(D.R)} result files.", ""]
    econ(D, A, L)
    alloc_map(D, A)
    misspec(D, A, L)
    exact(D, L)
    ils(D, L)
    robust(D, L)
    scale(D, L)
    sb(D, A, L)
    mip_fig(D, A)
    with open(os.path.join(A, "paper_tables.md"), "w") as fo:
        fo.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
