#!/usr/bin/env python3
"""
Tables for the RLS baseline (run_rls.py) and the certified-instance check:
  python analyze_rls.py --out paper_out
Writes paper_out/analysis_v2/rls_table.md with two sections.

1. RLS vs our methods.  Per (N, kappa), mean over instances, gaps in % of the best known objective
   of OUR runs (paper_out/res, i.e. without RLS; equal to the proven optimum where certified):
     two-phase  better of the naive- and exclusion-start two-phase runs at the RLS budget
     RLS        RLS at that budget (negative gap = RLS better than everything we found)
     RLS wins   instances where RLS beats our best known by more than 1e-6 relative
     price      price of ignoring interference as in Table 1, and re-measured with RLS included

2. Certified instances only (an exact run with optimal = true): gap of the two-phase method
   (better start, 60 s) to the proven optimum, mean and max, and how many are solved to optimality.
   This is the number quoted in the abstract ("within x% of the optimum on the instances that can
   be solved exactly").
"""
import argparse
import glob
import json
import os
from collections import defaultdict

import numpy as np

from analyze_paper import Data, bnum, fmt, ms

EXACT = ("gurobi", "cpsat", "gurobi_miqp")


def two_phase(D, n, s, k, T):
    v = [x["obj"] for x in D.R if x["ok"] and x["n"] == n and x["s"] == s and x["kappa"] == k
         and x["form"] == "border" and x["method"] in ("ignore_qils", "exclude_qils")
         and bnum(x["budget"]) == bnum(T) and x["seed"] == 0]
    return max(v) if v else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper_out")
    a = ap.parse_args()
    D = Data(a.out)
    R, NORES = [], []
    for fn in glob.glob(os.path.join(a.out, "res_rls", "*.json")):
        try:
            r = json.load(open(fn))
        except Exception:
            continue
        if "timed_out" not in r:
            continue        # first wrapper version: wrong parser (obj 0 or 1/scale), see check_rls.py
        n, s = (int(x) for x in r["inst"].replace("reg_", "").split("_s"))
        r.update(n=n, s=s, kappa=float(r["kappa"]))
        (R if r.get("obj") is not None else NORES).append(r)
    rls = {(r["n"], r["s"], r["kappa"]): r for r in R}
    groups = defaultdict(list)
    for r in R:
        groups[(r["n"], r["kappa"])].append(r)

    # ------------------------------------------------------------------ 1. RLS vs ours
    L = ["# RLS baseline (Liu et al., INFORMS J. Computing 2026) and certified-instance check", "",
         "## 1. RLS vs our methods", "",
         "Gaps in % of the best known objective of our runs (without RLS); negative = RLS better.", "",
         "| N | kappa | budget s | inst | two-phase (better start) | RLS | RLS wins | RLS time to best s | "
         "price of ignoring % | price incl. RLS % |", "|---|---|---|---|---|---|---|---|---|---|"]
    for (n, k) in sorted(groups):
        g2, gr, wins, tb, pr0, pr1 = [], [], 0, [], [], []
        T = None
        for r in sorted(groups[(n, k)], key=lambda r: r["s"]):
            best = D.best.get((n, r["s"], "border", k))
            if best is None or not np.isfinite(best):
                continue
            T = r["budget"]
            tp = two_phase(D, n, r["s"], k, T)
            if tp is not None:
                g2.append(100 * (best - tp) / abs(best))
            gr.append(100 * (best - r["obj"]) / abs(best))
            wins += r["obj"] > best * (1 + 1e-6)
            if r.get("t_best") is not None:
                tb.append(r["t_best"])
            nv = [x for x in D.R if x["ok"] and x["n"] == n and x["s"] == r["s"] and x["kappa"] == k
                  and x["form"] == "border" and x["method"] == "ignore" and x["seed"] == 0]
            if nv:
                fn_ = max(nv, key=lambda x: bnum(x["budget"]))["obj"]
                pr0.append(100 * (best - fn_) / best)
                b1 = max(best, r["obj"])
                pr1.append(100 * (b1 - fn_) / b1)
        if not gr:
            continue
        L.append(f"| {n:,} | {k:g} | {T:g} | {len(gr)} | {fmt(*ms(g2), nd=3)} | {fmt(*ms(gr), nd=3)} | "
                 f"{wins}/{len(gr)} | {fmt(ms(tb)[0], nd=0)} | {fmt(*ms(pr0), nd=2)} | {fmt(*ms(pr1), nd=2)} |")
    L.append("")

    # ------------------------------------------------------------------ 2. certified instances
    L += ["## 2. Certified instances: two-phase (better start, 60 s) vs the proven optimum", "",
          "| N | kappa | certified | two-phase optimal | mean gap % | max gap % | RLS mean gap % |",
          "|---|---|---|---|---|---|---|"]
    keys = sorted({(r["n"], r["kappa"]) for r in D.R if r["n"] <= 2000 and r["method"] in EXACT})
    allg = []
    for n, k in keys:
        insts = sorted({r["s"] for r in D.R if r["n"] == n and r["kappa"] == k and r["method"] in EXACT})
        g, gr, nopt, ncert = [], [], 0, 0
        for s in insts:
            opt = [r for r in D.find(n=n, s=s, form="border", kappa=k)
                   if r["method"] in EXACT and r.get("optimal") and r.get("obj") is not None]
            if not opt:
                continue
            ncert += 1
            ub = max(r["obj"] for r in opt)
            tp = two_phase(D, n, s, k, 60)
            if tp is None:
                continue
            gap = 100 * (ub - tp) / ub
            g.append(gap)
            nopt += gap < 1e-6
            if (n, s, k) in rls:
                gr.append(100 * (ub - rls[(n, s, k)]["obj"]) / ub)
        if not ncert:
            continue
        allg += g
        L.append(f"| {n} | {k:g} | {ncert}/{len(insts)} | {nopt}/{len(g)} | {fmt(ms(g)[0], nd=3)} | "
                 f"{fmt(max(g) if g else None, nd=3)} | {fmt(ms(gr)[0], nd=3)} |")
    if allg:
        L += ["", f"All certified instances: {len(allg)}, two-phase optimal in "
                  f"{sum(x < 1e-6 for x in allg)}, mean gap {np.mean(allg):.3f} %, max gap {max(allg):.3f} %."]

    # ------------------------------------------------------------------ 3. runs without a result
    # a run counts as 'without result' only if RLS was stopped at its time limit (T + grace) or its
    # memory limit before finishing turn 1; anything else (crash) is listed separately
    def limit_stop(r):
        return r.get("stop_reason") in ("time", "mem") or (r.get("timed_out") and "stop_reason" not in r)

    early = [r for r in NORES if not limit_stop(r)]
    NORES = [r for r in NORES if limit_stop(r)]
    L += ["", "## 3. RLS runs without a result (turn 1 not finished by the time or memory limit)", "",
          "wall = time RLS had been running when it was stopped (from res_rls/*.json, field wall_rls); "
          "limit = T + max(60 s, T/2) wall clock; resident-memory limit per run in field mem_gb "
          "(peak in peak_rss_gb).", "",
          "| N | kappa | budget s | runs without result | runs with result | wall min s | wall max s | "
          "wall min / budget |", "|---|---|---|---|---|---|---|---|"]
    ng = defaultdict(list)
    for r in NORES:
        ng[(r["n"], r["kappa"], r["budget"])].append(r)
    for (n, k, T) in sorted(ng):
        w = [r.get("wall_rls") for r in ng[(n, k, T)] if r.get("wall_rls") is not None]
        nres = len([r for r in R if r["n"] == n and r["kappa"] == k])
        L.append(f"| {n:,} | {k:g} | {T:g} | {len(ng[(n, k, T)])} | {nres} | {fmt(min(w) if w else None, nd=0)} | "
                 f"{fmt(max(w) if w else None, nd=0)} | {fmt(min(w) / T if w else None, nd=1)} |")
    if NORES:
        w = [r["wall_rls"] for r in NORES if r.get("wall_rls") is not None]
        L += ["", f"Total: {len(NORES)} runs without result; shortest running time before stop "
                  f"{min(w):.0f} s" if w else f"Total: {len(NORES)} runs without result."]
    else:
        L += ["", "None."]
    if early:
        L += ["", "Crashed (not counted; rerun them - see check_rls.py): " +
              ", ".join(f"N={r['n']:,} s{r['s']} kappa={r['kappa']:g} ({(r.get('wall_rls') or 0):.0f} s)"
                        for r in sorted(early, key=lambda r: (r['n'], r['s'], r['kappa'])))]
    A = os.path.join(a.out, "analysis_v2")
    os.makedirs(A, exist_ok=True)
    with open(os.path.join(A, "rls_table.md"), "w") as fo:
        fo.write("\n".join(L) + "\n")
    print("\n".join(L))


if __name__ == "__main__":
    main()
