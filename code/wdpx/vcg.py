#!/usr/bin/env python3
"""
VCG (Clarke pivot) payments for winner determination with interference externalities.

Valuations.  Bidder i winning bid b in allocation A has value
    u_i(A) = w_b - kappa * (w_b / P_b) * sum_{b' in A} n_bb'          (interference it bears)
losers have value 0, and sum_i u_i(A) = f_kappa(A).  Each bidder wins at most one bid (XOR).
VCG payment of winner i:   p_i = V(-i) - ( f(A) - u_i(A) ),   V(-i) = best welfare without bidder i.
p_i >= interference that i imposes on the other winners (removing i alone is feasible for -i), and
u_i - p_i = f(A) - V(-i) >= 0 (individual rationality).

Three allocation rules (the mechanism's model of welfare; bids are the same):
  --rule model    welfare f_kappa (interference-aware winner determination)
  --rule ignore   welfare w(A) (plain WDP; interference ignored by the mechanism)
  --rule exclude  welfare w(A) s.t. no two neighbouring licences of different bidders
Payments are computed under the rule's own model; the realized welfare at the true kappa is
reported for every rule.

Modes
  --mode exact   (small N) A and every V(-i) solved by Gurobi (A is computed here, not read).
                 Writes the allocation to <out>_alloc.npz so that the local mode can be validated
                 on exactly the same allocation.
  --mode local   (large N) A is read from --alloc. V(-i) is estimated by re-optimizing a window:
                 bids whose cells all lie within Chebyshev distance d of i's licence are free,
                 all other winners stay fixed; the window problem (a small GISP with adjusted
                 weights) is solved by descent + GISP-ILS for t_loc seconds. V(-i) is then a
                 lower bound -> payments are (slightly) underestimated. As a diagnostic the same
                 window is re-optimized WITH bidder i; an improvement means A is not locally
                 optimal (counted as n_local_improve).
Output: <out>.json (summary) and <out>_pay.npz (per winner: bid, w, u, p, V_minus, imposed, ...).
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import scipy.sparse as sp

from wdpx_common import _PILOT, QLS, check_feasible, f_obj, hard_graph, load_ext, load_instance, tag_of, warmup
from wdpx_solve import union_graph

sys.path.insert(0, _PILOT)
from mip_baseline import packing_rows  # noqa: E402
from wdp_common import incidence  # noqa: E402

RULES = ("model", "ignore", "exclude")


class Exact:
    """One Gurobi model per rule, re-solved with bidders fixed to 0."""

    def __init__(self, inst, rule, ext, threads, tl, gap):
        import gurobipy as gp
        from gurobipy import GRB
        self.GRB = GRB
        env = gp.Env(empty=True)
        env.setParam("OutputFlag", 0)
        env.start()
        m = gp.Model(env=env)
        m.Params.TimeLimit = tl
        m.Params.Threads = threads
        m.Params.MIPGap = gap
        A = packing_rows(inst)
        w = inst["w"]
        N = len(w)
        x = m.addMVar(N, vtype=GRB.BINARY, name="x")
        if A.shape[0] > 0:
            m.addConstr(A @ x <= 1.0)
        ei, ej, c = ext["ei"], ext["ej"], ext["c"]
        npair = len(c)
        r = np.arange(npair)
        B = sp.csr_matrix((np.ones(2 * npair), (np.concatenate([r, r]), np.concatenate([ei, ej]))),
                          shape=(npair, N))
        self.y = None
        if rule == "model" and npair:
            y = m.addMVar(npair, lb=0.0, ub=1.0, name="y")
            m.addConstr(B @ x - y <= 1.0)
            m.setObjective(w @ x - c @ y, GRB.MAXIMIZE)
            self.y = y.tolist()
        elif rule == "exclude" and npair:
            m.addConstr(B @ x <= 1.0)
            m.setObjective(w @ x, GRB.MAXIMIZE)
        else:
            m.setObjective(w @ x, GRB.MAXIMIZE)
        m.update()
        self.m, self.N, self.ei, self.ej = m, N, ei, ej
        self.xv = x.tolist()
        self.version = ".".join(map(str, gp.gurobi.version()))

    def solve(self, fix0=(), start=None):
        m = self.m
        ub = np.ones(self.N)
        ub[np.asarray(list(fix0), dtype=np.int64)] = 0.0
        m.setAttr("UB", self.xv, ub.tolist())
        m.reset(0)
        if start is not None:
            s = np.zeros(self.N)
            s[np.asarray(start, dtype=np.int64)] = 1.0
            m.setAttr("Start", self.xv, s.tolist())
            if self.y is not None:
                m.setAttr("Start", self.y, (s[self.ei] * s[self.ej]).tolist())
        m.optimize()
        if m.SolCount == 0:
            return None, False
        sel = np.nonzero(np.array(m.getAttr("X", self.xv)) > 0.5)[0].astype(np.int64)
        return sel, bool(m.Status == self.GRB.OPTIMAL)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", required=True)
    ap.add_argument("--ext", required=True)
    ap.add_argument("--kappa", type=float, required=True, help="true interference strength (> 0)")
    ap.add_argument("--rule", choices=RULES, required=True)
    ap.add_argument("--mode", choices=["local", "exact"], required=True)
    ap.add_argument("--alloc", default=None, help="local mode: npz with key 'sel' (the rule's allocation)")
    ap.add_argument("--d", type=int, default=3, help="local mode: window radius in cells")
    ap.add_argument("--t_loc", type=float, default=0.2, help="local mode: ILS seconds per window problem")
    ap.add_argument("--k_pert", type=int, default=1)
    ap.add_argument("--pert_mode", type=int, default=0)
    ap.add_argument("--no_check", action="store_true", help="local mode: skip the with-i diagnostic")
    ap.add_argument("--threads", type=int, default=4, help="exact mode: Gurobi threads")
    ap.add_argument("--time_limit", type=float, default=600, help="exact mode: per solve")
    ap.add_argument("--mip_gap", type=float, default=1e-6)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    if a.kappa <= 0:
        raise SystemExit("--kappa must be > 0")
    t_start = time.perf_counter()

    inst = load_instance(a.inst)
    w = inst["w"]
    N, M = len(w), inst["n_items_real"]
    Lg = int(np.ceil(np.sqrt(M)))
    ptr, items = inst["ptr"], inst["items"]
    ext = load_ext(a.ext, inst, a.kappa, "border")
    C_true = ext["Cs"]
    z = np.load(a.ext, allow_pickle=False)
    perim = np.maximum(z["perim"].astype(np.float64), 1.0)
    ei, ej, nbv = z["ei"].astype(np.int64), z["ej"].astype(np.int64), z["nb"].astype(np.float64)
    Nmat = sp.csr_matrix((np.concatenate([nbv, nbv]), (np.concatenate([ei, ej]), np.concatenate([ej, ei]))),
                         shape=(N, N))
    H = hard_graph(inst)
    if a.rule == "model":
        C, Heff, kr = C_true, H, a.kappa
    elif a.rule == "ignore":
        C, Heff, kr = sp.csr_matrix((N, N)), H, 0.0
    else:
        C, Heff, kr = sp.csr_matrix((N, N)), union_graph(H, ext), 0.0
    C = C.tocsr()
    Heff = Heff.tocsr()
    Ainc = incidence(inst).tocsr()                 # items_total x N
    Areal = Ainc[:M]
    bid_of = np.repeat(np.arange(N, dtype=np.int64), np.diff(ptr))
    real = items < M
    size_real = np.bincount(bid_of[real], minlength=N)

    def bids_of(b):
        its = items[ptr[b]:ptr[b + 1]]
        dum = its[its >= M]
        return Ainc[int(dum[0])].indices.astype(np.int64) if len(dum) else np.array([b], dtype=np.int64)

    # ------------------------------------------------------------------ allocation
    info = {}
    if a.mode == "exact":
        ex = Exact(inst, a.rule, ext, a.threads, a.time_limit, a.mip_gap)
        A, optA = ex.solve()
        if A is None:
            raise SystemExit("no solution for the full problem")
        info.update(gurobi=ex.version, alloc_optimal=optA)
        np.savez(a.out.replace(".json", "_alloc.npz"), sel=A)
    else:
        if not a.alloc:
            raise SystemExit("--alloc required in local mode")
        A = np.load(a.alloc)["sel"].astype(np.int64)
        warmup()
    A = np.unique(A)
    xA = np.zeros(N)
    xA[A] = 1.0
    inA = xA > 0
    P = C @ xA
    f_A = float(w[A].sum() - 0.5 * xA @ P)
    borne = kr * (w / perim) * (Nmat @ xA)              # interference borne by each bid
    imposed = kr * (Nmat @ (xA * w / perim))            # interference imposed on the others
    if a.rule == "model":
        chk = np.abs((borne + imposed)[A] - P[A]).max() if len(A) else 0.0
        if chk > 1e-6 * max(1.0, float(w.max())):
            raise SystemExit(f"internal check failed: borne + imposed != interference load ({chk})")

    # ------------------------------------------------------------------ window machinery (local)
    off = np.arange(-a.d, a.d + 1)
    dr, dc = np.meshgrid(off, off, indexing="ij")
    dr, dc = dr.ravel(), dc.ravel()

    def window(b):
        cb = items[ptr[b]:ptr[b + 1]]
        cb = cb[cb < M]
        r, c = cb // Lg, cb % Lg
        R = (r[:, None] + dr[None, :]).ravel()
        Cc = (c[:, None] + dc[None, :]).ravel()
        ok = (R >= 0) & (R < Lg) & (Cc >= 0) & (Cc < Lg)
        ids = R[ok] * Lg + Cc[ok]
        return np.unique(ids[ids < M])

    def solve_sub(idx, wl, start_ids, seed):
        keep = (wl > 0) | np.isin(idx, start_ids)
        idx, wl = idx[keep], wl[keep]
        if len(idx) == 0:
            return 0.0, 0
        Hs = Heff[idx][:, idx].tocsr()
        Hs.sort_indices()
        Cs_ = C[idx][:, idx].tocsr()
        Cs_.sort_indices()
        q = QLS(wl, Hs, Cs_, seed=seed)
        q.tol = 1e-9 * max(float(np.abs(wl).max()), 1e-12)
        q.set(np.nonzero(np.isin(idx, start_ids))[0])
        q.descent_all()
        if a.t_loc > 0:
            q.ils(a.t_loc, time.perf_counter(), [], a.k_pert, a.pert_mode)
        return float(q.f[0]), len(idx)

    # ------------------------------------------------------------------ payments
    rows = []
    n_not_opt = 0
    for t, b in enumerate(A):
        bi = bids_of(b)
        u = float(w[b] - borne[b])
        rec = dict(bid=int(b), n_bids=len(bi), w=float(w[b]), u=u, imposed=float(imposed[b]))
        if a.mode == "exact":
            start = A[~np.isin(A, bi)]
            sel, opt = ex.solve(fix0=bi, start=start)
            Vm = f_obj(w, C, sel) if sel is not None else float("nan")
            n_not_opt += not opt
            rec.update(V_minus=Vm, optimal=opt, cand=N, improve=0.0)
        else:
            win = window(b)
            cnt = np.asarray(Areal[win].sum(axis=0)).ravel()
            Rall = np.nonzero((cnt == size_real) & (size_real > 0))[0]
            Q = Rall[inA[Rall]]                              # winners inside the window (incl. b)
            inF = inA.copy()
            inF[Q] = False
            conf = (Heff[Rall] @ inF.astype(np.float64)) > 0
            free = Rall[~conf]
            sumQ = np.asarray(C[free][:, Q].sum(axis=1)).ravel() if len(Q) else np.zeros(len(free))
            wl = w[free] - (P[free] - sumQ)
            fQ = f_A - float(w[Q].sum()) + float(P[Q].sum()) - 0.5 * float(C[Q][:, Q].sum())
            isi = np.isin(free, bi)
            vm, nc = solve_sub(free[~isi], wl[~isi], Q[~np.isin(Q, bi)], a.seed + 2 * t)
            Vm = fQ + vm
            imp = 0.0
            if not a.no_check:
                vf, _ = solve_sub(free, wl, Q, a.seed + 2 * t + 1)
                imp = fQ + vf - f_A
            rec.update(V_minus=Vm, optimal=False, cand=int(nc), improve=float(imp))
        rec["p"] = rec["V_minus"] - (f_A - u)
        rows.append(rec)
        if (t + 1) % 200 == 0:
            print(f"[vcg] {t + 1}/{len(A)} winners, {time.perf_counter() - t_start:.0f} s", flush=True)

    # ------------------------------------------------------------------ output
    p = np.array([r["p"] for r in rows])
    imp_ = np.array([r["improve"] for r in rows])
    tol = 1e-6 * max(1.0, float(w.max()))
    np.savez(a.out.replace(".json", "_pay.npz"), **{k: np.array([r[k] for r in rows]) for k in rows[0]}) \
        if rows else None
    res = dict(inst=tag_of(a.inst), N=N, kappa=a.kappa, rule=a.rule, mode=a.mode,
               d=a.d if a.mode == "local" else None, t_loc=a.t_loc if a.mode == "local" else None,
               n_winners=int(len(A)), payasbid=float(w[A].sum()), f_rule=f_A,
               welfare_true=f_obj(w, C_true, A), interference_true=float(w[A].sum()) - f_obj(w, C_true, A),
               vcg_revenue=float(p.sum()) if len(p) else 0.0,
               vcg_over_payasbid=float(p.sum() / w[A].sum()) if len(p) else None,
               mean_p_over_u=float(np.mean(p / np.maximum([r["u"] for r in rows], 1e-12))) if len(p) else None,
               n_negative=int((p < -tol).sum()),
               n_below_imposed=int(sum(r["p"] < r["imposed"] - tol for r in rows)),
               n_ir_violations=int(sum(r["u"] - r["p"] < -tol for r in rows)),
               n_local_improve=int((imp_ > tol).sum()), max_improve=float(imp_.max()) if len(imp_) else 0.0,
               mean_cand=float(np.mean([r["cand"] for r in rows])) if rows else 0.0,
               n_not_optimal=n_not_opt, feasible_cpu_check=check_feasible(inst, A),
               time_total=time.perf_counter() - t_start, host=platform.node(),
               params={k: v for k, v in vars(a).items() if k != "out"}, **info)
    with open(a.out, "w") as fo:
        json.dump(res, fo)
    print(json.dumps({k: v for k, v in res.items() if k != "params"}))


if __name__ == "__main__":
    main()
