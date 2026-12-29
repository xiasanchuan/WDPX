#!/usr/bin/env python3
"""
Heuristics for WDP-X (WDP with negative allocative externalities), all scored with the true f.

  --method ignore       CHILS on the plain WDP weights for T s (externalities ignored), then f is
                        evaluated -> "price of ignoring externalities" baseline (= CHILS at kappa=0)
  --method ignore_qils  TWO-PHASE method: CHILS (plain weights) for chils_frac*T, then GISP-ILS
  --method greedy_qils  Lehmann greedy, then GISP-ILS for the whole budget (1 thread)
  --method lro          Linearize-and-Reoptimize (damped Frank-Wolfe with CHILS; negative result)
  --method polish       GISP-ILS from a given selection (--init npz with key 'sel'), e.g. dSB / SA
  --method exclude      EXCLUSION RULE: CHILS on the union graph H u S (neighbouring winners of
                        different bidders forbidden) for T s. The allocation has no interference,
                        so f = w(A) for every kappa. With --kappa_list and an --out containing
                        '{k}', one result file per kappa is written (same allocation).
  --method exclude_qils CHILS on H u S for chils_frac*T, then GISP-ILS (two-phase from the
                        exclusion allocation instead of the naive one)

GISP-ILS perturbation: --pert_mode 0 random insert | 1 local insert | 2 local destroy | 3 mix,
with --k_pert vertices per iteration.
Time budget T counts everything after setup (graph build, numba compile): graph writes, CHILS
calls (incl. parsing), descents, ILS.
"""
import argparse
import json
import os
import platform
import time

import numpy as np
import scipy.sparse as sp

from wdpx_common import (EXT_FORMS, QLS, ChilsLinear, check_feasible, f_obj, greedy_cpu,
                         hard_graph, load_ext, load_instance, tag_of, warmup)

CHILS_METHODS = ("ignore", "ignore_qils", "lro", "exclude", "exclude_qils")


def union_graph(H, ext):
    """Hard conflicts plus soft (interference) pairs: independent sets = exclusion allocations."""
    N = H.shape[0]
    ei, ej = np.asarray(ext["ei"], np.int64), np.asarray(ext["ej"], np.int64)
    S = sp.csr_matrix((np.ones(2 * len(ei)), (np.concatenate([ei, ej]), np.concatenate([ej, ei]))),
                      shape=(N, N))
    U = (H.astype(np.float64) + S).tocsr()
    U.setdiag(0)
    U.eliminate_zeros()
    U.data[:] = 1.0
    U.sort_indices()
    return U


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--method", required=True,
                    choices=["ignore", "ignore_qils", "greedy_qils", "lro", "polish", "exclude",
                             "exclude_qils"])
    ap.add_argument("--inst", required=True)
    ap.add_argument("--ext", required=True)
    ap.add_argument("--kappa", type=float, required=True)
    ap.add_argument("--ext_form", default="border", choices=EXT_FORMS)
    ap.add_argument("--T", type=float, required=True, help="time budget (s)")
    ap.add_argument("--chils", default=None, help="CHILS binary")
    ap.add_argument("--p", type=int, default=16, help="CHILS concurrent solutions")
    ap.add_argument("--threads", type=int, default=16, help="CHILS threads")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--work", default="/tmp", help="dir for temporary METIS / solution files")
    ap.add_argument("--out", required=True)
    ap.add_argument("--k_pert", type=int, default=1, help="ILS: vertices per perturbation")
    ap.add_argument("--pert_mode", type=int, default=0, choices=[0, 1, 2, 3])
    # ignore_qils
    ap.add_argument("--chils_frac", type=float, default=0.5)
    # lro
    ap.add_argument("--t_init_frac", type=float, default=0.25)
    ap.add_argument("--t_inner_frac", type=float, default=0.1)
    ap.add_argument("--max_iter", type=int, default=20)
    ap.add_argument("--patience", type=int, default=3)
    ap.add_argument("--beta", type=float, default=0.5, help="1 = undamped Frank-Wolfe")
    ap.add_argument("--polish_min_frac", type=float, default=0.1)
    ap.add_argument("--no_inner_descent", action="store_true")
    # polish
    ap.add_argument("--init", default=None)
    ap.add_argument("--t_offset", type=float, default=0.0, help="time already spent (e.g. dSB)")
    ap.add_argument("--label", default=None, help="method name written to the result")
    ap.add_argument("--budget", type=float, default=None, help="budget label (default T)")
    ap.add_argument("--kappa_eval", type=float, default=None,
                    help="also score the final solution at this (true) kappa -> obj_eval "
                         "(misspecification study: solve with --kappa, evaluate with --kappa_eval)")
    ap.add_argument("--kappa_list", default=None,
                    help="exclude only: comma list of kappas; --out must contain '{k}'")
    a = ap.parse_args()
    kappa_list = None
    if a.kappa_list:
        if a.method != "exclude":
            raise SystemExit("--kappa_list is only meaningful for --method exclude")
        if "{k}" not in a.out:
            raise SystemExit("--kappa_list needs an --out pattern containing '{k}'")
        kappa_list = [float(x) for x in a.kappa_list.split(",") if x.strip()]
    if a.method in ("exclude", "exclude_qils") and a.kappa <= 0:
        raise SystemExit("exclude needs --kappa > 0 (the soft graph is empty at kappa = 0)")
    out_main = a.out.format(k=f"{a.kappa:g}") if kappa_list else a.out

    # ------------------------------------------------------------------ setup (not timed)
    ts = time.perf_counter()
    inst = load_instance(a.inst)
    w = inst["w"]
    N = len(w)
    ext = load_ext(a.ext, inst, a.kappa, a.ext_form)
    Cs = ext["Cs"]
    H = hard_graph(inst)
    os.makedirs(a.work, exist_ok=True)
    prefix = os.path.join(a.work, os.path.basename(out_main).rsplit(".", 1)[0])
    cl = None
    if a.method in CHILS_METHODS:
        if not a.chils:
            raise SystemExit("--chils required for " + a.method)
        G = union_graph(H, ext) if a.method in ("exclude", "exclude_qils") else H
        cl = ChilsLinear(G, a.chils, a.p, a.threads, a.seed, prefix)
    warmup()
    q = QLS(w, H, Cs, seed=a.seed)
    setup_s = time.perf_counter() - ts
    tol = 1e-9 * float(w.max())

    traj, info = [], {}
    t_ref = time.perf_counter() - a.t_offset

    def now():
        return time.perf_counter() - t_ref

    def left():
        return a.T + a.t_offset - now()

    def ils():
        return q.ils(max(0.0, left()), t_ref, traj, a.k_pert, a.pert_mode)

    # ------------------------------------------------------------------ methods
    if a.method in ("ignore", "exclude"):
        idx, _ = cl.solve(w, a.T)
        traj.append((now(), f_obj(w, Cs, idx)))

    elif a.method in ("ignore_qils", "exclude_qils", "greedy_qils", "polish"):
        if a.method in ("ignore_qils", "exclude_qils"):
            start, _ = cl.solve(w, a.chils_frac * a.T)
        elif a.method == "greedy_qils":
            start, _ = greedy_cpu(inst)
        else:
            start = np.load(a.init, allow_pickle=False)["sel"]
        q.set(start)
        traj.append((now(), float(q.f[0])))
        info["f_start"] = float(q.f[0])
        info["descent_moves"] = q.descent_all()
        traj.append((now(), float(q.f[0])))
        info["f_after_descent"] = float(q.f[0])
        info.update(ils())
        idx = q.selected()

    else:  # lro
        t_init, t_inner = a.t_init_frac * a.T, a.t_inner_frac * a.T
        y, dur = cl.solve(w, t_init)
        overhead = max(0.0, dur - t_init)
        f_raw = f_obj(w, Cs, y)
        if not a.no_inner_descent:
            q.set(y)
            q.descent_all()
            y = q.selected()
        best_idx, best_f = y, f_obj(w, Cs, y)
        traj.append((now(), best_f))
        lro_log = [dict(it=0, t=now(), f_chils=f_raw, f_desc=best_f, chils_wall=dur, improved=True)]
        xbar = np.zeros(N)
        xbar[best_idx] = 1.0
        stall = 0
        for it in range(1, a.max_iter + 1):
            if now() + t_inner + overhead > a.T * (1.0 - a.polish_min_frac):
                break
            g = w - Cs @ xbar
            init = best_idx[g[best_idx] > 0]
            y, dur = cl.solve(g, t_inner, init)
            overhead = max(overhead, dur - t_inner)
            f_raw = f_obj(w, Cs, y)
            if not a.no_inner_descent:
                q.set(y)
                q.descent_all()
                y = q.selected()
            fy = f_obj(w, Cs, y)
            improved = fy > best_f + tol
            if improved:
                best_idx, best_f, stall = y, fy, 0
            else:
                stall += 1
            yv = np.zeros(N)
            yv[y] = 1.0
            xbar = (1.0 - a.beta) * xbar + a.beta * yv
            lro_log.append(dict(it=it, t=now(), f_chils=f_raw, f_desc=fy, chils_wall=dur,
                                improved=bool(improved), n_pos=int((g > 0).sum())))
            traj.append((now(), best_f))
            if stall >= a.patience:
                break
        info["lro_log"] = lro_log
        info["lro_iters"] = len(lro_log) - 1
        q.set(best_idx)
        if left() > 0:
            info.update(ils())
        idx = q.selected() if float(q.f[0]) >= best_f - tol else best_idx

    # ------------------------------------------------------------------ result
    t_total = now()
    if cl is not None:
        cl.cleanup()
    idx = np.asarray(idx, dtype=np.int64)
    fval = f_obj(w, Cs, idx)
    welfare = float(w[idx].sum())
    if a.kappa_eval is not None:
        Ce = load_ext(a.ext, inst, a.kappa_eval, a.ext_form)["Cs"]
        info["kappa_eval"] = a.kappa_eval
        info["obj_eval"] = f_obj(w, Ce, idx)
    uses_chils = a.method in CHILS_METHODS
    res = dict(inst=tag_of(a.inst), N=N, kappa=a.kappa, ext_form=a.ext_form,
               method=a.label or a.method,
               budget=a.budget if a.budget is not None else a.T, T=a.T, obj=fval,
               welfare_w=welfare, ext_loss=welfare - fval, n_sel=int(len(idx)),
               feasible_cpu_check=check_feasible(inst, idx), time_total=t_total,
               t_offset=a.t_offset, setup_s=setup_s,
               chils_threads=a.threads if uses_chils else 0, chils_p=a.p if uses_chils else 0,
               seed=a.seed, n_soft_pairs=int(len(ext["c"])), traj=traj, host=platform.node(),
               params={k: v for k, v in vars(a).items() if k not in ("out",)}, **info)
    if kappa_list:
        # same allocation scored at every kappa; the file for --kappa is written last, so its
        # existence (used by the scheduler to skip finished jobs) implies all others exist
        order = [k for k in kappa_list if f"{k:g}" != f"{a.kappa:g}"] + [a.kappa]
        for k in order:
            Ck = load_ext(a.ext, inst, k, a.ext_form)["Cs"]
            fk = f_obj(w, Ck, idx)
            rk = dict(res, kappa=k, obj=fk, ext_loss=welfare - fk)
            path = a.out.format(k=f"{k:g}")
            with open(path, "w") as fo:
                json.dump(rk, fo)
            np.savez(path.replace(".json", "_sel.npz"), sel=idx, obj=fk)
    else:
        with open(a.out, "w") as fo:
            json.dump(res, fo)
        np.savez(a.out.replace(".json", "_sel.npz"), sel=idx, obj=fval)
    print(json.dumps({k: v for k, v in res.items() if k not in ("traj", "lro_log", "params")}))


if __name__ == "__main__":
    main()
