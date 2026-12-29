#!/usr/bin/env python3
"""
Exact / MIP baselines for WDP-X (incumbent AND upper bound). kappa = 0 gives the plain WDP.

  max  w.x - c.y
  s.t. A x <= 1                      (item packing, incl. XOR dummy items)
       y_r >= x_i + x_j - 1          (every soft pair r = (i, j); c_r > 0 so y = x_i x_j at optimum)
       x binary, y in [0, 1]

  --solver gurobi --form lin   linearized model above (default)
  --solver gurobi --form miqp  objective w.x - x'Qx, Q upper-triangular (Gurobi linearizes itself)
  --solver cpsat               same as lin with y boolean, clause (not x_i or not x_j or y)
  --start sel.npz              optional MIP start / hint (e.g. best heuristic solution)
Needs gurobipy >= 10 (matrix API) with a full licence, or ortools.
"""
import argparse
import json
import os
import platform
import sys
import time

import numpy as np
import scipy.sparse as sp

from wdpx_common import _PILOT, EXT_FORMS, check_feasible, f_obj, load_ext, load_instance, tag_of

sys.path.insert(0, _PILOT)
from mip_baseline import _fn, _get, packing_rows  # noqa: E402


def run_gurobi(inst, ext, tl, threads, form, start, logfile, mip_gap):
    import gurobipy as gp
    from gurobipy import GRB
    t0 = time.perf_counter()
    A = packing_rows(inst)
    w = inst["w"]
    N = len(w)
    ei, ej, c = ext["ei"], ext["ej"], ext["c"]
    npair = len(c)
    m = gp.Model("wdpx")
    m.Params.TimeLimit = tl
    if threads > 0:
        m.Params.Threads = threads
    if mip_gap is not None:
        m.Params.MIPGap = mip_gap
    if logfile:
        m.Params.LogFile = logfile
    x = m.addMVar(N, vtype=GRB.BINARY, name="x")
    if A.shape[0] > 0:
        m.addConstr(A @ x <= 1.0, name="pack")
    y = None
    if npair == 0:
        m.setObjective(w @ x, GRB.MAXIMIZE)
    elif form == "lin":
        y = m.addMVar(npair, lb=0.0, ub=1.0, name="y")
        r = np.arange(npair)
        B = sp.csr_matrix((np.ones(2 * npair), (np.concatenate([r, r]), np.concatenate([ei, ej]))),
                          shape=(npair, N))
        m.addConstr(B @ x - y <= 1.0, name="pair")
        m.setObjective(w @ x - c @ y, GRB.MAXIMIZE)
    else:
        Q = sp.csr_matrix((c, (ei, ej)), shape=(N, N))
        m.setObjective(w @ x - x @ Q @ x, GRB.MAXIMIZE)
    if start:
        s = np.zeros(N)
        s[np.load(start)["sel"]] = 1.0
        x.Start = s
        if y is not None:
            y.Start = s[ei] * s[ej]
    m.update()
    t_build = time.perf_counter() - t0
    traj, btraj, last = [], [], [-1e9]

    def cb(model, where):
        if where == GRB.Callback.MIPSOL:
            traj.append((model.cbGet(GRB.Callback.RUNTIME), model.cbGet(GRB.Callback.MIPSOL_OBJ)))
        elif where == GRB.Callback.MIP:
            rt = model.cbGet(GRB.Callback.RUNTIME)
            if rt - last[0] >= 5.0:
                last[0] = rt
                btraj.append((rt, model.cbGet(GRB.Callback.MIP_OBJBST),
                              model.cbGet(GRB.Callback.MIP_OBJBND)))

    m.optimize(cb)
    res = dict(status=int(m.Status), optimal=bool(m.Status == GRB.OPTIMAL), runtime=m.Runtime,
               build_time=t_build, bound=float(m.ObjBound), traj=traj, bound_traj=btraj,
               version=".".join(map(str, gp.gurobi.version())), form=form,
               mip_gap=float(m.MIPGap) if m.SolCount > 0 else None)
    idx = np.nonzero(x.X > 0.5)[0] if m.SolCount > 0 else None
    return res, idx


def run_cpsat(inst, ext, tl, threads, start):
    import ortools
    from ortools.sat.python import cp_model
    t0 = time.perf_counter()
    A = packing_rows(inst)
    w = inst["w"]
    N = len(w)
    ei, ej, c = ext["ei"], ext["ej"], ext["c"]
    scale = 1e6 / float(w.max())
    wi = np.rint(w * scale).astype(np.int64).tolist()
    ci = np.rint(c * scale).astype(np.int64)
    keep = np.nonzero(ci > 0)[0]
    model = cp_model.CpModel()
    nb = _fn(model, "new_bool_var", "NewBoolVar")
    amo = _fn(model, "add_at_most_one", "AddAtMostOne")
    bor = _fn(model, "add_bool_or", "AddBoolOr")
    x = [nb("") for _ in range(N)]
    nx = [v.Not() for v in x]
    for r in range(A.shape[0]):
        amo([x[j] for j in A.indices[A.indptr[r]:A.indptr[r + 1]]])
    y = []
    for r in keep:
        yr = nb("")
        bor([nx[ei[r]], nx[ej[r]], yr])
        y.append(yr)
    ws = _fn(cp_model.LinearExpr, "weighted_sum", "WeightedSum")
    obj = ws(x, wi) - ws(y, ci[keep].tolist()) if len(y) else ws(x, wi)
    _fn(model, "maximize", "Maximize")(obj)
    if start:
        s = np.zeros(N, bool)
        s[np.load(start)["sel"]] = True
        hint = _fn(model, "add_hint", "AddHint")
        for i in range(N):
            hint(x[i], bool(s[i]))
    t_build = time.perf_counter() - t0

    class CB(cp_model.CpSolverSolutionCallback):
        def __init__(self):
            super().__init__()
            self.traj = []

        def on_solution_callback(self):
            self.traj.append((_get(self, "wall_time", "WallTime"),
                              _get(self, "objective_value", "ObjectiveValue") / scale))

    solver = cp_model.CpSolver()
    solver.parameters.max_time_in_seconds = tl
    if threads > 0:
        solver.parameters.num_workers = threads
    cb = CB()
    status = _fn(solver, "solve", "Solve")(model, cb)
    bv = _fn(solver, "boolean_value", "BooleanValue")
    res = dict(status=int(status), optimal=bool(status == cp_model.OPTIMAL),
               runtime=_get(solver, "wall_time", "WallTime"), build_time=t_build,
               bound=_get(solver, "best_objective_bound", "BestObjectiveBound") / scale,
               bound_note="integer-scaled model; bound approximate to ~1e-6 relative",
               traj=cb.traj, version=ortools.__version__)
    idx = np.array([i for i in range(N) if bv(x[i])], dtype=np.int64) if cb.traj else None
    return res, idx


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", required=True)
    ap.add_argument("--ext", required=True)
    ap.add_argument("--kappa", type=float, required=True)
    ap.add_argument("--ext_form", default="border", choices=EXT_FORMS)
    ap.add_argument("--solver", choices=["gurobi", "cpsat"], required=True)
    ap.add_argument("--form", choices=["lin", "miqp"], default="lin")
    ap.add_argument("--time_limit", type=float, default=3600)
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--mip_gap", type=float, default=None, help="Gurobi MIPGap (default 1e-4)")
    ap.add_argument("--start", default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    inst = load_instance(a.inst)
    ext = load_ext(a.ext, inst, a.kappa, a.ext_form)
    if a.solver == "gurobi":
        res, idx = run_gurobi(inst, ext, a.time_limit, a.threads, a.form, a.start,
                              a.out.replace(".json", ".log"), a.mip_gap)
    else:
        res, idx = run_cpsat(inst, ext, a.time_limit, a.threads, a.start)
    w = inst["w"]
    if idx is not None:
        fval = f_obj(w, ext["Cs"], idx)
        res.update(obj=fval, welfare_w=float(w[idx].sum()), ext_loss=float(w[idx].sum()) - fval,
                   n_sel=int(len(idx)), feasible_cpu_check=check_feasible(inst, idx))
        np.savez(a.out.replace(".json", "_sel.npz"), sel=idx, obj=fval)
    else:
        res.update(obj=None)
    res.update(inst=tag_of(a.inst), N=len(w), kappa=a.kappa, ext_form=a.ext_form,
               method=a.solver + ("" if a.form == "lin" else "_miqp"), budget=a.time_limit,
               time_total=res["runtime"] + res["build_time"], threads=a.threads,
               n_soft_pairs=int(len(ext["c"])), warm_start=bool(a.start), host=platform.node(),
               cpu_count=os.cpu_count())
    with open(a.out, "w") as fo:
        json.dump(res, fo)
    print(json.dumps({k: v for k, v in res.items() if k not in ("traj", "bound_traj")}))


if __name__ == "__main__":
    main()
