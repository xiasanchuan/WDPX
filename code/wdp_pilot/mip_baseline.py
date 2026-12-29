#!/usr/bin/env python3
"""
Baselines for WDP:  --solver gurobi | cpsat | greedy
Records the incumbent trajectory (time, objective) so it can be compared with dSB at equal time.
"""
import argparse
import json
import os
import platform
import time

import numpy as np

from wdp_common import check_feasible, greedy_cpu, incidence, load_instance, objective


def _get(obj, new, old):
    if hasattr(obj, new):
        v = getattr(obj, new)
        return v() if callable(v) else v
    return getattr(obj, old)()


def _fn(obj, new, old):
    return getattr(obj, new) if hasattr(obj, new) else getattr(obj, old)


def packing_rows(inst):
    A = incidence(inst)
    keep = np.diff(A.indptr) >= 2          # items in <2 bids impose no constraint
    return A[keep].tocsr()


def run_gurobi(inst, tl, threads, mipfocus, logfile):
    import gurobipy as gp
    from gurobipy import GRB
    t0 = time.perf_counter()
    A = packing_rows(inst)
    w = inst["w"]
    N = len(w)
    m = gp.Model("wdp")
    m.Params.TimeLimit = tl
    if threads > 0:
        m.Params.Threads = threads
    if mipfocus >= 0:
        m.Params.MIPFocus = mipfocus
    if logfile:
        m.Params.LogFile = logfile
    x = m.addMVar(N, vtype=GRB.BINARY)
    m.setObjective(w @ x, GRB.MAXIMIZE)
    m.addMConstr(A, x, "<", np.ones(A.shape[0]))
    m.update()
    t_build = time.perf_counter() - t0
    traj, btraj, last = [], [], [-1e9]

    def cb(model, where):
        if where == GRB.Callback.MIPSOL:
            traj.append((model.cbGet(GRB.Callback.RUNTIME), model.cbGet(GRB.Callback.MIPSOL_OBJ)))
        elif where == GRB.Callback.MIP:
            rt = model.cbGet(GRB.Callback.RUNTIME)
            if rt - last[0] >= 1.0:
                last[0] = rt
                btraj.append((rt, model.cbGet(GRB.Callback.MIP_OBJBST),
                              model.cbGet(GRB.Callback.MIP_OBJBND)))

    m.optimize(cb)
    res = dict(status=int(m.Status), runtime=m.Runtime, build_time=t_build,
               bound=float(m.ObjBound), traj=traj, bound_traj=btraj,
               version=".".join(map(str, gp.gurobi.version())),
               threads=threads, mipfocus=mipfocus, n_rows=int(A.shape[0]))
    if m.SolCount > 0:
        idx = np.nonzero(x.X > 0.5)[0]
        res.update(obj=objective(inst, idx), gap=float(m.MIPGap),
                   feasible_cpu_check=check_feasible(inst, idx))
    else:
        res.update(obj=None, gap=None)
    return res


def run_cpsat(inst, tl, threads):
    from ortools.sat.python import cp_model
    import ortools
    t0 = time.perf_counter()
    A = packing_rows(inst)
    w = inst["w"]
    N = len(w)
    scale = 1e6 / float(w.max())
    wi = np.rint(w * scale).astype(np.int64).tolist()
    model = cp_model.CpModel()
    nb = _fn(model, "new_bool_var", "NewBoolVar")
    amo = _fn(model, "add_at_most_one", "AddAtMostOne")
    x = [nb("") for _ in range(N)]
    for r in range(A.shape[0]):
        cols = A.indices[A.indptr[r]:A.indptr[r + 1]]
        amo([x[j] for j in cols])
    ws = _fn(cp_model.LinearExpr, "weighted_sum", "WeightedSum")
    _fn(model, "maximize", "Maximize")(ws(x, wi))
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
    res = dict(status=int(status), runtime=_get(solver, "wall_time", "WallTime"),
               build_time=t_build,
               bound=_get(solver, "best_objective_bound", "BestObjectiveBound") / scale,
               traj=cb.traj, version=ortools.__version__, threads=threads)
    if cb.traj:
        idx = np.array([i for i in range(N) if bv(x[i])], dtype=np.int64)
        res.update(obj=objective(inst, idx), feasible_cpu_check=check_feasible(inst, idx))
    else:
        res.update(obj=None)
    return res


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", required=True)
    ap.add_argument("--solver", choices=["gurobi", "cpsat", "greedy"], required=True)
    ap.add_argument("--time_limit", type=float, default=600)
    ap.add_argument("--threads", type=int, default=0, help="0 = solver default")
    ap.add_argument("--mipfocus", type=int, default=-1, help="Gurobi MIPFocus, -1 = default")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    inst = load_instance(a.inst)
    tag = os.path.basename(a.inst).rsplit(".", 1)[0]
    if a.solver == "gurobi":
        res = run_gurobi(inst, a.time_limit, a.threads, a.mipfocus, a.out.replace(".json", ".log"))
    elif a.solver == "cpsat":
        res = run_cpsat(inst, a.time_limit, a.threads)
    else:
        idx, t = greedy_cpu(inst)
        res = dict(obj=objective(inst, idx), runtime=t, traj=[(t, objective(inst, idx))],
                   feasible_cpu_check=check_feasible(inst, idx))
    res.update(inst=tag, solver=a.solver, N=len(inst["w"]), host=platform.node(),
               cpu_count=os.cpu_count(), time_limit=a.time_limit)
    with open(a.out, "w") as f:
        json.dump(res, f)
    print(json.dumps({k: v for k, v in res.items() if k not in ("traj", "bound_traj")}))


if __name__ == "__main__":
    main()
