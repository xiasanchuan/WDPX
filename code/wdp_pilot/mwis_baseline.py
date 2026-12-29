#!/usr/bin/env python3
"""
Run CHILS (Grossmann, Langedal, Schulz, SEA 2025; state-of-the-art MWIS heuristic) on the
bid-conflict graph and record (time, objective) points comparable with dSB / MIP baselines.

Uses CHILS blocked mode (-b): best weight after 10 %, 50 %, 100 % of the time limit T
(algorithm time, graph parsing excluded). Final solution is re-scored with the true float
prices and checked for feasibility on the original WDP instance.
"""
import argparse
import json
import os
import platform
import subprocess
import time

import numpy as np

from wdp_common import check_feasible, load_instance, objective


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", required=True)
    ap.add_argument("--graph", required=True)
    ap.add_argument("--chils", required=True, help="path to CHILS binary")
    ap.add_argument("--p", type=int, default=16, help="concurrent solutions (1 = baseline LS)")
    ap.add_argument("--threads", type=int, default=16)
    ap.add_argument("--T", type=float, default=600)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    meta = json.load(open(a.graph + ".meta.json"))
    scale = meta["scale"]
    sol = a.out.replace(".json", ".sol")
    cmd = [a.chils, "-g", a.graph, "-p", str(a.p), "-c", str(a.threads), "-t", str(a.T),
           "-r", str(a.seed), "-b", "-o", sol]
    t0 = time.perf_counter()
    pr = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if pr.returncode != 0:
        raise SystemExit(f"CHILS failed ({pr.returncode}):\n{pr.stdout}\n{pr.stderr}")
    line = [l for l in pr.stdout.strip().splitlines() if l.strip()][-1]
    f = line.split(",")
    w10, w50, w100 = int(f[3]), int(f[4]), int(f[5])
    t_best, t_total = float(f[6]), float(f[7])

    inst = load_instance(a.inst)
    if os.path.getsize(sol) > 0:
        idx = np.atleast_1d(np.loadtxt(sol, dtype=np.int64)) - 1
    else:
        idx = np.zeros(0, dtype=np.int64)
    obj = objective(inst, idx)
    feas = check_feasible(inst, idx)
    tag = os.path.basename(a.inst).rsplit(".", 1)[0]
    res = dict(inst=tag, solver="chils", p=a.p, threads=a.threads, T=a.T, seed=a.seed,
               obj=obj, feasible_cpu_check=feas,
               traj=[(0.1 * a.T, w10 / scale), (0.5 * a.T, w50 / scale), (t_total, obj)],
               w_int=[w10, w50, w100], scale=scale, t_best=t_best, t_algo=t_total,
               wall_incl_parse=wall, graph_n=meta["n"], graph_m=meta["m"],
               graph_export_s=meta["export_total_s"], host=platform.node(), cmd=" ".join(cmd))
    with open(a.out, "w") as fo:
        json.dump(res, fo)
    print(json.dumps({k: v for k, v in res.items() if k != "traj"}))


if __name__ == "__main__":
    main()
