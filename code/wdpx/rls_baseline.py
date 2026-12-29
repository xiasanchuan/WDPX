#!/usr/bin/env python3
"""
Baseline: RLS (reduction-driven local search for the generalized independent set problem,
Liu, Zhou, Xu, Xiao, Hao, INFORMS J. Computing 2026; code https://github.com/INFORMSJoC/2025.1203)
on one WDP-X instance.

WDP-X -> GIS: vertices = bids (profit w_b), permanent edges = hard conflict graph H (shared item,
incl. XOR dummies), removable edges = soft pairs with penalty c_bb'(kappa).  RLS reads integers, so
profits and penalties are multiplied by `scale` and rounded.  Results go to a separate directory
(res_rls/) so that analyze_*.py do not count RLS among the best-known solutions.

Scale (wrapper version 4).  RLS stores weights and ALL intermediate sums in 32-bit int.  Its
reduction rules sum the weights of a vertex's whole hard + soft neighbourhood (and the penalties of
its soft edges), e.g. Graph.cpp reduction around line 1465:  sum += max(0, dynamic_weight[v])  over
all neighbours, with no overflow check.  Versions <= 3 only bounded the objective (scale = 4e8 / UB);
on the dense small instances (N <= 2000: ~80 hard neighbours per bid) the neighbourhood sums then
exceed 2^31, wrap around, unsafe reductions fire and RLS returns a wrong value at t = 0.  Now
    B_v   = w_v + sum_{u in N_H(v)} w_u + sum_{u in N_S(v)} (w_u + c_vu)     (largest int sum per v)
    scale = floor(min(4e8 / UB, 2^29 / max_v B_v))
so every such sum stays <= 2^29 (4x headroom for folded vertices) and the objective <= 4e8.
B_max_int (= max_v B_v after scaling) and int32_safe are stored in every result.

  python rls_baseline.py --inst paper_out/inst/reg_10000_s1.npz --ext paper_out/ext/reg_10000_s1_border.npz \
      --kappa 0.5 --T 60 --rls RLS/Code/RLS_x86_64 --work paper_out/work_rls \
      --out paper_out/res_rls/reg_10000_s1_k0.5_rls_T60.json

How RLS runs (from its output): it performs 10 independent runs ("turns"), each with the search
time limit RLS_TIME (setup_rls.sh patches the hard-coded 30 s to read RLS_TIME), and prints per turn
    turn:<i> / cost time: <s> / res:<int> search_time: <s> size: <n>
and at the end average_res / best res / 'size of best res'.  One turn is one RLS run with budget T,
so this wrapper uses TURN 1 ONLY:
  * RLS is stopped as soon as the turn-1 'res:' line appears (the other 9 turns are not run);
  * obj = turn-1 res / scale, t_best = turn-1 search_time (time at which that value was found);
  * the 'size:' printed by RLS is |S| of its reduction phase (S.vnum of the outer graph), NOT the
    number of selected bids; it is stored as rls_size_field and must not be read as a solution size;
  * only lines that START with 'res:' are parsed (the old parser also matched 'best res:' and
    'size of best res:', which gave obj = 0 or 1/scale - records of that version are invalid).
Safety limits, checked every 0.5 s:
  * wall clock: RLS is killed at T + grace (grace default max(60 s, T/2)); a turn can overrun T
    because RLS checks its clock only between search iterations;
  * memory: RLS is killed when its resident memory (VmRSS) exceeds --mem_gb GB.  (A virtual
    address-space cap is NOT used: RLS reserves address space it never touches and then dies with
    std::bad_alloc even on N = 100.)
stop_reason in the result: 'turn1' (normal), 'exit' (RLS ended by itself), 'time', 'mem'.
RLS output is line-buffered (stdbuf) into a file, so nothing printed before a kill is lost.
"""
import argparse
import json
import os
import platform
import re
import shutil
import signal
import subprocess
import sys
import time

import numpy as np
import scipy.sparse as sp

from wdpx_common import hard_graph, load_ext, load_instance, tag_of

WRAPPER_VERSION = 4
INT32_MAX = 2 ** 31 - 1
SAFE_SUM = 2 ** 29          # bound on every neighbourhood sum RLS forms in int32 (4x headroom)
OBJ_CAP = 4e8               # bound on the scaled objective (as in versions <= 3)
TURN_RE = re.compile(r"^res:\s*(-?\d+)\s+search_time:\s*([0-9.eE+-]+)\s+size:\s*(\d+)", re.M)


def write_gis(path, w_int, H, ei, ej, p_int):
    """RLS input format (read_graph_GIS): header 'p gis n m_hard m_soft', then m_hard lines
    'e u v', n lines 'v u w', m_soft lines 's u v p' (1-based)."""
    Hu = sp.triu(H, k=1).tocoo()
    hu, hv = Hu.row.astype(np.int64) + 1, Hu.col.astype(np.int64) + 1
    keep = p_int != 0
    su, sv, sp_ = ei[keep] + 1, ej[keep] + 1, p_int[keep]
    n = len(w_int)
    with open(path, "w") as fo:
        fo.write(f"c WDP-X instance converted by rls_baseline.py\np gis {n} {len(hu)} {len(su)}\n")
        for chunk in range(0, len(hu), 1 << 20):
            a, b = hu[chunk:chunk + (1 << 20)], hv[chunk:chunk + (1 << 20)]
            fo.write("".join(f"e {x} {y}\n" for x, y in zip(a.tolist(), b.tolist())))
        fo.write("".join(f"v {i + 1} {x}\n" for i, x in enumerate(w_int.tolist())))
        for chunk in range(0, len(su), 1 << 20):
            a, b, c = su[chunk:chunk + (1 << 20)], sv[chunk:chunk + (1 << 20)], sp_[chunk:chunk + (1 << 20)]
            fo.write("".join(f"s {x} {y} {z}\n" for x, y, z in zip(a.tolist(), b.tolist(), c.tolist())))
    return len(hu), int(keep.sum())


def nbhd_load(w, H, ei, ej, p):
    """B_v = w_v + sum_{u in N_H(v)} w_u + sum_{u in N_S(v)} (w_u + p_vu) for every v (float64; exact
    for integer inputs below 2^53).  H: hard graph (pattern only), (ei, ej, p): soft pairs."""
    w = np.asarray(w, dtype=np.float64)
    N = len(w)
    Hb = sp.csr_matrix((np.ones(H.nnz), H.indices, H.indptr), shape=H.shape)
    p = np.asarray(p, dtype=np.float64)
    soft = (np.bincount(ei, weights=w[ej] + p, minlength=N) +
            np.bincount(ej, weights=w[ei] + p, minlength=N)) if len(ei) else np.zeros(N)
    return w + Hb @ w + soft


def gis_data(inst, ext_path, kappa, scale=None):
    """Integer GIS data exactly as written for RLS.  scale=None: overflow-safe rule (version 4);
    otherwise the given scale (used by verify_rls.py to re-check old records)."""
    w = inst["w"]
    N, M = len(w), inst["n_items_real"]
    ptr, items = inst["ptr"], inst["items"]
    bid_of = np.repeat(np.arange(N, dtype=np.int64), np.diff(ptr))
    real = items < M
    size = np.maximum(np.bincount(bid_of[real], minlength=N), 1)
    cellmax = np.zeros(M)
    np.maximum.at(cellmax, items[real], (w / size)[bid_of[real]])
    UB = float(cellmax.sum())
    H = hard_graph(inst)
    if kappa > 0:
        ext = load_ext(ext_path, inst, kappa, "border")
        ei, ej, c = ext["ei"].astype(np.int64), ext["ej"].astype(np.int64), ext["c"]
    else:
        ei = ej = np.zeros(0, np.int64)
        c = np.zeros(0)
    B1 = float(nbhd_load(w, H, ei, ej, c).max()) if N else 0.0
    if scale is None:
        scale = max(1, int(min(OBJ_CAP / UB, SAFE_SUM / max(B1, 1e-300))))
    w_int = np.rint(w * scale).astype(np.int64)
    p_int = np.rint(c * scale).astype(np.int64)
    keep = p_int != 0                                  # pairs rounded to 0 are not written
    B_int = nbhd_load(w_int, H, ei[keep], ej[keep], p_int[keep])
    B_max_int = int(B_int.max()) if N else 0
    return dict(w=w, w_int=w_int, p_int=p_int, c=c, ei=ei, ej=ej, H=H, scale=int(scale), UB=UB,
                B_max_int=B_max_int, int32_safe=B_max_int <= INT32_MAX)


def rss_gb(pid):
    """Resident memory of a process in GB (0 if it is gone)."""
    try:
        with open(f"/proc/{pid}/status") as f:
            for line in f:
                if line.startswith("VmRSS:"):
                    return int(line.split()[1]) / 2 ** 20
    except OSError:
        pass
    return 0.0


def read_text(path):
    try:
        with open(path, errors="replace") as f:
            return f.read()
    except OSError:
        return ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", required=True)
    ap.add_argument("--ext", required=True)
    ap.add_argument("--kappa", type=float, required=True)
    ap.add_argument("--T", type=float, required=True, help="RLS search time limit per turn (s)")
    ap.add_argument("--rls", required=True, help="patched RLS binary (setup_rls.sh)")
    ap.add_argument("--work", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--keep_graph", action="store_true")
    ap.add_argument("--grace", type=float, default=None,
                    help="seconds allowed beyond T before RLS is killed (default max(60, T/2))")
    ap.add_argument("--mem_gb", type=float, default=8.0,
                    help="RLS is killed when its resident memory exceeds this (GB; 0 = no limit)")
    a = ap.parse_args()

    t0 = time.perf_counter()
    inst = load_instance(a.inst)
    g = gis_data(inst, a.ext, a.kappa)
    N = len(g["w"])
    w_int, p_int, H, ei, ej = g["w_int"], g["p_int"], g["H"], g["ei"], g["ej"]
    scale, UB = g["scale"], g["UB"]
    if not g["int32_safe"]:
        raise SystemExit(f"neighbourhood sum {g['B_max_int']} > 2^31-1 even at scale {scale}")
    if scale < 100:
        print(f"[rls] warning: scale = {scale} (coarse rounding)", flush=True)
    os.makedirs(a.work, exist_ok=True)
    gpath = os.path.join(a.work, os.path.basename(a.out).replace(".json", ".gis"))
    m_hard, m_soft = write_gis(gpath, w_int, H, ei, ej, p_int)
    t_setup = time.perf_counter() - t0

    env = dict(os.environ, RLS_TIME=str(int(round(a.T))))
    grace = a.grace if a.grace is not None else max(60.0, 0.5 * a.T)
    hard = a.T + grace
    cmd = [a.rls, gpath]
    if shutil.which("stdbuf"):
        cmd = ["stdbuf", "-oL", "-eL"] + cmd          # stdbuf execs RLS: same pid, line-buffered output
    opath, epath = gpath[:-4] + ".stdout", gpath[:-4] + ".stderr"
    stop_reason, peak = "exit", 0.0
    t1 = time.perf_counter()
    with open(opath, "w") as fo, open(epath, "w") as fe:
        pr = subprocess.Popen(cmd, stdout=fo, stderr=fe, env=env)

        def on_term(*_):                              # scheduler killed us: take RLS down too
            try:
                pr.kill()
            except Exception:
                pass
            sys.exit(1)

        signal.signal(signal.SIGTERM, on_term)
        signal.signal(signal.SIGINT, on_term)
        while pr.poll() is None:
            peak = max(peak, rss_gb(pr.pid))
            if TURN_RE.search(read_text(opath)):
                stop_reason = "turn1"
            elif time.perf_counter() - t1 > hard:
                stop_reason = "time"
            elif a.mem_gb > 0 and peak > a.mem_gb:
                stop_reason = "mem"
            else:
                time.sleep(0.5)
                continue
            pr.kill()
            break
        rc = pr.wait()
    wall = time.perf_counter() - t1
    stdout, stderr = read_text(opath), read_text(epath)
    for p in ([opath, epath] + ([] if a.keep_graph else [gpath])):
        try:
            os.remove(p)
        except OSError:
            pass

    m = TURN_RE.search(stdout)                        # turn 1 only
    ok = m is not None
    res_int = int(m.group(1)) if ok else None
    out = dict(inst=tag_of(a.inst), N=N, kappa=a.kappa, ext_form="border", method="rls", budget=a.T, T=a.T,
               obj=(res_int / scale) if ok else None, obj_int=res_int, scale=scale, UB_w=UB,
               B_max_int=g["B_max_int"], int32_safe=bool(g["int32_safe"]), scale_rule="v4",
               rls_size_field=int(m.group(3)) if ok else None, t_best=float(m.group(2)) if ok else None,
               wall_rls=wall, setup_s=t_setup, m_hard=m_hard, m_soft=m_soft, seed=0,
               stop_reason=stop_reason, timed_out=(stop_reason == "time"), hard_limit_s=hard,
               mem_gb=a.mem_gb, peak_rss_gb=peak, wrapper_version=WRAPPER_VERSION,
               feasible_cpu_check=ok, has_sel=False, returncode=rc, host=platform.node(),
               stdout_tail=stdout[-2000:], stderr_tail=stderr[-2000:])
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    with open(a.out, "w") as fo:
        json.dump(out, fo)
    print(json.dumps({k: v for k, v in out.items() if not k.endswith("_tail")}))
    if not ok:
        raise SystemExit(f"RLS gave no turn-1 result (stop={stop_reason}, rc={rc}, peak {peak:.1f} GB); "
                         f"see stdout_tail / stderr_tail in " + a.out)


if __name__ == "__main__":
    main()
