#!/usr/bin/env python3
"""
Two checks of the RLS baseline results (paper_out/res_rls), run in wdpx_killtest/:
    python verify_rls.py --out paper_out                  # report only (writes nothing)
    python verify_rls.py --out paper_out --clean_unsafe   # also delete records that are NOT int32-safe,
                                                          # so that run_rls.py reruns them
Run --clean_unsafe only when run_rls.py is not running.

1. int32 overflow (every record).  RLS keeps weights and all intermediate sums in 32-bit int; its
   reduction rules sum the weights of a vertex's whole hard + soft neighbourhood.  With the scale that
   was used for the record (field 'scale'), B_max = max_v [w_v + sum_{N_H(v)} w_u + sum_{N_S(v)} (w_u + p_vu)]
   (integers) is recomputed.  B_max > 2^31-1 => the run is invalid ('UNSAFE').
2. Conversion (certified instances, N <= 2000).  The .gis file is written with the same scale and the
   same code as for the RLS run, parsed back from disk, and the GIS objective of Gurobi's proven-optimal
   allocation is evaluated from the parsed file.  It must equal optimum x scale up to rounding
   (0.5 per selected bid and per soft pair inside the allocation), and the allocation must be
   independent in the parsed hard edges.  'RLS>opt' flags records whose RLS value exceeds the proven
   optimum, which is impossible for a correct run.
"""
import argparse
import json
import os
import tempfile

import numpy as np

from analyze_paper import Data
from check_rls import plan
from rls_baseline import INT32_MAX, gis_data, write_gis
from wdpx_common import load_instance

EXACT = ("gurobi", "cpsat", "gurobi_miqp")


def parse_gis(path):
    """Read a .gis file back: (n, w[n], hard edges (m,2), soft (u, v, p)), 0-based."""
    with open(path) as f:
        lines = [ln for ln in f if not ln.startswith("c")]
    _, _, n, m, ms = lines[0].split()
    n, m, ms = int(n), int(m), int(ms)
    body = lines[1:]
    if len(body) != m + n + ms:
        raise ValueError(f"line count {len(body)} != {m}+{n}+{ms}")
    hard = np.array([ln.split()[1:3] for ln in body[:m]], dtype=np.int64).reshape(-1, 2) - 1
    vv = np.array([ln.split()[1:3] for ln in body[m:m + n]], dtype=np.int64).reshape(-1, 2)
    if not all(ln.startswith("e ") for ln in body[:m]) or not all(ln.startswith("v ") for ln in body[m:m + n]) \
            or not all(ln.startswith("s ") for ln in body[m + n:]):
        raise ValueError("unexpected line prefixes")
    w = np.zeros(n, dtype=np.int64)
    w[vv[:, 0] - 1] = vv[:, 1]
    soft = np.array([ln.split()[1:4] for ln in body[m + n:]], dtype=np.int64).reshape(-1, 3)
    soft[:, :2] -= 1
    return n, w, hard, soft


def gis_value(sel, w, hard, soft):
    x = np.zeros(len(w), dtype=bool)
    x[sel] = True
    indep = not bool(np.any(x[hard[:, 0]] & x[hard[:, 1]])) if len(hard) else True
    inside = x[soft[:, 0]] & x[soft[:, 1]] if len(soft) else np.zeros(0, bool)
    return int(w[x].sum() - soft[inside, 2].sum()), indep


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper_out")
    ap.add_argument("--clean_unsafe", action="store_true")
    ap.add_argument("--max_n", type=int, default=None, help="skip instances with N > max_n")
    a = ap.parse_args()
    D = Data(a.out)
    rows, unsafe_files, conv_fail = [], [], []
    inst_cache = {}
    for n, s, k, T in plan():
        if a.max_n is not None and n > a.max_n:
            continue
        tag = f"reg_{n}_s{s}"
        name = f"{tag}_k{k:g}_rls_T{T:g}"
        fn = os.path.join(a.out, "res_rls", name + ".json")
        ipath = os.path.join(a.out, "inst", f"{tag}.npz")
        epath = os.path.join(a.out, "ext", f"{tag}_border.npz")
        if not os.path.exists(fn) or not os.path.exists(ipath):
            continue
        r = json.load(open(fn))
        if r.get("scale") is None:
            continue
        if (n, s) not in inst_cache:
            inst_cache.clear()                         # keep one instance in memory
            inst_cache[(n, s)] = load_instance(ipath)
        inst = inst_cache[(n, s)]
        g = gis_data(inst, epath, k, scale=int(r["scale"]))
        safe = bool(g["int32_safe"])
        if not safe:
            unsafe_files.append(fn)
        conv, rls_gt_opt, opt_gap = "-", "-", None
        if n <= 2000:
            opt = [x for x in D.find(n=n, s=s, form="border", kappa=k)
                   if x["method"] in EXACT and x.get("optimal") and x.get("obj") is not None]
            if opt:
                best = max(opt, key=lambda x: x["obj"])
                sel = D.sel(best)
                if sel is not None:
                    sel = np.asarray(sel, dtype=np.int64)
                    with tempfile.TemporaryDirectory() as td:
                        gp = os.path.join(td, "x.gis")
                        write_gis(gp, g["w_int"], g["H"], g["ei"], g["ej"], g["p_int"])
                        _, wp, hard, soft = parse_gis(gp)
                    val, indep = gis_value(sel, wp, hard, soft)
                    x = np.zeros(len(g["w"]), dtype=bool)
                    x[sel] = True
                    npair_in = int(np.sum(x[g["ei"]] & x[g["ej"]])) if len(g["ei"]) else 0
                    expected = best["obj"] * g["scale"]
                    tol = 0.5 * (len(sel) + npair_in) + 1e-9 * abs(expected) + 1
                    ok = indep and abs(val - expected) <= tol
                    conv = "OK" if ok else f"FAIL(indep={indep}, diff={val - expected:.1f}, tol={tol:.1f})"
                    if not ok:
                        conv_fail.append(name)
                    if r.get("obj_int") is not None:
                        rls_gt_opt = "YES" if r["obj_int"] > expected + tol else "no"
                        opt_gap = 100 * (best["obj"] - r["obj"]) / best["obj"]
        rows.append((n, s, k, r["scale"], g["B_max_int"], g["B_max_int"] / INT32_MAX, safe, conv,
                     rls_gt_opt, opt_gap, r.get("wrapper_version")))
        print(f"{name:32s} scale={r['scale']:>9d} B_max={g['B_max_int']:>14d} ({g['B_max_int'] / INT32_MAX:7.2f} x 2^31) "
              f"{'safe' if safe else 'UNSAFE':6s} conversion={conv} RLS>opt={rls_gt_opt} "
              f"RLS gap to opt={'-' if opt_gap is None else f'{opt_gap:.3f}%'} v{r.get('wrapper_version')}",
              flush=True)

    print("\nSummary by N (records / int32-unsafe / conversion checked / conversion failed / RLS > optimum):")
    for n in sorted({x[0] for x in rows}):
        R = [x for x in rows if x[0] == n]
        print(f"  N={n:>7d}: {len(R):3d} / {sum(not x[6] for x in R):3d} / "
              f"{sum(x[7] != '-' for x in R):3d} / {sum(x[7].startswith('FAIL') for x in R):3d} / "
              f"{sum(x[8] == 'YES' for x in R):3d}   max B/2^31 = {max(x[5] for x in R):.2f}")
    print(f"\nint32-unsafe records: {len(unsafe_files)};  conversion failures: {len(conv_fail)}")
    if conv_fail:
        print("  conversion FAILED for:", *conv_fail, sep="\n    ")
    if a.clean_unsafe and unsafe_files:
        for f in unsafe_files:
            os.remove(f)
        print(f"[clean] deleted {len(unsafe_files)} int32-unsafe records; rerun them with run_rls.py "
              f"(rls_baseline.py version 4 chooses an overflow-safe scale)")


if __name__ == "__main__":
    main()
