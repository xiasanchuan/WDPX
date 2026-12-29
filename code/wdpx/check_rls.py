#!/usr/bin/env python3
"""
Status of the RLS baseline runs (run_rls.py), on either machine:
    python check_rls.py --out paper_out            # report only
    python check_rls.py --out paper_out --clean    # also delete stale / crashed records so they are rerun
    python check_rls.py --out paper_out --redo_mem # also delete runs stopped at the MEMORY limit
                                                   # (to rerun them with a larger limit)
Run --clean / --redo_mem only when run_rls.py is NOT running on either machine.

Every planned job (same plan as run_rls.py, all groups, no N limit) is one of
  ok        result with an objective (the turn-1 value of RLS)
  noresult  RLS stopped at its time or memory limit before finishing turn 1
            (a valid outcome: kept, not rerun)
  stale     written by the first wrapper version (no 'timed_out' field): its parser also matched
            'best res:' / 'size of best res:' at the end of RLS's output, so obj is wrong (0 or
            1/scale) -> deleted by --clean, rerun
  crashed   no objective and not a time/memory stop (e.g. std::bad_alloc under the old
            address-space cap) -> deleted by --clean, rerun
  missing   no result file yet -> run by run_rls.py
"""
import argparse
import json
import os
from collections import Counter, defaultdict

ECON_K = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
EXACT_K = (0.2, 0.5, 1.0)
STATES = ("ok", "noresult", "stale", "crashed", "missing")


def plan():
    p = [(n, s, k, T) for n, T in ((10000, 60), (100000, 300)) for s in range(1, 6) for k in ECON_K]
    p += [(n, s, k, 60) for n in (100, 200, 300) for s in range(1, 6) for k in EXACT_K]
    p += [(n, s, k, 60) for n in (500, 1000, 2000) for s in range(1, 4) for k in EXACT_K]
    p += [(500000, 1, k, 300) for k in (0.2, 0.5)]
    return p


def classify(r):
    if "timed_out" not in r:
        return "stale"
    if r.get("obj") is not None:
        return "ok"
    if r.get("stop_reason") in ("time", "mem") or (r.get("timed_out") and "stop_reason" not in r):
        return "noresult"
    return "crashed"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="paper_out")
    ap.add_argument("--clean", action="store_true")
    ap.add_argument("--redo_mem", action="store_true")
    a = ap.parse_args()
    res_dir = os.path.join(a.out, "res_rls")
    status = {}
    detail = defaultdict(list)
    late = []
    for n, s, k, T in plan():
        tag = f"reg_{n}_s{s}"
        if not (os.path.exists(os.path.join(a.out, "inst", f"{tag}.npz")) and
                os.path.exists(os.path.join(a.out, "ext", f"{tag}_border.npz"))):
            continue                                   # run_rls.py skips these too
        name = f"{tag}_k{k:g}_rls_T{T:g}"
        f = os.path.join(res_dir, name + ".json")
        if not os.path.exists(f):
            st = "missing"
        else:
            try:
                r = json.load(open(f))
            except Exception:
                r = {"timed_out": False}               # unreadable -> crashed
            st = classify(r)
            if st == "ok" and r.get("t_best") is not None and r["t_best"] > T:
                late.append((name, r["t_best"]))
            if st in ("crashed", "noresult"):
                err = (r.get("stderr_tail") or "").strip().splitlines()[-1:] or [""]
                detail[st].append(f"{name}  stop={r.get('stop_reason')}  rc={r.get('returncode')}  "
                                  f"wall={r.get('wall_rls') or 0:.0f}s  peak={r.get('peak_rss_gb')}GB  "
                                  f"{err[0][:60]}")
        memstop = st == "noresult" and r.get("stop_reason") == "mem"
        status[name] = (n, st, f, memstop)

    by_n = defaultdict(Counter)
    for n, st, _, _ in status.values():
        by_n[n][st] += 1
    print(f"{'N':>7s}" + "".join(f"{x:>9s}" for x in STATES))
    for n in sorted(by_n):
        print(f"{n:7d}" + "".join(f"{by_n[n][x]:9d}" for x in STATES))
    tot = Counter(st for _, st, _, _ in status.values())
    print(f"{'total':>7s}" + "".join(f"{tot[x]:9d}" for x in STATES) + f"   ({len(status)} planned jobs)")
    print(f"results found after the budget T (t_best > T): {len(late)}", *late[:10], sep="\n  ")
    for st in ("noresult", "crashed"):
        if detail[st]:
            print(f"{st}:", *detail[st], sep="\n  ")
    if a.clean or a.redo_mem:
        nrm = 0
        for n, st, f, memstop in status.values():
            if (a.clean and st in ("stale", "crashed")) or (a.redo_mem and memstop):
                os.remove(f)
                nrm += 1
        what = " + ".join((["stale/crashed"] if a.clean else []) + (["memory-stopped"] if a.redo_mem else []))
        print(f"[clean] deleted {nrm} {what} records; run run_rls.py to rerun them and the missing ones")


if __name__ == "__main__":
    main()
