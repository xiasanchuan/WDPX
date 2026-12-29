#!/usr/bin/env python3
"""
RLS baseline runs (rls_baseline.py) on the existing instances, split over PU1 and PU3 (shared
filesystem).  Each job reserves cores according to its size (1 / 4 / 16 / 64 for N < 1e4 /
1e4 / 1e5 / 5e5) to cap memory: few large jobs run at the same time.  The split is computed identically on both machines (longest jobs
first, each to the machine with the smaller load per core), so each job runs exactly once.

  once, one machine after the other (binary is built per architecture):
      PU1: bash setup_rls.sh          PU3: bash setup_rls.sh
  then on both at the same time:
      PU1: nohup python run_rls.py --machine PU1 > run_rls_PU1.log 2>&1 &
      PU3: nohup python run_rls.py --machine PU3 > run_rls_PU3.log 2>&1 &
  when both have finished (on either machine):
      python analyze_rls.py --out paper_out
  (single machine: --machine all --cores N;  --dry_run shows the plan)

Plan (same instances and budgets as the paper):
  main   N = 1e4 (60 s) and 1e5 (300 s), instances 1-5, kappa in {0.1, ..., 1.0}     80 jobs
  exact  N in {100, 200, 300} x 5 inst and {500, 1000, 2000} x 3 inst,
         kappa in {0.2, 0.5, 1}, 60 s                                                 72 jobs
  sb     N = 5e5, instance 1, kappa in {0.2, 0.5}, 300 s                               2 jobs
Results: paper_out/res_rls/*.json (kept apart from paper_out/res/).
"""
import argparse
import os
import platform
import sys

from run_all import HERE, Job, run_jobs

ECON_K = (0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.8, 1.0)
EXACT_K = (0.2, 0.5, 1.0)
# usable cores; with the per-job slot sizes below at most 9 (PU1) / 8 (PU3) jobs of N = 1e5 or
# 2 / 2 jobs of N = 5e5 run at the same time
MACHINES = {"PU1": 150, "PU3": 130}


def split(jobs):
    """Deterministic LPT assignment of jobs to machines, weighted by core counts."""
    load = {m: 0.0 for m in MACHINES}
    owner = {}
    for j in sorted(jobs, key=lambda j: (-j.est, j.name)):
        m = min(MACHINES, key=lambda m: ((load[m] + j.est * j.ncores) / MACHINES[m], m))
        load[m] += j.est * j.ncores
        owner[j.name] = m
    return owner, load


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True, choices=["PU1", "PU3", "all"])
    ap.add_argument("--out", default=os.path.join(HERE, "paper_out"))
    ap.add_argument("--pilot", default=os.path.join(HERE, "..", "wdp_pilot"))
    ap.add_argument("--rls", default=os.path.join(HERE, "RLS", "Code", f"RLS_{platform.machine()}"))
    ap.add_argument("--cores", type=int, default=None)
    ap.add_argument("--groups", default="main,exact,sb")
    ap.add_argument("--max_n", type=int, default=None, help="only instances with N <= max_n")
    # RLS's resident memory grows by GBs per second on the small (N < 1e4) instances; these two
    # options give them a larger memory limit and, through the slots, fewer at the same time
    ap.add_argument("--mem_small", type=float, default=8.0, help="RSS limit (GB) per RLS job with N < 1e4")
    ap.add_argument("--slots_small", type=int, default=1, help="cores reserved per RLS job with N < 1e4")
    ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    a = ap.parse_args()
    os.chdir(HERE)
    out = os.path.abspath(a.out)
    if not (os.access(a.rls, os.X_OK) or a.dry_run):
        sys.exit(f"RLS binary not found: {a.rls}  (run: bash setup_rls.sh on this machine)")
    RES, WORK, LOGS = (os.path.join(out, d) for d in ("res_rls", "work_rls", "logs_rls"))
    for d in (RES, WORK, LOGS):
        os.makedirs(d, exist_ok=True)
    groups = set(a.groups.split(","))
    plan = []
    if "main" in groups:
        plan += [(n, s, k, T) for n, T in ((10000, 60), (100000, 300)) for s in range(1, 6) for k in ECON_K]
    if "exact" in groups:
        plan += [(n, s, k, 60) for n in (100, 200, 300) for s in range(1, 6) for k in EXACT_K]
        plan += [(n, s, k, 60) for n in (500, 1000, 2000) for s in range(1, 4) for k in EXACT_K]
    if "sb" in groups:
        plan += [(500000, 1, k, 300) for k in (0.2, 0.5)]
    if a.max_n is not None:
        plan = [p for p in plan if p[0] <= a.max_n]
    jobs = []
    for n, s, k, T in plan:
        tag = f"reg_{n}_s{s}"
        inst = os.path.join(out, "inst", f"{tag}.npz")
        ext = os.path.join(out, "ext", f"{tag}_border.npz")
        if not (os.path.exists(inst) and os.path.exists(ext)):
            print(f"[rls] skip {tag}: instance or externality file missing", flush=True)
            continue
        name = f"{tag}_k{k:g}_rls_T{T:g}"
        res = os.path.join(RES, name + ".json")
        # each machine passes its own binary (built for its architecture)
        # cores reserved per job are a proxy for memory: large instances block many slots, so only
        # a few of them run at the same time (RLS itself is single-threaded).  mem_gb is the resident-
        # memory limit of each RLS process (rls_baseline.py --mem_gb, RLS killed above it); with
        # --cores 64 the worst case per machine is 64 x 8 = 16 x 8 = 4 x 32 = 1 x 128 GB (<= 512 GB).
        slots = 64 if n >= 500000 else 16 if n >= 100000 else 4 if n >= 10000 else a.slots_small
        mem_gb = 128 if n >= 500000 else 32 if n >= 100000 else 8 if n >= 10000 else a.mem_small
        cmd = [a.py, "rls_baseline.py", "--inst", inst, "--ext", ext, "--kappa", f"{k:g}", "--T", f"{T:g}",
               "--rls", a.rls, "--work", WORK, "--out", res, "--mem_gb", f"{mem_gb:g}"]
        # rls_baseline.py stops RLS after its first turn (~T s), at the latest at T + max(60, T/2) s
        jobs.append(Job(name, cmd, slots, est=T + 20 + n / 2000, out=res))
    if a.machine == "all":
        local = jobs
        cores = a.cores or os.cpu_count()
    else:
        owner, load = split(jobs)
        local = [j for j in jobs if owner[j.name] == a.machine]
        cores = a.cores or MACHINES[a.machine]
        print("[rls] split (core-s / cores): " +
              ", ".join(f"{m}: {sum(owner[j.name] == m for j in jobs)} jobs, {load[m] / MACHINES[m] / 60:.1f} min"
                        for m in MACHINES), flush=True)
    for j in local:
        j.host = a.machine
    print(f"[rls] {len(local)} of {len(jobs)} jobs on {a.machine}, {cores} cores", flush=True)
    bad = run_jobs(local, cores, [], LOGS, os.path.abspath(a.pilot), pin=True,
                   rerun=a.rerun, dry_run=a.dry_run, progress_every=60, always_run=())
    if bad:
        print(f"[rls] {len(bad)} jobs failed - see {LOGS}", flush=True)


if __name__ == "__main__":
    main()
