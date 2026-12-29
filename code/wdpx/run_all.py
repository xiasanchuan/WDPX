#!/usr/bin/env python3
"""
Resource-aware job scheduler (Job / run_jobs, also used by run_paper.py) + the WDP-X kill-test plan.

All jobs run CONCURRENTLY as soon as their dependencies are done. Every job is pinned (taskset)
to its own disjoint set of cores; ready jobs are started longest-first and smaller jobs back-fill
free cores. Jobs whose result file already exists are skipped (restart = resume); --rerun forces.

Kill-test plan:
  nohup python run_all.py > run_all.log 2>&1 &
  python run_all.py --dry_run
"""
import argparse
import json
import os
import signal
import subprocess
import sys
import time

HERE = os.path.dirname(os.path.abspath(__file__))
CHILS_METHODS = ("ignore", "ignore_qils", "lro")
ONE_CORE_METHODS = ("greedy_qils",)


class Job:
    def __init__(self, name, cmd, ncores=1, gpu=False, est=60.0, deps=(), out=None, host=None):
        self.name, self.cmd, self.ncores, self.gpu, self.est = name, cmd, int(ncores), gpu, float(est)
        self.deps, self.out, self.host = list(deps), out, host
        self.wait_files = []                     # outputs of jobs run on another machine
        self.state = "wait"                      # wait | run | done | failed | skipped
        self.proc = self.logf = None
        self.cores, self.gid = [], None
        self.t0 = self.t1 = None


def gurobi_ok(py):
    code = ("import gurobipy as gp\nm = gp.Model(); m.Params.OutputFlag = 0\nx = m.addVars(3000)\n"
            "m.setObjective(x.sum(), gp.GRB.MAXIMIZE); m.addConstr(x.sum() <= 1); m.optimize()\n")
    try:
        return subprocess.run([py, "-c", code], capture_output=True, timeout=180).returncode == 0
    except Exception:
        return False


def run_jobs(jobs, cores, gpus, logdir, pilot, pin=True, rerun=False, dry_run=False,
             progress_every=60.0, always_run=("warmup_numba",), numba_cache=None, wait_timeout_h=12.0):
    """Run a list of Job objects on `cores` CPU cores and the GPU indices in `gpus`.
    A job starts when its local dependencies are done AND all its wait_files exist (results of
    jobs that another machine runs on the shared filesystem).
    Returns the list of failed/skipped job names."""
    by = {}
    for j in jobs:
        if j.name in by:
            raise ValueError(f"duplicate job name {j.name}")
        by[j.name] = j
    for j in jobs:
        for d in j.deps:
            if d not in by:
                raise ValueError(f"job {j.name}: unknown dependency {d}")
        if j.ncores > cores:
            raise ValueError(f"job {j.name} needs {j.ncores} cores > {cores}")
        if j.gpu and not gpus:
            raise ValueError(f"job {j.name} needs a GPU but none is configured")
        if j.name not in always_run and not rerun and j.out and os.path.exists(j.out):
            j.state = "done"
    todo = [j for j in jobs if j.state == "wait"]
    work_cs = sum(j.est * j.ncores for j in todo)
    crit = max((j.est for j in todo), default=0)
    n_remote = sum(bool(j.wait_files) for j in todo)
    print(f"[plan] {len(jobs)} jobs, {len(jobs) - len(todo)} already done, {len(todo)} to run "
          f"({n_remote} also wait for results of the other machine); cores={cores}, gpus={gpus}",
          flush=True)
    print(f"[plan] work = {work_cs / 3600:.1f} core-h -> wall >= max({work_cs / cores / 60:.0f} min, "
          f"longest job {crit / 60:.0f} min)", flush=True)
    if dry_run:
        for j in todo:
            print(f"  {j.name:60s} cores={j.ncores:3d} gpu={int(j.gpu)} est={j.est:7.0f}s deps={len(j.deps)}")
        return []

    os.makedirs(logdir, exist_ok=True)
    free = list(range(cores))
    gfree = list(gpus)
    t_start = time.time()
    last_activity = t_start
    last_print = [0.0]

    def kill_all(*_):
        for j in jobs:
            if j.state == "run" and j.proc.poll() is None:
                try:
                    os.killpg(j.proc.pid, signal.SIGTERM)
                except Exception:
                    pass
        print("[sched] interrupted, children terminated", flush=True)
        sys.exit(1)

    signal.signal(signal.SIGTERM, kill_all)
    signal.signal(signal.SIGINT, kill_all)

    def launch(j):
        try:
            cmd = j.cmd() if callable(j.cmd) else j.cmd
        except Exception as e:
            j.state = "failed"
            print(f"[fail] {j.name}: cannot build command ({e})", flush=True)
            return
        j.cores = free[:j.ncores]
        del free[:j.ncores]
        if j.gpu:
            j.gid = gfree.pop(0)
        env = dict(os.environ, WDP_PILOT=pilot)
        if numba_cache:
            env["NUMBA_CACHE_DIR"] = numba_cache
        for v in ("OMP_NUM_THREADS", "MKL_NUM_THREADS", "OPENBLAS_NUM_THREADS", "NUMBA_NUM_THREADS"):
            env[v] = str(j.ncores)
        if j.gpu:
            env["CUDA_VISIBLE_DEVICES"] = str(j.gid)
        full = (["taskset", "-c", ",".join(map(str, j.cores))] if pin else []) + [str(c) for c in cmd]
        j.logf = open(os.path.join(logdir, j.name + ".log"), "w")
        j.logf.write(" ".join(full) + "\n\n")
        j.logf.flush()
        j.proc = subprocess.Popen(full, stdout=j.logf, stderr=subprocess.STDOUT, cwd=HERE, env=env,
                                  start_new_session=True)
        j.state, j.t0 = "run", time.time()

    while True:
        for j in jobs:
            if j.state == "run" and j.proc.poll() is not None:
                rc = j.proc.returncode
                j.t1 = time.time()
                j.logf.close()
                free.extend(j.cores)
                free.sort()
                if j.gid is not None:
                    gfree.append(j.gid)
                    gfree.sort()
                ok = rc == 0 and (j.out is None or os.path.exists(j.out))
                j.state = "done" if ok else "failed"
                print(f"[{'done' if ok else 'FAIL'}] {j.name}  ({(j.t1 - j.t0) / 60:.1f} min, rc={rc})",
                      flush=True)
        changed = True
        while changed:
            changed = False
            for j in jobs:
                if j.state == "wait" and any(by[d].state in ("failed", "skipped") for d in j.deps):
                    j.state = "skipped"
                    changed = True
                    print(f"[skip] {j.name} (dependency failed)", flush=True)
        ready = [j for j in jobs if j.state == "wait" and all(by[d].state == "done" for d in j.deps)
                 and all(os.path.exists(f) for f in j.wait_files)]
        ready.sort(key=lambda j: (-j.est, -j.ncores))
        for j in ready:
            if j.ncores <= len(free) and (not j.gpu or gfree):
                launch(j)
        running = [j for j in jobs if j.state == "run"]
        waiting = [j for j in jobs if j.state == "wait"]
        if not running and not waiting:
            break
        now = time.time()
        if running or ready:
            last_activity = now
        elif waiting:
            remote = [f for j in waiting for f in j.wait_files if not os.path.exists(f)]
            if not remote:
                print("[sched] deadlock: waiting jobs with unmet dependencies", flush=True)
                break
            if now - last_activity > wait_timeout_h * 3600:
                print(f"[sched] gave up after {wait_timeout_h} h waiting for the other machine; "
                      f"missing e.g. {remote[:3]}", flush=True)
                break
            if now - last_print[0] >= progress_every:
                print(f"[sched] idle, waiting for {len(set(remote))} result files of the other machine, "
                      f"e.g. {os.path.basename(remote[0])}", flush=True)
        if now - last_print[0] >= progress_every:
            last_print[0] = now
            busy = cores - len(free)
            rem_cs = sum(max(0.0, j.est - (now - j.t0)) * j.ncores for j in running) + \
                sum(j.est * j.ncores for j in waiting)
            rem_crit = max([max(0.0, j.est - (now - j.t0)) for j in running] +
                           [j.est for j in waiting] + [0.0])
            nd = sum(j.state == "done" for j in jobs)
            print(f"[{(now - t_start) / 60:6.1f} min] running {len(running)} (cores busy {busy}/{cores}, "
                  f"gpus busy {len(gpus) - len(gfree)}/{len(gpus)}), waiting {len(waiting)}, "
                  f"done {nd}/{len(jobs)}; est. remaining ~{max(rem_cs / cores, rem_crit) / 60:.0f} min",
                  flush=True)
        time.sleep(1.0)

    bad = [j.name for j in jobs if j.state in ("failed", "skipped")]
    print(f"[sched] finished in {(time.time() - t_start) / 60:.1f} min; failed/skipped: {len(bad)}",
          flush=True)
    for b in bad:
        print("   ", b, flush=True)
    return bad


# ===================================================================== kill-test plan
def build_killtest_jobs(a):
    py, out = a.py, a.out
    res, work = os.path.join(out, "res"), os.path.join(out, "work")
    inst = lambda n: os.path.join(a.pilot, "pilot_out", "inst", f"reg_{n}_s1.npz")  # noqa: E731
    ext = lambda n: os.path.join(out, "ext", f"reg_{n}_s1_border.npz")             # noqa: E731
    setup = lambda n: 5.0 + 3e-4 * n                                                  # noqa: E731
    jobs = [Job("warmup_numba", [py, "wdpx_common.py"], 1, est=30)]
    for n in a.sizes:
        dep = []
        if not os.path.exists(inst(n)):
            jobs.append(Job(f"gen_inst_{n}", [py, os.path.join(a.pilot, "gen_cauction.py"), "--dist",
                                              "regions", "--n_bids", str(n), "--seed", "1", "--workers",
                                              "32", "--out", inst(n)], 32, est=60 + n / 2000,
                            out=inst(n)))
            dep = [f"gen_inst_{n}"]
        jobs.append(Job(f"ext_{n}", [py, "gen_externality.py", "--inst", inst(n), "--out", ext(n)], 2,
                        est=10 + n / 1000, deps=dep, out=ext(n)))
    ne = a.exact_size
    if ne in a.sizes:
        for s in a.exact_solvers:
            for k in a.kappas:
                name = f"reg_{ne}_s1_k{k}_{s}_T{a.tex:g}"
                jobs.append(Job(name, [py, "exact_baseline.py", "--solver", s, "--inst", inst(ne),
                                       "--ext", ext(ne), "--kappa", str(k), "--time_limit", f"{a.tex:g}",
                                       "--threads", str(a.cp), "--out", os.path.join(res, name + ".json")],
                                a.cp, est=a.tex + 120, deps=[f"ext_{ne}"],
                                out=os.path.join(res, name + ".json")))
    for n in a.sizes:
        for k in a.kappas:
            for T in a.budgets:
                for seed in a.seeds:
                    for m in CHILS_METHODS + ONE_CORE_METHODS:
                        name = f"reg_{n}_s1_k{k}_{m}_T{T:g}" + ("" if seed == 0 else f"_s{seed}")
                        jobs.append(Job(name, [py, "wdpx_solve.py", "--method", m, "--inst", inst(n),
                                               "--ext", ext(n), "--kappa", str(k), "--T", f"{T:g}",
                                               "--chils", a.chils, "--p", str(a.cp), "--threads",
                                               str(a.cp), "--seed", str(seed), "--work", work,
                                               "--out", os.path.join(res, name + ".json")],
                                        a.cp if m in CHILS_METHODS else 1, est=T + setup(n),
                                        deps=[f"ext_{n}", "warmup_numba"],
                                        out=os.path.join(res, name + ".json")))
    if a.gpus:
        for n in a.sizes:
            for k in a.kappas:
                base = f"reg_{n}_s1_k{k}_dsb"
                raw = os.path.join(res, base + "_raw.json")
                sel = os.path.join(work, base + "_best.npz")
                jobs.append(Job(base + "_raw", [py, "dsb_x.py", "--algo", "dsb", "--inst", inst(n),
                                                "--ext", ext(n), "--kappa", str(k), "--device", "cuda:0",
                                                "--steps", a.dsb_steps, "--xi", a.dsb_xi,
                                                "--seeds", a.dsb_seeds, "--alpha", "1.0",
                                                "--out_json", raw, "--out_sel", sel],
                                4, gpu=True, est=30 + n / 500, deps=[f"ext_{n}"], out=raw))
                for T in a.budgets:
                    name = f"reg_{n}_s1_k{k}_dsb_qils_T{T:g}"

                    def polish(raw=raw, sel=sel, T=T, n=n, k=k, name=name):
                        tcfg = float(json.load(open(raw))["t_best_cfg"])
                        return [py, "wdpx_solve.py", "--method", "polish", "--label", "dsb_qils",
                                "--budget", f"{T:g}", "--init", sel, "--t_offset", f"{tcfg}",
                                "--T", f"{max(1.0, T - tcfg)}", "--inst", inst(n), "--ext", ext(n),
                                "--kappa", str(k), "--work", work,
                                "--out", os.path.join(res, name + ".json")]
                    jobs.append(Job(name, polish, 1, est=T + setup(n),
                                    deps=[base + "_raw", "warmup_numba"],
                                    out=os.path.join(res, name + ".json")))
    return jobs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--pilot", default=os.path.join(HERE, "..", "wdp_pilot"))
    ap.add_argument("--out", default=os.path.join(HERE, "kt_out"))
    ap.add_argument("--chils", default=None, help="default <pilot>/CHILS/CHILS")
    ap.add_argument("--sizes", default="10000,100000")
    ap.add_argument("--kappas", default="0.05,0.2,0.5")
    ap.add_argument("--budgets", default="60,300")
    ap.add_argument("--seeds", default="0,1,2")
    ap.add_argument("--tex", type=float, default=3600)
    ap.add_argument("--exact_size", type=int, default=10000)
    ap.add_argument("--exact_solver", default="auto", choices=["auto", "gurobi", "cpsat", "both", "none"])
    ap.add_argument("--cp", type=int, default=16, help="threads per CHILS / exact job")
    ap.add_argument("--cores", type=int, default=os.cpu_count())
    ap.add_argument("--gpus", default="0,1", help="GPU indices, '' = no dSB")
    ap.add_argument("--dsb_steps", default="2000,5000")
    ap.add_argument("--dsb_xi", default="0.5,1")
    ap.add_argument("--dsb_seeds", default="0,1")
    ap.add_argument("--no_pin", action="store_true")
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--progress_every", type=float, default=60)
    a = ap.parse_args()

    os.chdir(HERE)
    a.pilot, a.out = os.path.abspath(a.pilot), os.path.abspath(a.out)
    a.chils = os.path.abspath(a.chils or os.path.join(a.pilot, "CHILS", "CHILS"))
    a.sizes = [int(s) for s in a.sizes.split(",") if s]
    a.kappas = [float(s) for s in a.kappas.split(",") if s]
    a.budgets = [float(s) for s in a.budgets.split(",") if s]
    a.seeds = [int(s) for s in a.seeds.split(",") if s]
    a.gpus = [int(s) for s in a.gpus.split(",") if s.strip()]
    for d in ("ext", "res", "work", "logs", "summary"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    if not os.access(a.chils, os.X_OK):
        sys.exit(f"CHILS binary not found: {a.chils}  (build it with ../wdp_pilot/run_mwis.sh)")
    a.exact_solvers = {"auto": ["gurobi"] if gurobi_ok(a.py) else ["cpsat"], "both": ["gurobi", "cpsat"],
                       "none": [], "gurobi": ["gurobi"], "cpsat": ["cpsat"]}[a.exact_solver]
    print(f"[plan] exact solvers: {a.exact_solvers}", flush=True)
    jobs = build_killtest_jobs(a)
    run_jobs(jobs, a.cores, a.gpus, os.path.join(a.out, "logs"), a.pilot, pin=not a.no_pin,
             rerun=a.rerun, dry_run=a.dry_run, progress_every=a.progress_every)
    if not a.dry_run:
        subprocess.run([a.py, "summarize_killtest.py", "--res", os.path.join(a.out, "res"),
                        "--out", os.path.join(a.out, "summary")], cwd=HERE)


if __name__ == "__main__":
    main()
