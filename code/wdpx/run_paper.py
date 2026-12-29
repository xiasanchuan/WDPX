#!/usr/bin/env python3
"""
All experiments for the paper, split over two machines that share the filesystem.

  PU3 (120 cores, GPUs 0,1):   ils, econ, misspec            (economics core of the paper)
  PU1 (150 cores, GPUs 0-3):   sb, exact, scale, robust      (benchmark, quality, scale, robustness)

  on PU3:  nohup python run_paper.py --machine PU3 > run_paper_PU3.log 2>&1 &
  on PU1:  nohup python run_paper.py --machine PU1 > run_paper_PU1.log 2>&1 &
  (single machine: --machine all --cores N --gpus 0,1)
  --dry_run shows the plan; finished jobs are skipped on restart; both machines may start in any
  order: a job that needs a result produced on the other machine waits for that file.
  Every comparison table uses results from ONE machine (all methods of an (instance, kappa,
  budget) cell are owned by the same machine), so time budgets are comparable.

Groups
  econ    price of ignoring externalities: N in {1e4, 1e5} x 5 instances x 8 kappas,
          CHILS-ignoring-externalities vs two-phase (CHILS -> GISP-ILS)
  misspec auctioneer uses a wrong interference strength: solve with kappa_hat = factor * kappa,
          evaluate at the true kappa (1e5 x 3 instances, kappa in {0.3, 0.5, 0.8})
  ils     GISP-ILS perturbation variants; the best one is used by every two-phase / polish job
  exact   quality vs proven optimum / bound: N in {500, 1000, 2000} x 3 instances, Gurobi 1800 s
  robust  alternative externality form (flat cost per shared border edge), 1e5 x 3 instances
  scale   N = 1e6
  sb      physics-inspired GPU solvers (dSB, SA) vs CP-SAT, Gurobi, CHILS, two-phase;
          kappa 0 (plain WDP), 0.2, 0.5; N in {1e4, 1e5, 5e5}
"""
import argparse
import glob
import json
import os
import socket
import subprocess
import sys
from collections import defaultdict

from run_all import HERE, Job, gurobi_ok, run_jobs

ILS_VARIANTS = [(0, 1), (1, 3), (2, 3), (2, 6), (3, 3)]
MACHINES = {
    "PU3": dict(cores=120, gpus="0,1", groups=("ils", "econ", "misspec"), chils="CHILS/CHILS"),
    "PU1": dict(cores=150, gpus="0,1,2,3", groups=("sb", "exact", "scale", "robust"), chils="CHILS_PU1/CHILS"),
}
# build order = ownership priority for jobs shared by several groups (first group owns the job)
BUILD_ORDER = ["ils", "sb", "exact", "scale", "robust", "econ", "misspec"]


def workers_for(n):
    """generator processes: ~100 bids per generator task (8 tasks / worker)."""
    return int(min(64, max(1, round(n / 800))))


def setup_est(n):
    return 5.0 + 3e-4 * n


def kstr(k):
    return f"{k:g}"


def chils_runs(path):
    if not os.access(path, os.X_OK):
        return False, "not found / not executable"
    try:
        subprocess.run([path, "-h"], capture_output=True, timeout=30)
        return True, ""
    except OSError as e:          # e.g. Exec format error (binary built on the other architecture)
        return False, str(e)
    except subprocess.TimeoutExpired:
        return True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True, choices=["PU3", "PU1", "all"])
    ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--pilot", default=os.path.join(HERE, "..", "wdp_pilot"))
    ap.add_argument("--out", default=os.path.join(HERE, "paper_out"))
    ap.add_argument("--chils", default=None, help="default <pilot>/CHILS/CHILS (PU3), <pilot>/CHILS_PU1/CHILS (PU1)")
    ap.add_argument("--groups", default="econ,misspec,ils,exact,robust,scale,sb",
                    help="groups to build (each machine runs only the groups it owns)")
    ap.add_argument("--cores", type=int, default=None)
    ap.add_argument("--gpus", default=None)
    ap.add_argument("--cp", type=int, default=16, help="threads per CHILS / big MIP job")
    ap.add_argument("--exact_solver", default="auto", choices=["auto", "gurobi", "cpsat"])
    ap.add_argument("--pert", default="auto", help="'auto' (best ILS variant) or 'mode,k', e.g. 2,3")
    # econ
    ap.add_argument("--econ_sizes", default="10000,100000")
    ap.add_argument("--econ_T", default="10000:60,100000:300")
    ap.add_argument("--econ_insts", default="1,2,3,4,5")
    ap.add_argument("--econ_kappas", default="0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0")
    # misspec
    ap.add_argument("--mis_insts", default="1,2,3")
    ap.add_argument("--mis_kappas", default="0.3,0.5,0.8")
    ap.add_argument("--mis_factors", default="0.5,0.75,1.25,1.5")
    # exact
    ap.add_argument("--exact_sizes", default="500,1000,2000")
    ap.add_argument("--exact_insts", default="1,2,3")
    ap.add_argument("--exact_kappas", default="0.2,0.5,1.0")
    ap.add_argument("--exact_T", type=float, default=1800)
    ap.add_argument("--exact_threads", type=int, default=8)
    ap.add_argument("--exact_heur_T", type=float, default=60)
    # ils
    ap.add_argument("--ils_size", type=int, default=100000)
    ap.add_argument("--ils_kappas", default="0.5,0.8")
    ap.add_argument("--ils_seeds", default="0,1,2")
    ap.add_argument("--ils_T", type=float, default=300)
    # robust
    ap.add_argument("--robust_insts", default="1,2,3")
    ap.add_argument("--robust_kappas", default="0.2,0.5,0.8")
    # scale
    ap.add_argument("--scale_size", type=int, default=1000000)
    ap.add_argument("--scale_kappas", default="0.2,0.5")
    ap.add_argument("--scale_T", type=float, default=600)
    # sb
    ap.add_argument("--sb_sizes", default="10000,100000,500000")
    ap.add_argument("--sb_kappas", default="0,0.2,0.5")
    ap.add_argument("--sb_T", default="60,300")
    ap.add_argument("--sb_mip_T", type=float, default=1800)
    ap.add_argument("--sb_cpsat_T", type=float, default=600)
    ap.add_argument("--sb_mip_max_n_ext", type=int, default=100000,
                    help="MIP / CP-SAT with externalities only up to this N (model too large above)")
    ap.add_argument("--sb_steps", default="2000,10000")
    ap.add_argument("--sb_alpha", default="0.8,1.2")
    ap.add_argument("--no_pin", action="store_true")
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--no_analysis", action="store_true")
    ap.add_argument("--wait_timeout_h", type=float, default=12)
    ap.add_argument("--progress_every", type=float, default=60)
    a = ap.parse_args()

    os.chdir(HERE)
    py, me = a.py, a.machine
    a.pilot, a.out = os.path.abspath(a.pilot), os.path.abspath(a.out)
    if me == "all":
        owner = {g: "all" for g in BUILD_ORDER}
        cores = a.cores or os.cpu_count()
        gpus_s = a.gpus if a.gpus is not None else "0,1"
        chils = a.chils or os.path.join(a.pilot, "CHILS", "CHILS")
    else:
        owner = {g: m for m, cfg in MACHINES.items() for g in cfg["groups"]}
        cores = a.cores or MACHINES[me]["cores"]
        gpus_s = a.gpus if a.gpus is not None else MACHINES[me]["gpus"]
        chils = a.chils or os.path.join(a.pilot, MACHINES[me]["chils"])
    chils = os.path.abspath(chils)
    gpus = [int(s) for s in gpus_s.split(",") if s.strip()]
    groups = [g for g in BUILD_ORDER if g in set(x.strip() for x in a.groups.split(","))]
    local_groups = [g for g in groups if owner[g] == me]
    print(f"[plan] machine={me} ({socket.gethostname()}), local groups={local_groups}, cores={cores}, "
          f"gpus={gpus}", flush=True)
    for d in ("inst", "ext", "res", "work", "logs", "analysis", "numba_cache"):
        os.makedirs(os.path.join(a.out, d), exist_ok=True)
    res, work = os.path.join(a.out, "res"), os.path.join(a.out, "work")
    exact_solver = a.exact_solver
    if exact_solver == "auto":
        needs_mip = any(g in ("exact", "sb") for g in local_groups)
        exact_solver = ("gurobi" if gurobi_ok(py) else "cpsat") if needs_mip else "gurobi"
    ints = lambda s: [int(x) for x in s.split(",") if x]        # noqa: E731
    flts = lambda s: [float(x) for x in s.split(",") if x]      # noqa: E731

    J = {}
    cur = {"host": None}

    def add(job):
        if job.name not in J:
            job.host = cur["host"]
            J[job.name] = job
        return job.name

    def inst_path(n, s):
        return os.path.join(a.out, "inst", f"reg_{n}_s{s}.npz")

    def ext_path(n, s):
        return os.path.join(a.out, "ext", f"reg_{n}_s{s}_border.npz")

    def need(n, s):
        gname, ename = f"gen_{n}_s{s}", f"ext_{n}_s{s}"
        if gname not in J:
            wk = workers_for(n)
            add(Job(gname, [py, os.path.join(a.pilot, "gen_cauction.py"), "--dist", "regions",
                            "--n_bids", n, "--seed", s, "--workers", wk, "--out", inst_path(n, s)],
                    wk, est=30 + n / 1000, out=inst_path(n, s)))
            add(Job(ename, [py, "gen_externality.py", "--inst", inst_path(n, s), "--out", ext_path(n, s)],
                    2, est=10 + n / 500, deps=[gname], out=ext_path(n, s)))
        return ename

    def base(n, s, k, form):
        return f"reg_{n}_s{s}" + ("" if form == "border" else f"_{form}") + f"_k{kstr(k)}"

    def common(n, s, k, form):
        return ["--inst", inst_path(n, s), "--ext", ext_path(n, s), "--kappa", kstr(k), "--ext_form", form]

    ils_jobs = []

    def best_pert():
        if a.pert != "auto":
            m, k = (int(x) for x in a.pert.split(","))
            return m, k
        score, best_by_key, rows = defaultdict(list), defaultdict(float), []
        for fn in glob.glob(os.path.join(res, "*_ils_m*_k*_T*.json")):
            r = json.load(open(fn))
            if r.get("obj") is None:
                continue
            key = (r["inst"], r["kappa"])
            rows.append((r["method"], key, r["obj"]))
            best_by_key[key] = max(best_by_key[key], r["obj"])
        for lab, key, f in rows:
            score[lab].append(f / best_by_key[key])
        if not score:
            return 0, 1
        lab = max(score, key=lambda l: sum(score[l]) / len(score[l]))
        m, k = lab.split("_m")[1].split("_k")
        return int(m), int(k)

    def chils_threads(n):
        return a.cp if n >= 10000 else max(1, a.cp // 2)

    def heur(n, s, k, form, method, T, seed=0, label=None, pert=None, kappa_eval=None):
        e = need(n, s)
        lab = label or method
        name = f"{base(n, s, k, form)}_{lab}_T{T:g}" + (f"_r{seed}" if seed else "")
        out = os.path.join(res, name + ".json")
        th = chils_threads(n)
        uses_chils = method in ("ignore", "ignore_qils", "lro")
        argv = [py, "wdpx_solve.py", "--method", method] + common(n, s, k, form) + \
            ["--T", f"{T:g}", "--chils", chils, "--p", th, "--threads", th, "--seed", seed,
             "--work", work, "--out", out] + (["--label", label] if label else []) + \
            (["--kappa_eval", kstr(kappa_eval)] if kappa_eval is not None else [])
        deps = [e, "warmup_numba"]
        if method == "ignore":
            cmd = argv
        elif pert is not None:
            cmd = argv + ["--pert_mode", pert[0], "--k_pert", pert[1]]
        else:
            deps += ils_jobs
            cmd = lambda argv=argv: argv + ["--pert_mode", best_pert()[0], "--k_pert", best_pert()[1]]  # noqa: E731
        return add(Job(name, cmd, th if uses_chils else 1, est=T + setup_est(n), deps=deps, out=out))

    def mip(n, s, k, form, solver, T, threads):
        e = need(n, s)
        name = f"{base(n, s, k, form)}_{solver}_T{T:g}"
        out = os.path.join(res, name + ".json")
        return add(Job(name, [py, "exact_baseline.py", "--solver", solver] + common(n, s, k, form) +
                       ["--time_limit", f"{T:g}", "--threads", threads, "--out", out],
                       threads, est=T + 60 + 2e-3 * n, deps=[e], out=out))

    def gpu_solver(n, s, k, algo, budgets):
        e = need(n, s)
        b = base(n, s, k, "border")
        raw = os.path.join(res, f"{b}_{algo}_raw.json")
        sel = os.path.join(work, f"{b}_{algo}_best.npz")
        rname = add(Job(f"{b}_{algo}_raw", [py, "dsb_x.py", "--algo", algo] + common(n, s, k, "border") +
                        ["--device", "cuda:0", "--steps", a.sb_steps, "--alpha", a.sb_alpha,
                         "--out_json", raw, "--out_sel", sel],
                        4, gpu=True, est=120 + n / 200, deps=[e], out=raw))
        for T in budgets:
            name = f"{b}_{algo}_qils_T{T:g}"
            out = os.path.join(res, name + ".json")

            def cmd(raw=raw, sel=sel, T=T, out=out, n=n, s=s, k=k):
                tcfg = float(json.load(open(raw))["t_best_cfg"])
                m, kp = best_pert()
                return [py, "wdpx_solve.py", "--method", "polish", "--label", f"{algo}_qils",
                        "--budget", f"{T:g}", "--init", sel, "--t_offset", f"{tcfg}",
                        "--T", f"{max(1.0, T - tcfg)}"] + common(n, s, k, "border") + \
                    ["--work", work, "--pert_mode", m, "--k_pert", kp, "--out", out]
            add(Job(name, cmd, 1, est=T + setup_est(n), deps=[rname, "warmup_numba"] + ils_jobs, out=out))

    # ------------------------------------------------------------------ groups (BUILD_ORDER)
    for g in groups:
        cur["host"] = owner[g]
        if g == "ils":
            for k in flts(a.ils_kappas):
                for (m, kp) in ILS_VARIANTS:
                    for seed in ints(a.ils_seeds):
                        ils_jobs.append(heur(a.ils_size, 1, k, "border", "ignore_qils", a.ils_T, seed,
                                             label=f"ils_m{m}_k{kp}", pert=(m, kp)))
        elif g == "sb":
            sbT = flts(a.sb_T)
            for n in ints(a.sb_sizes):
                for k in flts(a.sb_kappas):
                    for T in sbT:
                        heur(n, 1, k, "border", "ignore", T)
                        heur(n, 1, k, "border", "ignore_qils", T)
                    if k == 0 or n <= a.sb_mip_max_n_ext:
                        mip(n, 1, k, "border", exact_solver, a.sb_mip_T, a.cp)
                        if exact_solver != "cpsat":
                            mip(n, 1, k, "border", "cpsat", a.sb_cpsat_T, a.cp)
                    for algo in ("dsb", "sa"):
                        gpu_solver(n, 1, k, algo, sbT)
        elif g == "exact":
            for n in ints(a.exact_sizes):
                for s in ints(a.exact_insts):
                    for k in flts(a.exact_kappas):
                        mip(n, s, k, "border", exact_solver, a.exact_T, a.exact_threads)
                        heur(n, s, k, "border", "ignore", a.exact_heur_T)
                        heur(n, s, k, "border", "ignore_qils", a.exact_heur_T)
        elif g == "scale":
            for k in flts(a.scale_kappas):
                heur(a.scale_size, 1, k, "border", "ignore", a.scale_T)
                heur(a.scale_size, 1, k, "border", "ignore_qils", a.scale_T)
        elif g == "robust":
            for s in ints(a.robust_insts):
                for k in flts(a.robust_kappas):
                    heur(100000, s, k, "flat", "ignore", 300)
                    heur(100000, s, k, "flat", "ignore_qils", 300)
        elif g == "econ":
            tmap = {int(x.split(":")[0]): float(x.split(":")[1]) for x in a.econ_T.split(",")}
            for n in ints(a.econ_sizes):
                for s in ints(a.econ_insts):
                    for k in flts(a.econ_kappas):
                        heur(n, s, k, "border", "ignore", tmap[n])
                        heur(n, s, k, "border", "ignore_qils", tmap[n])
        elif g == "misspec":
            for s in ints(a.mis_insts):
                for kt in flts(a.mis_kappas):
                    heur(100000, s, kt, "border", "ignore", 300)          # factor 0 and 1 come from
                    heur(100000, s, kt, "border", "ignore_qils", 300)     # the econ runs (same names)
                    for fac in flts(a.mis_factors):
                        heur(100000, s, round(kt * fac, 6), "border", "ignore_qils", 300,
                             label=f"misspec_t{kstr(kt)}", kappa_eval=kt)

    # ------------------------------------------------------------------ select local jobs
    local = [j for j in J.values() if j.host == me]
    for j in local:
        keep = []
        for d in j.deps:
            if d == "warmup_numba" or J[d].host == me:
                keep.append(d)
            else:
                j.wait_files.append(J[d].out)
        j.deps = keep
    local.insert(0, Job("warmup_numba", [py, "wdpx_common.py"], 1, est=30, host=me))
    uses_chils = any("--chils" in (j.cmd if isinstance(j.cmd, list) else []) or callable(j.cmd)
                     for j in local)
    if uses_chils and not a.dry_run:
        ok, msg = chils_runs(chils)
        if not ok:
            sys.exit(f"CHILS binary unusable on this machine: {chils} ({msg}).\nBuild it here, e.g.\n"
                     f"  git clone https://github.com/KarlsruheMIS/CHILS.git {os.path.dirname(chils)} && "
                     f"make -C {os.path.dirname(chils)} -j 16")
    print(f"[plan] exact solver={exact_solver}; {len(local)} local jobs of {len(J) + 1} in total", flush=True)
    cache = os.path.join(a.out, "numba_cache", me)
    os.makedirs(cache, exist_ok=True)
    bad = run_jobs(local, cores, gpus, os.path.join(a.out, "logs"), a.pilot, pin=not a.no_pin,
                   rerun=a.rerun, dry_run=a.dry_run, progress_every=a.progress_every,
                   numba_cache=cache, wait_timeout_h=a.wait_timeout_h)
    if not a.dry_run and not a.no_analysis:
        subprocess.run([py, "analyze_paper.py", "--out", a.out], cwd=HERE)
    if bad:
        print(f"[paper] {len(bad)} jobs failed/skipped - see {os.path.join(a.out, 'logs')}", flush=True)


if __name__ == "__main__":
    main()
