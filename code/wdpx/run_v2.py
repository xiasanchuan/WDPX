#!/usr/bin/env python3
"""
Second batch of experiments for the IEEE Access version (reviewer-proofing), two machines that
share the filesystem, same scheduler and result conventions as run_paper.py.

  PU3 (140 cores, GPUs 0,1):  policy, noise, budget, struct, vcg            (economics; same machine as econ)
  PU1 (160 cores, GPUs 0-3):  exact2, miqp, seeds, scale2, steps, vcg_exact (quality, SB, scale)

  on PU3:  nohup python run_v2.py --machine PU3 > run_v2_PU3.log 2>&1 &
  on PU1:  nohup python run_v2.py --machine PU1 > run_v2_PU1.log 2>&1 &
  (single machine: --machine all --cores N --gpus 0,1;  --dry_run shows the plan;
   finished jobs are skipped on restart; --groups a,b restricts the groups)

Groups
  policy  exclusion rule (CHILS on H u S, one run per instance, scored at all kappas) and the
          two-phase method started from it (exclude_qils), N in {1e4, 1e5} x 5 inst x 8 kappas
  noise   independent repetitions (seed 1) of the naive and two-phase runs, 1e5 x 5 inst,
          kappa in {0.1, 0.2, 0.3, 0.5}: noise floor of the 'displaced winners' share
  budget  budget sensitivity, 1e5 x 3 inst, kappa in {0.3, 0.5, 1}, budgets 75 / 150 / 1200 s
          (300 s exists from econ)
  struct  market structure: item/bid ratio and bundle growth probability varied, 1e4 x 3 inst,
          8 kappas; separate tree paper_out/struct/ (does not touch the main results)
  exact2  proven optima N in {100, 200, 300} x 5 inst x kappa {0.2, 0.5, 1} (Gurobi, 3600 s) +
          heuristics; exclusion runs added for the existing N in {500, 1000, 2000}
  miqp    Gurobi MIQP form, warm-started with the best known solution, N in {500, 1000},
          3 inst, kappa {0.2, 0.5, 1}, 7200 s
  seeds   two more seeds (1, 2) for every heuristic and GPU solver of the SB table
  scale2  N = 1e6 with a larger CHILS share (chils_frac 0.65 / 0.8) and the exclusion start
  steps   dSB / SA with 5x and 10x more steps (N = 1e5, kappa 0 and 0.5); separate tree
          paper_out/steps/
  vcg     VCG payments (vcg.py, local window re-optimization) for the rules ignore / exclude /
          model: 1e4 x 5 inst x kappa {0.2, 0.5, 1}; 1e5 x 3 inst x kappa 0.5; window-size and
          ILS-time sensitivity on one instance. Runs after the policy / budget jobs of the same
          (instance, kappa) so that the 'model' allocation is the final best-found one.
  vcg_exact  exact VCG with Gurobi, N in {100, 200, 300} x 5 inst x kappa {0.2, 0.5, 1} x 3 rules,
          plus the local method on the same allocations (validation of the local estimate)
  vcg_d   window-size convergence of the local VCG estimate: 1e4 x 5 inst x kappa 0.5 x 3 rules
          x d in {5, 8, 12}; and d = 12 (window = whole grid) on the exact allocations N <= 300
          (needs the vcg_exact results). Jobs alternate between the machines; run on BOTH:
            PU3: python run_v2.py --machine PU3 --groups vcg_d
            PU1: python run_v2.py --machine PU1 --groups vcg_d
  VCG results go to paper_out/vcg/.
At the end analyze_paper.py and analyze_v2.py are run (the machine that finishes last has the
complete analysis: paper_out/analysis/ and paper_out/analysis_v2/).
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

MACHINES = {
    "PU3": dict(cores=140, gpus="0,1", groups=("policy", "noise", "budget", "struct", "vcg", "vcg_d"),
                chils="CHILS/CHILS"),
    "PU1": dict(cores=160, gpus="0,1,2,3", groups=("exact2", "miqp", "seeds", "scale2", "steps",
                                                    "vcg_exact"),
                chils="CHILS_PU1/CHILS"),
}
# vcg groups last: their dependencies are found by name among the jobs registered before them
BUILD_ORDER = ["policy", "noise", "budget", "struct", "exact2", "miqp", "seeds", "scale2", "steps",
               "vcg", "vcg_exact", "vcg_d"]
ECON_KAPPAS = "0.1,0.2,0.3,0.4,0.5,0.6,0.8,1.0"
# market-structure variants: (tag suffix, items per bid, add_item_prob); first = paper default
STRUCT_VARIANTS = [("M0.2_p0.85", 0.2, 0.85), ("M0.1_p0.85", 0.1, 0.85), ("M0.4_p0.85", 0.4, 0.85),
                   ("M0.2_p0.75", 0.2, 0.75), ("M0.2_p0.92", 0.2, 0.92)]


def kstr(k):
    return f"{k:g}"


def workers_for(n):
    return int(min(64, max(1, round(n / 800))))


def setup_est(n):
    return 5.0 + 3e-4 * n


def chils_runs(path):
    if not os.access(path, os.X_OK):
        return False, "not found / not executable"
    try:
        subprocess.run([path, "-h"], capture_output=True, timeout=30)
        return True, ""
    except OSError as e:
        return False, str(e)
    except subprocess.TimeoutExpired:
        return True, ""


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--machine", required=True, choices=["PU3", "PU1", "all"])
    ap.add_argument("--py", default=sys.executable)
    ap.add_argument("--pilot", default=os.path.join(HERE, "..", "wdp_pilot"))
    ap.add_argument("--out", default=os.path.join(HERE, "paper_out"))
    ap.add_argument("--chils", default=None)
    ap.add_argument("--groups", default=",".join(BUILD_ORDER))
    ap.add_argument("--cores", type=int, default=None)
    ap.add_argument("--gpus", default=None)
    ap.add_argument("--cp", type=int, default=16, help="threads per CHILS / big MIP job")
    ap.add_argument("--pert", default="auto", help="'auto' (best ILS variant of run_paper) or 'mode,k'")
    ap.add_argument("--econ_T", default="10000:60,100000:300")
    # exact2 / miqp
    ap.add_argument("--exact2_sizes", default="100,200,300")
    ap.add_argument("--exact2_insts", default="1,2,3,4,5")
    ap.add_argument("--exact_kappas", default="0.2,0.5,1.0")
    ap.add_argument("--exact2_T", type=float, default=3600)
    ap.add_argument("--exact_threads", type=int, default=8)
    ap.add_argument("--exact_heur_T", type=float, default=60)
    ap.add_argument("--old_exact_sizes", default="500,1000,2000")
    ap.add_argument("--old_exact_insts", default="1,2,3")
    ap.add_argument("--miqp_sizes", default="500,1000")
    ap.add_argument("--miqp_T", type=float, default=7200)
    # seeds / steps
    ap.add_argument("--sb_sizes", default="10000,100000,500000")
    ap.add_argument("--sb_kappas", default="0,0.2,0.5")
    ap.add_argument("--sb_T", default="60,300")
    ap.add_argument("--sb_seeds", default="1,2")
    ap.add_argument("--sb_steps", default="2000,10000")
    ap.add_argument("--sb_alpha", default="0.8,1.2")
    ap.add_argument("--long_steps", default="20000,50000")
    # scale2
    ap.add_argument("--scale_fracs", default="0.65,0.8")
    ap.add_argument("--scale_T", type=float, default=600)
    ap.add_argument("--vcg_threads", type=int, default=4, help="Gurobi threads per exact VCG job")
    ap.add_argument("--no_pin", action="store_true")
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--dry_run", action="store_true")
    ap.add_argument("--no_analysis", action="store_true")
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
    ints = lambda s: [int(x) for x in s.split(",") if x]        # noqa: E731
    flts = lambda s: [float(x) for x in s.split(",") if x]      # noqa: E731

    # result trees: main (paper_out), struct and steps live in sub-trees so that analyze_paper.py
    # (which reads paper_out/res only) is not affected by them
    def tree(root):
        t = {d: os.path.join(root, d) for d in ("inst", "ext", "res", "work", "logs")}
        for d in t.values():
            os.makedirs(d, exist_ok=True)
        return t

    MAIN = tree(a.out)
    STRUCT = tree(os.path.join(a.out, "struct"))
    STEPS = dict(tree(os.path.join(a.out, "steps")), inst=MAIN["inst"], ext=MAIN["ext"])
    VCG = os.path.join(a.out, "vcg")
    os.makedirs(VCG, exist_ok=True)
    os.makedirs(os.path.join(a.out, "numba_cache"), exist_ok=True)
    res_main = MAIN["res"]

    J = {}
    cur = {"host": None}

    def add(job):
        if job.name not in J:
            job.host = cur["host"]
            J[job.name] = job
        return job.name

    def ipath(t, tag):
        return os.path.join(t["inst"], f"{tag}.npz")

    def epath(t, tag):
        return os.path.join(t["ext"], f"{tag}_border.npz")

    def need(t, tag, n, s, gen_extra=()):
        """instance + externality data (generated only if missing)."""
        gname, ename = f"gen_{tag}", f"ext_{tag}"
        if ename not in J:
            wk = workers_for(n)
            add(Job(gname, [py, os.path.join(a.pilot, "gen_cauction.py"), "--dist", "regions",
                            "--n_bids", n, "--seed", s, "--workers", wk, *gen_extra,
                            "--out", ipath(t, tag)], wk, est=30 + n / 1000, out=ipath(t, tag)))
            add(Job(ename, [py, "gen_externality.py", "--inst", ipath(t, tag), "--out", epath(t, tag)],
                    2, est=10 + n / 500, deps=[gname], out=epath(t, tag)))
        return ename

    def best_pert():
        if a.pert != "auto":
            m, k = (int(x) for x in a.pert.split(","))
            return m, k
        score, best_by_key, rows = defaultdict(list), defaultdict(float), []
        for fn in glob.glob(os.path.join(res_main, "*_ils_m*_k*_T*.json")):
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

    PERT = best_pert()
    print(f"[plan] GISP-ILS perturbation (mode, k) = {PERT}", flush=True)

    def chils_threads(n):
        return a.cp if n >= 10000 else max(1, a.cp // 2)

    def heur(t, tag, n, k, method, T, seed=0, label=None, kappa_list=None, extra=()):
        """wdpx_solve.py job; name convention identical to run_paper.py."""
        e = f"ext_{tag}"
        if e not in J:
            raise RuntimeError(f"instance {tag} not registered")
        lab = label or method
        kk = "{k}" if kappa_list else kstr(k)
        stem = f"{tag}_k{kk}_{lab}_T{T:g}" + (f"_r{seed}" if seed else "")
        out_arg = os.path.join(t["res"], stem + ".json")
        out_done = out_arg.format(k=kstr(k)) if kappa_list else out_arg
        name = os.path.basename(out_done)[:-5] + ("_xall" if kappa_list else "")
        th = chils_threads(n)
        uses_chils = method in ("ignore", "ignore_qils", "exclude", "exclude_qils")
        argv = [py, "wdpx_solve.py", "--method", method, "--inst", ipath(t, tag), "--ext", epath(t, tag),
                "--kappa", kstr(k), "--ext_form", "border", "--T", f"{T:g}", "--chils", chils,
                "--p", th, "--threads", th, "--seed", seed, "--work", t["work"], "--out", out_arg]
        if label:
            argv += ["--label", label]
        if kappa_list:
            argv += ["--kappa_list", ",".join(kstr(x) for x in kappa_list)]
        if method not in ("ignore", "exclude"):
            argv += ["--pert_mode", PERT[0], "--k_pert", PERT[1]]
        argv += list(extra)
        return add(Job(name, argv, th if uses_chils else 1, est=T + setup_est(n),
                       deps=[e, "warmup_numba"], out=out_done))

    def reg(t, n, s, gen_extra=(), suffix=""):
        tag = f"reg_{n}_s{s}" + (f"_{suffix}" if suffix else "")
        need(t, tag, n, s, gen_extra)
        return tag

    def mip(t, tag, n, k, solver, T, threads, form="lin", start_fn=None, deps=()):
        e = f"ext_{tag}"
        lab = solver + ("" if form == "lin" else "_miqp")
        name = f"{tag}_k{kstr(k)}_{lab}_T{T:g}"
        out = os.path.join(t["res"], name + ".json")
        argv = [py, "exact_baseline.py", "--solver", solver, "--form", form, "--inst", ipath(t, tag),
                "--ext", epath(t, tag), "--kappa", kstr(k), "--ext_form", "border",
                "--time_limit", f"{T:g}", "--threads", threads, "--out", out]
        if start_fn is not None:
            cmd = lambda argv=argv: argv + ["--start", start_fn()]  # noqa: E731
        else:
            cmd = argv
        return add(Job(name, cmd, threads, est=T + 60 + 2e-3 * n, deps=[e] + list(deps), out=out))

    def best_sel(t, tag, k):
        """path of the _sel.npz with the highest objective among all results of (tag, kappa)."""
        def fn():
            best, path = -float("inf"), None
            for js in glob.glob(os.path.join(t["res"], f"{tag}_k{kstr(k)}_*.json")):
                try:
                    r = json.load(open(js))
                except Exception:
                    continue
                sp_ = js[:-5] + "_sel.npz"
                if r.get("obj") is not None and r.get("feasible_cpu_check", True) and \
                        os.path.exists(sp_) and float(r["kappa"]) == k and r["obj"] > best:
                    best, path = r["obj"], sp_
            if path is None:
                raise RuntimeError(f"no start solution for {tag} k={k}")
            return path
        return fn

    def gpu_solver(t, tag, n, k, algo, budgets, seed, steps, suffix=""):
        e = f"ext_{tag}"
        b = f"{tag}_k{kstr(k)}"
        rs = (f"_r{seed}" if seed else "") + suffix
        raw = os.path.join(t["res"], f"{b}_{algo}_raw{rs}.json")
        sel = os.path.join(t["work"], f"{b}_{algo}_best{rs}.npz")
        rname = add(Job(f"{b}_{algo}_raw{rs}",
                        [py, "dsb_x.py", "--algo", algo, "--inst", ipath(MAIN, tag), "--ext", epath(MAIN, tag),
                         "--kappa", kstr(k), "--ext_form", "border", "--device", "cuda:0",
                         "--steps", steps, "--alpha", a.sb_alpha, "--seeds", seed,
                         "--out_json", raw, "--out_sel", sel],
                        4, gpu=True, est=(120 + n / 200) * (5 if suffix else 1), deps=[e], out=raw))
        for T in budgets:
            name = f"{b}_{algo}_qils_T{T:g}{rs}"
            out = os.path.join(t["res"], name + ".json")

            def cmd(raw=raw, sel=sel, T=T, out=out):
                tcfg = float(json.load(open(raw))["t_best_cfg"])
                return [py, "wdpx_solve.py", "--method", "polish", "--label", f"{algo}_qils",
                        "--budget", f"{T:g}", "--init", sel, "--t_offset", f"{tcfg}",
                        "--T", f"{max(1.0, T - tcfg)}", "--inst", ipath(MAIN, tag), "--ext", epath(MAIN, tag),
                        "--kappa", kstr(k), "--ext_form", "border", "--seed", seed,
                        "--work", t["work"], "--pert_mode", PERT[0], "--k_pert", PERT[1], "--out", out]
            add(Job(name, cmd, 1, est=T + setup_est(n), deps=[rname, "warmup_numba"], out=out))

    def vcg_job(tag, n, k, rule, mode, alloc_fn=None, deps=(), d=3, tloc=0.2, suffix=""):
        name = f"vcg_{tag}_k{kstr(k)}_{rule}_{mode}{suffix}"
        out = os.path.join(VCG, name + ".json")
        argv = [py, "vcg.py", "--inst", ipath(MAIN, tag), "--ext", epath(MAIN, tag), "--kappa", kstr(k),
                "--rule", rule, "--mode", mode, "--d", d, "--t_loc", tloc, "--threads", a.vcg_threads,
                "--pert_mode", PERT[0], "--k_pert", PERT[1], "--out", out]
        cmd = (lambda argv=argv: argv + ["--alloc", alloc_fn()]) if alloc_fn else argv
        nc = a.vcg_threads if mode == "exact" else 1
        est = 900 if mode == "exact" else 60 + 2.5 * tloc * n / 25
        return add(Job(name, cmd, nc, est=est, deps=[f"ext_{tag}", "warmup_numba"] + list(deps), out=out))

    def rule_alloc(tag, n, k, rule, T):
        """allocation used by the mechanism under each rule (local mode)."""
        if rule == "model":
            return best_sel(MAIN, tag, k)
        lab = "ignore" if rule == "ignore" else "exclude"
        p = os.path.join(MAIN["res"], f"{tag}_k{kstr(k)}_{lab}_T{T:g}_sel.npz")
        return lambda p=p: p

    def vcg_deps(tag, k, T):
        pre = f"{tag}_k{kstr(k)}_"
        d = [nm for nm, j in J.items() if nm.startswith(pre) and j.host == cur["host"]]
        ex = f"{tag}_k1_exclude_T{T:g}_xall"
        if ex in J and J[ex].host == cur["host"]:
            d.append(ex)
        return d

    tmap = {int(x.split(":")[0]): float(x.split(":")[1]) for x in a.econ_T.split(",")}
    econ_k = flts(ECON_KAPPAS)

    # ------------------------------------------------------------------ groups
    for g in groups:
        cur["host"] = owner[g]
        if g == "policy":
            for n in (10000, 100000):
                for s in range(1, 6):
                    tag = reg(MAIN, n, s)
                    heur(MAIN, tag, n, 1.0, "exclude", tmap[n], kappa_list=econ_k)
                    for k in econ_k:
                        heur(MAIN, tag, n, k, "exclude_qils", tmap[n])
        elif g == "noise":
            for s in range(1, 6):
                tag = reg(MAIN, 100000, s)
                heur(MAIN, tag, 100000, 0.1, "ignore", 300, seed=1)
                for k in (0.1, 0.2, 0.3, 0.5):
                    heur(MAIN, tag, 100000, k, "ignore_qils", 300, seed=1)
        elif g == "budget":
            for s in (1, 2, 3):
                tag = reg(MAIN, 100000, s)
                for k in (0.3, 0.5, 1.0):
                    for T in (75, 150, 1200):
                        heur(MAIN, tag, 100000, k, "ignore", T)
                        heur(MAIN, tag, 100000, k, "ignore_qils", T)
        elif g == "struct":
            n = 10000
            for suf, ratio, p in STRUCT_VARIANTS:
                for s in (1, 2, 3):
                    tag = reg(STRUCT, n, s, ("--n_items", int(round(ratio * n)), "--add_item_prob", p), suf)
                    heur(STRUCT, tag, n, 0.5, "ignore", tmap[n])            # kappa-independent
                    heur(STRUCT, tag, n, 1.0, "exclude", tmap[n], kappa_list=econ_k)
                    for k in econ_k:
                        heur(STRUCT, tag, n, k, "ignore_qils", tmap[n])
        elif g == "exact2":
            kx = flts(a.exact_kappas)
            for n in ints(a.exact2_sizes):
                for s in ints(a.exact2_insts):
                    tag = reg(MAIN, n, s)
                    heur(MAIN, tag, n, kx[-1], "exclude", a.exact_heur_T, kappa_list=kx)
                    for k in kx:
                        mip(MAIN, tag, n, k, "gurobi", a.exact2_T, a.exact_threads)
                        for m in ("ignore", "ignore_qils", "exclude_qils"):
                            heur(MAIN, tag, n, k, m, a.exact_heur_T)
            for n in ints(a.old_exact_sizes):
                for s in ints(a.old_exact_insts):
                    tag = reg(MAIN, n, s)
                    heur(MAIN, tag, n, kx[-1], "exclude", a.exact_heur_T, kappa_list=kx)
                    for k in kx:
                        heur(MAIN, tag, n, k, "exclude_qils", a.exact_heur_T)
        elif g == "miqp":
            for n in ints(a.miqp_sizes):
                for s in ints(a.old_exact_insts):
                    tag = reg(MAIN, n, s)
                    for k in flts(a.exact_kappas):
                        d = [x for x in (f"{tag}_k{kstr(k)}_exclude_qils_T{a.exact_heur_T:g}",
                                         f"{tag}_k{kstr(flts(a.exact_kappas)[-1])}_exclude_T"
                                         f"{a.exact_heur_T:g}_xall") if x in J]
                        mip(MAIN, tag, n, k, "gurobi", a.miqp_T, a.exact_threads, form="miqp",
                            start_fn=best_sel(MAIN, tag, k), deps=d)
        elif g == "seeds":
            sbT = flts(a.sb_T)
            for n in ints(a.sb_sizes):
                tag = reg(MAIN, n, 1)
                for k in flts(a.sb_kappas):
                    for seed in ints(a.sb_seeds):
                        for T in sbT:
                            heur(MAIN, tag, n, k, "ignore", T, seed=seed)
                            heur(MAIN, tag, n, k, "ignore_qils", T, seed=seed)
                        for algo in ("dsb", "sa"):
                            gpu_solver(MAIN, tag, n, k, algo, sbT, seed, a.sb_steps)
        elif g == "scale2":
            n = 1000000
            tag = reg(MAIN, n, 1)
            for k in (0.2, 0.5):
                for cf in flts(a.scale_fracs):
                    heur(MAIN, tag, n, k, "ignore_qils", a.scale_T, label=f"ignore_qils_cf{cf:g}",
                         extra=("--chils_frac", cf))
                heur(MAIN, tag, n, k, "exclude_qils", a.scale_T)
        elif g == "steps":
            n = 100000
            tag = reg(MAIN, n, 1)
            for k in (0.0, 0.5):
                for algo in ("dsb", "sa"):
                    gpu_solver(STEPS, tag, n, k, algo, [300.0], 0, a.long_steps, suffix="_long")
        elif g == "vcg":
            plan = [(10000, s, k) for s in range(1, 6) for k in (0.2, 0.5, 1.0)] + \
                   [(100000, s, 0.5) for s in (1, 2, 3)]
            for n, s, k in plan:
                tag = reg(MAIN, n, s)
                T = tmap[n]
                dps = vcg_deps(tag, k, T)
                for rule in ("ignore", "exclude", "model"):
                    vcg_job(tag, n, k, rule, "local", rule_alloc(tag, n, k, rule, T), dps)
            tag = reg(MAIN, 10000, 1)                       # sensitivity of the local estimate
            dps = vcg_deps(tag, 0.5, tmap[10000])
            for d_, tl, suf in ((2, 0.2, "_d2"), (5, 0.2, "_d5"), (3, 1.0, "_t1")):
                vcg_job(tag, 10000, 0.5, "model", "local", rule_alloc(tag, 10000, 0.5, "model", tmap[10000]),
                        dps, d=d_, tloc=tl, suffix=suf)
        elif g == "vcg_exact":
            for n in ints(a.exact2_sizes):
                for s in ints(a.exact2_insts):
                    tag = reg(MAIN, n, s)
                    for k in flts(a.exact_kappas):
                        for rule in ("ignore", "exclude", "model"):
                            ename = vcg_job(tag, n, k, rule, "exact")
                            alloc = os.path.join(VCG, ename + "_alloc.npz")
                            vcg_job(tag, n, k, rule, "local", lambda p=alloc: p, [ename])
        elif g == "vcg_d":
            # window-size convergence of the local VCG estimate (all three rules), and the local
            # estimate with a window that covers the whole small grid (search error only).
            # The jobs are split alternately between PU3 and PU1 (all inputs already exist on the
            # shared filesystem, no Gurobi needed): run  --groups vcg_d  on BOTH machines.
            cnt = [0]

            def alt():
                if me != "all":
                    cur["host"] = ("PU3", "PU1")[cnt[0] % 2]
                cnt[0] += 1

            for s in range(1, 6):
                tag = reg(MAIN, 10000, s)
                for d_ in (12, 8, 5):
                    for rule in ("ignore", "exclude", "model"):
                        alt()
                        vcg_job(tag, 10000, 0.5, rule, "local", rule_alloc(tag, 10000, 0.5, rule, tmap[10000]),
                                vcg_deps(tag, 0.5, tmap[10000]), d=d_, suffix=f"_d{d_}")
            for n in ints(a.exact2_sizes):
                for s in ints(a.exact2_insts):
                    tag = reg(MAIN, n, s)
                    for k in flts(a.exact_kappas):
                        for rule in ("ignore", "exclude", "model"):
                            alloc = os.path.join(VCG, f"vcg_{tag}_k{kstr(k)}_{rule}_exact_alloc.npz")
                            alt()
                            vcg_job(tag, n, k, rule, "local", lambda p=alloc: p, d=12, suffix="_d12")

    # ------------------------------------------------------------------ select local jobs
    local = [j for j in J.values() if j.host == me]
    names = {j.name for j in local}
    for j in local:
        # dependencies owned by the other machine (in practice only instance / externality files,
        # which already exist from run_paper.py): wait for their output files instead
        keep = []
        for d in j.deps:
            if d == "warmup_numba" or d in names:
                keep.append(d)
            else:
                j.wait_files.append(J[d].out)
        j.deps = keep
    local.insert(0, Job("warmup_numba", [py, "wdpx_common.py"], 1, est=30, host=me))
    needs_chils = any(isinstance(j.cmd, list) and "--chils" in j.cmd for j in local)
    if needs_chils and not a.dry_run:
        ok, msg = chils_runs(chils)
        if not ok:
            sys.exit(f"CHILS binary unusable on this machine: {chils} ({msg}).\nBuild it here, e.g.\n"
                     f"  git clone https://github.com/KarlsruheMIS/CHILS.git {os.path.dirname(chils)} && "
                     f"make -C {os.path.dirname(chils)} -j 16")
    needs_grb = any("exact_baseline.py" in (j.cmd if isinstance(j.cmd, list) else [])
                    or j.name.endswith(f"_gurobi_miqp_T{a.miqp_T:g}") or j.name.endswith("_exact")
                    for j in local)
    if needs_grb and not a.dry_run and not gurobi_ok(py):
        sys.exit("Gurobi is not usable on this machine (licence?) but exact2 / miqp / vcg_exact need it.")
    print(f"[plan] {len(local)} local jobs of {len(J) + 1} in total", flush=True)
    cache = os.path.join(a.out, "numba_cache", me)
    os.makedirs(cache, exist_ok=True)
    bad = run_jobs(local, cores, gpus, MAIN["logs"], a.pilot, pin=not a.no_pin, rerun=a.rerun,
                   dry_run=a.dry_run, progress_every=a.progress_every, numba_cache=cache,
                   wait_timeout_h=12.0)
    if not a.dry_run and not a.no_analysis:
        subprocess.run([py, "analyze_paper.py", "--out", a.out], cwd=HERE)
        subprocess.run([py, "analyze_v2.py", "--out", a.out], cwd=HERE)
    if bad:
        print(f"[v2] {len(bad)} jobs failed/skipped - see {MAIN['logs']}", flush=True)


if __name__ == "__main__":
    main()
