#!/usr/bin/env python3
"""
GPU physics-inspired QUBO solvers for WDP-X (and the plain WDP at kappa = 0):
  --algo dsb  discrete simulated bifurcation (pilot's WDP class, dsb_wdp.py)
  --algo sa   simulated annealing, synchronous random-subset Metropolis updates on the GPU
              (the usual comparator in SB papers)

QUBO:  E(x) = -w.x + 1/2 x'Q_off x + sum_{b<b'} c_bb' x_b x_b' = -w.x + 1/2 x'(Q_off + C) x
       Q_off = item-conflict penalties (alpha * max bid on the item), C = externalities;
       all in units of max(w), as in the pilot.
Pipeline per config: R replicas -> parallel greedy decode (always feasible) -> rank replicas by
the true f (GPU, fp32) -> best selection saved.  Quadratic-aware polishing afterwards:
   wdpx_solve.py --method polish --init <out_sel> --label <algo>_qils
Reported times: t_best_cfg = time of the single config that produced the best replica (the
SB-favourable convention), sweep_time = whole parameter sweep.
"""
import argparse
import json
import sys
import time

import numpy as np
import torch

from wdpx_common import _PILOT, EXT_FORMS, check_feasible, f_obj, load_ext, load_instance, tag_of

sys.path.insert(0, _PILOT)
from dsb_wdp import WDP, _csr_torch, sync  # noqa: E402


class WDPX(WDP):
    def __init__(self, inst, Cs, device, prio="wsqrt"):
        super().__init__(inst, device, prio)
        self.wmax = float(inst["w"].max())
        self.C = _csr_torch((Cs / self.wmax).tocsr(), self.dev) if Cs.nnz else None

    def Qoff(self, X):
        Y = super().Qoff(X)
        return Y if self.C is None else Y + self.C @ X

    @torch.no_grad()
    def fx(self, sel):
        """true objective (fp32) for selections (N, R)."""
        X = sel.float()
        f = (self.w[:, None] * X).sum(0)
        if self.C is not None:
            f = f - 0.5 * (X * (self.C @ X)).sum(0)
        return f * self.wmax

    @torch.no_grad()
    def sa(self, R, sweeps, T0, T1, p_upd, seed):
        """Synchronous random-subset Metropolis: each sweep proposes flips for a random fraction
        p_upd of the spins (all replicas in parallel), geometric schedule T0 -> T1."""
        g = torch.Generator(device=self.dev)
        g.manual_seed(seed)
        x = (torch.rand(self.N, R, generator=g, device=self.dev) < 0.5).float()
        for k in range(sweeps):
            T = T0 * (T1 / T0) ** (k / max(1, sweeps - 1))
            h = self.w[:, None] - self.Qoff(x)
            dE = (1.0 - 2.0 * x) * (-h)
            prop = torch.rand(self.N, R, generator=g, device=self.dev) < p_upd
            u = torch.rand(self.N, R, generator=g, device=self.dev)
            acc = prop & (u < torch.exp(-dE.clamp(min=0.0) / T))
            x = torch.where(acc, 1.0 - x, x)
        return x > 0.5


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--algo", choices=["dsb", "sa"], default="dsb")
    ap.add_argument("--inst", required=True)
    ap.add_argument("--ext", required=True)
    ap.add_argument("--kappa", type=float, required=True)
    ap.add_argument("--ext_form", default="border", choices=EXT_FORMS)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--R", type=int, default=64)
    ap.add_argument("--chunk", type=int, default=16)
    ap.add_argument("--steps", default="2000,10000", help="dSB steps / SA sweeps")
    ap.add_argument("--alpha", default="0.8,1.2", help="penalty factor(s)")
    ap.add_argument("--seeds", default="0")
    # dSB
    ap.add_argument("--xi", default="0.5,1")
    ap.add_argument("--c0_mode", default="fro")
    ap.add_argument("--dt", type=float, default=1.0)
    # SA
    ap.add_argument("--sa_T0", default="0.1,0.3", help="initial temperature(s), units of max(w)")
    ap.add_argument("--sa_T1", type=float, default=1e-3)
    ap.add_argument("--sa_p", type=float, default=0.05, help="fraction of spins proposed per sweep")
    ap.add_argument("--out_json", required=True)
    ap.add_argument("--out_sel", required=True)
    a = ap.parse_args()

    inst = load_instance(a.inst)
    ext = load_ext(a.ext, inst, a.kappa, a.ext_form)
    t0 = time.perf_counter()
    P = WDPX(inst, ext["Cs"], a.device)
    sync(a.device)
    t_setup = time.perf_counter() - t0

    P.dsb(4, 5, a.dt, 0.1, 0)                      # warm-up
    P.sa(4, 5, 0.1, 0.01, 0.05, 0)
    P.greedy_fill(torch.zeros(P.N, 2, dtype=torch.bool, device=P.dev))
    sync(a.device)
    gsel, _ = P.greedy_fill(None)
    g_idx = np.nonzero(gsel[:, 0].cpu().numpy())[0]
    f_greedy = f_obj(inst["w"], ext["Cs"], g_idx)

    steps_l = [int(s) for s in a.steps.split(",")]
    seeds_l = [int(s) for s in a.seeds.split(",")]
    configs = []
    for alpha in [float(s) for s in a.alpha.split(",")]:
        if a.algo == "dsb":
            for mode in a.c0_mode.split(","):
                for xi in [float(s) for s in a.xi.split(",")]:
                    for steps in steps_l:
                        for seed in seeds_l:
                            configs.append(dict(alpha=alpha, c0_mode=mode, xi=xi, steps=steps, seed=seed))
        else:
            for T0 in [float(s) for s in a.sa_T0.split(",")]:
                for steps in steps_l:
                    for seed in seeds_l:
                        configs.append(dict(alpha=alpha, T0=T0, T1=a.sa_T1, p=a.sa_p, steps=steps,
                                            seed=seed))

    recs, best = [], (-np.inf, None, None, None)
    for cfg in configs:
        P.set_alpha(cfg["alpha"])
        sync(a.device)
        t1 = time.perf_counter()
        if a.algo == "dsb":
            c0 = P.c0(cfg["xi"], cfg["c0_mode"], gsel)
            B = P.dsb(a.R, cfg["steps"], a.dt, c0, cfg["seed"])
        else:
            c0 = None
            B = P.sa(a.R, cfg["steps"], cfg["T0"], cfg["T1"], cfg["p"], cfg["seed"])
        sync(a.device)
        t2 = time.perf_counter()
        fbest, sbest = -np.inf, None
        for s in range(0, a.R, a.chunk):
            sel, _ = P.greedy_fill(B[:, s:s + a.chunk])
            fv = P.fx(sel)
            j = int(torch.argmax(fv))
            if float(fv[j]) > fbest:
                fbest, sbest = float(fv[j]), sel[:, j].clone()
        sync(a.device)
        t3 = time.perf_counter()
        viol = P.violations(B)
        recs.append(dict(cfg, c0=c0, t_anneal=t2 - t1, t_decode=t3 - t2, f_best_fp32=fbest,
                         raw_feasible_frac=float((viol == 0).float().mean()),
                         raw_viol_mean=float(viol.float().mean())))
        print(json.dumps(recs[-1]), flush=True)
        if fbest > best[0]:
            best = (fbest, sbest.cpu().numpy(), cfg, t3 - t1)
        del B

    idx = np.nonzero(best[1])[0].astype(np.int64)
    fval = f_obj(inst["w"], ext["Cs"], idx)
    np.savez(a.out_sel, sel=idx, obj=fval)
    res = dict(inst=tag_of(a.inst), N=P.N, kappa=a.kappa, ext_form=a.ext_form,
               method=f"{a.algo}_raw", budget="-", obj=fval,
               welfare_w=float(inst["w"][idx].sum()), n_sel=int(len(idx)),
               feasible_cpu_check=check_feasible(inst, idx),
               t_best_cfg=best[3], time_total=best[3], best_cfg=best[2], f_greedy_gpu=f_greedy,
               t_setup=t_setup, sweep_time=float(sum(r["t_anneal"] + r["t_decode"] for r in recs)),
               n_configs=len(recs), configs=recs, R=a.R, device=str(a.device),
               gpu=torch.cuda.get_device_name(a.device) if "cuda" in a.device else "cpu",
               n_soft_pairs=int(len(ext["c"])))
    with open(a.out_json, "w") as fo:
        json.dump(res, fo)
    print(json.dumps({k: v for k, v in res.items() if k != "configs"}))


if __name__ == "__main__":
    main()
