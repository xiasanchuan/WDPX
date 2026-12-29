#!/usr/bin/env python3
"""
GPU discrete simulated bifurcation (dSB) for combinatorial-auction winner determination.

QUBO (bids x_i in {0,1}, items g, B_g = bids containing g):
    E(x) = - sum_i w_i x_i + sum_g P_g sum_{i<j in B_g} x_i x_j ,   P_g = alpha * max_{i in B_g} w_i
         = - w^T x + 1/2 x^T Q_off x ,   Q = A^T diag(P) A ,  Q_off = Q - diag(Q)
Ising form (s = 2x - 1): J = -Q_off/4, local field  J s + h = 1/2 (w - Q_off x).
Coupling is NEVER formed: Q_off x = A^T (P * (A x)) - diag(Q) x  (two SpMMs, O(nnz * R)).

Pipeline per replica:
  dSB  ->  decode (GPU-parallel greedy, == sequential greedy; dSB-selected bids first)  ->  feasible
       ->  local search (GPU-parallel 1-in / k-out swaps with positive gain, until no move)
steps = 0 is the ablation "random preferred set + greedy + LS" (no dSB dynamics).

Writes one JSON line per run to --out.
"""
import argparse
import json
import time

import numpy as np
import torch

from wdp_common import check_feasible, incidence, load_instance, priority_key


def _csr_torch(S, dev):
    return torch.sparse_csr_tensor(
        torch.from_numpy(S.indptr.astype(np.int64)),
        torch.from_numpy(S.indices.astype(np.int64)),
        torch.from_numpy(S.data.astype(np.float32)),
        size=S.shape).to(dev)


class WDP:
    def __init__(self, inst, device, prio="wsqrt"):
        self.dev = d = torch.device(device)
        w, ptr = inst["w"], inst["ptr"]
        self.N = N = len(w)
        assert N < 2 ** 21, "move keys assume N < 2^21"
        self.M = inst["n_items_total"]
        A = incidence(inst)
        self.A = _csr_torch(A, d)
        self.At = _csr_torch(A.T.tocsr(), d)
        bid_of = np.repeat(np.arange(N, dtype=np.int64), np.diff(ptr))
        self.bid_of = torch.from_numpy(bid_of).to(d)
        self.item_of = torch.from_numpy(inst["items"].astype(np.int64)).to(d)
        self.w_raw = torch.from_numpy(w).to(d)                       # float64, true prices
        self.w64 = self.w_raw / float(w.max())                        # float64, max 1
        self.w = self.w64.float()
        self.wmax_item = torch.zeros(self.M, device=d).scatter_reduce_(
            0, self.item_of, self.w[self.bid_of], reduce="amax", include_self=True)
        order = np.argsort(priority_key(inst, prio), kind="stable")  # ascending
        rank = np.empty(N, dtype=np.int64)
        rank[order] = np.arange(N)
        self.rank = torch.from_numpy(rank).to(d)                     # higher = better
        self.set_alpha(1.0)

    # ------------------------------------------------------------- QUBO pieces
    def set_alpha(self, alpha):
        self.alpha = alpha
        self.P = alpha * self.wmax_item
        self.qd = (self.At @ self.P[:, None]).squeeze(1)             # diag(Q)

    def Qoff(self, X):
        """Q_off @ X for dense X (N, R)."""
        U = self.A @ X
        return self.At @ (self.P[:, None] * U) - self.qd[:, None] * X

    @torch.no_grad()
    def c0(self, xi, mode, b_ref, a0=1.0):
        if mode == "fro":   # Goto et al.: c0 = 0.5 / (sqrt(N) sigma_J),  J = -Q_off/4
            g = torch.Generator(device=self.dev)
            g.manual_seed(12345)
            z = torch.randint(0, 2, (self.N, 8), generator=g, device=self.dev).float() * 2 - 1
            fro2 = (self.Qoff(z) ** 2).sum(0).mean()
            scale = 0.25 * torch.sqrt(fro2 / self.N)
        else:               # 'field': rms local field at the greedy solution
            f = 0.5 * self.w[:, None] - 0.5 * self.Qoff(b_ref.float())
            scale = torch.sqrt((f ** 2).mean())
        return float(xi * 0.5 * a0 / scale)

    # ------------------------------------------------------------- dSB
    @torch.no_grad()
    def dsb(self, R, steps, dt, c0, seed, a0=1.0):
        g = torch.Generator(device=self.dev)
        g.manual_seed(seed)
        q = (torch.rand(self.N, R, generator=g, device=self.dev) - 0.5) * 0.2
        p = (torch.rand(self.N, R, generator=g, device=self.dev) - 0.5) * 0.2
        hw = 0.5 * self.w[:, None]
        for k in range(steps):
            a = a0 * k / steps
            b = (q > 0).float()
            f = hw - 0.5 * self.Qoff(b)
            p.add_(dt * (c0 * f - (a0 - a) * q))
            q.add_(dt * a0 * p)
            over = q.abs() > 1.0
            q.clamp_(-1.0, 1.0)
            p.masked_fill_(over, 0.0)
        return q > 0

    # ------------------------------------------------------------- decoding
    @torch.no_grad()
    def greedy_fill(self, pref=None, max_rounds=5000):
        """Parallel greedy (== sequential greedy by priority). pref: (N, Rc) bool, preferred
        bids get priority above all others. Returns feasible selection (N, Rc) bool."""
        N, M, dev = self.N, self.M, self.dev
        Rc = 1 if pref is None else pref.shape[1]
        prio = self.rank[:, None].expand(N, Rc)
        if pref is not None:
            prio = prio + pref.long() * N
        bo, io = self.bid_of, self.item_of
        io_e = io[:, None].expand(-1, Rc)
        prio_e = prio[bo]
        sel = torch.zeros(N, Rc, dtype=torch.bool, device=dev)
        occ = torch.zeros(M, Rc, dtype=torch.bool, device=dev)
        alive = torch.ones(N, Rc, dtype=torch.bool, device=dev)
        rounds = 0
        for rounds in range(1, max_rounds + 1):
            blk = torch.zeros(N, Rc, dtype=torch.int32, device=dev).index_add_(0, bo, occ[io].int())
            alive &= (blk == 0)
            if not bool(alive.any()):
                break
            al_e = alive[bo]
            val = prio_e.masked_fill(~al_e, -1)
            mx = torch.full((M, Rc), -1, dtype=torch.int64, device=dev).scatter_reduce_(
                0, io_e, val, reduce="amax", include_self=True)
            lose_e = al_e & (mx[io] != prio_e)
            lose = torch.zeros(N, Rc, dtype=torch.int32, device=dev).index_add_(0, bo, lose_e.int())
            new = alive & (lose == 0)
            sel |= new
            alive &= ~new
            occ |= torch.zeros(M, Rc, dtype=torch.int32, device=dev).index_add_(0, io, new[bo].int()) > 0
        return sel, rounds

    # ------------------------------------------------------------- local search
    @torch.no_grad()
    def local_search(self, sel, max_rounds=500, tol=1e-9):
        """GPU-parallel 1-in / k-out moves on feasible selections sel (N, Rc).
        Move j (unselected): add j, remove its owners O(j) (selected bids sharing an item with j).
        gain_j = w_j - sum_{o in O(j)} w_o. Moves with positive gain are applied in parallel when
        they are the max-gain move on every item they touch and every owner they remove
        (non-overlapping moves), so the selection stays feasible and the objective strictly
        increases each round. Pure additions (O(j) empty) are included."""
        N, M, dev = self.N, self.M, self.dev
        Rc = sel.shape[1]
        sel = sel.clone()
        bo, io = self.bid_of, self.item_of
        nnz = bo.numel()
        io_e = io[:, None].expand(-1, Rc)
        bo_e = bo[:, None].expand(-1, Rc)
        r_e = torch.arange(Rc, device=dev)[None, :].expand(nnz, Rc)
        QB = float(2 ** 30)
        rounds = 0
        for rounds in range(1, max_rounds + 1):
            # owner of every item (feasible => unique)
            val = torch.where(sel[bo], bo_e, torch.full_like(bo_e, -1))
            own = torch.full((M, Rc), -1, dtype=torch.int64, device=dev).scatter_reduce_(
                0, io_e, val, reduce="amax", include_self=True)
            own_e = own[io]
            # unique (r, j, o) pairs for unselected j
            has = (~sel[bo]) & (own_e >= 0)
            key = (r_e[has] * N + bo_e[has]) * N + own_e[has]
            uk = torch.unique(key)
            o_u = uk % N
            j_u = (uk // N) % N
            r_u = uk // (N * N)
            loss = torch.zeros(N * Rc, dtype=torch.float64, device=dev).index_add_(
                0, j_u * Rc + r_u, self.w64[o_u]).view(N, Rc)
            gain = self.w64[:, None] - loss
            valid = (~sel) & (gain > tol)
            if not bool(valid.any()):
                break
            mkey = torch.where(valid,
                               torch.floor(gain.clamp(min=0) * QB).long() * (2 ** 21)
                               + torch.arange(N, device=dev)[:, None],
                               torch.full((N, Rc), -1, dtype=torch.int64, device=dev))
            # claims on items
            mkey_e = mkey[bo]
            imx = torch.full((M, Rc), -1, dtype=torch.int64, device=dev).scatter_reduce_(
                0, io_e, mkey_e, reduce="amax", include_self=True)
            lose_i = torch.zeros(N, Rc, dtype=torch.int32, device=dev).index_add_(
                0, bo, ((mkey_e >= 0) & (imx[io] != mkey_e)).int())
            # claims on removed owners
            mk_p = mkey.view(-1)[j_u * Rc + r_u]
            oidx = o_u * Rc + r_u
            omx = torch.full((N * Rc,), -1, dtype=torch.int64, device=dev).scatter_reduce_(
                0, oidx, mk_p, reduce="amax", include_self=True)
            lose_o = torch.zeros(N * Rc, dtype=torch.int32, device=dev).index_add_(
                0, j_u * Rc + r_u, ((mk_p >= 0) & (omx[oidx] != mk_p)).int()).view(N, Rc)
            win = valid & (lose_i == 0) & (lose_o == 0)
            # apply: remove owners of winners, add winners
            wp = win.view(-1)[j_u * Rc + r_u]
            sel.view(-1)[oidx[wp]] = False
            sel |= win
        return sel, rounds

    def objective(self, sel):
        return (self.w_raw[:, None] * sel.double()).sum(0)

    @torch.no_grad()
    def violations(self, B):
        """number of over-sold items per replica for raw dSB output."""
        cnt = self.A @ B.float()
        return (cnt > 1.5).sum(0)


def sync(dev):
    if torch.device(dev).type == "cuda":
        torch.cuda.synchronize(dev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", required=True)
    ap.add_argument("--out", required=True, help="jsonl results")
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--R", type=int, default=64, help="replicas")
    ap.add_argument("--chunk", type=int, default=16, help="replicas per decode/LS chunk")
    ap.add_argument("--steps", default="0,500,2000,5000", help="0 = random-start ablation")
    ap.add_argument("--xi", default="0.5,1")
    ap.add_argument("--alpha", default="0.8,1.2")
    ap.add_argument("--c0_mode", default="fro,field")
    ap.add_argument("--dt", type=float, default=1.0)
    ap.add_argument("--seeds", default="0")
    ap.add_argument("--prio", default="wsqrt", choices=["wsqrt", "w"])
    ap.add_argument("--no_ls", action="store_true", help="skip local search")
    ap.add_argument("--save_best", default=None, help="npz with best selection")
    a = ap.parse_args()

    steps_l = [int(s) for s in a.steps.split(",")]
    xi_l = [float(s) for s in a.xi.split(",")]
    alpha_l = [float(s) for s in a.alpha.split(",")]
    mode_l = a.c0_mode.split(",")
    seed_l = [int(s) for s in a.seeds.split(",")]

    inst = load_instance(a.inst)
    tag = a.inst.split("/")[-1].rsplit(".", 1)[0]
    t0 = time.perf_counter()
    P = WDP(inst, a.device, a.prio)
    sync(a.device)
    t_setup = time.perf_counter() - t0
    fout = open(a.out, "w")
    gpu_name = torch.cuda.get_device_name(a.device) if "cuda" in a.device else "cpu"

    def emit(rec):
        rec.update(inst=tag, N=P.N, M=P.M, device=str(a.device), gpu=gpu_name)
        fout.write(json.dumps(rec) + "\n")
        fout.flush()
        print(json.dumps(rec), flush=True)

    # warm-up (kernels, cuSPARSE handles)
    P.dsb(4, 5, a.dt, 0.1, 0)
    ws, _ = P.greedy_fill(torch.zeros(P.N, 2, dtype=torch.bool, device=P.dev))
    P.local_search(ws, max_rounds=2)
    sync(a.device)

    # GPU greedy baseline (+ LS)
    t0 = time.perf_counter()
    gsel, grounds = P.greedy_fill(None)
    sync(a.device)
    tg = time.perf_counter() - t0
    gobj = float(P.objective(gsel)[0])
    emit(dict(method="greedy_gpu", obj=gobj, time=tg, rounds=grounds, setup_time=t_setup))
    if not a.no_ls:
        t0 = time.perf_counter()
        gls, lr = P.local_search(gsel)
        sync(a.device)
        emit(dict(method="greedy_ls_gpu", obj=float(P.objective(gls)[0]),
                  time=tg + time.perf_counter() - t0, ls_rounds=lr))

    best = (-np.inf, None, None)
    done_random = False
    for alpha in alpha_l:
        P.set_alpha(alpha)
        for mode in mode_l:
            for xi in xi_l:
                c0 = P.c0(xi, mode, gsel)
                for steps in steps_l:
                    if steps == 0:              # independent of alpha / c0: run once
                        if done_random:
                            continue
                        done_random = True
                    for seed in seed_l:
                        sync(a.device)
                        t0 = time.perf_counter()
                        B = P.dsb(a.R, steps, a.dt, c0, seed)
                        sync(a.device)
                        t1 = time.perf_counter()
                        sels = []
                        rmax = 0
                        for s in range(0, a.R, a.chunk):
                            sel, rr = P.greedy_fill(B[:, s:s + a.chunk])
                            sels.append(sel)
                            rmax = max(rmax, rr)
                        sync(a.device)
                        t2 = time.perf_counter()
                        obj_dec = torch.cat([P.objective(s_) for s_ in sels])
                        lsr = 0
                        if not a.no_ls:
                            for k in range(len(sels)):
                                sels[k], r_ = P.local_search(sels[k])
                                lsr = max(lsr, r_)
                        sync(a.device)
                        t3 = time.perf_counter()
                        obj_ls = torch.cat([P.objective(s_) for s_ in sels])
                        j = int(torch.argmax(obj_ls))
                        bobj = float(obj_ls[j])
                        viol = P.violations(B)
                        emit(dict(method="dsb", alpha=alpha, c0_mode=mode, xi=xi, c0=c0,
                                  steps=steps, seed=seed, R=a.R, dt=a.dt,
                                  t_dsb=t1 - t0, t_decode=t2 - t1, t_ls=t3 - t2,
                                  time_nols=t2 - t0, time=t3 - t0,
                                  best_obj_nols=float(obj_dec.max()), best_obj=bobj,
                                  mean_obj=float(obj_ls.mean()),
                                  greedy_obj=gobj, gain_vs_greedy=(bobj - gobj) / gobj,
                                  raw_feasible_frac=float((viol == 0).float().mean()),
                                  raw_viol_mean=float(viol.float().mean()),
                                  decode_rounds_max=rmax, ls_rounds_max=lsr))
                        if bobj > best[0]:
                            best = (bobj, sels[j // a.chunk][:, j % a.chunk].cpu().numpy(),
                                    dict(alpha=alpha, c0_mode=mode, xi=xi, steps=steps, seed=seed))
                        del B, sels

    idx = np.nonzero(best[1])[0]
    feas = check_feasible(inst, idx)
    emit(dict(method="dsb_best_check", obj=best[0], feasible_cpu_check=feas, config=best[2]))
    if a.save_best:
        np.savez(a.save_best, sel=idx, obj=best[0])
    fout.close()


if __name__ == "__main__":
    main()
