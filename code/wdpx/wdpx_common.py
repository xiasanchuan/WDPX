"""
Shared code for WDP-X (WDP with negative allocative externalities = GISP).

  f(S) = sum_{b in S} w_b - sum_{b<b' in S} c_bb'      S feasible for the WDP (independent set
                                                       of the hard bid-conflict graph H)
Contents
  load_ext / f_obj / hard_graph     data + objective (externality forms: border, flat)
  MetisWriter / ChilsLinear         CHILS (Grossmann, Langedal, Schulz 2025) with changing weights
  QLS                               quadratic-aware local search + ILS (numba): the GISP-ILS
                                    phase of the two-phase method and the common polisher
Requires: numpy scipy numba.
"""
import json
import os
import subprocess
import sys
import time

import numba as nb
import numpy as np
import scipy.sparse as sp

_PILOT = os.environ.get("WDP_PILOT", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "..", "wdp_pilot"))
if _PILOT not in sys.path:
    sys.path.insert(0, _PILOT)
from wdp_common import check_feasible, greedy_cpu, incidence, load_instance  # noqa: E402,F401

EXT_FORMS = ("border", "flat")


# =============================================================================== data
def load_ext(path, inst, kappa, form="border"):
    """Pairwise externality costs for strength kappa; Cs = symmetric CSR (c at (i,j) and (j,i)).
      border: c = kappa * n_bb' * (w_b/P_b + w_b'/P_b')   (value-proportional border interference)
      flat  : c = kappa * n_bb' * 2 u,  u = median_b (w_b/P_b)  (same cost per shared border edge)
    kappa = 0 gives the plain WDP (no soft pairs)."""
    if kappa < 0:
        raise ValueError("kappa must be >= 0 (negative externalities only)")
    if form not in EXT_FORMS:
        raise ValueError(f"unknown externality form {form}")
    z = np.load(path, allow_pickle=False)
    ei, ej = z["ei"].astype(np.int64), z["ej"].astype(np.int64)
    nbv = z["nb"].astype(np.float64)
    perim = np.maximum(z["perim"].astype(np.float64), 1.0)
    w = inst["w"]
    N = len(w)
    if len(perim) != N:
        raise ValueError("externality file does not match instance")
    if form == "border":
        c = kappa * nbv * (w[ei] / perim[ei] + w[ej] / perim[ej])
    else:
        c = kappa * nbv * 2.0 * float(np.median(w / perim))
    keep = c > 0
    ei, ej, c = ei[keep], ej[keep], c[keep]
    Cs = sp.csr_matrix((np.concatenate([c, c]), (np.concatenate([ei, ej]), np.concatenate([ej, ei]))),
                       shape=(N, N))
    Cs.sum_duplicates()
    Cs.sort_indices()
    return dict(ei=ei, ej=ej, c=c, Cs=Cs, kappa=kappa, form=form, meta=json.loads(str(z["meta"])))


def f_obj(w, Cs, idx):
    x = np.zeros(len(w))
    x[np.asarray(idx, dtype=np.int64)] = 1.0
    return float(w @ x - 0.5 * x @ (Cs @ x))


def hard_graph(inst):
    """Bid-conflict graph (shared item incl. XOR dummies), CSR, sorted, no diagonal."""
    A = incidence(inst)
    H = (A.T.tocsr() @ A).tocsr()
    H.setdiag(0)
    H.eliminate_zeros()
    H.sort_indices()
    return H


def tag_of(path):
    return os.path.basename(path).rsplit(".", 1)[0]


# =============================================================================== CHILS
class MetisWriter:
    """METIS (weight type 10) writer; neighbour lists are formatted once, weights per call."""

    def __init__(self, H):
        self.N = N = H.shape[0]
        ip, ix = H.indptr, (H.indices.astype(np.int64) + 1)
        self.tails = []
        for i in range(N):
            nb_ = ix[ip[i]:ip[i + 1]]
            self.tails.append(((" " + " ".join(map(str, nb_.tolist()))) if len(nb_) else "").encode()
                              + b"\n")
        self.header = f"{N} {H.nnz // 2} 10\n".encode()

    def write(self, path, wint):
        ws = np.asarray(wint, dtype=np.int64).tolist()
        tails = self.tails
        with open(path, "wb") as fo:
            fo.write(self.header)
            fo.write(b"".join(str(ws[i]).encode() + tails[i] for i in range(self.N)))


def run_chils(binary, graph, t, p, threads, seed, out_sol, init_sol=None):
    cmd = [binary, "-g", graph, "-p", str(p), "-c", str(threads), "-t", str(t), "-r", str(seed),
           "-o", out_sol]
    if init_sol:
        cmd += ["-i", init_sol]
    t0 = time.perf_counter()
    pr = subprocess.run(cmd, capture_output=True, text=True)
    wall = time.perf_counter() - t0
    if pr.returncode != 0:
        raise RuntimeError(f"CHILS failed ({pr.returncode}): {' '.join(cmd)}\n{pr.stdout}\n{pr.stderr}")
    if os.path.exists(out_sol) and os.path.getsize(out_sol) > 0:
        idx = np.atleast_1d(np.loadtxt(out_sol, dtype=np.int64)) - 1
    else:
        idx = np.zeros(0, dtype=np.int64)
    return idx, wall


class ChilsLinear:
    """Solve max sum_b g_b x_b over independent sets of H with CHILS (g may be <= 0)."""

    def __init__(self, H, binary, p, threads, seed, prefix, scale_max=1e6):
        self.mw = MetisWriter(H)
        self.bin, self.p, self.threads, self.seed = binary, p, threads, seed
        self.prefix, self.scale_max = prefix, scale_max
        self.calls = 0

    def solve(self, g, t, init_idx=None):
        """Returns (idx with g>0 only, wall seconds incl. graph write)."""
        t0 = time.perf_counter()
        pos = g > 0
        if not pos.any():
            return np.zeros(0, dtype=np.int64), time.perf_counter() - t0
        scale = self.scale_max / float(g[pos].max())
        wint = np.where(pos, np.maximum(1, np.rint(g * scale)), 1).astype(np.int64)
        graph = self.prefix + ".graph"
        self.mw.write(graph, wint)
        init = None
        if init_idx is not None and len(init_idx):
            init = self.prefix + ".init"
            np.savetxt(init, np.sort(np.asarray(init_idx, dtype=np.int64)) + 1, fmt="%d")
        idx, _ = run_chils(self.bin, graph, t, self.p, self.threads, self.seed + self.calls,
                           self.prefix + ".sol", init)
        self.calls += 1
        idx = idx[pos[idx]]
        return idx, time.perf_counter() - t0

    def cleanup(self):
        for ext in (".graph", ".init", ".sol"):
            try:
                os.remove(self.prefix + ext)
            except OSError:
                pass


# =============================================================================== GISP-ILS kernels
# State: sel (uint8), P_v = sum_{k in S} c_vk, f = objective. Effective weight e_v = w_v - P_v.
# Insert j and remove its selected hard neighbours O (soft pairs never join hard neighbours):
#     gain = e_j - sum_{o in O} e_o - sum_{o<o' in O} c_oo'
# Drop v in S: gain = -e_v.   c >= 0 is assumed (negative externalities).
# Tabu (per ILS iteration): a tabu vertex keeps its current state during that iteration's descent.
@nb.njit(cache=True)
def _seed(s):
    np.random.seed(s)


@nb.njit(cache=True)
def _flip(v, add, sel, P, f, w, sp_, si, sc, log, logc):
    if add:
        f[0] += w[v] - P[v]
        sel[v] = 1
        for t in range(sp_[v], sp_[v + 1]):
            P[si[t]] += sc[t]
    else:
        f[0] -= w[v] - P[v]
        sel[v] = 0
        for t in range(sp_[v], sp_[v + 1]):
            P[si[t]] -= sc[t]
    if logc[1] == 1:
        if logc[0] < log.shape[0]:
            log[logc[0]] = v
            logc[0] += 1
        else:
            logc[2] = 1


@nb.njit(cache=True)
def _push_row(v, ptr, idx, stack, inq, ctr):
    for t in range(ptr[v], ptr[v + 1]):
        u = idx[t]
        if inq[u] == 0:
            inq[u] = 1
            stack[ctr[0]] = u
            ctr[0] += 1


@nb.njit(cache=True)
def _descent(it, tol, sel, P, f, w, hp, hi, sp_, si, sc, stack, inq, ctr, mark, stamp, tabu, obuf,
             log, logc):
    moves = 0
    while ctr[0] > 0:
        ctr[0] -= 1
        v = stack[ctr[0]]
        inq[v] = 0
        if tabu[v] == it:
            continue
        if sel[v] == 1:
            if w[v] - P[v] < -tol:
                _flip(v, False, sel, P, f, w, sp_, si, sc, log, logc)
                _push_row(v, sp_, si, stack, inq, ctr)
                _push_row(v, hp, hi, stack, inq, ctr)
                moves += 1
            continue
        gain = w[v] - P[v]
        stamp[0] += 1
        st = stamp[0]
        no = 0
        ok = True
        for t in range(hp[v], hp[v + 1]):
            k = hi[t]
            if sel[k] == 1:
                if tabu[k] == it:
                    ok = False
                    break
                obuf[no] = k
                no += 1
                mark[k] = st
                gain -= w[k] - P[k]
        if (not ok) or gain <= tol:
            continue
        if no >= 2:
            s = 0.0
            for a in range(no):
                o = obuf[a]
                for t in range(sp_[o], sp_[o + 1]):
                    if mark[si[t]] == st:
                        s += sc[t]
            gain -= 0.5 * s
            if gain <= tol:
                continue
        for a in range(no):
            _flip(obuf[a], False, sel, P, f, w, sp_, si, sc, log, logc)
        _flip(v, True, sel, P, f, w, sp_, si, sc, log, logc)
        for a in range(no):
            _push_row(obuf[a], hp, hi, stack, inq, ctr)
            _push_row(obuf[a], sp_, si, stack, inq, ctr)
        _push_row(v, sp_, si, stack, inq, ctr)
        _push_row(v, hp, hi, stack, inq, ctr)
        moves += 1
    return moves


@nb.njit(cache=True)
def _pick_unsel(N, it, sel, w, P, tabu):
    for tries in range(64):
        u = np.random.randint(0, N)
        if sel[u] == 0 and tabu[u] != it and w[u] - P[u] > 0.0:
            return u
    return -1


@nb.njit(cache=True)
def _pick_sel(N):
    return np.random.randint(0, N)


@nb.njit(cache=True)
def _pick_soft_nb(cur, want, it, sel, tabu, sp_, si):
    deg = sp_[cur + 1] - sp_[cur]
    if deg <= 0:
        return -1
    for tries in range(16):
        u = si[sp_[cur] + np.random.randint(0, deg)]
        if sel[u] == want and tabu[u] != it:
            return u
    return -1


@nb.njit(cache=True)
def _force_insert(v, it, sel, P, f, w, hp, hi, sp_, si, sc, stack, inq, ctr, tabu, obuf, log, logc):
    no = 0
    for t in range(hp[v], hp[v + 1]):
        k = hi[t]
        if sel[k] == 1:
            if tabu[k] == it:
                return False
            obuf[no] = k
            no += 1
    for a in range(no):
        _flip(obuf[a], False, sel, P, f, w, sp_, si, sc, log, logc)
    _flip(v, True, sel, P, f, w, sp_, si, sc, log, logc)
    tabu[v] = it
    for a in range(no):
        _push_row(obuf[a], hp, hi, stack, inq, ctr)
        _push_row(obuf[a], sp_, si, stack, inq, ctr)
    _push_row(v, sp_, si, stack, inq, ctr)
    _push_row(v, hp, hi, stack, inq, ctr)
    return True


@nb.njit(cache=True)
def _force_remove(v, it, sel, P, f, w, hp, hi, sp_, si, sc, stack, inq, ctr, tabu, log, logc):
    _flip(v, False, sel, P, f, w, sp_, si, sc, log, logc)
    tabu[v] = it
    _push_row(v, hp, hi, stack, inq, ctr)
    _push_row(v, sp_, si, stack, inq, ctr)


@nb.njit(cache=True)
def _ils_chunk(n_iter, k_pert, pert_mode, tol, itc, sel, P, f, w, hp, hi, sp_, si, sc, stack, inq,
               ctr, mark, stamp, tabu, obuf, log, logc):
    """ILS iterations. Perturbation (tabu for the iteration), then local descent; keep if not
    worse, otherwise undo via the flip log.
      pert_mode 0: force-insert k_pert random profitable bids
      pert_mode 1: force-insert a random profitable bid + (k_pert-1) bids along a random walk on
                   the soft (interference) graph  -> local insertion
      pert_mode 2: remove a random winner + (k_pert-1) winners along a soft-graph random walk,
                   forbid their re-insertion -> local destroy & repair (creates buffer zones)
      pert_mode 3: mode 1 or 2 with probability 1/2 each"""
    N = sel.shape[0]
    nacc = 0
    for r in range(n_iter):
        itc[0] += 1
        it = itc[0]
        f0 = f[0]
        logc[0] = 0
        logc[1] = 1
        logc[2] = 0
        mode = pert_mode
        if mode == 3:
            mode = 1 if np.random.random() < 0.5 else 2
        if mode == 2:
            v = -1
            for tries in range(64):
                u = _pick_sel(N)
                if sel[u] == 1:
                    v = u
                    break
            if v >= 0:
                _force_remove(v, it, sel, P, f, w, hp, hi, sp_, si, sc, stack, inq, ctr, tabu, log, logc)
                cur = v
                for q in range(k_pert - 1):
                    nxt = _pick_soft_nb(cur, 1, it, sel, tabu, sp_, si)
                    if nxt < 0:
                        break
                    _force_remove(nxt, it, sel, P, f, w, hp, hi, sp_, si, sc, stack, inq, ctr, tabu,
                                  log, logc)
                    cur = nxt
        else:
            prev = -1
            for q in range(k_pert):
                if q == 0 or mode == 0:
                    v = _pick_unsel(N, it, sel, w, P, tabu)
                else:
                    v = _pick_soft_nb(prev, 0, it, sel, tabu, sp_, si)
                if v < 0:
                    if mode == 0 and q > 0:
                        continue
                    break
                if _force_insert(v, it, sel, P, f, w, hp, hi, sp_, si, sc, stack, inq, ctr, tabu,
                                 obuf, log, logc):
                    prev = v
                elif prev < 0:
                    break
        _descent(it, tol, sel, P, f, w, hp, hi, sp_, si, sc, stack, inq, ctr, mark, stamp, tabu,
                 obuf, log, logc)
        if f[0] < f0 - tol and logc[2] == 0:
            logc[1] = 0
            for j in range(logc[0] - 1, -1, -1):
                u = log[j]
                _flip(u, sel[u] == 0, sel, P, f, w, sp_, si, sc, log, logc)
        else:
            nacc += 1
        logc[1] = 0
    return nacc


class QLS:
    """Quadratic-aware local search (1-in / k-out swaps + drops) and ILS on top of it."""

    def __init__(self, w, H, Cs, seed=0, log_cap=1 << 20):
        self.N = N = len(w)
        self.w = np.ascontiguousarray(w, dtype=np.float64)
        self.hp = H.indptr.astype(np.int64)
        self.hi = H.indices.astype(np.int32)
        self.sp = Cs.indptr.astype(np.int64)
        self.si = Cs.indices.astype(np.int32)
        self.sc = Cs.data.astype(np.float64)
        if self.sc.size and self.sc.min() < 0:
            raise ValueError("QLS assumes c >= 0 (negative externalities)")
        self.Cs = Cs
        self.sel = np.zeros(N, np.uint8)
        self.P = np.zeros(N)
        self.f = np.zeros(1)
        self.stack = np.zeros(N, np.int32)
        self.inq = np.zeros(N, np.uint8)
        self.ctr = np.zeros(1, np.int64)
        self.mark = np.zeros(N, np.int64)
        self.stamp = np.zeros(1, np.int64)
        self.tabu = np.full(N, -10, np.int64)
        self.itc = np.zeros(1, np.int64)
        self.obuf = np.zeros(int(np.diff(self.hp).max()) + 1 if N else 1, np.int32)
        self.log = np.zeros(log_cap, np.int32)
        self.logc = np.zeros(3, np.int64)
        self.tol = 1e-9 * float(self.w.max())
        self.rng = np.random.default_rng(seed)
        _seed(seed)

    def _args(self):
        return (self.sel, self.P, self.f, self.w, self.hp, self.hi, self.sp, self.si, self.sc,
                self.stack, self.inq, self.ctr, self.mark, self.stamp, self.tabu, self.obuf,
                self.log, self.logc)

    def set(self, idx):
        self.sel[:] = 0
        self.sel[np.asarray(idx, dtype=np.int64)] = 1
        self.recompute()

    def recompute(self):
        x = self.sel.astype(np.float64)
        self.P[:] = self.Cs @ x
        self.f[0] = float(self.w @ x - 0.5 * (x @ self.P))

    def descent_all(self):
        self.stack[:] = self.rng.permutation(self.N).astype(np.int32)
        self.inq[:] = 1
        self.ctr[0] = self.N
        self.logc[1] = 0
        moves = _descent(-1, self.tol, *self._args())
        self.recompute()
        return int(moves)

    def ils(self, T, t_ref, traj, k_pert=1, pert_mode=0, recompute_every=10):
        t0 = time.perf_counter()
        n, chunks, nit, nacc = 64, 0, 0, 0
        while time.perf_counter() - t0 < T:
            t1 = time.perf_counter()
            nacc += _ils_chunk(n, k_pert, pert_mode, self.tol, self.itc, *self._args())
            nit += n
            dt = time.perf_counter() - t1
            if dt < 0.1:
                n = min(2 * n, 1 << 22)
            elif dt > 0.5:
                n = max(1, n // 2)
            chunks += 1
            if chunks % recompute_every == 0:
                self.recompute()
            traj.append((time.perf_counter() - t_ref, float(self.f[0])))
        self.recompute()
        return dict(ils_iters=int(nit), ils_accepted=int(nacc), k_pert=int(k_pert),
                    pert_mode=int(pert_mode))

    def selected(self):
        return np.nonzero(self.sel)[0].astype(np.int64)


def warmup():
    """Compile the numba kernels once (cache=True) before timed / parallel runs."""
    w = np.array([3.0, 2.0, 2.0, 1.0])
    H = sp.csr_matrix((np.ones(4), ([0, 1, 2, 3], [1, 0, 3, 2])), shape=(4, 4))
    Cs = sp.csr_matrix((np.array([0.5, 0.5, 0.2, 0.2]), ([1, 2, 0, 3], [2, 1, 3, 0])), shape=(4, 4))
    H.sort_indices()
    Cs.sort_indices()
    q = QLS(w, H, Cs)
    q.set([0])
    q.descent_all()
    for mode in (0, 3):
        q.ils(0.02, time.perf_counter(), [], k_pert=2, pert_mode=mode)


if __name__ == "__main__":
    t0 = time.perf_counter()
    warmup()
    print(f"numba kernels compiled/cached in {time.perf_counter() - t0:.1f} s")
