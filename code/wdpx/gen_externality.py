#!/usr/bin/env python3
"""
Allocative (negative) externalities on top of a 'regions' WDP instance  ->  WDP-X / GISP.

Economic model (spectrum-style border interference)
  Items are cells of the L x L grid used by gen_cauction.py --dist regions (L = ceil(sqrt(M))).
  Two bids b, b' that are HARD-compatible (no shared item, incl. XOR dummy items => different
  bidders) but whose licences touch interfere at their common border:
      n_bb'  = number of 4-neighbour grid edges (i in b, j in b')
      P_b    = exterior perimeter of b (number of on-grid edges from b to cells outside b)
  If both win, each loses the fraction kappa of its value proportional to the share of its
  border that touches the other winner:
      c_bb' = kappa * n_bb' * ( w_b / P_b + w_b' / P_b' )
  => a winner completely enclosed by other winners loses (about) the fraction kappa of its value.
  Objective:  max  sum_b w_b x_b - sum_{b<b'} c_bb' x_b x_b'   s.t. WDP packing constraints.
  Only kappa-independent data are stored; kappa is applied at load time (wdpx_common.load_ext).

Output .npz: ei, ej (int32, ei < ej), nb (int32 = n_bb'), perim (float64 [N]), meta (json)
"""
import argparse
import json
import os
import sys
import time

import numpy as np
import scipy.sparse as sp

_PILOT = os.environ.get("WDP_PILOT", os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                                  "..", "wdp_pilot"))
sys.path.insert(0, _PILOT)
from wdp_common import incidence, load_instance  # noqa: E402


def grid_adjacency(M):
    """Symmetric 0/1 adjacency of the item grid, same neighbourhood as gen_cauction.regions."""
    L = int(np.ceil(np.sqrt(M)))
    j = np.arange(M, dtype=np.int64)
    c = j % L
    right = (c < L - 1) & (j + 1 < M)
    down = j + L < M
    src = np.concatenate([j[right], j[down]])
    dst = np.concatenate([j[right] + 1, j[down] + L])
    G = sp.coo_matrix((np.ones(len(src), np.float32), (src, dst)), shape=(M, M))
    return (G + G.T).tocsr(), L


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", required=True, help="regions instance (.npz from gen_cauction.py)")
    ap.add_argument("--out", required=True)
    a = ap.parse_args()

    t0 = time.perf_counter()
    inst = load_instance(a.inst)
    if inst["meta"].get("dist") != "regions":
        raise SystemExit("externalities need the spatial 'regions' distribution")
    w, ptr, items = inst["w"], inst["ptr"], inst["items"]
    N, M = len(w), inst["n_items_real"]
    bid_of = np.repeat(np.arange(N, dtype=np.int64), np.diff(ptr))
    real = items < M

    Ar = sp.csr_matrix((np.ones(int(real.sum()), np.float32), (bid_of[real], items[real])),
                       shape=(N, M))
    Ar.sum_duplicates()
    Ar.data[:] = 1.0
    G, L = grid_adjacency(M)

    Nb = (Ar @ G).tocsr()                          # (N, M): #edges from b's cells to cell j
    Next = (Nb - Nb.multiply(Ar)).tocsr()          # keep only cells outside b
    Next.eliminate_zeros()
    perim = np.asarray(Next.sum(axis=1)).ravel().astype(np.float64)

    Nadj = (Next @ Ar.T).tocsr()                   # (N, N): n_bb' (symmetric for disjoint b, b')
    Af = incidence(inst)                           # (M_total, N) incl. XOR dummy items
    Ov = (Af.T.tocsr() @ Af).tocsr()               # hard conflicts (+ diagonal)
    Ov.data[:] = 1.0
    Nadj = (Nadj - Nadj.multiply(Ov)).tocsr()      # drop hard-conflicting pairs
    Nadj.eliminate_zeros()
    U = sp.triu(Nadj, k=1).tocoo()
    ei = U.row.astype(np.int32)
    ej = U.col.astype(np.int32)
    nb = np.rint(U.data).astype(np.int32)
    del Nadj, Ov, Nb, Next

    has = np.zeros(N, bool)
    has[ei] = True
    has[ej] = True
    rel = nb * (w[ei] / np.maximum(perim[ei], 1) + w[ej] / np.maximum(perim[ej], 1)) \
        / np.minimum(w[ei], w[ej])                 # c / (kappa * min(w)) per pair
    meta = dict(inst=os.path.basename(a.inst), n_bids=N, n_items=M, grid_L=L,
                n_pairs=int(len(ei)), soft_pairs_per_bid=2.0 * len(ei) / N,
                frac_bids_with_soft_pair=float(has.mean()),
                mean_perimeter=float(perim.mean()), mean_nb=float(nb.mean()) if len(nb) else 0.0,
                median_c_over_kappa_minw=float(np.median(rel)) if len(rel) else 0.0,
                p90_c_over_kappa_minw=float(np.quantile(rel, 0.9)) if len(rel) else 0.0,
                model="c_bb' = kappa * n_bb' * (w_b/P_b + w_b'/P_b')",
                gen_time_s=time.perf_counter() - t0)
    np.savez(a.out, ei=ei, ej=ej, nb=nb, perim=perim, meta=np.array(json.dumps(meta)))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
