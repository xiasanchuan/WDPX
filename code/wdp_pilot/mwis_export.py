#!/usr/bin/env python3
"""
Export a WDP instance as its bid-conflict graph (MWIS) in METIS format with integer vertex
weights (weight type 10), as required by CHILS / KaMIS.

  vertex i  = bid i (1-indexed in the file), weight = round(w_i * scale), scale = scale_max / max(w)
  edge (i,j) iff bids i and j share at least one item (incl. XOR dummy items)

Writes  <out>            METIS graph (sorted, symmetric, no self loops)
        <out>.meta.json  scale, n, m, export time, rounding error bound
"""
import argparse
import json
import time

import numpy as np

from wdp_common import incidence, load_instance


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--inst", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--scale_max", type=float, default=1e6, help="max integer weight")
    a = ap.parse_args()

    t0 = time.perf_counter()
    inst = load_instance(a.inst)
    w = inst["w"]
    N = len(w)
    A = incidence(inst)                       # (M, N)
    C = (A.T.tocsr() @ A).tocsr()             # (N, N), shared-item counts
    C.setdiag(0)
    C.eliminate_zeros()
    C.sort_indices()
    m = C.nnz // 2
    t_graph = time.perf_counter() - t0

    scale = a.scale_max / float(w.max())
    wint = np.maximum(1, np.rint(w * scale)).astype(np.int64)
    max_rel_err = float(np.max(np.abs(wint / scale - w) / w))

    ip = C.indptr
    ix = C.indices.astype(np.int64) + 1
    with open(a.out, "w", buffering=1 << 24) as f:
        f.write(f"{N} {m} 10\n")
        buf = []
        for i in range(N):
            nb = ix[ip[i]:ip[i + 1]]
            if len(nb):
                buf.append(str(int(wint[i])) + " " + " ".join(map(str, nb.tolist())))
            else:
                buf.append(str(int(wint[i])))
            if len(buf) >= 20000:
                f.write("\n".join(buf) + "\n")
                buf = []
        if buf:
            f.write("\n".join(buf) + "\n")
    t_total = time.perf_counter() - t0

    meta = dict(inst=a.inst, n=N, m=int(m), scale=scale, max_rel_round_err=max_rel_err,
                avg_degree=2.0 * m / N, max_degree=int(np.diff(ip).max()),
                incidence_nnz=int(len(inst["items"])),
                graph_build_s=t_graph, export_total_s=t_total)
    with open(a.out + ".meta.json", "w") as f:
        json.dump(meta, f)
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
