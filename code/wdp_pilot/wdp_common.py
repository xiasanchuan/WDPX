"""Shared utilities for the WDP (combinatorial-auction winner determination) dSB pilot."""
import json
import time

import numpy as np
import scipy.sparse as sp


def load_instance(path):
    z = np.load(path, allow_pickle=False)
    return dict(
        w=z["w"].astype(np.float64),
        ptr=z["ptr"].astype(np.int64),
        items=z["items"].astype(np.int64),
        n_items_total=int(z["n_items_total"]),
        n_items_real=int(z["n_items_real"]),
        meta=json.loads(str(z["meta"])),
    )


def incidence(inst):
    """A: (n_items_total x n_bids) CSR, A[g, i] = 1 if bid i contains item g."""
    ptr, items, w = inst["ptr"], inst["items"], inst["w"]
    N, M = len(w), inst["n_items_total"]
    bid_of = np.repeat(np.arange(N, dtype=np.int64), np.diff(ptr))
    A = sp.csr_matrix((np.ones(len(items), np.float32), (items, bid_of)), shape=(M, N))
    A.sum_duplicates()
    return A


def check_feasible(inst, sel_idx):
    """True if no item is sold twice."""
    ptr, items = inst["ptr"], inst["items"]
    sel_idx = np.asarray(sel_idx, dtype=np.int64)
    if sel_idx.size == 0:
        return True
    starts, ends = ptr[sel_idx], ptr[sel_idx + 1]
    used = np.concatenate([items[s:e] for s, e in zip(starts, ends)])
    return bool(np.bincount(used, minlength=inst["n_items_total"]).max() <= 1)


def objective(inst, sel_idx):
    return float(inst["w"][np.asarray(sel_idx, dtype=np.int64)].sum())


def priority_key(inst, prio="wsqrt"):
    w, ptr = inst["w"], inst["ptr"]
    if prio == "wsqrt":  # Lehmann et al. greedy: w / sqrt(|S|)
        return w / np.sqrt(np.diff(ptr))
    return w.copy()


def greedy_cpu(inst, prio="wsqrt"):
    """Sequential greedy in decreasing priority (Lehmann-style)."""
    t0 = time.perf_counter()
    ptr, items = inst["ptr"], inst["items"]
    order = np.argsort(-priority_key(inst, prio), kind="stable")
    used = np.zeros(inst["n_items_total"], dtype=bool)
    chosen = []
    for i in order:
        its = items[ptr[i]:ptr[i + 1]]
        if not used[its].any():
            used[its] = True
            chosen.append(i)
    return np.array(chosen, dtype=np.int64), time.perf_counter() - t0
