#!/usr/bin/env python3
"""
Combinatorial-auction (WDP) instance generator for the dSB pilot.

  --dist arbitrary : re-implementation of the CATS "arbitrary relationships" generator
                     in the form used by learn2branch / Ecole (Gasse et al. 2019).
                     Dense item-compatibility matrix -> O(n_items^2) memory.
                     Use only for small validation instances (e.g. 300 items x 1500 bids).
  --dist regions   : scalable CATS-style variant. Items live on a 2-D grid, item
                     compatibility only between grid neighbours (spatial bundles, like
                     regional spectrum licences), bidder private values drawn lazily,
                     same pricing / substitutable-bid / XOR(dummy-item) rules as above.
                     O(nnz) memory, parallel over bidders -> 1e5 .. 1e6 bids.

Output .npz:
  w [N] float64 bid prices;  ptr [N+1] int64;  items [nnz] int32
  (items of bid i = items[ptr[i]:ptr[i+1]]; real items 0..n_items-1, dummy XOR items after)
  n_items_total, n_items_real, meta (json string)
"""
import argparse
import bisect
import json
import random
import time
from multiprocessing import Pool

import numpy as np


# ----------------------------------------------------------------- arbitrary (small)
def _next_item_dense(mask, interests, compats, rng):
    prob = (1.0 - mask) * interests * compats[mask.astype(bool), :].mean(axis=0)
    s = prob.sum()
    if not np.isfinite(s) or s <= 0:
        prob = 1.0 - mask
        s = prob.sum()
    return int(rng.choice(len(interests), p=prob / s))


def gen_arbitrary(n_items, n_bids, seed, min_value=1.0, max_value=100.0, value_deviation=0.5,
                  add_item_prob=0.9, max_n_sub_bids=5, additivity=0.2, budget_factor=1.5,
                  resale_factor=0.5, xor_min_bids=3):
    rng = np.random.default_rng(seed)
    values = min_value + (max_value - min_value) * rng.random(n_items)
    compats = np.triu(rng.random((n_items, n_items)), k=1)
    compats = compats + compats.T
    compats = compats / compats.sum(1)
    bids, n_dummy = [], 0
    while len(bids) < n_bids:
        interests = rng.random(n_items)
        pvals = values + max_value * value_deviation * (2 * interests - 1)
        bidder = {}
        item = int(rng.choice(n_items, p=interests / interests.sum()))
        mask = np.zeros(n_items)
        mask[item] = 1
        while rng.random() < add_item_prob:
            if mask.sum() == n_items:
                break
            mask[_next_item_dense(mask, interests, compats, rng)] = 1
        bundle = np.nonzero(mask)[0]
        price = pvals[bundle].sum() + len(bundle) ** (1 + additivity)
        if price < 0:
            continue
        bidder[tuple(bundle.tolist())] = price
        subs = []
        for it in bundle:
            m2 = np.zeros(n_items)
            m2[it] = 1
            while m2.sum() < len(bundle):
                m2[_next_item_dense(m2, interests, compats, rng)] = 1
            sb = np.nonzero(m2)[0]
            subs.append((sb, pvals[sb].sum() + len(sb) ** (1 + additivity)))
        budget = budget_factor * price
        min_resale = resale_factor * values[bundle].sum()
        for sb, spr in sorted(subs, key=lambda t: -t[1]):
            if len(bidder) >= max_n_sub_bids + 1 or len(bids) + len(bidder) >= n_bids:
                break
            if spr < 0 or spr > budget or values[sb].sum() < min_resale:
                continue
            key = tuple(sb.tolist())
            if key in bidder:
                continue
            bidder[key] = spr
        dummy = []
        if len(bidder) >= xor_min_bids:
            dummy = [n_items + n_dummy]
            n_dummy += 1
        for key, pr in bidder.items():
            bids.append((list(key) + dummy, float(pr)))
    return bids, n_items, n_dummy


# ----------------------------------------------------------------- regions (scalable)
_G = {}


def _init_worker(values, cw_r, cw_d, L, M, cumv, params):
    _G.update(values=values, cw_r=cw_r, cw_d=cw_d, L=L, M=M, cumv=cumv, P=params)


def _regions_task(args):
    seed, n_target = args
    values, cw_r, cw_d = _G["values"], _G["cw_r"], _G["cw_d"]
    L, M, cumv, P = _G["L"], _G["M"], _G["cumv"], _G["P"]
    maxv, dev = P["max_value"], P["value_deviation"]
    add_p, add = P["add_item_prob"], P["additivity"]
    max_sub, bf, rf = P["max_n_sub_bids"], P["budget_factor"], P["resale_factor"]
    xor_min, max_bundle = P["xor_min_bids"], P["max_bundle"]
    rnd = random.Random(seed)
    tot = cumv[-1]

    def nbrs(i):
        r, c = divmod(i, L)
        out = []
        if c > 0:
            out.append((i - 1, cw_r[i - 1]))
        if c < L - 1 and i + 1 < M:
            out.append((i + 1, cw_r[i]))
        if r > 0:
            out.append((i - L, cw_d[i - L]))
        if i + L < M:
            out.append((i + L, cw_d[i]))
        return out

    out_items, out_price, n_dummy = [], [], 0
    while len(out_items) < n_target:
        interest = {}

        def gi(j):
            v = interest.get(j)
            if v is None:
                v = rnd.random()
                interest[j] = v
            return v

        def pv(j):
            return values[j] + maxv * dev * (2.0 * gi(j) - 1.0)

        def grow(first, size):
            bundle = {first}
            front = {}
            for j, wt in nbrs(first):
                front[j] = front.get(j, 0.0) + wt
            while True:
                if size is None:
                    if len(bundle) >= max_bundle or rnd.random() >= add_p:
                        break
                elif len(bundle) >= size:
                    break
                if not front:
                    break
                cands = list(front.items())
                ws = [wt * gi(j) for j, wt in cands]
                r = rnd.random() * sum(ws)
                acc, pick = 0.0, cands[-1][0]
                for (j, _), wj in zip(cands, ws):
                    acc += wj
                    if acc >= r:
                        pick = j
                        break
                bundle.add(pick)
                del front[pick]
                for j, wt in nbrs(pick):
                    if j not in bundle:
                        front[j] = front.get(j, 0.0) + wt
            return sorted(bundle)

        first = min(bisect.bisect_right(cumv, rnd.random() * tot), M - 1)
        b0 = grow(first, None)
        price = sum(pv(j) for j in b0) + len(b0) ** (1 + add)
        if price < 0:
            continue
        bidder = {tuple(b0): price}
        subs = []
        for it in b0:
            sb = grow(it, len(b0))
            subs.append((sb, sum(pv(j) for j in sb) + len(sb) ** (1 + add)))
        budget = bf * price
        min_resale = rf * sum(values[j] for j in b0)
        subs.sort(key=lambda t: -t[1])
        for sb, spr in subs:
            if len(bidder) >= max_sub + 1 or len(out_items) + len(bidder) >= n_target:
                break
            if spr < 0 or spr > budget or sum(values[j] for j in sb) < min_resale:
                continue
            k = tuple(sb)
            if k in bidder:
                continue
            bidder[k] = spr
        d = -1
        if len(bidder) >= xor_min:
            d = n_dummy
            n_dummy += 1
        for k, pr in bidder.items():
            out_items.append(list(k) + ([-(d + 1)] if d >= 0 else []))  # negative = local dummy id
            out_price.append(float(pr))
    return out_items, out_price, n_dummy


def gen_regions(n_items, n_bids, seed, workers, min_value=1.0, max_value=100.0,
                value_deviation=0.5, add_item_prob=0.85, max_n_sub_bids=5, additivity=0.2,
                budget_factor=1.5, resale_factor=0.5, xor_min_bids=2, max_bundle=40):
    rng = np.random.default_rng(seed)
    M = n_items
    L = int(np.ceil(np.sqrt(M)))
    values = (min_value + (max_value - min_value) * rng.random(M))
    cw_r = rng.random(M)
    cw_d = rng.random(M)
    cumv = np.cumsum(values)
    params = dict(max_value=max_value, value_deviation=value_deviation,
                  add_item_prob=add_item_prob, additivity=additivity,
                  max_n_sub_bids=max_n_sub_bids, budget_factor=budget_factor,
                  resale_factor=resale_factor, xor_min_bids=xor_min_bids, max_bundle=max_bundle)
    n_tasks = max(1, workers * 8)
    per = [n_bids // n_tasks + (1 if t < n_bids % n_tasks else 0) for t in range(n_tasks)]
    seeds = [int(s.generate_state(1)[0]) for s in np.random.SeedSequence(seed).spawn(n_tasks)]
    tasks = [(s, n) for s, n in zip(seeds, per) if n > 0]
    initargs = (values.tolist(), cw_r.tolist(), cw_d.tolist(), L, M, cumv.tolist(), params)
    if workers > 1:
        with Pool(workers, initializer=_init_worker, initargs=initargs) as pool:
            results = pool.map(_regions_task, tasks, chunksize=1)
    else:
        _init_worker(*initargs)
        results = [_regions_task(t) for t in tasks]
    bids, offset = [], 0
    for out_items, out_price, nd in results:
        for its, pr in zip(out_items, out_price):
            real = [j for j in its if j >= 0]
            dum = [M + offset + (-j - 1) for j in its if j < 0]
            bids.append((real + dum, pr))
        offset += nd
    return bids, M, offset


# ----------------------------------------------------------------- main
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dist", choices=["arbitrary", "regions"], required=True)
    ap.add_argument("--n_bids", type=int, required=True)
    ap.add_argument("--n_items", type=int, default=None, help="default n_bids//5 (learn2branch ratio)")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--workers", type=int, default=16, help="regions only")
    ap.add_argument("--add_item_prob", type=float, default=None)
    ap.add_argument("--out", required=True)
    a = ap.parse_args()
    n_items = a.n_items or max(1, a.n_bids // 5)
    t0 = time.perf_counter()
    kw = {} if a.add_item_prob is None else {"add_item_prob": a.add_item_prob}
    if a.dist == "arbitrary":
        bids, M, nd = gen_arbitrary(n_items, a.n_bids, a.seed, **kw)
    else:
        bids, M, nd = gen_regions(n_items, a.n_bids, a.seed, a.workers, **kw)
    bids = bids[:a.n_bids]
    N = len(bids)
    sizes = np.array([len(b[0]) for b in bids], dtype=np.int64)
    ptr = np.zeros(N + 1, dtype=np.int64)
    ptr[1:] = np.cumsum(sizes)
    items = np.fromiter((j for b in bids for j in b[0]), dtype=np.int32, count=int(ptr[-1]))
    w = np.array([b[1] for b in bids], dtype=np.float64)
    used = np.unique(items)
    n_tot = M + nd
    real_mask = items < M
    deg = np.bincount(items[real_mask], minlength=M)
    real_sizes = np.bincount(np.repeat(np.arange(N), sizes)[real_mask], minlength=N)
    meta = dict(dist=a.dist, n_bids=N, n_items=M, n_dummy=int(nd), seed=a.seed,
                nnz=int(ptr[-1]), mean_bundle_real=float(real_sizes.mean()),
                max_bundle_real=int(real_sizes.max()), mean_bids_per_item=float(deg.mean()),
                max_bids_per_item=int(deg.max()), items_unused=int(n_tot - len(used)),
                gen_time_s=time.perf_counter() - t0)
    np.savez(a.out, w=w, ptr=ptr, items=items, n_items_total=np.int64(n_tot),
             n_items_real=np.int64(M), meta=np.array(json.dumps(meta)))
    print(json.dumps(meta))


if __name__ == "__main__":
    main()
