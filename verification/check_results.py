"""Independent checks on stored WDP-X results and grid geometry. Requires NumPy."""
from pathlib import Path
from collections import defaultdict, Counter
from statistics import mean
import json

root = Path(__file__).resolve().parent.parent / 'code/wdpx/paper_out'
def load(folder):
    return [dict(json.loads(p.read_bytes()), src=p) for p in sorted((root / folder).glob('*.json'))]

runs, vcg, rls = map(load, ('res','vcg','res_rls'))
print("Records", len(runs),len(vcg),len(rls))
by = defaultdict(list)
for r in runs:
    if r.get('ext_form','border')=='border' and r.get('obj') is not None and r.get('feasible_cpu_check',True):
        by[r['inst'],r['kappa']].append(r)

def one(rows, method, T):
    xs = [r for r in rows if r['method']==method and r.get('seed',0)==0 and r['budget']==T]
    assert len(xs)==1
    return xs[0]

ks = (.1,.2,.3,.4,.5,.6,.8,1.)
for n,T in [(10000,60),(100000,300)]:
    main = defaultdict(list)
    nmissing = nsaved = 0
    print("N",n)
    for s in range(1,6):
        name = f'reg_{n}_s{s}'
        bases = [one(by[name,k],'ignore',T) for k in ks]
        print(name,"distinct nominal values",len({round(x['welfare_w'],6) for x in bases}))
        # 使用 k=0.1 对应的那次 CHILS 作为固定基准，另列按最高名义价值选取的结果。
        first = bases[0]
        highest = max(bases,key=lambda a:a['welfare_w'])
        for k,b in zip(ks,bases):
            rows=by[name,k]
            top=max(rows,key=lambda x:x['obj'])
            V=top['obj']
            def price(a):
                return 100*(1-(a['welfare_w']-k*a['ext_loss']/a['kappa'])/V)
            saved=[r['obj'] for r in rows if (r['src'].with_name(r['src'].stem+'_sel.npz').exists()
                   or (r['src'].name.endswith('_raw.json') and
                       (root/'work'/r['src'].name.replace('_raw.json','_best.npz')).exists()))]
            nmissing += max(saved)<V-1e-6
            nsaved += sum(r['src'].with_name(r['src'].stem+'_sel.npz').exists() for r in rows
                          if r['method']=='exclude_qils' and r['budget']==T)
            ex=one(rows,'exclude',T)['obj']
            tp=one(rows,'ignore_qils',T)['obj']
            main[k].append((100*(1-b['obj']/V),price(first),price(highest),100*(1-ex/V),
                            100*(1-b['obj']/max(saved)),
                            100*(1-tp/V)))
    print("k    Ignore   fixed-first fixed-highest  Exclude  Ignore(sel only) gap-single-start")
    for k in ks:
        print(k,*(f'{mean(col):.4f}' for col in zip(*main[k])))
    print("Cases without a saved selection attaining the best objective",nmissing,"/40. Saved exclusion starts",nsaved,"/40")

gaps=[]
for (name,k),rows in by.items():
    cert=[r['obj'] for r in rows if r['method'].startswith('gurobi') and r.get('optimal') and r['N']<=500]
    if cert:
        tp=max(one(rows,m,60)['obj'] for m in ('ignore_qils','exclude_qils'))
        gaps.append(100*(1-tp/max(cert)))
print("Certified, matched (gap < 0.0001%), mean/max gap (%)", len(gaps),sum(abs(g)<1e-4 for g in gaps),mean(gaps),max(gaps))
for n,mode in [(100,'exact'),(200,'exact'),(300,'exact'),(10000,'local'),(100000,'local')]:
    for k in (.2,.5,1.):
        rows=[r for r in vcg if r['N']==n and r['mode']==mode and r['kappa']==k and r['rule']=='ignore']
        if not rows: continue
        if mode=='exact':
            assert all(r['alloc_optimal'] and r['n_not_optimal']==0 for r in rows)
        diffs=[(r['welfare_true']-r['vcg_revenue'])/r['payasbid'] for r in rows]
        print('Ignore',n,k,mode,'mean net/W0, negative',round(mean(diffs),5),sum(x<0 for x in diffs),'/',len(diffs))
print('RLS N>=100000',Counter((r['N'],r.get('wrapper_version'),r['timed_out'],r['t_best']<=r['budget'],'turn:1' in r['stdout_tail']) for r in rls if r['N']>=100000))
print('VCG windows N=10000',Counter((r['d'],r['t_loc']) for r in vcg if r['N']==10000))

# 交叉点与 rho*k=0.2。只在相同实例和同一 border 模型下重估，保留日志所记可行的解。
def w(a): return a['welfare_w']
def loss(a): return a['ext_loss']/a['kappa']
def value(a,k): return w(a)-k*loss(a)
for n,T in [(10000,60),(100000,300)]:
    for policy in ('first','highest'):
        cases=[]
        for s in range(1,6):
            name=f'reg_{n}_s{s}'
            def base(m):
                xs=[one(by[name,k],m,T) for k in ks]
                return xs[0] if policy=='first' else max(xs,key=w)
            b,e=base('ignore'),base('exclude')
            assert abs(loss(e))<1e-5
            cross=(w(b)-w(e))/loss(b)
            cutoff=.2*w(b)/loss(b)
            options=[r for k in ks for r in by[name,k]
                     if r['method'] in ('ignore_qils','exclude_qils') and r['budget']==T
                     and r.get('seed',0)==0 and r.get('feasible_cpu_check') and r.get('welfare_w') is not None]
            assert len(options)==16 and all(abs(value(r,r['kappa'])-r['obj'])<1e-5 for r in options)
            def gap(k):
                simple=max(value(b,k),w(e))
                return 100*(1-simple/max([simple]+[value(r,k) for r in options]))
            cases.append((cross,gap(cross),cutoff,gap(cutoff)))
        print("N, policy, cross, gap(%), k at rho*k=0.2, gap(%)",n,policy)
        for x in cases: print(*(f"{a:.5f}" for a in x))
        print("mean",*(f"{mean(col):.5f}" for col in zip(*cases)))

for n,T in [(10000,60),(100000,300)]:
    for k in [.2,.5,1.]:
        pairs=[]
        for s in range(1,6):
            rows=by[f'reg_{n}_s{s}',k]
            top=max(x['obj'] for x in rows)
            def delta(obj): return 100*(1-obj/top)
            r=next(x for x in rls if x['inst']==f'reg_{n}_s{s}' and x['kappa']==k)
            pairs.append((delta(one(rows,'ignore_qils',T)['obj']),delta(r['obj'])))
        print("Single naive-start vs RLS gaps (%)", n,k,*(round(mean(col),4) for col in zip(*pairs)))

# 针对已有误设实验的前三个实例，补入 k=0.225 处已找到的分配。
threshold_gaps=[]
for s in (1,2,3):
    name=f'reg_100000_s{s}'
    b=one(by[name,.1],'ignore',300)
    m=one(by[name,.225],'misspec_t0.3',300)
    cutoff=.2*w(b)/loss(b)
    print("Extra feasible candidate",name,cutoff,100*(1-value(b,cutoff)/value(m,cutoff)))
    for k in (.225,.23):
        baselines=[one(by[name,t],'ignore',300) for t in ks]
        best_w=max(baselines,key=w)
        if k==.23:
            threshold_gaps.append(100*(1-max(value(x,k) for x in baselines)/value(m,k)))
        print(name,k,"rho*k range",min(k*loss(x)/w(x) for x in baselines),max(k*loss(x)/w(x) for x in baselines),
              "loss % first, highest nominal, best realized among 8",
              *(round(100*(1-value(x,k)/value(m,k)),5) for x in [b,best_w,max(baselines,key=lambda y:value(y,k))]))
print("Mean gap (%) at k=0.23 with ex post best Ignore",mean(threshold_gaps))
# 只按一个起点的同预算解，区分换标包和失去所有标包的 bidder。可选依赖 NumPy。
try:
    import numpy as np
except ImportError:
    print("NumPy unavailable, skipping allocation checks.")
    raise SystemExit(0)

def sel(r):
    with np.load(r['src'].with_name(r['src'].stem+'_sel.npz')) as z:
        return z['sel'].astype(int)

def check(r):
    # 从原始格网和 XOR 虚拟物品重建福利，不调用求解器或已有软边文件。
    bids=sel(r)
    owner=np.full(total,-1,dtype=int)
    for i in bids:
        cells=items[ptr[i]:ptr[i+1]]
        assert (owner[cells]<0).all()
        owner[cells]=i
    src,dst=owner[u],owner[v]
    border=(src>=0)&(src!=dst)
    P=np.bincount(src[border],minlength=len(weights))
    B=np.bincount(src[border&(dst>=0)],minlength=len(weights))
    assert abs(weights[bids].sum()-w(r))<1e-5
    assert abs((weights[bids]*B[bids]/np.maximum(1,P[bids])).sum()-loss(r))<1e-5
    return bids

def ids(bids):
    return {int(items[ptr[i+1]-1]) if items[ptr[i+1]-1]>=M else -1-int(i) for i in bids}
drops=defaultdict(list)
for s in range(1,6):
    name=f'reg_100000_s{s}'
    with np.load(root/'inst'/(name+'.npz')) as z:
        weights,ptr,items=z['w'],z['ptr'],z['items']
        M,total=int(z['n_items_real']),int(z['n_items_total'])
    L=int(np.ceil(np.sqrt(M)))
    j=np.arange(M)
    right=j[(j%L<L-1)&(j+1<M)]
    down=j[j+L<M]
    a=np.r_[right,down]
    b=np.r_[right+1,down+L]
    u,v=np.r_[a,b],np.r_[b,a]
    if s<=3: check(one(by[name,.225],'misspec_t0.3',300))
    for k in ks:
        base=check(one(by[name,k],'ignore',300))
        model=check(one(by[name,k],'ignore_qils',300))
        drops[k].append((100*len(set(base)-set(model))/len(base),100*len(ids(base)-ids(model))/len(base)))
for k,g in drops.items():
    print("Displaced bid / bidder (%), single naive start",k,*(round(mean(col),3) for col in zip(*g)))
