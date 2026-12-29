"""Reproduce the numerical additions to the WDP-X paper, Python >=3.10.
With no arguments only the compact records next to this script are needed.
--extract PATH rebuilds them from paper_out, and requires NumPy for XOR mapping.
"""
import argparse, csv, json
from pathlib import Path
from collections import defaultdict
from statistics import mean, stdev

here = Path(__file__).resolve().parent
ap = argparse.ArgumentParser()
ap.add_argument('--extract', type=Path, metavar='PAPER_OUT')
args = ap.parse_args()
ks = [.1,.2,.3,.4,.5,.6,.8,1.]
rules = ('ignore','exclude','model')

def write(name, rows):
    with (here / (name+'.csv')).open('w',encoding='utf-8',newline='') as f:
        wr = csv.DictWriter(f,fieldnames=list(rows[0]))
        wr.writeheader()
        wr.writerows(rows)

def extract(root):
    import numpy as np
    data = {}
    fields = {
        'res': 'inst N method kappa ext_form seed budget obj optimal welfare_w ext_loss feasible_cpu_check obj_eval n_sel',
        'vcg': 'inst N mode rule kappa d t_loc welfare_true payasbid vcg_revenue n_winners n_ir_violations n_not_optimal alloc_optimal',
        'res_rls': 'inst N kappa budget obj t_best wall_rls timed_out scale'
    }
    for folder,keys in fields.items():
        data[folder]=[]
        for f in sorted((root/folder).glob('*.json')):
            r=json.loads(f.read_bytes())
            row={k:r.get(k) for k in keys.split()}
            row['file']=f.name
            if folder=='vcg':
                row['allocation']=Path(r['params'].get('alloc') or '').name
            data[folder].append(row)
    assert [len(data[x]) for x in fields]==[1145,327,154], 'Expected the archived study directories'
    with (here/'records.json').open('w',encoding='utf-8') as f:
        json.dump(data,f,separators=(',',':'),allow_nan=False)
    overlap=[]
    for s in range(1,6):
        name=f'reg_100000_s{s}'
        with np.load(root/'inst'/(name+'.npz')) as z:
            ptr,items,M=z['ptr'],z['items'],int(z['n_items_real'])
        # A bidder with at least two bids has a shared XOR item. Singleton IDs are negative.
        def bidders(indices):
            result=set()
            for i in indices:
                cells=items[ptr[i]:ptr[i+1]]
                dummy=cells[cells>=M]
                result.add(int(dummy[0]) if len(dummy) else -1-int(i))
            assert len(result)==len(indices)
            return result
        for k in ks:
            def read(m):
                with np.load(root/'res'/f'{name}_k{k:g}_{m}_T300_sel.npz') as z:
                    return set(z['sel'].tolist())
            a,b=read('ignore'),read('ignore_qils')
            overlap.append(dict(inst=name,kappa=k,initial=len(a),lost_bids=len(a-b),
                                lost_bidders=len(bidders(a)-bidders(b))))
    write('xor_counts',overlap)
    # The larger windows survive in the archived aggregate table only.
    tables=(here.parent/'results/analysis_v2/tables_v2.md').read_text(encoding='utf-8')
    section=tables.split('### 11e.',1)[1].split('### 11d.',1)[0]
    windows=[]
    for line in section.splitlines():
        if not line.startswith('| 10,000 | 0.5 | local d='): continue
        x=[v.strip() for v in line.strip('|').split('|')]
        windows.append(dict(radius=x[2].split('=')[1].split()[0],rule=x[3],instances=x[4],
                            revenue_over_W0=x[7].split()[0],revenue_vs_ignore=x[10].split()[0],
                            rule_ir_violations=x[12],improved_windows=x[13]))
    assert len(windows)==12
    write('windows',windows)

if args.extract:
    extract(args.extract)
data=json.loads((here/'records.json').read_bytes())
runs=defaultdict(list)
for r in data['res']:
    if (r['ext_form'] or 'border')=='border' and r['obj'] is not None and r['feasible_cpu_check'] is not False:
        runs[r['inst'],r['kappa']].append(r)
def get(inst,k,m,t):
    xs=[r for r in runs[inst,k] if r['method']==m and r['budget']==t and not r['seed']]
    assert len(xs)==1,(inst,k,m,t)
    return xs[0]
def score(r,k):
    return r['welfare_w']-k*r['ext_loss']/r['kappa']
def gap(a,v):
    return 100*(1-a/v)
def avg(rows):
    return [mean(c) for c in zip(*rows)]
def show(label,nums):
    print(label,*(f'{x:.5f}' for x in nums))
cross,points=[],[]
for n,t in [(10000,60),(100000,300)]:
    for s in range(1,6):
        inst=f'reg_{n}_s{s}'
        I,E=[get(inst,.1,m,t) for m in rules[:2]]
        assert abs(E['ext_loss'])<1e-5
        options=[get(inst,k,m,t) for k in ks for m in ('ignore_qils','exclude_qils')]
        assert all(r['feasible_cpu_check'] and abs(score(r,r['kappa'])-r['obj'])<1e-5 for r in options)
        x=(I['welfare_w']-E['welfare_w'])/(I['ext_loss']/.1)
        ref=max(score(r,x) for r in options+[I,E])
        cross.append(dict(inst=inst,N=n,k_cross=x,common_value=E['welfare_w'],reference=ref,
                          loss_pct=gap(E['welfare_w'],ref)))
        for k in ks:
            best=max(runs[inst,k],key=lambda r:r['obj'])
            v=best['obj']
            points.append(dict(inst=inst,N=n,kappa=k,reference_run=best['file'],reference=v,
                               ignore=gap(get(inst,k,'ignore',t)['obj'],v),
                               exclude=gap(get(inst,k,'exclude',t)['obj'],v),
                               fixed_ignore=gap(score(I,k),v)))
    vals=[r for r in cross if r['N']==n]
    g=[r['loss_pct'] for r in vals]
    show(f'Crossing N={n}: mean k, mean loss %, sd, min, max',
         [mean(r['k_cross'] for r in vals),mean(g),stdev(g),min(g),max(g)])
    for k in ks:
        show(f'Policy N={n} k={k} I/E/fixed I (%)',avg(
            [r[x] for x in ('ignore','exclude','fixed_ignore')] for r in points if r['N']==n and r['kappa']==k))
write('crossings',cross)
write('policies',points)
# Same three markets and common welfare reference for the comparison in Section IX.
paired=[]
for r in points:
    if r['N']!=100000 or r['kappa']!=.5 or r['inst'] not in ('reg_100000_s1','reg_100000_s2','reg_100000_s3'):
        continue
    out=dict(inst=r['inst'],true_kappa=.5,reference=r['reference'],ignore_pct=r['ignore'],
             exclude_pct=r['exclude'],better_simple_pct=min(r['ignore'],r['exclude']))
    for k,col in [(.375,'under_pct'),(.625,'over_pct')]:
        a=get(r['inst'],k,'misspec_t0.5',300)
        assert a['feasible_cpu_check'] and abs(score(a,.5)-a['obj_eval'])<1e-5
        out[col]=gap(score(a,.5),r['reference'])
    paired.append(out)
assert len(paired)==3
write('paired',paired)
show('Matched markets at 0.5: Ignore, Exclude, better simple, 25% under, 25% over (%)',
     avg([r[key] for key in ('ignore_pct','exclude_pct','better_simple_pct','under_pct','over_pct')] for r in paired))
# A held allocation evaluated at a different strength; no optimizer called.
test=[]
for s in range(1,4):
    inst=f'reg_100000_s{s}'
    fixed=[get(inst,k,'ignore',300) for k in ks]
    alt=get(inst,.225,'misspec_t0.3',300)
    z=[.23*r['ext_loss']/r['kappa']/r['welfare_w'] for r in fixed]
    test.append(dict(inst=inst,kappa=.23,min_product=min(z),max_product=max(z),
                 gap_percent=gap(max(score(r,.23) for r in fixed),score(alt,.23))))
write('threshold',test)
show('At 0.23: min and max product, mean gap (%)',[min(x['min_product'] for x in test),max(x['max_product'] for x in test),mean(x['gap_percent'] for x in test)])
# VCG: all monetary terms normalized within the same instance by Ignore nominal value.
payments=defaultdict(dict)
for r in data['vcg']:
    if r['mode']=='exact' or (r['N']>=10000 and r['d']==3 and r['t_loc']==.2):
        if r['mode']=='exact':
            assert r['alloc_optimal'] and not r['n_not_optimal']
        payments[r['N'],r['kappa'],r['inst']][r['rule']]=r
net=[]
for (n,k,inst),rows in sorted(payments.items()):
    base=rows['ignore']['payasbid']
    out=dict(inst=inst,N=n,kappa=k,mode=rows['ignore']['mode'],W0=base)
    for m in rules:
        row=rows[m]
        out['rev_'+m]=row['vcg_revenue']/base
        out['surplus_'+m]=(row['welfare_true']-row['vcg_revenue'])/base
    out['relative']=out['rev_model']/out['rev_ignore']
    out['nominal']=rows['model']['payasbid']/base
    net.append(out)
write('payments',net)
large=[r for r in net if r['N']==100000 and r['kappa']==.5]
delta_s=100*mean(r['surplus_model']-r['surplus_ignore'] for r in large)
delta_r=100*mean(r['rev_model']-r['rev_ignore'] for r in large)
show('Changes in surplus, revenue and welfare (points of W0)',[delta_s,delta_r,delta_s+delta_r])
for n,k in sorted({(r['N'],r['kappa']) for r in net}):
    rows=[r for r in net if (r['N'],r['kappa'])==(n,k)]
    neg=sum(r['surplus_ignore']<0 for r in rows)
    show(f'VCG {n} {k} negative I {neg}/{len(rows)}, rev I E M, net I E M, rel, nominal',
         avg([r[p+m] for p in ('rev_','surplus_') for m in rules]+[r['relative'],r['nominal']] for r in rows))
for m in rules:
    errs=[]
    for r in data['vcg']:
        if (r['N'],r['kappa'],r['rule'],r['mode'],r['d'])==(300,.5,m,'local',3):
            exact=payments[300,.5,r['inst']][m]
            errs.append(100*(r['vcg_revenue']/exact['vcg_revenue']-1))
    show('Local error (%) '+m,[mean(errs)])
# A single naive start and both starts, with the same per-run time label.
comp=[]
for r in data['res_rls']:
    n,k,i,t=r['N'],r['kappa'],r['inst'],r['budget']
    v=max(a['obj'] for a in runs[i,k])
    one=get(i,k,'ignore_qils',t)['obj']
    both=max(one,get(i,k,'exclude_qils',t)['obj']) if n!=500000 else None
    comp.append(dict(inst=i,N=n,kappa=k,T=t,naive_start=gap(one,v),
                     better_start=gap(both,v) if both else '',rls=gap(r['obj'],v)))
write('comparison',comp)
certified=[]
for (inst,k),records in runs.items():
    cert=[r['obj'] for r in records if r['N']<=500 and r['method'].startswith('gurobi') and r['optimal']]
    if not cert: continue
    opt=max(cert)
    a=max(get(inst,k,m,60)['obj'] for m in ('ignore_qils','exclude_qils'))
    certified.append(dict(inst=inst,kappa=k,certified=opt,two_start=a,gap_pct=gap(a,opt)))
write('certified',certified)
g=[r['gap_pct'] for r in certified]
show('Certified cases, matches, mean and max gap (%)',[len(g),sum(abs(x)<1e-4 for x in g),mean(g),max(g)])
big=[r for r in data['res_rls'] if r['N']>=100000]
assert len(big)==42 and all(r['t_best']<=r['budget'] for r in big)
show('RLS large cases, maximum reported time to best, min and max outer times',
     [len(big),max(r['t_best'] for r in big),min(r['wall_rls'] for r in big),max(r['wall_rls'] for r in big)])
for n,k in sorted({(r['N'],r['kappa']) for r in comp}):
    rows=[r for r in comp if (r['N'],r['kappa'])==(n,k)]
    show(f'Gaps N={n} k={k} single, both (if run), RLS',
         avg([r[j] for j in ('naive_start','better_start','rls') if r[j]!=''] for r in rows))
with (here/'xor_counts.csv').open(encoding='utf-8') as f:
    counts=list(csv.DictReader(f))
for k in ks:
    show(f'Lost bid and bidder % at {k}',avg([100*int(r[j])/int(r['initial']) for j in ('lost_bids','lost_bidders')]
         for r in counts if float(r['kappa'])==k))
