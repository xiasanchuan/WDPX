"""Optional direct searches. No run is launched without --run.
Keep this script beside verification/. Use an existing WDPX Linux environment.
"""
from pathlib import Path
import argparse, csv, sys, subprocess, json, shlex

here=Path(__file__).resolve().parent
p=argparse.ArgumentParser(description=__doc__)
p.add_argument('--wdpx',type=Path,default=here/'code/wdpx',
               help='directory holding wdpx_solve.py and paper_out/')
p.add_argument('--chils',type=Path,help='path to the built CHILS executable')
p.add_argument('--study',choices=['cross','weak','single'],default='cross')
p.add_argument('--out',type=Path,default=here/'optional_results')
p.add_argument('--run',action='store_true',help='execute jobs instead of printing commands')
a=p.parse_args()
wd=a.wdpx.resolve()
solver=wd/'wdpx_solve.py'
chils=(a.chils or wd.parent/'wdp_pilot/CHILS/CHILS').resolve()
dest=a.out.resolve()/a.study
archive=wd/'paper_out'
if dest.is_relative_to(archive):
    p.error('Use a new destination outside paper_out.')
if a.run and not chils.is_file():
    p.error('CHILS executable missing. Set --chils.')
with (here/'verification/crossings.csv').open(encoding='utf-8') as f:
    rows=list(csv.DictReader(f))
records=json.loads((here/'verification/records.json').read_bytes())['res']
def first(tag,m):
    r,=[r for r in records if r['inst']==tag and r['method']==m and r['kappa']==.1
        and not r['seed'] and r['budget']==budget and r['ext_form']=='border']
    return r
def score(r,k):
    return r['welfare_w']-k*r['ext_loss']/r['kappa']
jobs=seconds=0
report=[]
for row in rows:
    n=int(row['N'])
    tag=row['inst']
    if a.study=='weak' and n!=100000: continue
    budget=60 if n==10000 else 300
    base=first(tag,'ignore')
    ex=first(tag,'exclude')['welfare_w']
    grid={'cross':[float(row['k_cross'])],'weak':[.21,.22,.23,.24,.25],
          'single':[.2,.5,1.]}[a.study]
    starts=['ignore_qils'] if a.study=='single' else ['ignore_qils','exclude_qils']
    threads=1 if a.study=='single' else 16
    ip=archive/'inst'/(tag+'.npz')
    ep=archive/'ext'/(tag+'_border.npz')
    for path in (solver,ip,ep):
        if not path.is_file(): raise FileNotFoundError(path)
    for k in grid:
        vals=[]
        for method in starts:
            name=f'{tag}_k{k:.12g}_{method}'
            jf=dest/(name+'.json')
            sf=dest/(name+'_sel.npz')
            cmd=list(map(str,[sys.executable,solver,'--inst',ip,'--ext',ep,'--kappa',repr(k),
                     '--method',method,'--T',budget,'--p',threads,'--threads',threads,'--seed',0,
                     '--chils',chils,'--chils_frac',.5,'--ext_form','border','--pert_mode',0,
                     '--k_pert',1,'--work',dest/'work','--out',jf]))
            jobs+=1
            seconds+=budget
            if not a.run:
                print(shlex.join(cmd))
                continue
            dest.mkdir(parents=True,exist_ok=True)
            if not jf.exists() and not sf.exists():
                subprocess.run(cmd,cwd=wd,check=True)
            if not (jf.exists() and sf.exists()):
                raise RuntimeError(f'Incomplete job {name}. Choose a new --out directory.')
            r=json.loads(jf.read_bytes())
            if (r['inst'],r['kappa'],r['method'],r['budget'],r['chils_threads'],r['seed'],r['feasible_cpu_check'])!=(tag,k,method,budget,threads,0,True):
                raise ValueError(f'Unexpected saved job {name}. Choose a new --out directory.')
            vals.append(r['obj'])
        if a.run:
            naive=score(base,k)
            ref=max(vals+[naive,ex])
            if a.study=='cross': ref=max(ref,float(row['reference']))
            report.append(dict(inst=tag,kappa=k,ignore=naive,exclude=ex,best_new=max(vals),
                       reference=ref,loss_ignore_pct=100*(1-naive/ref),
                       loss_better_pct=100*(1-max(naive,ex)/ref),
                       archived_same_k=max((r['obj'] for r in records if r['inst']==tag and r['kappa']==k
                            and r['ext_form']=='border' and r['obj'] is not None and r['feasible_cpu_check'] is not False),default='')))
if report:
    with (dest/'comparison.csv').open('w',encoding='utf-8',newline='') as f:
        out=csv.DictWriter(f,fieldnames=list(report[0]))
        out.writeheader()
        out.writerows(report)
print(f'{jobs} planned calls, {seconds} seconds of serial search budgets plus setup. Execution enabled: {a.run}')
