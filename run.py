"""Local CPU reproduction of the six paired fits. No downloads or parameter updates."""
from pathlib import Path
import sys, argparse, hashlib, json
from collections import defaultdict
ROOT=Path(__file__).resolve().parent
sys.path.insert(0,str(ROOT/'src'))

def verify():
    lines=(ROOT/'SHA256.txt').read_text('utf8').splitlines()
    for row in lines:
        digest,name=row.split('  ',1)
        if hashlib.sha256((ROOT/name).read_bytes()).hexdigest()!=digest:
            raise RuntimeError('Changed release file: '+name)
    print('Verified',len(lines),'release files.')

def demo():
    import forward9
    for k in u.MAIN:
        model=u.network(k)
        forward9.smoke(k,model)
        print(k,'frozen',sum(p.numel() for p in model.parameters()),'parameters')
    print('Synthetic input checks passed for all six models.')

def prepare():
    import fetch,inputs9,histories
    fetch.collect()
    lock=u.W/'prepared.json'
    if not lock.exists():
        inputs9.prepare_all()
        u.write(lock,{g:u.sha(u.datafile(g)) for g in u.STAGES})
    check_inputs()
    histories.prepare()

def check_inputs():
    inp=u.read(u.W/'inputs.json')
    u.require(inp['version']==u.sha(ROOT/'SHA256.txt'),'Different release. Move work/ aside.')
    prepared=u.read(u.W/'prepared.json')
    for g in u.STAGES:u.check(u.datafile(g),prepared[g])

def regular(g,k,compute=False):
    p=u.result(g,k)
    rc=p.with_suffix('.json')
    if not rc.exists() and compute:
        import forward9
        u.save(p,**forward9.compute(g,k))
        u.write(rc,dict(hash=u.sha(p),task=[g,k],source=u.sha(u.W/'prepared.json')))
    r=u.read(rc)
    u.require(r['task']==[g,k] and r['source']==u.sha(u.W/'prepared.json'),'Mismatched predictions')
    u.check(p,r['hash'])

def evaluate():
    import ah_core as c,histories
    check_inputs()
    histories.prepare()
    for i,(g,k) in enumerate(u.jobs(),1):
        print('Quarterly',i,len(u.jobs()),g,k,flush=True)
        regular(g,k,True)
    for i,(length,k) in enumerate(c.JOBS,1):
        print('Window',i,len(c.JOBS),length,k,flush=True)
        if not c.done(length,k):histories.evaluate(length,k)

def report():
    import ah_core as c,boundary,followup,summarize9,histories
    check_inputs()
    histories.prepare()
    for g,k in u.jobs():regular(g,k)
    for length,k in c.JOBS:u.require(c.done(length,k),'Run evaluate first')
    out=u.W/'report';out.mkdir(exist_ok=True)
    summarize9.report(out)
    t=defaultdict(list)
    win=boundary.report(t)
    checks=followup.report(t)
    extra=c.OUT/'report';extra.mkdir(exist_ok=True)
    for name,rows in t.items():u.table(extra/(name+'.csv'),rows)
    u.write(extra/'checks.json',dict(windows=win,followup=checks,environment=u.runtime()))
    print('Reports written to',out,'and',extra)
    compare()

def compare():
    import csv,math
    def rows(p):
        with p.open(encoding='utf-8-sig',newline='') as f:return list(csv.DictReader(f))
    for folder,out in [('quarterly',u.W/'report'),('sensitivity',u.W/'sensitivity/report')]:
        for src in sorted((ROOT/'reference'/folder).glob('*.csv')):
            dest=out/src.name
            if not dest.exists():print(src.name,'missing');continue
            a,b=rows(src),rows(dest)
            if len(a)!=len(b):print(src.name,'row counts differ',len(a),len(b));continue
            if not a or a[0].keys()!=b[0].keys():print(src.name,'columns differ or empty');continue
            # Compare keyed rows independently of model iteration order.
            labels=[key for key in a[0] if key in {
                'grid','group','panel','model','seed','condition','horizon','lower','upper','scope',
                'metric','fit','L','stage','sample','level','method','budget_bp','lead','offset',
                'period','subset','before','after','case','reference','anchor','block','cluster','day',
                'grouping','pair','scenario','threshold','component','quantile','unit','cluster_start','threshold_pp','left','right','series'}]
            key=lambda r:tuple(r[k] for k in labels)
            drift=0.;other=0
            for x,y in zip(sorted(a,key=key),sorted(b,key=key)):
                for n,v in x.items():
                    if y[n]==v:continue
                    try:d=abs(float(v)-float(y[n]))
                    except (TypeError,ValueError):other+=1;continue
                    if math.isfinite(d):drift=max(drift,d)
                    else:other+=1
            print(src.name,len(a),'rows, maximum absolute numeric drift',drift,'other differences',other)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['verify','demo','prepare','evaluate','report','compare','reproduce'])
    action=p.parse_args().action
    verify()
    if action!='verify':
        import run_ress as u
        u.env_worker()
        print(u.runtime())
        if action=='reproduce':
            demo();prepare();evaluate();report()
        else:globals()[action]()
