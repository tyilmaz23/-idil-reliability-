"""Read the published aggregates or compare a local reproduction at display precision."""
from pathlib import Path
import csv,argparse
R=Path(__file__).resolve().parent
def rows(p,**kw):
    with p.open(encoding='utf8',newline='') as f:
        return [r for r in csv.DictReader(f) if all(r[k]==str(v) for k,v in kw.items())]
def one(p,**kw):
    selected=rows(p,**kw)
    if len(selected)!=1:raise ValueError((p,kw,len(selected)))
    return selected[0]
def readout(q,s):
    out={}
    for group in ['all','omit44']:
        r=one(s/'effects.csv',sample='Q3',stage='boundary',horizon=30,metric='excess',group=group,L=90)
        out[group+' paired drives']=int(r['n'])
        out[group+' mean absolute excess in percentage points (IDIL, GRU)']=tuple(round(float(r[k]),2) for k in ['idil_abs','gru_abs'])
    for cond in ['clean','h24']:
        r=one(s/'coverage.csv',grid='Q3_spread00',lead=7,budget_bp=100,condition=cond,group='all')
        out[cond+' failures (quarter, scheduled, eligible)']=tuple(int(r[k]) for k in ['quarter','scheduled','eligible'])
        out[cond+' mean timely warnings (IDIL, GRU)']=tuple(round(float(r[k]),1) for k in ['idil_hits','gru_hits'])
        for model in ['idil','gru']:
            r=one(q/'calendar_common3.csv',grid='Q3_spread00',model=model,horizon=30,group='fleet',condition=cond)
            out[cond+' '+model+' Brier']=round(float(r['brier']),6)
    points=[r for r in rows(q/'calibration.csv',grid='Q3_spread00',horizon=30,group='fleet') if r['condition'] in ('clean','h24')]
    out['Figure 6 bins (all, known < 30)']=(len(points),sum(int(r['known'])<30 for r in points))
    r=one(q/'calibration.csv',grid='Q3_spread00',horizon=30,group='fleet',model='gru',seed=44,condition='clean',lower='0.9')
    out['GRU 44 recorded top bin (known, predicted %, observed %)']=(int(r['known']),round(100*float(r['predicted']),3),round(100*float(r['observed']),3))
    return out
if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--local',action='store_true')
    a=p.parse_args()
    ref=readout(R/'reference/quarterly',R/'reference/sensitivity')
    target=readout(R/'work/report',R/'work/sensitivity/report') if a.local else ref
    for k,v in target.items():print(k,v,'' if v==ref[k] else 'reference: '+str(ref[k]))
    if target!=ref:raise SystemExit('Differences at the displayed precision. Inspect the tables.')
