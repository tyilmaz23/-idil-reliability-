from run_ress import *
from collections import defaultdict
from itertools import product

def summary(v,b):
    d=v-b
    return dict(n=len(v),mean=float(v.mean()),median=float(np.median(v)),p95=float(np.quantile(v,.95)),
                over90=int((v>=.9).sum()),delta=float(d.mean()),median_delta=float(np.median(d)),mean_abs=float(np.abs(d).mean()),
                up90=int(((v>=.9)&(b<.9)).sum()),down90=int(((v<.9)&(b>=.9)).sum()))
def ratio(a,b):return float(a/b) if b else None
def num(v):return float(v) if np.isfinite(v) else None
def desc(k):
    a,s=k.rsplit('_s',1)
    return dict(panel='matched' if k in MAIN else 'core',model=a,seed=int(s))
def metrics(a,ys,g,tables):
    from evaluate_checkpoint import weighted_auc,weighted_auprc
    groups={'fleet':np.ones(len(a['length']),bool),'family':a['target'],'direct_drop':a['drop'],'clear':a['clear'],
        'still_visible':a['visible'],'no_drop':a['target']&~a['drop'],'outside_clear':~a['clear'],'new_drop':a['new'],'outside_drop':~a['drop']}
    for hidx,h in enumerate([7,30]):
        y=a['event_observed'].astype(bool)&(a['duration_days']<=h)
        w=a['w'+str(h)]
        for name,sel in groups.items():
            if not sel.any():continue
            m=a['base'][sel].sum();wt=w[sel];ev=y[sel];known=wt>0
            device=a['device'][sel]
            tag=dict(grid=g,horizon=h,group=name,drives=len(np.unique(device)),events=int(ev.sum()),unresolved=int((~known).sum()),
                     observed=ratio((ev*wt).sum(),wt.sum()))
            for k,Y in ys.items():
                q=Y[sel,:,hidx];b=q[:,0]
                for j,cond in enumerate(plans(g)):
                    v=q[:,j]
                    fp=(v>=.9)&known&~ev
                    item=dict(**tag,**desc(k),condition=cond,**summary(v,b),
                        brier=float((wt*(ev-v)**2).sum()/m),predicted=ratio((wt*v).sum(),wt.sum()),
                        false90=int(fp.sum()),false90_drives=len(np.unique(device[fp])),
                        hits90=int(((v>=.9)&ev).sum()),loss_change=float((wt*((ev-v)**2-(ev-b)**2)).sum()/m))
                    if name in ('fleet','family'):
                        item.update(auroc=num(weighted_auc(ev[known],v[known],wt[known])),
                                    ap=num(weighted_auprc(ev[known],v[known],wt[known])))
                    item['unknown90']=int(((v>=.9)&~known).sum())
                    if item['predicted'] is not None:item['calibration_gap']=item['predicted']-item['observed']
                    tables['calendar'].append(item)
                    if name in ('fleet','family') and g.endswith('spread00'):
                        cuts=[0,.001,.005,.01,.02,.05,.1,.25,.5,.9,1.000001]
                        bins=np.searchsorted(cuts,v,side='right')-1
                        for l in np.unique(bins):
                            pick=bins==l;den=wt[pick].sum()
                            tables['calibration'].append(dict(grid=g,horizon=h,group=name,**desc(k),condition=cond,
                                lower=cuts[l],upper=cuts[l+1],rows=int(pick.sum()),known=int(known[pick].sum()),
                                predicted=ratio((wt[pick]*v[pick]).sum(),den),observed=ratio((wt[pick]*ev[pick]).sum(),den)))
            if h==30 and g.endswith('spread00') and name in ['fleet','family','clear'] and known.any():
                for j,cond in enumerate(plans(g)[:2]):
                    scores={k:wt*(ev-ys[k][sel,j,1])**2 for k in MAIN}
                    contrasts(scores,device,a['base'][sel],g+'_'+name,cond,'brier',tables)

def interval(v,dev,den):
    # Resample whole drives, conditional on frozen fits, masks and censor curve.
    _,ix=np.unique(dev,return_inverse=True);ix=ix.reshape(-1)
    x=np.bincount(ix,weights=v);w=np.bincount(ix,weights=den)
    rng=np.random.default_rng(20261218)
    result=[]
    for _ in range(20):
        ids=rng.integers(len(x),size=(100,len(x)),dtype=np.int32)
        result.extend(x[ids].sum(1)/w[ids].sum(1))
    lo,hi=np.quantile(result,[.025,.975])
    return dict(n_devices=len(x),estimate=float(x.sum()/w.sum()),lo=float(lo),hi=float(hi))
def contrasts(values,dev,den,scope,cond,stat,tables):
    pairs=[('idil','gru',[13,43,44])]
    for left,right,seeds in pairs:
        delta=np.stack([values[left+'_s'+str(s)]-values[right+'_s'+str(s)] for s in seeds])
        means=delta.sum(1)/den.sum()
        scores=np.abs(np.asarray(list(product([-1,1],repeat=len(seeds))))@means)
        tables['paired'].append(dict(scope=scope,condition=cond,metric=stat,left=left,right=right,
            **interval(delta.mean(0),dev,den),**{'d'+str(s):float(v) for s,v in zip(seeds,means)},
            sign_flip_p=float(np.mean(scores>=abs(means.sum())-1e-14))))
def synthetic(a,ys,g,tables):
    cond=plans(g);dev=a['device'];den=np.ones(len(dev))
    if not len(dev):return
    for hidx,h in enumerate([7,30]):
        for j,name in enumerate(cond):
            for k,y in ys.items():
                tables['synthetic'].append(dict(grid=g,**desc(k),horizon=h,condition=name,**summary(y[:,j,hidx],y[:,0,hidx])))
        for case,ref in [('drop_89','clean'),('drop_97','clean'),('drop_89','restore_first'),('drop_89','drop_88')]:
            diff={}
            for k,y in ys.items():
                v=y[:,cond.index(case),hidx];b=y[:,cond.index(ref),hidx]
                diff[k]=v-b
                item=dict(grid=g,**desc(k),horizon=h,case=case,reference=ref,**summary(v,b))
                if h==30 and ref=='drop_88':item.update(interval(v-b,dev,den))
                tables['synthetic_pairs'].append(item)
            if h==30:contrasts(diff,dev,den,g,case+'_minus_'+ref,'risk_change',tables)

def transition(a,ys,tables):
    off=a['offset'];dev=a['device'];day=a['day'];origin=a['origin']
    windows={'history':day<273,'Q3':day>=273,'Q3_carry':(day>=273)&(origin<273),'Q3_new':(day>=273)&(origin>=273)}
    for hi,h in enumerate([7,30]):
        for o in OFFSETS:
            for period,sel in windows.items():
                ids=np.flatnonzero(sel&(off==o))
                if not len(ids):continue
                neg=a['duration_days'][ids]>h
                pos=a['event_observed'][ids]&(a['duration_days'][ids]<=h)
                tag=dict(period=period,horizon=h,offset=o,visible=int(a['visible'][ids].sum()),complete9=int(a['complete9'][ids].sum()),
                         median_lag=float(np.median(a['lag'][ids])),events=int(pos.sum()),unresolved=int((~(neg|pos)).sum()))
                for k,y in ys.items():
                    for j,name in enumerate(plans(REAL)):
                        v=y[ids,j,hi]
                        tables['transition'].append(dict(**desc(k),**tag,condition=name,false90=int(((v>=.9)&neg).sum()),
                            unknown90=int(((v>=.9)&~(pos|neg)).sum()),hits90=int(((v>=.9)&pos).sum()),**summary(v,y[ids,0,hi])))
        for before,after in [(87,88),(88,89),(89,90),(88,97),(88,105),(-1,0)]:
            i=np.flatnonzero(off==before);j=np.flatnonzero(off==after)
            _,ii,jj=np.intersect1d(dev[i],dev[j],return_indices=True)
            i=i[ii];j=j[jj]
            for period,sel in dict(windows,boundary=day>=273).items():
                keep=(day[i]<273)&(day[j]>=273) if period=='boundary' else sel[i]&sel[j]
                for scope,mask in [('all',keep),('exit',keep&a['visible'][i]&~a['visible'][j]&a['complete9'][i]&a['complete9'][j])]:
                    if not mask.any():continue
                    p=i[mask];q=j[mask];d=dev[p];den=np.ones(len(p));diff={}
                    primary=before==88 and after==89 and h==30
                    for k,y in ys.items():
                        jump=y[q,:,hi]-y[p,:,hi];diff[k]=jump[:,0]-jump[:,1]
                        row=dict(period=period,**desc(k),horizon=h,subset=scope,before=before,after=after,
                           n=len(p),before_risk=float(y[p,0,hi].mean()),after_risk=float(y[q,0,hi].mean()),
                           up90=int(((y[q,0,hi]>=.9)&(y[p,0,hi]<.9)).sum()),excess=float(diff[k].mean()),
                           **{c:float(jump[:,j0].mean()) for j0,c in enumerate(plans(REAL))})
                        if primary and scope=='all' and period=='Q3':row.update(interval(diff[k],d,den))
                        tables['crossing'].append(row)
                    if primary:contrasts(diff,d,den,period+'_'+scope,'88_to_89','clean_jump_minus_h24_jump',tables)

def policy(a,ys,g,tables):
    day=a['day'];dev=a['device'];dur=a['duration_days']
    pos=a['event_observed']&(dur<=30);neg=dur>30
    failures=np.unique(dev[pos])
    require(len(failures)==int(pos.sum()),'Duplicate failure opportunities')
    dates,count=np.unique(day,return_counts=True);starts=np.r_[0,count.cumsum()[:-1]]
    quotas={}
    for bp in (10,50,100,200,500):
        slots=np.diff(np.r_[0,count.cumsum()*bp//10000])
        quotas[bp]=np.arange(len(dev))-np.repeat(starts,count)<np.repeat(slots,count)
        require(quotas[bp].sum()==len(dev)*bp//10000,'Budget mismatch')
    paired=defaultdict(dict)
    for k,Y in ys.items():
        original={}
        for j,c in enumerate(plans(g)):
            risk=Y[:,j,1];order=np.lexsort((dev,-risk,day))
            for bp,select in quotas.items():
                ix=order[select];flag=np.zeros(len(dev),bool);flag[ix]=True
                unique=np.unique(dev[ix])
                if j==0:original[bp]=(flag,unique)
                old,olddev=original[bp]
                common=int((flag&old).sum())
                fp=int(neg[ix].sum());tp=int(pos[ix].sum());unresolved=len(ix)-fp-tp
                require(fp+tp<=len(ix),'Budget accounting')
                for lead in [7,14]:
                    eligible=pos&(dur>=lead);events=dev[eligible];hit=flag[eligible]
                    missed=len(events)-int(hit.sum())
                    row=dict(grid=g,**desc(k),condition=c,budget_bp=bp,lead=lead,opportunities=len(dev),dates=len(dates),
                        alerts=len(ix),distinct_alerted=len(unique),repeat_alerts=len(ix)-len(unique),
                        known_false=fp,unresolved=unresolved,any_hit=tp,precision_known=ratio(tp,tp+fp),
                        positive_drives=len(failures),eligible_events=len(events),timely=int(hit.sum()),missed_eligible=missed,
                        missed_all=len(failures)-int(hit.sum()),recall_eligible=ratio(hit.sum(),len(events)),recall_all=ratio(hit.sum(),len(failures)),
                        common_with_clean=common,changed_slots=len(ix)-common,shared_devices=len(np.intersect1d(olddev,unique)),
                        gained_events=int((flag&eligible&~old).sum()),lost_events=int((old&eligible&~flag).sum()),
                        target_alerts=int(a['target'][ix].sum()),drop_alerts=int(a['drop'][ix].sum()),clear_alerts=int(a['clear'][ix].sum()),
                        false_after_drop=int((neg[ix]&a['drop'][ix]).sum()),**{'units_x'+str(r):len(ix)+r*missed for r in [1,5,10,25,50,100]})
                    tables['maintenance'].append(row)
                    if g.endswith('spread00') and bp==100 and k in MAIN and j<2 and len(events):
                        paired[(lead,c)][k]=hit.astype(float)
    for (lead,c),vals in paired.items():
        devices=dev[pos&(dur>=lead)]
        contrasts(vals,devices,np.ones(len(devices)),g+'_bp100_lead'+str(lead),c,'timely_recall',tables)

def aggregate(tables,source,fields,cols):
    grouped=defaultdict(list)
    for r in tables[source]:
        if r['seed']==42:continue
        grouped[tuple(r[k] for k in fields)].append(r)
    for key,rows in grouped.items():
        require(sorted(r['seed'] for r in rows)==[13,43,44],'Missing common seed '+source)
        out=dict(zip(fields,key))
        for field in cols:
            values=[r.get(field) for r in rows]
            if None not in values:
                out[field]=float(np.mean(values))
                out[field+'_min']=min(values);out[field+'_max']=max(values)
                out[field+'_without44']=float(np.mean([r[field] for r in rows if r['seed']!=44]))
        tables[source+'_common3'].append(out)

def report(out):
    runtime()
    tables=defaultdict(list)
    for g in STAGES:
        progress('REPORT',grid=g)
        a=load(datafile(g));ys={}
        for k in panel(g):
            r=load(result(g,k));ys[k]=r['risk']
            require(ys[k].shape==(len(a['day']),len(plans(g)),2) and np.isfinite(ys[k]).all(),'Result dimensions '+g+k)
        if g in SYN:synthetic(a,ys,g,tables)
        elif g==REAL:transition(a,ys,tables)
        else:
            metrics(a,ys,g,tables)
            policy(a,ys,g,tables)
        del a,ys
    common=['panel','model']
    aggregate(tables,'calendar',common+['grid','horizon','group','condition'],['brier','ap','auroc','false90','calibration_gap','loss_change'])
    aggregate(tables,'maintenance',common+['grid','condition','budget_bp','lead'],['timely','missed_eligible','known_false','changed_slots','recall_all','recall_eligible'])
    aggregate(tables,'crossing',common+['period','subset','before','after','horizon'],['n','clean','h24','excess','up90'])
    aggregate(tables,'synthetic',common+['grid','condition','horizon'],['mean','delta','over90'])
    for key,rows in tables.items():
        if rows:table(out/(key+'.csv'),rows)
