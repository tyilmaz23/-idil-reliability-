from ah_core import *
from histories import cube
def weights(dev,d,event,h,strata,t,key):
    _,i,n=np.unique(dev,return_inverse=True,return_counts=True)
    base=1./n[i.reshape(-1)]
    w=np.zeros(len(dev))
    for level in np.unique(strata):
        pick=strata==level
        b=base[pick];dur=d[pick];ev=event[pick];g=1.;out=np.zeros(len(b))
        for day in np.unique(dur[dur<=h]):
            y=dur==day
            out[y&ev]=1/max(g,1e-4)
            g*=1-b[y&~ev].sum()/b[dur>=day].sum()
        out[dur>h]=1/max(g,1e-4)
        w[pick]=b*out
        t['ipcw_support'].append(dict(**key,level=int(level),n=len(out),g_h=g,unknown=counts(out==0),
          beyond_h=counts(dur>h),max_inverse=out.max(),weak=int(g<.05 or counts(dur>h)<20)))
    return base,w
def sensitivity(t,key,a,risk,h,strat,ref=None):
    dev=a['device'];dur=a['duration_days'];ev=a['event_observed'].astype(bool)
    y=ev&(dur<=h);known=y|(dur>h)
    base,w=weights(dev,dur,ev,h,strat,t,key)
    if ref is not None:need(np.allclose(w,ref,rtol=0,atol=1e-10),'Reference IPCW mismatch')
    if not w.sum():return
    loss=(risk-y)**2
    brier=(loss*w).sum(1)/base.sum()
    gap=((risk-y)*w).sum(1)/w.sum()
    # Bounds assign one shared binary outcome per unresolved landmark to both fits and all selected seeds.
    err0=risk**2;err1=(risk-1)**2
    B=dict(**key,n=len(dev),events=counts(y),unknown=counts(~known),landmark_ess=w.sum()**2/np.sum(w**2))
    for grp,v1,v2,delta in byseed(brier):
        j=GROUPS[grp];jj=np.array(j)+3
        row=dict(**B,group=grp,idil=v1,gru=v2,difference=delta,gap_idil=gap[j].mean(),gap_gru=gap[jj].mean())
        if key['method']=='pooled':
            x0=err0[j].mean(0)-err0[jj].mean(0);x1=err1[j].mean(0)-err1[jj].mean(0)
            observed=loss[j].mean(0)-loss[jj].mean(0)
            row['complete_case_diff']=np.average(observed[known],weights=base[known])
            for label,v in [('lower',np.minimum(x0,x1)),('upper',np.maximum(x0,x1)),('all_survive',x0),('all_fail',x1)]:
                row['device_weighted_no_ipcw_'+label]=np.average(np.where(known,observed,v),weights=base)
        t['censor_scores'].append(row)
    return brier
def selection(dev,day,risk,bp):
    dates,num=np.unique(day,return_counts=True)
    order=np.lexsort((dev,-risk,day))
    cap=np.diff(np.r_[0,np.cumsum(num)*bp//10000])
    selected=np.zeros(len(day),bool)
    idx=np.arange(len(day))-np.repeat(np.r_[0,np.cumsum(num)[:-1]],num)
    selected[order[idx<np.repeat(cap,num)]]=True
    need(counts(selected)==len(dev)*bp//10000,'Quota mismatch')
    return selected
def policies(t,g,a,R,fail,old):
    dev=a['device'];day=a['day'];dur=a['duration_days']
    allq=np.flatnonzero((fail>=273)&(fail<=364))
    pos=a['event_observed'].astype(bool)&(dur<=30)
    need(np.array_equal(fail[dev[pos]],day[pos]+dur[pos]) and counts(pos)==len(np.unique(dev[pos])),'Scheduled failure mismatch')
    need(np.isin(dev[pos],allq).all(),'Unmatched raw failure')
    for lead in [7,14]:
        elig=pos&(dur>=lead)
        for bp in [10,50,100,200,500]:
            for j,cond in enumerate(['clean','h24']):
                S=np.stack([selection(dev,day,r,bp) for r in R[:,:,j,1]])
                hits=S[:,elig].sum(1)
                tag=dict(grid=g,lead=lead,budget_bp=bp,condition=cond,slots=counts(S[0]),quarter=len(allq),scheduled=counts(pos),
                    eligible=counts(elig),no_30day_origin=len(allq)-counts(pos),short_lead=counts(pos)-counts(elig))
                for k,n in zip(K,hits):
                    v=old[g,k,cond,bp,lead]
                    need([int(v[f]) for f in ['positive_drives','eligible_events','timely','alerts']]==[counts(pos),counts(elig),int(n),counts(S[0])],'Policy replay '+str(tag)+k)
                for group,a1,b1,d in byseed(hits):
                    r=dict(**tag,group=group,idil_hits=a1,gru_hits=b1)
                    for den in ('quarter','scheduled','eligible'):
                        for label,v in [('idil',a1),('gru',b1),('diff',d)]:r[label+'_'+den]=ratio(v,tag[den])
                    t['coverage'].append(r)
def audit_extremes(t):
    a=data('transition','day','origin','offset','duration_days','event_observed','device')
    i=np.flatnonzero((a['offset']==89)&(a['day']>=273))
    prev=a['device'][(a['offset']==88)&(a['day']>=273)]
    d=a['duration_days'][i];event=a['event_observed'][i].astype(bool)
    R=np.stack([legacy('transition',k)[i,:2,1] for k in K])
    mature=a['day'][i]+30<364
    failure=event&(d<=30);negative=d>30;unknown=~(negative|failure)
    terminal=unknown&(a['day'][i]+d==364)
    for name,mask in [('all89',np.ones(len(i),bool)),('paired',np.isin(a['device'][i],prev))]:
        for sample,use in [('any',mask),('mature',mask&mature),('late',mask&~mature)]:
            for j,cond in enumerate(['clean','h24']):
                risks=R[:,:,j]
                for k,r in zip(K,risks):
                    z=use&(r>=.9);n=counts(z);e=counts(z&failure);m=counts(z&unknown)
                    t['extreme_followup'].append(dict(sample=name,period=sample,condition=cond,fit=k,
                       origins=counts(use),extreme=n,events=e,known_false=counts(z&negative),unresolved=m,
                       at_quarter_end=counts(z&terminal),last_seen_earlier=counts(z&unknown&~terminal),
                       event_fraction_lower=ratio(e,n),event_fraction_upper=ratio(e+m,n)))
                if sample=='mature' and use.any():
                    sub={k:v[i][use] for k,v in a.items()}
                    tag=dict(grid='offset89_'+name,condition=cond,horizon=30)
                    for method,z in [('pooled',np.zeros(len(i),int)),('drop_30day_block',a['origin'][i]//30)]:
                        sensitivity(t,dict(tag,method=method),sub,risks[:,use],30,z[use])
def report(t):
    def csvrows(name):
        with (u.W/'report'/(name+'.csv')).open(encoding='utf-8-sig',newline='') as f:
            for r in csv.DictReader(f):
                if r['panel']=='matched' and r['grid'].startswith('Q3') and r['condition'] in ('clean','h24'):yield r
    old={(r['grid'],r['model']+'_s'+r['seed'],r['condition'],int(r['budget_bp']),int(r['lead'])):r for r in csvrows('maintenance')}
    bri={(r['grid'],r['model']+'_s'+r['seed'],r['condition'],int(r['horizon'])):float(r['brier']) for r in csvrows('calendar') if r['group']=='fleet'}
    _,raw,seen,ranks,pos,first,adj,fail,fam=cube()
    audit_extremes(t)
    names=manifest()['feature_names']
    cols=[names.index('smart_'+str(i)+'_raw') for i in [5,187,197,198]]
    for g in u.GRIDS[6:]:
        a=data(g,'day','device','duration_days','event_observed','group_id','drop','w7','w30')
        dev=a['device'];day=a['day']
        need(np.all(seen[dev,day]) and (day+30<365).all() and np.all(a['group_id']==fam[dev]),'Schedule alignment')
        need(np.array_equal(a['event_observed'].astype(bool),fail[dev]<365),'Event replay')
        end=np.where(fail[dev]<365,fail[dev],pos[dev,ranks[dev,-1]-1])
        need(np.array_equal(a['duration_days'],end-day) and np.array_equal(a['drop'],first[dev]<=day),'Follow-up mismatch')
        vals=raw[dev,day][:,cols]
        # Three diagnostic states: any positive, all available zero, incomplete without positive.
        health=np.where((vals>0).any(1),1,np.where(np.isfinite(vals).all(1),0,2))
        R=np.stack([legacy(g,k)[:,:2,:] for k in K])
        for hidx,h in enumerate([7,30]):
            for method,z in [('pooled',np.zeros(len(dev),int)),('family',fam[dev]),
                    ('family_drop',fam[dev]*2+a['drop']),('family_drop_health',(fam[dev]*2+a['drop'])*3+health)]:
                for j,cond in enumerate(['clean','h24']):
                    b=sensitivity(t,dict(grid=g,method=method,horizon=h,condition=cond),a,R[:,:,j,hidx],h,z,
                        a['w'+str(h)] if method=='pooled' else None)
                    if method=='pooled':
                        need(np.allclose(b,[bri[g,k,cond,h] for k in K],atol=1e-10,rtol=0),'Brier replay '+g)
        policies(t,g,a,R,fail,old)
    return dict(raw_first_failures_Q3=counts((fail>=273)&(fail<=364)),schedules=6,policy_replay='PASS',pooled_brier_replay='PASS')
