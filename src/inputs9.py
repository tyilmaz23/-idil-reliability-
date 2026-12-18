from run_ress import *
def weights(x,h):
    # Whole-grid device-weighted reverse KM. No refitting by intervention or subset.
    _,i,n=np.unique(x['serial_number'],return_inverse=True,return_counts=True)
    base=1./n[i.reshape(-1)]
    event=x['event_observed'].astype(bool);d=x['duration_days']
    w=np.zeros(len(d));q=1.
    for day in np.unique(d[d<=h]):
        w[(d==day)&event]=1/max(1e-4,q)
        q*=1-base[(d==day)&~event].sum()/base[d>=day].sum()
    w[d>h]=1/max(q,1e-4)
    return base,w*base
def concat(rows):
    return {k:np.concatenate([r[k] for r in rows]) for k in rows[0]}
def norm(a,mu,sd):
    return np.where(np.isfinite(a),(np.log1p(np.maximum(a,0))-mu)/sd,0).astype('f4')
def raw(m,support):
    names=set();files=[]
    for t,d in enumerate(days()):
        p=(W/'days')/(d+'.npz')
        check(p,read(p.with_suffix('.json'))['hash'])
        with np.load(p,allow_pickle=False) as z:
            ids=z['serial']
            require(len(np.unique(ids))==len(ids),'Duplicate raw key '+d)
            names.update(ids.tolist())
        files.append(p)
    s=np.array(sorted(names));n=len(s)
    arr=np.full((n,365,10),np.nan);ev=np.full((n,365),-1,np.int8)
    family=np.full(n,-1,int)
    for t,p in enumerate(files):
        z=load(p);ix=np.searchsorted(s,z['serial'])
        require(np.all((family[ix]<0)|(family[ix]==z['family'])),'Model changed for same serial')
        family[ix]=z['family'];arr[ix,t]=z['values'][:,:10];ev[ix,t]=z['events']
    seen=ev>=0;fail=np.where((ev==1).any(1),np.argmax(ev==1,1),999)
    ranks=np.cumsum(seen,axis=1,dtype=np.int16);pos=np.zeros_like(ranks)
    prev=np.full(n,-1,int);first=np.full(n,999,int);adjust=np.zeros((n,5))
    rr=np.arange(n);target=family==m['group_ids'][TGT];repeated=0
    for t in range(365):
        idx=rr[seen[:,t]];pos[idx,ranks[idx,t]-1]=t
        old=arr[rr,prev,1];cur=arr[:,t,1]
        valid=np.isfinite(cur)&(cur>=0)&target
        hit=valid&(prev>=0)&(old>50000)&(cur<5000)
        repeated+=int((hit&(first!=999)).sum())
        hit&=first==999
        for j in np.flatnonzero(hit):
            hist=arr[j,max(0,prev[j]-30):prev[j]+1,1]
            ii=np.flatnonzero(np.isfinite(hist)&(hist>=0))
            rate=np.clip(np.median(np.diff(hist[ii])/np.diff(ii)),0,24) if len(ii)>1 else 24.
            adjust[j,:4]=old[j]-cur[j]+np.array([24.,12.,18.,rate])*(t-prev[j])
            adjust[j,4]=old[j]
        first[hit]=t;prev[valid]=t
        if t==272:require(int((first<999).sum())==SRC['drop_count'],'Historical transition count')
    support['raw']=dict(devices=n,first_by_june=int((first<273).sum()),first_Q3=int(((first>=273)&(first<999)).sum()),repeated=repeated,
        target_Q3=int((target&seen[:,273:].any(1)).sum()),all_Q3=int(seen[:,273:].any(1).sum()))
    return s,arr,seen,ranks,pos,first,adjust,fail,family

def windows(cube,idx,day,mu,sd):
    s,arr,seen,ranks,pos,first,adjust,fail,family=cube
    require(np.all(seen[idx,day]) and np.all(day<fail[idx]),'Invalid landmark')
    count=ranks[idx,day];L=np.minimum(count,90)
    valid=np.arange(90)[None,:]<L[:,None]
    ti=pos[idx[:,None],np.where(valid,count[:,None]-L[:,None]+np.arange(90),0)]
    raw=arr[idx[:,None],ti];raw[~valid]=np.nan
    v=raw[:,:,1].copy();after=(ti>=first[idx,None])&np.isfinite(v)
    gap=np.where(valid,np.diff(ti,axis=1,prepend=ti[:,:1])/30.,0).astype('f4')
    return dict(features=norm(raw,mu,sd),sensor_mask=np.isfinite(raw).astype('f4'),timespans=gap,length=L.astype('i8'),
                after=after,adjust=adjust[idx],raw9=v,age=day[:,None]-ti,device=idx,day=day,drop=first[idx]<=day,group_id=family[idx])

def labels(a,cube,end):
    s,arr,seen,ranks,pos,first,adjust,fail,family=cube
    idx=a['device'];day=a['day']
    last=pos[idx,ranks[idx,end]-1];event=fail[idx]<=end
    a['duration_days']=np.where(event,fail[idx],last)-day;a['event_observed']=event
    require(np.all(a['duration_days']>=event.astype(int)),'Invalid outcome')

def calendar(g,cube,m,mu,sd,support):
    s,arr,seen,ranks,pos,first,adjust,fail,family=cube
    past=g.startswith('Q2')
    start,end=(182,272) if past else (273,364)
    shift=int(g[-2:])
    slot=np.array([(int.from_bytes(hashlib.sha256(('calendar-v1|'+v).encode()).digest()[:8],'big')+shift)%30 if 'spread' in g else shift for v in s])
    ids=np.repeat(np.arange(len(s)),2);t=(start+slot[:,None]+np.array([0,30])).ravel()
    ok=seen[ids,t]&(t<fail[ids])&(ranks[ids,t]>=7)
    ids=ids[ok];day=t[ok];require(len(ids)>0,'Empty date grid')
    a=windows(cube,ids,day,mu,sd);labels(a,cube,end)
    for h in [7,30]:
        a['base'],a['w'+str(h)]=weights(dict(serial_number=ids,event_observed=a['event_observed'],duration_days=a['duration_days']),h)
    a['target']=family[ids]==m['group_ids'][TGT]
    v=a['raw9'];a['clear']=a['drop']&((v>=0)&(v<5000)).all(1)
    a['visible']=a['drop']&(v>50000).any(1)
    a['new']=a['drop']&(first[ids]>=start)
    support['calendar'][g]=dict(rows=len(day),devices=len(np.unique(ids)),events=int((a['event_observed']&(a['duration_days']<=30)).sum()),
        drop=int(a['drop'].sum()),all90_low=int(a['clear'].sum()),anchors=[days()[int(x)] for x in np.unique(day)])
    save(datafile(g),**a)

def extra(cube,m,mu,sd,support):
    s,arr,seen,ranks,pos,first,adjust,fail,family=cube
    valid=np.flatnonzero(first<999);rows=[]
    basecount=ranks[valid,first[valid]]
    for k in OFFSETS:
        rank=basecount+k
        ok=(rank>=90)&(rank<=ranks[valid,-1])
        ids=valid[ok];d=pos[ids,rank[ok]-1];use=d<fail[ids]
        ids=ids[use];d=d[use]
        support['transition'][str(k)]=dict(total=len(valid),short_history=int((rank<90).sum()),insufficient_followup=int((rank>ranks[valid,-1]).sum()),
            failed_by_landmark=int((~use).sum()),eligible=len(ids),q3=int((d>=273).sum()),q3_new=int((first[ids]>=273).sum()))
        if len(ids):
            x=windows(cube,ids,d,mu,sd);labels(x,cube,364)
            x['offset']=np.full(len(ids),k);x['origin']=first[ids]
            x['lag']=d-first[ids]
            x['visible']=(x['raw9']>50000).any(1)
            x['complete9']=np.isfinite(x['raw9']).all(1)
            rows.append(x)
    require(rows,'No transition windows')
    x=concat(rows);del rows
    save(datafile(REAL),**x);del x
    for g,date in zip(SYN,['2026-04-15','2026-08-15']):
        t=days().index(date)
        ids=np.flatnonzero((family==m['group_ids'][TGT])&(first>t)&(fail>t)&seen[:,t]&(ranks[:,t]>=90))
        x=windows(cube,ids,np.full(len(ids),t),mu,sd)
        keep=(x['raw9']>50000).all(1)&(x['age'][:,0]==89)
        x={k:v[keep] for k,v in x.items()}
        support[g]=dict(eligible=int(keep.sum()),before_history_filter=len(ids),date=date)
        save(datafile(g),**x)

def prepare_all():
    progress('PREPARE_RAW')
    m=read(ROOT/'manifest.json')
    st=[m['feature_stats'][k] for k in m['feature_names']]
    mu=np.array([x['mean'] for x in st]);sd=np.array([x['std'] for x in st])
    support=dict(calendar={},transition={})
    cube=raw(m,support)
    for g in GRIDS:
        progress('ALIGN',grid=g)
        calendar(g,cube,m,mu,sd,support)
    extra(cube,m,mu,sd,support)
    write(W/'support.json',support)
    progress('PREPARED',support=support['raw'])
