from ah_core import *
import inputs9 as inp
CUBE=['serial_idx','raw','seen','ranks','pos','first','adj','fail','family']
def cube():
    return tuple(np.load(OUT/'cube'/(k+'.npy'),mmap_mode='r',allow_pickle=False) for k in CUBE)
def prepare():
    path=OUT/'cube';path.mkdir(exist_ok=True,parents=True)
    rc=path/'ready.json'
    if rc.exists():
        for n,h in read(rc).items():verify(path/n,h)
        return
    state('RECONSTRUCT',days=365)
    support={}
    c=inp.raw(manifest(),support)
    need(support['raw']==read(u.W/'support.json')['raw'],'Raw population drift')
    for name,v in zip(CUBE,c):
        # Serial numbers are not needed downstream.
        if name=='serial_idx':v=np.arange(len(v))
        f=path/(name+'.npy')
        with f.open('wb') as stream:np.save(stream,v,allow_pickle=False)
    write(rc,{k+'.npy':digest(path/(k+'.npy')) for k in CUBE})
def indices(c,L):
    _,raw,seen,ranks,pos,first,adj,fail,fam=c
    ids=np.flatnonzero(first<365)
    ranks4=ranks[ids,first[ids],None]+np.arange(L-3,L+1)
    ok=(ranks4>=L)&(ranks4<=ranks[ids,-1,None])
    day=pos[ids[:,None],np.maximum(0,np.minimum(ranks4-1,364))]
    ok&=day<fail[ids,None]
    keep=ok[:,1]&ok[:,2]
    ids=ids[keep];day=day[keep];ok=ok[keep]
    need(len(ids)>0,'No pairs')
    return ids,np.where(ok,day,-1)
def build(c,idx,t,L):
    m=manifest()
    stats=[m['feature_stats'][f] for f in m['feature_names']]
    a=inp.windows(c,idx,t,np.array([f['mean'] for f in stats]),np.array([f['std'] for f in stats]))
    need(np.all(a['length']>=L),'Short window')
    ii=np.arange(len(idx))[:,None];jj=a['length'][:,None]-L+np.arange(L)
    for f in ('features','sensor_mask','timespans','after','raw9','age'):a[f]=a[f][ii,jj]
    a['timespans'][:,0]=0
    a['target']=np.ones(len(idx),bool);a['length'][:]=L
    return a
def stored(L,ids,day):
    old=data('transition','day','offset','device','origin')
    first=cube()[5]
    need(np.array_equal(first[old['device']],old['origin']),'Index date alignment')
    slots=np.full(day.shape,-1)
    for j in range(4):
        sel=np.flatnonzero(day[:,j]>=0)
        mask=old['offset']==L-3+j
        q=np.flatnonzero(mask&np.isin(old['device'],ids[sel]))
        q=q[np.argsort(old['device'][q])]
        need(np.array_equal(old['device'][q],ids[sel]) and np.array_equal(old['day'][q],day[sel,j]),'90-record alignment')
        slots[sel,j]=q
    return slots
def evaluate(L,k):
    import torch,forward9 as fw
    start=time.monotonic()
    c=cube();ids,day=indices(c,L)
    st=manifest()['feature_stats']['smart_9_raw']
    net=u.network(k)
    before={n:t.clone() for n,t in net.state_dict().items()}
    real=np.full((len(ids),4,2,2),np.nan)
    exit9=np.ones(len(ids),bool)
    diff=0.
    if L==90:
        slots=stored(L,ids,day);prev=legacy('transition',k)
        real[day>=0]=prev[slots[day>=0],:2]
    for j in range(4):
        ix=np.flatnonzero(day[:,j]>=0)
        for i in range(0,len(ix),1024):
            z=ix[i:i+1024];a=build(c,ids[z],day[z,j],L)
            if j in [1,2]:
                exit9[z]&=np.isfinite(a['raw9']).all(1)&((a['raw9'][:,0]>50000) if j==1 else (a['raw9']<=50000).all(1))
            if L!=90:
                for b,cond in enumerate(['clean','h24']):real[z,j,b]=fw.predict(k,net,fw.change(a,cond,st))
    need(np.isfinite(real[day>=0]).all(),'Incomplete observed histories')
    res=dict(real=real,ids=ids,day=day,origin=c[5][ids],exit9=exit9)
    for g in u.SYN:
        a=u.load(u.datafile(g));n=len(a['length'])
        need(np.all(a['length']==90) and np.all(a['raw9']>50000) and np.all(a['age']==np.arange(89,-1,-1)),'Synthetic eligibility')
        mat=np.empty((n,6,2))
        for i in range(0,n,1024):
            sl=slice(i,i+1024)
            b={f:a[f][sl,-L:].copy() for f in ['features','timespans','sensor_mask','raw9','age']}
            b.update(length=np.full(len(b['age']),L),target=np.ones(len(b['age']),bool),group_id=a['group_id'][sl])
            b['timespans'][:,0]=0
            for j,age in enumerate([None,L-3,L-2,L-1,L,L-1]):
                x=b if age is None else fw.change(b,'drop_'+str(age),st)
                if j==3:alllow=x['features'].copy()
                if j==5:
                    x['features'][:,0,1]=b['features'][:,0,1]
                    need(np.all(np.count_nonzero(x['features']!=alllow,axis=(1,2))==1),'Restoration failed')
                mat[sl,j]=fw.predict(k,net,x)
        if L==90:
            idx=[u.plans(g).index(s) for s in ['clean','drop_87','drop_88','drop_89','drop_90','restore_first']]
            ref=legacy(g,k)[:,idx]
            diff=max(diff,float(np.abs(ref-mat).max()))
            need(diff<=1e-5,'Synthetic replay differs '+k+' '+g+' '+str(diff))
        res[g]=mat
    need(all(torch.equal(t,before[s]) for s,t in net.state_dict().items()),'Weights changed')
    f=result(L,k);save(f,**res)
    write(f.with_suffix('.json'),dict(job=task(L,k),version=stamp(),sha256=digest(f),seconds=round(time.monotonic()-start,2),
        pairs=len(ids),exit9=counts(exit9),replay_max_abs=diff if L==90 else None,reference90=L==90))
    return task(L,k)
