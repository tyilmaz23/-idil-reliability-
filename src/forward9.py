from run_ress import *
import torch
from liquid_survival.training import _forward,_trim_padded_timesteps
from inputs9 import norm

def predict(k,net,a):
    b=dict(features=torch.from_numpy(a['features']).float(),sensor_mask=torch.from_numpy(a['sensor_mask']).float(),
           timespans=torch.from_numpy(a['timespans']).float(),lengths=torch.from_numpy(a['length']).long(),
           group_ids=torch.from_numpy(a['group_id']).long())
    with torch.inference_mode():
        _,_,surv=_forward(net,MODELS[k]['model'],_trim_padded_timesteps(b),record_trajectories=False)
        q=1.-surv[:,[2,4]].double().numpy()
    require(np.isfinite(q).all() and np.all((q>=0)&(q<=1)) and (q[:,1]+1e-6>=q[:,0]).all(),'Invalid risk '+k)
    return q
def smoke(k,net):
    a=dict(features=np.zeros((3,90,10),'f4'),sensor_mask=np.ones((3,90,10),'f4'),
           timespans=np.full((3,90),1/30,'f4'),length=np.array([90,90,90]),group_id=np.array([0,1,2]))
    require(predict(k,net,a).shape==(3,2),'Bad output')
def change(a,cond,st):
    if cond=='clean':return a
    x=dict(a);x['features']=a['features'].copy()
    f=x['features'][:,:,1];active=a['target']
    if cond in ('h24','h12','h18','empirical','hold'):
        b=a['after'] & active[:,None]
        col=['h24','h12','h18','empirical','hold'].index(cond)
        base=a['adjust'][:,col,None]
        corrected=np.broadcast_to(base,f.shape) if cond=='hold' else a['raw9']+base
        f[b]=norm(corrected[b],st['mean'],st['std'])
    elif cond in ['masked','mean_only']:
        f[active]=0
        if cond=='masked':
            x['sensor_mask']=a['sensor_mask'].copy()
            x['sensor_mask'][active,:,1]=0
    elif cond.startswith('drop_') or cond=='restore_first':
        age=89 if cond=='restore_first' else int(cond.split('_')[1])
        new=12.+24.*(age-a['age'])
        b=new>=0
        if cond=='restore_first':b[:,0]=False
        f[b]=norm(new[b],st['mean'],st['std'])
    else:raise ValueError(cond)
    return x

def compute(g,k):
    a=load(datafile(g))
    if 'target' not in a:a['target']=np.ones(len(a['length']),bool)
    net=network(k)
    initial={n:t.clone() for n,t in net.state_dict().items()}
    mf=read(ROOT/'manifest.json')
    st=mf['feature_stats']['smart_9_raw']
    require(mf['bin_edges_days'][2]==7 and mf['bin_edges_days'][4]==30,'Horizon mismatch')
    n=len(a['length']);cond=plans(g)
    y=np.empty((n,len(cond),2),dtype='f8')
    for lo in range(0,n,1024):
        sl=slice(lo,min(n,lo+1024))
        batch={s:v[sl] for s,v in a.items() if s in ('features','sensor_mask','timespans','length','group_id','target','after','adjust','raw9','age')}
        for j,name in enumerate(cond):
            q=change(batch,name,st)
            if j and np.array_equal(q['features'],batch['features']) and np.array_equal(q['sensor_mask'],batch['sensor_mask']):
                y[sl,j]=y[sl,0]
            else:
                v=predict(k,net,q)
                if j:
                    same=(q['features'][:,:,1]==batch['features'][:,:,1]).all(1)&(q['sensor_mask'][:,:,1]==batch['sensor_mask'][:,:,1]).all(1)
                    require(np.array_equal(v[same],y[sl,0][same]),'Unchanged row drift: '+g+' '+k)
                y[sl,j]=v
    require(all(torch.equal(t,initial[s]) for s,t in net.state_dict().items()),'Weights changed')
    return dict(risk=y)
