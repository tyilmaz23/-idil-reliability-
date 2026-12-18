from ah_core import *
from collections import defaultdict
from itertools import product
def flip(d):
    return float(np.mean([abs(np.dot(d,v))>=abs(sum(d))-1e-11 for v in product([-1,1],repeat=len(d))]))
def stats(t,key,values,detail=False):
    # values in percentage points. Compute device statistics per fit before averaging seeds.
    if not values.shape[1]:return
    av=np.abs(values)
    for g,a,b,d in byseed(values.mean(1)):
        j=GROUPS[g];r=av.mean(1)
        t['effects'].append(dict(**key,n=values.shape[1],group=g,idil=a,gru=b,difference=d,
             idil_abs=r[j].mean(),gru_abs=r[np.array(j)+3].mean(),abs_difference=r[j].mean()-r[np.array(j)+3].mean(),
             seed_flip=flip(values[:3].mean(1)-values[3:].mean(1)) if g=='all' else None))
    if not detail:return
    for k,v in zip(K,values):
        z=np.abs(v)
        t['tails'].append(dict(**key,fit=k,n=len(z),mean=v.mean(),signed_median=np.median(v),mean_abs=z.mean(),
           **{'abs_p'+str(p):np.percentile(z,p) for p in [50,75,90,95,99,100]},
           **{f'{side}_gt_{cut}':counts(x>cut) for side,x in [('abs',z),('up',v),('down',-v)] for cut in [5,10,50]}))
        if key['sample'] in ('Q3','reference','synthetic_aug','synthetic_apr'):
            ec=np.searchsorted(np.sort(z),np.arange(201),side='right')
            for cut,n in enumerate(ec):t['ecdf'].append(dict(**key,fit=k,threshold_pp=cut,n=len(z),le=int(n)))
def clusters(t,key,x,dates,anchor):
    # Resample clusters as units, preserving all within-cluster paired contributions.
    for unit,code in [('day',dates),('week',dates-(dates+2)%7)]:
        levels,ix,N=np.unique(code,return_inverse=True,return_counts=True)
        m=len(N);ix=ix.reshape(-1)
        sums=np.stack([np.bincount(ix,weights=v,minlength=m) for v in x])
        order=np.lexsort((levels,-N))
        B=4000
        w=np.random.default_rng(20261218).multinomial(m,np.full(m,1/m),size=B)
        reps=w@sums.T/(w@N)[:,None]
        for group,a,b,d in byseed(sums):
            tag=dict(**key,group=group,anchor=anchor,unit=unit)
            j=GROUPS[group];sample=reps[:,j].mean(1)-reps[:,np.array(j)+3].mean(1)
            loo=(d.sum()-d)/(N.sum()-N) if m>1 else None
            r=dict(**tag,n=int(N.sum()),clusters=m,largest=int(N.max()),max_share=float(N.max()/N.sum()),
                inverse_concentration=1/np.sum((N/N.sum())**2),idil=a.sum()/N.sum(),gru=b.sum()/N.sum(),
                difference=d.sum()/N.sum(),equal_cluster=(d/N).mean(),draws=B,limited_support=bool(m<20 or N.max()/N.sum()>.2))
            if m>1:
                r.update(lo=np.quantile(sample,.025),hi=np.quantile(sample,.975),loo_min=loo.min(),loo_max=loo.max())
                for top in [1,3,5,10]:
                    if m>top:
                        z=order[top:];r['exclude_largest_'+str(top)]=d[z].sum()/N[z].sum()
            t['cluster'].append(r)
            if key['L']==90:
                for i in order:t['cluster_influence'].append(dict(**tag,cluster_start=date(levels[i]),n=N[i],idil=a[i]/N[i],
                     gru=b[i]/N[i],difference=d[i]/N[i],leave_out=loo[i] if m>1 else None))
def report(t):
    # The original 4,020 define a cohort for following the same drops backwards in event time.
    ref=load(result(90,K[0]))
    refids=ref['ids'][ref['day'][:,1]>=273]
    need(len(refids)==P['reference_n'],'Reference device count')
    check=[]
    shared=refids.copy()
    for L in Ls:
        a=load(result(L,K[0]))
        shared=np.intersect1d(shared,a['ids'][(a['day']>=0).all(1)&a['exit9']])
    for L in Ls:
        fits=[load(result(L,k)) for k in K]
        base=fits[0];ids,day,origin,ex=[base[n] for n in ['ids','day','origin','exit9']]
        need(all(np.array_equal(a[n],base[n]) for a in fits for n in ['ids','day','origin','exit9']),'Pairing failed')
        same=np.isin(ids,refids)
        need(same.sum()==len(refids),'Missing reference history')
        q3=day[:,1]>=273
        groups={'reference':same,'Q3':q3,'Q3_new':q3&(origin>=273),'Q3_carry':q3&(origin<273),'Q3_exit':q3&ex,
            'prior':day[:,2]<273,'straddle':(day[:,1]<273)&(day[:,2]>=273),'reference_complete4':same&(day>=0).all(1),
            'Q3_complete4':q3&(day>=273).all(1),'shared_complete4':np.isin(ids,shared)}
        Y=np.stack([a['real'] for a in fits])*100
        for name,z in groups.items():
            t['window_support'].append(dict(L=L,sample=name,n=counts(z),confirmed=counts(z&ex),
                both_Q3=counts(z&q3),Q3_origin=counts(z&(origin>=273)),earlier_eligible=counts(z&(day[:,0]>=0)),
                later_eligible=counts(z&(day[:,3]>=0)),median_lag=np.median(day[z,2]-origin[z]) if z.any() else None))
            if not z.any():continue
            for j,stage in enumerate(['before','boundary','after']):
                use=z&(day[:,j]>=0)&(day[:,j+1]>=0)
                if name.startswith('Q3'):use&=day[:,j]>=273
                if name=='prior':use&=day[:,j+1]<273
                if not use.any():continue
                for hi,h in enumerate([7,30]):
                    jump=(Y[:,:,j+1,:,hi]-Y[:,:,j,:,hi])[:,use,:]
                    need(jump.shape==(6,counts(use),2),'Boundary axes')
                    for kind,x in [('observed',jump[:,:,0]),('continuity',jump[:,:,1]),('excess',jump[:,:,0]-jump[:,:,1]),
                                   ('abs_observed_minus_abs_continuity',np.abs(jump[:,:,0])-np.abs(jump[:,:,1]))]:
                        tag=dict(L=L,sample=name,stage=stage,horizon=h,metric=kind)
                        stats(t,tag,x,h==30 and j==1 and name in ('reference','Q3','Q3_new','Q3_carry'))
                        if h==30 and j==1 and name=='Q3' and kind=='excess':
                            clusters(t,tag,x,origin[use],'drop')
                            if L==90:
                                clusters(t,tag,x,day[use,2],'exit')
                                clusters(t,dict(tag,metric='absolute_excess'),np.abs(x),origin[use],'drop')
                                check.append(x.mean(1)/100)
        for sample in u.SYN:
            S=np.stack([a[sample] for a in fits])*100
            for hi,h in enumerate([7,30]):
                for j,label in enumerate(['original','before','last_high','all_low','after','restored']):
                    for k,x in zip(K,S[:,:,j,hi]):
                        t['controlled_levels'].append(dict(L=L,sample=sample,horizon=h,fit=k,condition=label,n=len(x),
                            risk_pp=x.mean(),median=np.median(x),ge90=counts(x>=90)))
                for stage,a,b in [('before',2,1),('boundary',3,2),('after',4,3),('single_value',3,5)]:
                    stats(t,dict(L=L,sample=sample,stage=stage,horizon=h,metric='controlled'),S[:,:,a,hi]-S[:,:,b,hi],h==30 and stage in ['boundary','single_value'])
    need(len(check)==1,'Missing primary contrast')
    print('Absolute drift in excess by fit (probability):', np.abs(check[0]-P['excess']))
    return dict(reference_pairs=len(refids),excess_by_fit=check[0].tolist(),fits=K)
