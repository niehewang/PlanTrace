"""Additional comparisons and certificate coverage."""
import os
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import sys,shutil,time
import numpy as np,pandas as pd
from public_runtime import load, digest, record, stamp
from main_check import stats, arrays, TREE_ROOT, TESTS
from model_bank import save_arrays,NSOURCE,NREF,TASKS,families,roles
from one_bit import Panel,Service,query
from provenance import compare,self_test
import anchor_distance
from robust_panel import probe,coverage,tests
from pathlib import Path
COMPARISON = Path(__file__).resolve().parents[1] / 'artifacts' / 'comparison'

def boundary(d,c,t,b):
    """Correct the inherited development ablation using its actual quote offsets."""
    m=6
    sign=(-1.)**np.arange(10)
    assert c.shape==t.shape==b.shape and b.shape[1]==16
    theta=np.where(b[:,:m],1.,-1.)@(2.**(-np.arange(m)-2))
    assert np.array_equal(c[:,m:],np.broadcast_to(d.ix[d.chosen[:10]],(len(b),10)))
    assert np.allclose(t[:,m:],d.d[c[:,m:]]*np.exp(theta[:,None]+.006*sign),rtol=1e-12,atol=0)
    from one_bit import evidence
    votes=(b[:,m:]==(sign<0)).mean(1)
    return votes+.01*np.arctan(evidence(d,c,t,b))/np.pi

def width_adjusted(d,svc,B):
    """Additional matched input baseline. Clear the exact-source scale uncertainty."""
    from benchmark_panels import _Transcript
    m=min(6,B//2)
    panel=_Transcript(d,svc,B,m)
    items=d.random[d.random!=d.anchor][:B-m]
    delta=(-1.)**np.arange(B-m)*(.006+.5/2**m)
    for j,h in zip(items,delta):panel.ask(d.ix[j],panel.theta+h)
    hits=(panel.bits[:,m:]==(delta<0)).mean(1)
    return panel.finish(hits)
def measured(d,svc,B,old,names,clean):
    result,meta=probe(d,svc,B)
    assert svc.n==B
    sc,c,t,b=result
    wide,wc,wt,wb=width_adjusted(d,svc,B)
    assert svc.n==2*B
    m=min(6,B//2)
    assert np.array_equal(wb[:,:m],b[:,:m])
    record=dict(meta,wide_case=wc,wide_toll=wt,wide_paid=svc.paid(wt),wide_bit=wb,case=c,toll=t,paid=svc.paid(t),bit=b)
    scores={'Greedy':sc,'Greedy_vote':meta['vote'],'Greedy_ll':meta['likelihood']}
    scores['IPWide']=wide
    rho=2*.95*.05/(.95**2+.05**2)
    scores['SACWide']=1-(1-rho)*2*wide*(1-wide)
    z=np.log(d.reference[:,d.ix]/d.d[d.ix])
    pos=d.chosen[:B-m]
    baseline=coverage(z,d.anchor,pos,.65*d.mu[pos],.5/2**m)
    record['standard_flags']=baseline
    counts=[]
    if clean:
        distances=anchor_distance.evaluate(d,B,meta['local'],meta['offset'],meta['flags'],baseline)
        for k,block in distances.items():
            record[k+'_distances']=block
            for level,dist in enumerate(block):
                lower={'Proposed':baseline,'Greedy':meta['flags']}.get(k)
                counts.append(dict(method=k,surrogate=level/4,mean=dist.mean(),minimum=dist.min(),
                                   nonzero=(dist>0).mean(),atleast3=(dist>=3).mean(),
                                   lower=np.nan if lower is None else lower[level].sum(1).mean()))
    if 'anchor' in old:
        assert clean and B==16
        record['BoundaryCorrected']=boundary(d,*old['anchor'])
        scores['BoundaryCorrected']=record['BoundaryCorrected']
    for key,(ids,fee,bits) in {**{k:v for k,v in old.items() if k!='anchor'},'Greedy':(c,t,b)}.items():
        assert np.array_equal(bits[:,:m],b[:,:m])
        h=compare(d,ids,fee,bits)
        for field in ['holm','margin']:scores['MPT_'+key+'_'+field]=h[field]
        record[key+'_matched']=h['matched']
        record[key+'_passed']=h['passed']
        scores['MPT_'+key+'_decision']=h['passed'].astype(float)
    rows=[]
    for key,score in scores.items():
        p,output=stats(score,names)
        record[key+'_score']=score;record[key+'_p']=p
        for row in output:
            if key.endswith('_decision'):
                row['direct_tpr']=score[names==row['variant']].mean()
                row['direct_fpr']=score[names=='ind'].mean()
            rows.append(dict(method=key,**row))
    return record,rows,counts
def harness():
    rng=np.random.default_rng(8812)
    gp=np.exp(rng.normal(0,.15,(289,45)))
    d=Panel(gp[255],gp[:24],np.tile((np.arange(45)%4)[:,None],(1,3)),782)
    d.reference=gp[:24]
    for mode,B in TESTS:
        svc=Service(gp[24:],rng.uniform(-.5,.5,265),B,mode,902,.05)
        (s,c,t,b),_,_=query(d,svc,B)
        svc.n=0
        raw,rows,counts=measured(d,svc,B,{'Proposed':(c,t,b)},np.array(roles()[24:]+families()),mode=='clean')
        assert np.array_equal(raw['bit'],(np.exp(svc.a)*gp[24:][np.arange(265)[:,None],raw['case']]>raw['paid'])^svc.flip)
        assert len(counts)==(16 if mode=='clean' else 0) and len(rows)==77
    check=Service(gp[24:],np.zeros(265),16,'clean',3,.05)
    (q,c,t,b),_,_=query(d,check,16,'anchor')
    score=boundary(d,c,t,b)
    exact=Service(np.tile(d.d,(201,1)),np.linspace(-.5,.5,201),16,'clean',3,.05)
    assert (width_adjusted(d,exact,16)[0]==1).all()
    manual=np.mean(b[:,6:]==(np.arange(10)%2==1),axis=1)
    assert np.all(np.abs(score-manual)<.005)
    return tests()+'; '+anchor_distance.tests()+'; matched prefixes, response replay, three budgets and stresses'

def run(out):
    metrics=[];cert=[];timings=[];index={};total=0
    for z,task in enumerate(TASKS):
        dest=out/task;dest.mkdir()
        root=TREE_ROOT/task
        ids,=arrays(root/'instances.npz','ids')
        gp=np.concatenate([arrays(root/n,'gap')[0] for n in load(root/'bank.json')['parts']])
        names=np.array(roles()[NREF:]+families())
        for j in range(NSOURCE):
            old_path=COMPARISON/task/f'owner_{j:02d}.npz'
            go,a=arrays(root/f'owner_{j:02d}.npz','gap','log_scale')
            if not old_path.exists():
                assert np.sum((go[0]>1e-5)&(gp[:24]>1e-5).all(0))<32
                continue
            if shutil.disk_usage(out).free<3*2**30:raise OSError('disk reserve')
            seed=200000+z*100+j
            d=Panel(go[0],gp[:NREF],ids,seed);d.reference=gp[:NREF]
            Y=np.vstack((gp[NREF:],go))
            allraw={}
            with np.load(old_path) as f:
                assert np.array_equal(f['kind'],names)
                for label,B in TESTS:
                    key=label+str(B)
                    svc=Service(Y,a[NREF:],B,label,seed+8000,.05*np.median(d.d[d.ix]))
                    assert np.array_equal(svc.a,f[key+'_logscale']) and np.array_equal(svc.flip,f[key+'_flip'])
                    old={k:tuple(f[key+'_'+k+'_'+v] for v in ('case','toll','bit')) for k in ['Proposed','IPGuard']}
                    if key=='clean16':
                        old['anchor']=tuple(f[key+'_anchor_'+v] for v in ('case','toll','bit'))
                    start=time.perf_counter()
                    raw,rows,counts=measured(d,svc,B,old,names,label=='clean')
                    assert np.array_equal(raw['wide_bit'],(np.exp(svc.a)*Y[np.arange(len(Y))[:,None],raw['wide_case']]>raw['wide_paid'])^svc.flip)
                    assert np.array_equal(raw['bit'],(np.exp(svc.a)*Y[np.arange(len(Y))[:,None],raw['case']]>raw['paid'])^svc.flip)
                    timings.append(dict(task=task,source=j,condition=label,B=B,elapsed=time.perf_counter()-start))
                    total+=svc.n*len(Y)
                    allraw.update({key+'_'+k:v for k,v in raw.items()})
                    metrics.extend(dict(task=task,source=j,condition=label,B=B,**row) for row in rows)
                    if label=='clean':cert.extend(dict(task=task,source=j,B=B,**row) for row in counts)
            save_arrays(dest/old_path.name,**allraw)
            record(out/'progress.json',dict(task=task,source=j,calls=total,at=stamp()))
            print(task,j,'complete',flush=True)
        index[task]={p.name:digest(p) for p in dest.iterdir()}
        for name,rows in [('per_source',metrics),('timing',timings),('coverage',cert)]:
            pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    record(out/'index.json',index)
    if metrics:
        pd.DataFrame(metrics).groupby(['condition','B','method','variant','task'])[['auc','tpr','fpr','tie','shifted_fpr','direct_tpr','direct_fpr']].mean().to_csv(out/'summary.csv')
    else:pd.DataFrame([dict(calls=0)]).to_csv(out/'summary.csv',index=False)
    return dict(calls=total,panels=len(timings))
