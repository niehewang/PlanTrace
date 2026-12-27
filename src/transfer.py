"""Neural transfer evaluation with transformation-matched reference distributions."""
import os
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import sys,time,shutil
import numpy as np,pandas as pd
from public_runtime import load, digest, record, stamp
from one_bit import Service,Panel,query,pvalue,evidence,auc,evaluate_all,tests
from model_bank import save_arrays
from neural_bank import MARKETS,NSOURCE,POOL,NREF,layout,roles,families
from provenance import compare
from pathlib import Path
BASE = Path(__file__).resolve().parents[1] / 'artifacts' / 'neural'

def read(p,*keys):
    with np.load(p,allow_pickle=False) as f:return tuple(f[k] for k in keys)
def assess(s):
    out=[];records={}
    for name,(left,right) in layout().items():
        variant='exact' if name=='base' else name
        group=np.asarray(families())
        yy=s[POOL-NREF:]
        v=yy[group==variant]
        null=s[max(0,left-NREF):right-NREF]
        assert len(null)==199 and len(v)>0
        pv=pvalue(null[:99],v)
        local=auc(v,null[99:])
        raw=auc(v,s[99:199])
        hit=(pv<=.05)
        tail=(pvalue(null[:99],null[99:])<=.05)
        row=dict(variant=variant,auc=local,base_auc=raw,n_pos=len(v),tp=hit.sum(),tpr=hit.mean(),
                 fp=tail.sum(),fpr=tail.mean(),tie=(v[:,None]==null[None,99:]).mean())
        if name in ('ft02','ft10','base'):
            ref={'base':'fresh','ft02':'fresh02','ft10':'fresh10'}[name]
            independent=yy[group==ref]
            row['fresh_hits']=int((pvalue(null[:99],independent)<=.05).sum())
            if name!='base':row['paired']=(np.mean(v>independent)+.5*np.mean(v==independent))
        out.append(row)
        records[variant]=pvalue(null[:99],s)
    return out,records
def score(d,Y,a,seed,B):
    svc=Service(Y,a,B,'clean',seed,.01)
    us,v,ll=query(d,svc,B)
    panels={'Proposed':us,**evaluate_all(d,svc,B)}
    assert svc.n==7*B
    scores={k:z[0] for k,z in panels.items()}
    raw=dict(eligible=d.ix,anchor=d.ix[d.anchor],chosen=d.ix[d.chosen],mu=d.mu,sd=d.sd,log_scale=a)
    for k,(_,c,t,b) in panels.items():
        assert np.array_equal(b,np.exp(a[:,None])*Y[np.arange(len(Y))[:,None],c]>t)
        raw[k+'_case']=c.astype('int32')
        raw[k+'_toll']=t
        raw[k+'_bit']=b
    for k in ['Proposed','IPGuard']:
        h=compare(d,*panels[k][1:])
        scores['MPT_'+k]=h['holm']
        scores['margin_'+k]=h['margin']
        raw[k+'_passed']=h['passed']
        raw[k+'_matched']=h['matched']
    scores.update(votes=v,likelihood=ll)
    summary=[]
    for k,s in scores.items():
        assert np.isfinite(s).all()
        raw[k+'_score']=s
        rows,rec=assess(s)
        for x,arr in rec.items():raw[k+'_'+x+'_p']=arr
        summary.extend(dict(method=k,**row) for row in rows)
    return summary,raw,svc.n*len(Y)

def run(out):
    summaries=[];times=[];utilities=[];index={};coverage=[];calls=0
    for z,key in enumerate(MARKETS):
        root=BASE/key;dest=out/key;dest.mkdir()
        manifest=load(root/'bank.json')
        ids,=read(root/'instances.npz','ids')
        gp,role,variant,ut=[np.concatenate(p) for p in zip(*(read(root/x,'gap','role','variant','utility') for x in manifest['parts']))]
        for name,(l,r) in layout().items():
            assert (variant[l:r]==name).all() and role[l:r].tolist()==roles()[0 if l==0 else NREF:]
        def store_values(j,roles0,variants,values):
            for i,(rol,mode,(mae,regret)) in enumerate(zip(roles0,variants,values)):
                utilities.append(dict(task=key,source=j,local=i,role=rol,variant=mode,mae=mae,regret=regret))
        store_values(-1,role,variant,ut)
        for j in range(NSOURCE):
            if shutil.disk_usage(out).free<3*2**30:raise OSError('disk reserve')
            go,kind,vo,a,uo=read(root/f'owner_{j:02d}.npz','gap','kind','variant','log_scale','utility')
            assert kind.tolist()==families() and len(a)==POOL+len(kind)
            store_values(j,kind,vo,uo)
            n=np.sum((go[0]>1e-5)&(gp[:NREF]>1e-5).all(0))
            coverage.append(dict(task=key,source=j,n=len(ids),possible=int((go[0]>1e-5).sum()),eligible=n,feasible=int(n>=32)))
            if n<32:continue
            d=Panel(go[0],gp[:NREF],ids,780000+z*100+j)
            d.reference=gp[:NREF]
            Y=np.vstack([gp[NREF:],go])
            for B in [8,16,32]:
                start=time.perf_counter()
                rows,raw,nc=score(d,Y,a[NREF:],781000+z*100+j,B)
                times.append(dict(task=key,source=j,B=B,calls=nc,s=time.perf_counter()-start))
                calls+=nc
                summaries.extend(dict(task=key,source=j,B=B,**row) for row in rows)
                save_arrays(dest/f'owner_{j:02d}_B{B}.npz',**raw)
                record(out/'progress.json',dict(task=key,source=j,B=B,calls=calls,at=stamp()))
            print(key,j,'complete',flush=True)
        index[key]={p.name:digest(p) for p in dest.iterdir()}
        for name,rows in [('per_source',summaries),('timing',times),('utility',utilities),('coverage',coverage)]:
            pd.DataFrame(rows).to_csv(out/(name+'.csv'),index=False)
    record(out/'index.json',index)
    if summaries:
        df=pd.DataFrame(summaries)
        df.groupby(['task','B','method','variant'])[['auc','base_auc','tpr','fpr','tie','paired','fresh_hits']].mean().to_csv(out/'summary.csv')
    else:pd.DataFrame(coverage).to_csv(out/'summary.csv',index=False)
    return dict(calls=calls,feasible=sum(x['feasible'] for x in coverage),roots=len(coverage))
def harness():
    x=np.zeros(POOL-NREF+len(families()))
    p,m=assess(x)
    assert all(r['auc']==.5 and r['fpr']==0 for r in p)
    x[-len(families()):][:11]=1
    p,m=assess(x)
    assert all(r['auc']==1 and r['tpr']==1 for r in p)
    assert p[1]['paired']==p[2]['paired']==1
    rng=np.random.default_rng(598)
    G=np.exp(rng.uniform(-.2,.2,(60,72)))
    d=Panel(G[0],G[1:25],np.tile(np.arange(72)[:,None],(1,3)),90)
    d.reference=G[1:25]
    for b in (8,16,32):
        svc=Service(G,np.zeros(len(G)),b,'clean',42,.01)
        q,v,ll=query(d,svc,b)
        res=compare(d,*q[1:])
        assert res['matched'].shape==(len(G),25) and np.isfinite(res['holm']).all()
    return tests()+'; neural score groups, null ties, exact pairing and matched query scores'
