"""Construct fixed, disjoint model pools for two families of planning tasks."""
import os
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import sys,json,time,hashlib,shutil
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import pandas as pd
from sklearn.ensemble import ExtraTreesRegressor,RandomForestRegressor
from scheduling import inputs,solve,labels,PLANS,self_test_schedule,dataset
from routing import margins,city_inputs,catalog,alternatives,self_test
from public_runtime import load, digest, record, stamp

TASKS=['Barcelona','NP','Winnipeg','DE','Chicago-Sketch','FR','chicago-regional','BE']
MARKETS={'NP','DE','FR','BE'}
NREF,NCAL,NNEG,NOUT,NSOURCE,NDONOR=24,99,100,32,12,10
POOL=NREF+NCAL+NNEG+NOUT
def roles():
    return ['ref']*NREF+['cal']*NCAL+['ind']*NNEG+['rf']*NOUT
def families():
    return ['exact']+[s for s in ['share25','share50','share75'] for _ in range(NDONOR)]+['prune','round','distill']

class Task:
    def __init__(self,key,seed):
        self.key=key;self.power=key in MARKETS
        if self.power:
            X,y,day,date=inputs(key)
            tr=np.where(day<1456)[0];te=np.where(day>=1456)[0][::4]
            self.X=X[tr];self.Y=y[tr];self.Xall=X[te]
            self.test=slice(None);self.actual=y[te]
            self.truth=y[te]@PLANS.T;self.ids=labels(day[te])
            self.extra=dict(day=day[te],date=date[te],train=tr,test=te)
            self.naive=X[te,9:33]
        else:
            n,u,v,X,y=city_inputs(key)
            self.n=n;self.u=u;self.v=v
            order=np.random.default_rng(seed).permutation(len(y))
            k=int(len(y)*.7);tr=order[:k];self.test=order[k:]
            self.X=X[tr];self.Y=np.log(y[tr]);self.Xall=X;self.actual=y
            self.pairs=catalog(n,u,v,seed+1,24,64)
            _,self.ids=margins(n,u,v,y,self.pairs,True)
            self.extra=dict(u=u,v=v,n=n,train=tr,test=self.test)
            self.naive=np.full_like(y,np.median(y[tr]))
            all_cost=[]
            for s,targets in self.pairs:
                ix,q=alternatives(n,u,v,y,s,targets)
                good=q[:,np.isfinite(q).sum(0)>=2]
                all_cost.extend(good[np.isfinite(good)])
            self.truth=np.asarray(all_cost)
            _,self.group=np.unique(self.ids[:,:2],axis=0,return_inverse=True)
            self.idx=np.argsort(self.group,kind='stable')
            self.boundary=np.r_[0,np.flatnonzero(np.diff(self.group[self.idx]))+1]
            self.best=np.minimum.reduceat(self.truth[self.idx],self.boundary)
            assert len(self.ids)==len(self.truth) and len(self.best)>0
    def train(self,seed,rf=False,trees=False,teacher=None):
        model=RandomForestRegressor if rf else ExtraTreesRegressor
        m=model(n_estimators=24,bootstrap=True,min_samples_leaf=2,
                max_features=.3 if self.power else .7,random_state=seed,n_jobs=1)
        m.fit(self.X,self.Y if teacher is None else teacher)
        if trees:return np.array([t.predict(self.Xall) for t in m.estimators_]),m
        return m.predict(self.Xall)
    def transform(self,z):return z if self.power else np.exp(z)
    def measure(self,p):
        assert p.shape==self.actual.shape and np.isfinite(p).all()
        mae=np.mean(np.abs(p[self.test]-self.actual[self.test]))
        if self.power:
            d,winner=solve(p)
            regret=self.truth[np.arange(len(winner)),winner]-self.truth.min(1)
        else:
            d=margins(self.n,self.u,self.v,p,self.pairs)
            # The regret of committing to this first edge and completing optimally.
            # Stable order breaks ties on the input edge index.
            group=self.group
            chosen=np.minimum.reduceat(np.where(d[self.idx]>=0,self.idx,len(d)),self.boundary)
            assert (chosen<len(d)).all()
            regret=self.truth[chosen]-self.best
        assert np.isfinite(d).all() and np.all(regret>=-1e-7)
        return d,float(mae),float(np.mean(regret))

def save_arrays(p,**arrays):
    tmp=p.with_suffix('.inprogress')
    with tmp.open('xb') as f:np.savez_compressed(f,**arrays)
    tmp.replace(p)
def build(key,root):
    folder=root/key
    folder.mkdir(exist_ok=False)
    seed=20000+TASKS.index(key)*10000
    started=time.perf_counter()
    def mark(stage,n):
        if shutil.disk_usage(folder).free<3*2**30:raise OSError("disk reserve")
        record(folder/'progress.json',dict(task=key,updated=stamp(),stage=stage,count=n,elapsed=time.perf_counter()-started))
    mark('loading',0)
    task=Task(key,seed)
    _,base_mae,base_regret=task.measure(task.naive)
    assert task.measure(task.actual)[2]<1e-7
    save_arrays(folder/'instances.npz',actual=task.actual,ids=task.ids,**task.extra)
    def summarize(name,ps,tag,random_states,additional):
        gaps=[];utility=[]
        for p in ps:
            d,a,r=task.measure(p)
            gaps.append(d);utility.append([a,r])
        assert len(ps)==len(tag)==len(random_states)
        assert np.asarray(gaps).shape==(len(ps),len(task.ids))
        save_arrays(folder/name,pred=np.asarray(ps),gap=np.asarray(gaps),kind=np.array(tag),
                    seed=np.asarray(random_states),utility=np.asarray(utility),**additional)
    chunks=[]
    for start in range(0,POOL,15):
        end=min(POOL,start+15)
        seeds=np.arange(start,end)+seed+100
        kinds=roles()[start:end]
        preds=[task.transform(task.train(int(r),rf=k=='rf')) for r,k in zip(seeds,kinds)]
        name=f'pool_{start:03d}.npz'
        summarize(name,preds,kinds,seeds,{})
        chunks.append(name)
        mark('trained controls',end)
    for j in range(NSOURCE):
        s=seed+500+j
        f,teacher=task.train(s,trees=True)
        donor_seeds=np.arange(NDONOR)+seed+1000+NDONOR*j
        parts={6:[],12:[],18:[]}
        for r in donor_seeds:
            g,_=task.train(int(r),trees=True)
            for k in parts:parts[k].append(task.transform(np.concatenate([f[:k],g[k:]],axis=0).mean(0)))
        pred=task.transform(f.mean(0))
        step=max(1e-12,float(np.ptp(pred))/255.)
        rounded=pred.min()+np.rint((pred-pred.min())/step)*step
        pseudo=teacher.predict(task.X)
        student=task.transform(task.train(seed+2000+j,teacher=pseudo))
        ps=[pred]+parts[6]+parts[12]+parts[18]+[task.transform(f[:12].mean(0)),rounded,student]
        rng=np.random.default_rng(seed+3000+j)
        # Ref/cal/test scales and noise are independent of model generation.
        scales=rng.uniform(-.5,.5,POOL+len(ps))
        summarize(f'owner_{j:02d}.npz',ps,families(),[s]+list(donor_seeds)*3+[s,s,seed+2000+j],
                  dict(log_scale=scales,root_seed=s,quantum=step))
        mark('trained sources',j+1)
    files={p.name:digest(p) for p in folder.glob('*.npz')}
    summary=dict(task=key,source=NSOURCE,reference=NREF,calibration=NCAL,independent=NNEG,
                 shifted=NOUT,donors=NSOURCE*NDONOR,items=len(task.ids),labels=len(task.Y),seed=seed,
                 base_mae=base_mae,base_regret=base_regret,seconds=time.perf_counter()-started)
    record(folder/'bank.json',dict(summary=summary,parts=chunks,sha256=files))
    mark('complete',NSOURCE)
    return summary

def run(out):
    results=[]
    with ProcessPoolExecutor(max_workers=1) as pool:
        jobs={k:pool.submit(build,k,out) for k in TASKS}
        for k,j in jobs.items():
            results.append(j.result())
            print(k,'done',results[-1]['items'],flush=True)
            pd.DataFrame(results).to_csv(out/'summary.csv',index=False)
    record(out/'index.json',{k:digest(out/k/'bank.json') for k in TASKS})
    return {'datasets':len(results),'source_count':len(results)*NSOURCE,'total_fitted':len(results)*(POOL+NSOURCE*(NDONOR+2))}
def tests():
    for key in TASKS:
        if key in MARKETS:dataset(key)
        else:
            n,u,v,x,y=city_inputs(key)
            assert len(u)==len(v)==len(x)==len(y) and np.isfinite(x).all()
    seeds=set()
    for j in range(len(TASKS)):
        base=20000+10000*j
        now={base+start+i for start,n in [(100,POOL),(500,NSOURCE),(1000,NSOURCE*NDONOR),(2000,NSOURCE)] for i in range(n)}
        assert len(now)==POOL+NSOURCE*(2+NDONOR) and not seeds.intersection(now)
        seeds.update(now)
    assert len(families())==34 and len(roles())==255
    return self_test()+'; '+self_test_schedule()+'; disjoint seed ranges and eight input schemas'
