"""Factorial price controls and an anchor-relative Gaussian design."""
import os
for name in ("MKL_NUM_THREADS","OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    os.environ[name]="1"
from pathlib import Path
import shutil,sys
import numpy as np
import pandas as pd
from scipy.special import ndtr
from public_runtime import load, digest, record, stamp
from one_bit import Panel,Service,evidence,query
from benchmark_panels import _Transcript
import model_bank as et
import neural_bank as nn
from main_check import stats,arrays
from transfer import assess
B,M=16,6
HALF=.5/2**M

def schedule(d):
    # Reference deviations relative to the same anchor used in the paid prefix.
    z=np.log(d.reference[:,d.ix]/d.d[d.ix])
    z=z-z[:,[d.anchor]]
    loc=np.median(z,axis=0)
    sigma=np.maximum(.003,1.4826*np.median(abs(z-loc),axis=0))
    resolution=.012**2+HALF**2/3
    s0=np.sqrt(sigma**2+resolution)
    s1=np.sqrt(.5*sigma**2+resolution)
    m=.5*abs(loc)/(s0+s1)
    cut=loc*(s1+.5*s0)/(s0+s1)
    assert np.allclose(abs(cut-.5*loc)/s1,m) and np.allclose(abs(loc-cut)/s0,m)
    # The same deterministic group and sign constraints as the original rule.
    import copy
    alt=copy.copy(d)
    alt.mu=loc
    alt.rank=m
    j=alt.order(B-M)
    probability=.006+.988*ndtr(m[j])
    weight=np.log(probability/(1-probability))
    return j,cut[j],weight,loc,sigma

def design(d):
    items=d.chosen[:B-M]
    sign=np.where(d.mu[items]<0,-1.,1.)
    relative=.65*d.mu[items]
    j,c,w,loc,sd=schedule(d)
    menus={'original':(items,relative),'reverse':(items,-relative),
           'small_in':(items,.006*sign),'small_out':(items,-.006*sign),
           'wide_in':(items,(HALF+.006)*sign),'wide_out':(items,-(HALF+.006)*sign),
           'balanced':(j,c)}
    return menus,dict(weight=w,center=loc,dispersion=sd)

def evaluate(d,y,a):
    svc=Service(y,a,B,'clean',0,.01)
    menus,raw=design(d)
    raw.update(eligible=d.ix,anchor=d.ix[d.anchor],scale=a)
    scores={}
    for name,(items,c) in menus.items():
        q=_Transcript(d,svc,B,M)
        for j,offset in zip(items,c):
            q.ask(d.ix[j],q.theta+offset)
        agreed=(q.bits[:,M:]==(c<0))
        ll=evidence(d,q.cases,q.tolls,q.bits)
        votes=agreed.mean(axis=1)
        s=votes+.01*np.arctan(ll)/np.pi
        if name=='balanced':
            w=raw['weight']
            scores['weighted']=agreed@w/w.sum() if w.sum()>1e-12 else votes
        scores[name]=s
        _,cases,tolls,bits=q.finish(s)
        assert np.array_equal(np.exp(a[:,None])*y[np.arange(len(y))[:,None],cases]>tolls,bits)
        raw[name+'_votes']=votes
        raw[name+'_offset']=c
        raw[name+'_case']=cases.astype('int32')
        raw[name+'_toll']=tolls
        raw[name+'_bit']=bits
        if name!='original':assert np.array_equal(bits[:,:M],raw['original_bit'][:,:M])
    assert svc.n==B*7
    for k,s in scores.items():
        assert np.isfinite(s).all()
        raw[k+'_score']=s
    return scores,raw,len(y)*svc.n

def run(out,root):
    rows=[];idx={};coverage=[];calls=0
    for bank,tasks,count,start in [('trees',et.TASKS,12,200000),('neural',nn.MARKETS,6,780000)]:
        neural=bank=='neural'
        for z,task in enumerate(tasks):
            group=('network_' if neural else 'forest_')+task
            dest=out/group;dest.mkdir()
            folder=root/bank/task
            files=load(folder/'bank.json')['parts']
            references=np.concatenate([arrays(folder/name,'gap')[0] for name in files])
            assert len(references)==(nn.POOL if neural else et.POOL)
            ids=arrays(folder/'instances.npz','ids')[0]
            for j in range(count):
                if shutil.disk_usage(out).free<3*2**30:raise OSError('disk reserve')
                go,kind,a=arrays(folder/f'owner_{j:02d}.npz','gap','kind','log_scale')
                assert kind.tolist()==(nn.families() if neural else et.families())
                y=np.vstack([references[24:],go])
                eligible=int(np.sum((go[0]>1e-5)&(references[:24]>1e-5).all(0)))
                common=dict(population='network' if neural else 'forest',task=task,source=j)
                coverage.append(dict(**common,eligible=eligible,feasible=int(eligible>=32)))
                if eligible<32:continue
                d=Panel(go[0],references[:24],ids,start+100*z+j)
                d.reference=references[:24]
                scores,raw,n=evaluate(d,y,a[24:])
                calls+=n
                for key,s in scores.items():
                    if neural:
                        lines,rec=assess(s)
                        for mode,p in rec.items():raw[key+'_'+mode+'_p']=p
                    else:
                        p,lines=stats(s,np.r_[np.asarray(et.roles()[24:]),kind])
                        raw[key+'_p']=p
                    rows.extend(dict(**common,method=key,**r) for r in lines)
                et.save_arrays(dest/f'owner_{j:02d}.npz',**raw)
            idx[group]={p.name:digest(p) for p in dest.iterdir()}
            print(group,'complete',calls,flush=True)
    record(out/'index.json',idx)
    df=pd.DataFrame(rows)
    df.to_csv(out/'per_source.csv',index=False)
    pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
    if rows:
        table=df.groupby(['population','task','method','variant'])[['auc','tpr','fpr','tie']].mean()
        table.to_csv(out/'summary.csv')
    else:pd.DataFrame(coverage).to_csv(out/'summary.csv',index=False)
    return dict(calls=calls,feasible=sum(v['feasible'] for v in coverage),roots=len(coverage))

def tests():
    rng=np.random.default_rng(43)
    for delta in (0.,.1):
        src=np.exp(rng.normal(0,.1,100))
        ref=src*np.exp(rng.normal(0,delta,(24,100)))
        d=Panel(src,ref,np.tile(np.arange(100)[:,None],(1,3)),51)
        d.reference=ref
        y=np.vstack((src,ref))
        a=rng.uniform(-.5,.5,len(y))
        scores,raw,n=evaluate(d,y,a)
        orig=query(d,Service(y,a,16,'clean',0,.01),16)[0]
        assert np.array_equal(scores['original'],orig[0]) and n==25*16*7
        assert all(np.array_equal(raw['original_'+k],v) for k,v in zip(('case','toll','bit'),orig[1:]))
        assert np.array_equal(raw['small_in_offset'],-raw['small_out_offset'])
        assert np.array_equal(raw['wide_in_offset'],-raw['wide_out_offset'])
        assert len(scores)==8 and raw['wide_in_votes'][0]==1
        assert raw['wide_out_votes'][0]==1 and 0<=scores['weighted'].min()<=scores['weighted'].max()<=1+1e-12
    return 'Seven schedules, prefix equality, factorial signs, equal Gaussian margins, zero weights, transcript replay and original agreement'
