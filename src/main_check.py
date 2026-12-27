"""Pre-specified held-out evaluations for the two planning families."""
import os
for key in ['MKL_NUM_THREADS','OPENBLAS_NUM_THREADS','OMP_NUM_THREADS','NUMEXPR_NUM_THREADS']:os.environ[key]='1'
import sys,time,shutil
import numpy as np,pandas as pd
from public_runtime import load, digest, record, stamp
from one_bit import Service,Panel,query,pvalue,evidence,auc,evaluate_all,tests
from model_bank import roles,families,TASKS,MARKETS,save_arrays,NSOURCE,NREF,POOL
from case_paths import road_case,energy_case,self_test
from bootstrap_auc import bootstrap_auc
ORDER=['Proposed','EC2','GBS','InfoGain','IPGuard','ModelDiff','SAC']
TESTS=[('clean',b) for b in [8,16,32]]+[(s,16) for s in ('grid','noise','drift')]
from pathlib import Path
TREE_ROOT = Path(__file__).resolve().parents[1] / 'artifacts' / 'trees'

def arrays(path,*keys):
    with np.load(path,allow_pickle=False) as f:return tuple(f[k] for k in keys)
def stats(score,names):
    assert np.isfinite(score).all()
    cal=score[names=='cal'];negative=score[names=='ind']
    p=pvalue(cal,score)
    null=p[names=='ind']
    common=dict(fp=int((null<=.05).sum()),fpr=float((null<=.05).mean()),
                shifted_fp=int((p[names=='rf']<=.05).sum()),shifted_fpr=float((p[names=='rf']<=.05).mean()))
    rows=[]
    for name in dict.fromkeys(families()):
        y=score[names==name]
        rows.append(dict(variant=name,n_pos=len(y),n_neg=len(negative),tp=int((p[names==name]<=.05).sum()),
                    tpr=float((p[names==name]<=.05).mean()),auc=auc(y,negative),
                    tie=float((y[:,None]==negative).mean()),**common))
    return p,rows

def evaluate(d,Y,a,names,seed,task,j):
    outputs=[];raw=dict(eligible=d.ix,anchor=d.ix[d.anchor],chosen=d.ix[d.chosen],
                        mu=d.mu,sd=d.sd,kind=names,initial_scale=a)
    timing=[];total=0
    for stress,B in TESTS:
        label=stress+str(B)
        main=label=='clean16'
        svc=Service(Y,a,B,stress,seed,.05*np.median(d.d[d.ix]))
        raw[label+'_flip']=svc.flip
        raw[label+'_logscale']=svc.a
        raw[label+'_quantum']=svc.step if stress=='grid' else 0.
        start=time.perf_counter()
        us,votes,ll=query(d,svc,B)
        first=time.perf_counter()
        panels={'Proposed':us,**evaluate_all(d,svc,B)}
        second=time.perf_counter()
        assert svc.n==len(ORDER)*B and list(panels)==ORDER
        scores={k:r[0] for k,r in panels.items()}
        if main:
            scores.update(votes=votes)
            for k,(_,cases,tolls,bits) in panels.items():
                scores[k+'_likelihood']=ll if k=='Proposed' else evidence(d,cases,tolls,bits)
            for policy in ('open','anchor','oneway','random'):
                panels[policy],_,_=query(d,svc,B,policy)
                scores[policy]=panels[policy][0]
            # Conservative passive agreement on the same 16 selected tasks.
            # This diagnostic may be highly tied because all design references agree.
            cases=np.broadcast_to(d.ix[d.chosen[:B]],(len(Y),B))
            tolls=np.zeros(cases.shape)
            bits=np.stack([svc(c,t) for c,t in zip(cases.T,tolls.T)],axis=1)
            panels['passive']=(bits.mean(1),cases,tolls,bits)
            scores['passive']=bits.mean(1)
        third=time.perf_counter()
        timing.append(dict(task=task,source=j,condition=stress,B=B,n=len(Y),proposed=first-start,
                           six_external=second-first,extra=third-second))
        assert svc.n==len(panels)*B
        total+=svc.n*len(Y)
        for k,(_,cases,tolls,bits) in panels.items():
            assert cases.shape==tolls.shape==bits.shape==(len(Y),B)
            replay=(np.exp(svc.a)*Y[np.arange(len(Y))[:,None],cases]>svc.paid(tolls))^svc.flip
            assert np.array_equal(bits,replay)
            prefix=label+'_'+k
            raw[prefix+'_case']=cases.astype('int32')
            raw[prefix+'_toll']=tolls
            raw[prefix+'_bit']=bits
            if stress=='grid':raw[prefix+'_paid']=svc.paid(tolls)
        for k,score in scores.items():
            p,rows=stats(score,names)
            raw[label+'_'+k+'_score']=score
            raw[label+'_'+k+'_p']=p
            outputs.extend(dict(task=task,source=j,condition=stress,B=B,method=k,**row) for row in rows)
    return raw,outputs,timing,total

def examples(root,dest,ids,task,files):
    by={}
    for j,path in files.items():
        names,sc,p=arrays(path,'kind','clean16_Proposed_score','clean16_Proposed_p')
        for i in np.where((names=='share50')|(names=='ind'))[0]:
            by[j,int(i)]=str(names[i]),float(sc[i]),float(p[i])
    pos=[k for k,v in by.items() if v[0]=='share50']
    if not pos:return {}
    med=float(np.median([by[k][1] for k in pos]))
    miss=[k for k in pos if by[k][2]>.05]
    fp=[k for k,v in by.items() if v[0]=='ind' and v[2]<=.05]
    choose={'typical':min(pos,key=lambda k:abs(by[k][1]-med)),
            'missed':max(miss,key=lambda k:by[k][2],default=None),
            'false_positive':min(fp,key=lambda k:by[k][2],default=None)}
    selected={}
    for description,key in choose.items():
        if key is None:
            selected[description]=None
            continue
        j,i=key
        file=files[j]
        with np.load(file) as f:
            c,t,b=(f['clean16_Proposed_'+x][i] for x in ('case','toll','bit'))
            scale=float(np.exp(f['initial_scale'][i]))
        owner=root/f'owner_{j:02d}.npz'
        predictions,gaps=arrays(owner,'pred','gap')
        if i<POOL-NREF:
            r=i+NREF
            ps,gs=arrays(root/f'pool_{r//15*15:03d}.npz','pred','gap')
            pred,gap=ps[r%15],gs[r%15]
        else:pred,gap=predictions[i+NREF-POOL],gaps[i+NREF-POOL]
        k=next((k for k in range(6,16) if bool(gap[c[k]]>0)!=bool(b[k])),15)
        item=ids[c[k]]
        def explain(pred):
            if task in MARKETS:
                days,dates=arrays(root/'instances.npz','day','date')
                row=int(np.flatnonzero(days==item[0])[0])
                return dict(date=str(dates[row]),**energy_case(pred[row]*scale,item[1],t[k]))
            u,v=arrays(root/'instances.npz','u','v')
            return road_case(u,v,pred*scale,*item,t[k])
        s=explain(predictions[0]);w=explain(pred)
        selected[description]=dict(source=j,row=i,kind=by[key][0],score=by[key][1],p=by[key][2],median=med,
            scale=scale,question=k,case_id=int(c[k]),item=item.tolist(),price=float(t[k]),target_bit=bool(b[k]),
            source_at_matched_scale=s,target=w,verified=bool(w['after']['uses']==b[k] and w['before']['uses']==(gap[c[k]]>0)))
    return selected

def run(out):
    units=[];utilities=[];times=[];coverage=[];index={}
    calls=0
    pos=np.full((8,12,7,10),np.nan)
    neg=np.full((8,12,7,100),np.nan)
    for z,task in enumerate(TASKS):
        root=TREE_ROOT/task;dest=out/task;dest.mkdir()
        manifest=load(root/'bank.json')
        ids,=arrays(root/'instances.npz','ids')
        gp,nm,ut=[np.concatenate(a) for a in zip(*(arrays(root/p,'gap','kind','utility') for p in manifest['parts']))]
        assert nm.tolist()==roles() and len(ids)==gp.shape[1]
        def utility(names,values,source):
            for i,(name,(mae,regret)) in enumerate(zip(names,values)):
                utilities.append(dict(task=task,source=source,local=i,variant=name,mae=mae,regret=regret))
        utility(nm,ut,-1)
        files={}
        for j in range(NSOURCE):
            if shutil.disk_usage(out).free<3*2**30:raise OSError('disk reserve')
            go,no,a,uo=arrays(root/f'owner_{j:02d}.npz','gap','kind','log_scale','utility')
            assert no.tolist()==families()
            utility(no,uo,j)
            names=np.r_[nm[NREF:],no]
            Y=np.vstack((gp[NREF:],go))
            eligible=np.flatnonzero((go[0]>1e-5)&(gp[:NREF]>1e-5).all(0))
            coverage.append(dict(task=task,source=j,n=len(ids),possible=int((go[0]>1e-5).sum()),
                         eligible=len(eligible),feasible=int(len(eligible)>=32)))
            if len(eligible)<32:continue
            seed=200000+z*100+j
            d=Panel(go[0],gp[:NREF],ids,seed);d.reference=gp[:NREF]
            raw,rows,duration,n=evaluate(d,Y,a[NREF:],names,seed+8000,task,j)
            calls+=n
            path=dest/f'owner_{j:02d}.npz'
            save_arrays(path,**raw);files[j]=path
            units.extend(rows);times.extend(duration)
            for m,method in enumerate(ORDER):
                score=raw['clean16_'+method+'_score']
                pos[z,j,m]=score[names=='share50']
                neg[z,j,m]=score[names=='ind']
            record(out/'progress.json',dict(task=task,source=j,calls=calls,at=stamp()))
            print(task,j,'complete',flush=True)
        record(dest/'examples.json',examples(root,dest,ids,task,files))
        index[task]={p.name:digest(p) for p in dest.iterdir()}
        pd.DataFrame(units).to_csv(out/'per_source.csv',index=False)
        pd.DataFrame(times).to_csv(out/'timing.csv',index=False)
        pd.DataFrame(coverage).to_csv(out/'coverage.csv',index=False)
        pd.DataFrame(utilities).to_csv(out/'utility.csv',index=False)
    record(out/'index.json',index)
    if units:
        summary=pd.DataFrame(units).groupby(['condition','B','method','variant','task'])[['auc','tpr','fpr','shifted_fpr','tie']].mean()
        summary.to_csv(out/'summary.csv')
    else:pd.DataFrame(coverage).to_csv(out/'summary.csv',index=False)
    full=bool(np.isfinite(pos).all() and np.isfinite(neg).all())
    if full:
        report,draws=bootstrap_auc(pos,neg)
        record(out/'inference.json',report)
        save_arrays(out/'resamples.npz',draws=draws,positive=pos,negative=neg)
    return dict(calls=calls,domains=len(index),feasible=sum(v['feasible'] for v in coverage),full_analysis=full)
