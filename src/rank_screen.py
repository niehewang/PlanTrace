"""Twelve-source screening using whole-row null ranks. No fitting or tuning."""
import os
for envkey in ('OMP_NUM_THREADS','MKL_NUM_THREADS','OPENBLAS_NUM_THREADS',
               'NUMEXPR_NUM_THREADS','VECLIB_MAXIMUM_THREADS'):
    os.environ[envkey]='1'

import sys
import zipfile
import shutil
from pathlib import Path

import numpy as np
import pandas as pd
from model_bank import TASKS, NSOURCE, NREF, NCAL, NNEG, NDONOR, roles, families
from one_bit import Service, query, evaluate_all
from composite import (ORDER, B, RF_CAL, RF_TEST, RESERVE, archive, report, frame, sha,
                       require, reference_pool, get_design, seeds)
from public_runtime import load, digest, record, stamp

ROOT = Path(__file__).resolve().parents[1] / 'artifacts'
POLICIES = ('local_et','local_max','global_et','global_max')
METRICS = ('any','truth','unique_correct','wrong_unique','top_tie','tie_reject',
           'wrong_called','unique_correct_called','top_truth')
LEVEL = .05
ET_END = NCAL+NNEG
RF_START = ET_END
POS_START = RF_START+RF_CAL+RF_TEST
N_POS = NSOURCE*NDONOR
N_ALL = POS_START+N_POS
N_METHOD = len(ORDER)
TARGET = np.repeat(np.arange(NSOURCE),NDONOR)
FULL_KIND = np.repeat(['cal','ind','rf_cal','rf','share50'],
                      [NCAL,NNEG,RF_CAL,RF_TEST,N_POS])
TEST_INDEX = np.flatnonzero(np.isin(FULL_KIND,['ind','rf','share50']))
TRUE_ID = np.r_[np.full(NNEG+RF_TEST,-1,dtype=int),TARGET]
OLD_POS = len(roles())-NREF+families().index('share50')


def upper(cal, x):
    """Columnwise inclusive ranks. Axis order is method, model ID, source."""
    require(cal.ndim==3 and x.ndim==3 and cal.shape[::2]==x.shape[::2],
            'unaligned ranks')
    # Work one column at a time to avoid a four-dimensional bool materialization.
    values = np.empty(x.shape, float)
    for j in range(x.shape[2]):
        above = cal[:,:,j,None] >= x[:,None,:,j]
        values[:,:,j] = (1+above.sum(1))/(1+cal.shape[1])
    return values


def ranks(cal, x):
    peak = np.max(cal,axis=2,keepdims=True)
    global_p = upper(np.broadcast_to(peak,cal.shape),x)
    direct = upper(peak, np.max(x,axis=2,keepdims=True))
    require(np.array_equal(global_p.min(2),direct[:,:,0]), 'rank of row maximum')
    local = upper(cal,x)
    require(np.all(local <= global_p), 'screen cannot lower column ranks')
    return local,global_p


def assess(score):
    require(score.shape==(N_METHOD,N_ALL,NSOURCE) and np.isfinite(score).all(),
            'score layout or missing source')
    test = score[:,TEST_INDEX]
    et,g_et = ranks(score[:,:NCAL],test)
    rf,g_rf = ranks(score[:,RF_START:RF_START+RF_CAL],test)
    p = np.stack([et,np.maximum(et,rf),g_et,np.maximum(g_et,g_rf)])
    q = p.min(3)
    require(np.array_equal(q[3],np.maximum(g_et.min(2),g_rf.min(2))),
            'component maximum')
    require((q[0]<=q[1]).all() and (q[0]<=q[2]).all() and
            (q[1]<=q[3]).all() and (q[2]<=q[3]).all(), 'non-nested decisions')
    return dict(score=score, kind=FULL_KIND, test_index=TEST_INDEX, truth=TRUE_ID,
                method=np.array(ORDER), rule=np.array(POLICIES),
                p_by_source=p, p_any=q, p_rf_local=rf, p_rf_global=g_rf,
                top=test==test.max(2,keepdims=True))


def counts(task, panel):
    rows = []
    population = FULL_KIND[TEST_INDEX]
    for i,rule in enumerate(POLICIES):
        for j,method in enumerate(ORDER):
            for group in ('ind','rf','share50'):
                selected = population==group
                target = TRUE_ID[selected]
                passed = panel['p_by_source'][i,j,selected] <= LEVEL
                alert = passed.any(1)
                top = panel['top'][j,selected]
                tie = top.sum(1)>1
                measures = {'any':alert, 'top_tie':tie, 'tie_reject':tie & alert}
                if group=='share50':
                    match = target[:,None]==np.arange(NSOURCE)
                    best = (match & top).any(1)
                    called = (passed & match).any(1)
                    correct = alert & ~tie & best
                    wrong = alert & ~tie & ~best
                    measures.update(truth=called, top_truth=best, unique_correct=correct,
                                    wrong_unique=wrong, wrong_called=(passed & ~match).any(1),
                                    unique_correct_called=correct & called)
                    require(np.array_equal(alert,correct | wrong | (tie & alert)),
                            'unclassified positive')
                    if rule.startswith('global'):
                        require(not (correct & ~called).any(), 'maximum not called')
                row = dict(task=task,method=method,rule=rule,population=group,n=len(alert))
                for k in METRICS:
                    row[k+'_n'] = int(measures[k].sum()) if k in measures else np.nan
                    row[k+'_rate'] = float(measures[k].mean()) if k in measures else np.nan
                rows.append(row)
    return rows


def summary(rows):
    table = pd.DataFrame(rows)
    index = ['method','population']
    means = [k+'_rate' for k in METRICS]
    groups = table.groupby(index+['rule'],sort=False)
    macro = groups[means].mean().join(groups['n'].sum()).reset_index()
    pairs = []
    for (method,group),frame0 in macro.groupby(index,sort=False):
        t=frame0.set_index('rule')
        for before,after in [('local_et','global_et'),('local_max','global_max'),
                             ('global_et','global_max')]:
            diff = t.loc[before,means]-t.loc[after,means]
            pairs.append(dict(method=method,population=group,before=before,after=after,
                              **{k+'_loss':diff[k] for k in means}))
    return macro,pd.DataFrame(pairs)


def query_missing(design, gap, z, j):
    require(len(gap)==N_POS-NDONOR, 'wrong number of missing conversations')
    key=1040000+100*z+j
    a=np.random.default_rng(key).uniform(-.5,.5,len(gap))
    svc=Service(gap,a,B,'clean',1050000+100*z+j,.05*np.median(design.d[design.ix]))
    source,_,_=query(design,svc,B)
    policies={'Proposed':source,**evaluate_all(design,svc,B)}
    require(tuple(policies)==ORDER and svc.n==N_METHOD*B, 'screening budget')
    score,case,toll,bit=(np.stack(field) for field in zip(*policies.values()))
    require(score.shape==(N_METHOD,len(gap)) and np.isfinite(score).all(),
            'unusable screening score')
    truth=gap[np.arange(len(gap))[None,:,None],case]*np.exp(a)[None,:,None]>toll
    require(np.array_equal(bit,truth), 'failed new answer replay')
    return dict(score=score,case=case,toll=toll,bit=bit,log_scale=a)


def selected_rows(zf, key):
    """Decode historical ET rows and the true-source half-reuse rows only."""
    with zf.open(key+'.npy') as f:
        fmt=np.lib.format
        reader={(1,0):fmt.read_array_header_1_0,(2,0):fmt.read_array_header_2_0}
        shape,fortran,dtype=reader[fmt.read_magic(f)](f)
        require(not dtype.hasobject and len(shape) in (1,2) and
                shape[0]==len(roles())-NREF+len(families()), 'comparison trace header')
        offset=f.tell()
        def section(begin,n):
            width=1 if len(shape)==1 else shape[1]
            if fortran and width>1:
                result=[]
                for col in range(width):
                    f.seek(offset+(col*shape[0]+begin)*dtype.itemsize)
                    result.append(np.frombuffer(f.read(n*dtype.itemsize),dtype,count=n))
                return np.column_stack(result)
            f.seek(offset+begin*width*dtype.itemsize)
            size=n*width
            v=np.frombuffer(f.read(size*dtype.itemsize),dtype,count=size)
            return v.reshape((n,)+shape[1:])
        return np.concatenate([section(0,ET_END),section(OLD_POS,NDONOR)])


def historical(owner):
    with zipfile.ZipFile(owner) as zf:
        kinds=selected_rows(zf,'kind')
        require(kinds.tolist()==['cal']*NCAL+['ind']*NNEG+['share50']*NDONOR,
                'historical identity')
        scale=selected_rows(zf,'clean16_logscale')
        require((scale==scale[:,:1]).all(), 'nonconstant historical scales')
        fields={'log_scale':scale[:,0]}
        for label in ('score','case','toll','bit'):
            fields[label]=np.stack([selected_rows(zf,'clean16_'+m+'_'+label) for m in ORDER])
    return fields


def joint_trace(design, half, et, rf, z, j):
    own = TARGET==j
    idx=np.r_[np.arange(ET_END), POS_START+np.flatnonzero(own)]
    added=POS_START+np.flatnonzero(~own)
    same=np.array_equal
    require(same(et['score'][:,:NCAL],rf['original_cal']) and
            same(et['score'][:,NCAL:ET_END],rf['evaluated'][:,:NNEG]) and
            same(et['score'][:,ET_END:],rf['evaluated'][:,-NDONOR:]) and
            same(rf['score'][:,RF_CAL:],rf['evaluated'][:,NNEG:NNEG+RF_TEST]),
            'source score alignment')
    require(same(rf['method'],ORDER) and same(rf['rf_seed'],seeds(z)) and
            same(rf['rf_kind'],['rf_cal']*RF_CAL+['rf_test']*RF_TEST),'RF identities')
    fresh = query_missing(design,half[~own],z,j)
    trace={}
    for name,dtype in (('score',float),('case',np.int32),('toll',float),('bit',bool)):
        shape=(N_METHOD,N_ALL) if name=='score' else (N_METHOD,N_ALL,B)
        x=np.empty(shape,dtype=dtype)
        x[:,idx]=et[name]
        x[:,RF_START:POS_START]=rf[name]
        x[:,added]=fresh[name]
        trace[name]=x
    scale=np.empty(N_ALL)
    scale[idx]=et['log_scale']
    scale[RF_START:POS_START]=rf['log_scale']
    scale[added]=fresh['log_scale']
    trace.update(log_scale=scale,added=added,seed=1040000+100*z+j,
                 method=np.array(ORDER),kind=FULL_KIND,source=j)
    require((np.abs(scale)<=.5).all() and np.isfinite(trace['toll']).all() and
            (trace['toll']>0).all(), 'invalid scale or quote')
    for name in ('case','toll','bit'):
        v=trace[name]
        require((v[:,:,:6]==v[:1,:,:6]).all(),'anchor divergence')
    c=trace['case'][:,POS_START:]
    real=half[np.arange(N_POS)[None,:,None],c]*np.exp(scale[POS_START:])[None,:,None]
    require(same(real>trace['toll'][:,POS_START:],trace['bit'][:,POS_START:]),
            'replay of true and nonorigin sessions')
    return trace


def half_pool(root,key,z):
    values=[]
    for i in range(NSOURCE):
        base=20000+10000*z
        ix=np.array(families())=='share50'
        with np.load(root / 'trees' / key / f'owner_{i:02d}.npz',allow_pickle=False) as f:
            require(f['kind'].tolist()==families() and int(f['root_seed'])==base+500+i and
                    np.array_equal(f['seed'][ix],base+1000+i*NDONOR+np.arange(NDONOR)),
                    'wrong source or donor identity')
            values.append(f['gap'][ix])
    return np.concatenate(values)


def run(out,root=ROOT):
    """Use a new directory, an aligned tree bank, and the two sealed single-source panels."""
    rows=[]
    index={}
    calls=0
    for z,key in enumerate(TASKS):
        folder=out / key
        folder.mkdir()
        files={}
        with np.load(root / 'trees' / key / 'instances.npz',allow_pickle=False) as raw:
            ids=raw['ids']
        refs=reference_pool(root,key)
        half=half_pool(root,key,z)
        score=np.empty((N_METHOD,N_ALL,NSOURCE))
        for j in range(NSOURCE):
            require(shutil.disk_usage(out).free>=RESERVE,'screen disk reserve')
            name=f'owner_{j:02d}.npz'
            old=root / 'comparison' / key / name
            design=get_design(root,key,j,z,ids,refs,old)
            et=historical(old)
            with np.load(root / 'composite' / key / name,allow_pickle=False) as rf:
                trace=joint_trace(design,half,et,rf,z,j)
            archive(folder / name,**trace)
            files[name]=sha(folder / name)
            with np.load(folder / name,allow_pickle=False) as check:
                require(all(np.array_equal(check[k],v) for k,v in trace.items()),
                        'incomplete trace write')
                score[:,:,j]=check['score']
            calls+=N_METHOD*B*(N_POS-NDONOR)
            report(out / 'progress.json',dict(task=key,source=j,calls=calls,at=stamp()),True)
            print(key,j+1,'completed',calls,flush=True)
            del trace,et
        panel=assess(score)
        archive(folder / 'screen.npz',**panel)
        files['screen.npz']=sha(folder / 'screen.npz')
        rows.extend(counts(key,panel))
        index[key]=files
        frame(out / 'by_task.csv',rows,True)
        del score,panel,half
    require(calls==1182720 and len(rows)==672,'incomplete screen')
    macro,changes=summary(rows)
    require(len(macro)==84 and len(changes)==63,'incomplete grouped metrics')
    frame(out / 'macro.csv',macro)
    frame(out / 'changes.csv',changes)
    report(out / 'index.json',index)
    return dict(datasets=len(index),sources=NSOURCE,calls=calls,
                per_candidate_budget=NSOURCE*B,per_task_candidates=len(TEST_INDEX))


def self_test():
    """Small synthetic rank and batch checks only. No files or training."""
    import io
    from one_bit import Panel
    issued=[base+z*100+j for base in (1040000,1050000)
            for z in range(8) for j in range(NSOURCE)]
    require(len(set(issued))==len(issued),'service seed conflict')
    x=np.zeros((N_METHOD,N_ALL,NSOURCE))
    tied=assess(x)
    require((tied['p_any']==1).all() and tied['top'].all(),'all-tied ranks')
    for j in range(NSOURCE):
        x[:,j,j]=1.
    x[:,NCAL,:]=.5
    x[:,POS_START,0]=2.
    x[:,POS_START+1,1]=2.
    x[:,POS_START+2,:2]=2.
    panel=assess(x)
    require(np.allclose(panel['p_any'][:,0,0],[.02,.025,.13,.13]),'column versus max')
    rows=counts('toy',panel)
    pos=next(r for r in rows if r['population']=='share50' and r['rule']=='global_max')
    require([pos[k+'_n'] for k in ('any','truth','unique_correct','wrong_unique','tie_reject',
                                   'wrong_called')]==[3,2,1,1,1,2],'attribution counts')
    require(len(summary(rows)[0])==84,'table layout')
    # Compare each rank to explicit scalar counts, including threshold ties.
    rng=np.random.default_rng(987)
    v=rng.integers(0,6,(2,19,4))
    t=rng.integers(0,6,(2,7,4))
    l,g=ranks(v,t)
    for i,b,j in np.ndindex(t.shape):
        require(l[i,b,j]==(1+sum(value[j]>=t[i,b,j] for value in v[i]))/20 and
                g[i,b,j]==(1+sum(max(value)>=t[i,b,j] for value in v[i]))/20,
                'direct rank check')
    old=np.arange(len(roles())-NREF+len(families()))
    selected=np.r_[old[:ET_END],old[OLD_POS:OLD_POS+NDONOR]]
    mem=io.BytesIO()
    two=np.column_stack([old,old+1])
    np.savez_compressed(mem,a=old,b=two,c=np.ascontiguousarray(two))
    with zipfile.ZipFile(mem) as zf:
        for name,data in [('a',old),('b',two),('c',two)]:
            require(np.array_equal(selected_rows(zf,name),data[selected]), 'historical slice')
    toy=np.exp(rng.normal(size=(NREF+1,35))*.11)
    d=Panel(toy[0],toy[1:],np.tile(np.arange(35)[:,None],(1,3)),200000)
    d.reference=toy[1:]
    gap=np.exp(rng.normal(size=(N_POS,35))*.11)
    q=query_missing(d,gap[TARGET!=0],0,0)
    require(q['bit'].shape==(7,110,16),'synthetic acquisition')
    return 'synthetic whole-vector ties, exact ranks, gap between local/global, source attribution and held-out sessions'
