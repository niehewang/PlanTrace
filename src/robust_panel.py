"""Greedy selection using sufficient post-anchor separation certificates."""
import numpy as np
from benchmark_panels import _Transcript
from one_bit import evidence

def bands(z,anchor,h):
    a=z[:,anchor,None]
    return z-np.maximum(a,0)-h,z-np.minimum(a,0)+h

def coverage(z,anchor,j,offset,h):
    # Each witness certifies both a reference and a log-interpolated surrogate.
    # The two hypothetical services are conditioned on the same anchor answers.
    lo,hi=bands(z,anchor,h)
    cuts=offset[None,:]
    opposite=np.where(cuts>0,lo[:,j]>cuts,hi[:,j]<cuts)
    source=np.abs(cuts)>h
    flags=[]
    for weight in [0.,.25,.5,.75]:
        l,u=bands(weight*z,anchor,h)
        same=np.where(cuts>0,u[:,j]<cuts,l[:,j]>cuts)
        flags.append(source & opposite & same)
    return np.stack(flags,axis=0) # fraction, reference, query

def select(d,B):
    m=min(6,B//2)
    count=B-m
    h=.5/2**m
    z=np.log(d.reference[:,d.ix]/d.d[d.ix])
    pool=np.delete(np.arange(len(d.ix)),d.anchor)
    mu=d.mu[pool]
    polarity=np.where(mu<0,-1,1)
    q=np.column_stack([.65*mu,.50*mu,.8*mu,polarity*(h+.006)])
    local=np.repeat(pool,q.shape[1])
    offs=q.ravel()
    good=np.abs(offs)>h
    local=local[good];offs=offs[good]
    flags=coverage(z,d.anchor,local,offs,h)
    features=flags.reshape(-1,len(local)).astype(float)
    ids,n=np.unique(d.edges[pool],return_counts=True)
    group=np.searchsorted(ids,d.edges[local])
    cap=next(c for c in range(1,count+1) if np.minimum(n,c).sum()>=count)
    counts=np.zeros(len(ids),int)
    tally=np.zeros(len(features))
    eligible=np.ones(len(local),bool)
    chosen=[]
    gains=[]
    for k in range(count):
        weight=np.sqrt(tally+1)-np.sqrt(tally)
        gain=weight@features
        gain[~eligible]=-np.inf
        top=gain.max()
        assert np.isfinite(top)
        candidates=np.flatnonzero(gain>=top-1e-10)
        t=candidates[np.argmax(d.rank[local[candidates]])]
        tally+=features[:,t]
        counts[group[t]]+=1
        eligible&=(local!=local[t]) & (counts[group]<cap)
        chosen.append(t);gains.append(gain[t])
    return local[chosen],offs[chosen],flags[:,:,chosen],np.array(gains),cap

def probe(d,oracle,B):
    local,offset,flags,gains,cap=select(d,B)
    m=min(6,B//2)
    transcript=_Transcript(d,oracle,B,m)
    for j,s in zip(local,offset):
        transcript.ask(d.ix[j],transcript.theta+s)
    vote=(transcript.bits[:,m:]==(offset<0)).mean(1)
    ll=evidence(d,transcript.cases,transcript.tolls,transcript.bits)
    result=transcript.finish(vote+.01*np.arctan(ll)/np.pi)
    return result,dict(local=local,offset=offset,flags=flags,gains=gains,cap=cap,vote=vote,likelihood=ll)
def tests():
    from one_bit import Panel,Service
    rng=np.random.default_rng(29871)
    g=np.exp(rng.normal(0,.2,(25,39)))
    d=Panel(g[0],g[1:],np.tile((np.arange(39)%6)[:,None],(1,3)),119);d.reference=g[1:]
    z=np.log(g[1:,d.ix]/g[0,d.ix])
    for B in (8,16,32):
        m=min(6,B//2)
        j,s,flags,gains,cap=select(d,B)
        assert len(set(j))==B-m and d.anchor not in j
        assert np.bincount(d.edges[j]).max()<=cap and (np.diff(gains)<=1e-8).all()
        assert np.isclose(np.sqrt(flags.sum(2)).sum(),gains.sum())
        Y=np.vstack((g[0],np.power(g[1:],.5)*np.power(g[0],.5),g[1:]))
        a=rng.uniform(-.5,.5,len(Y))
        svc=Service(Y,a,B,'clean',245,.01)
        (_,cases,tolls,bits),raw=probe(d,svc,B)
        assert svc.n==B and np.array_equal(cases[:,m:][0],d.ix[j])
        assert np.all(bits[0,m:]==(s<0))
        # Check every anchor bin including endpoint saturation.
        h=.5/2**m
        for w in [0.,.25,.5,.75,1.]:
            lower,upper=bands(w*z,d.anchor,h)
            centers=-.5+(2*np.arange(2**m)+1)*h
            for k,theta in enumerate(centers):
                lo=np.full(len(z),-.5) if k==0 else np.maximum(-.5,theta-h-w*z[:,d.anchor])
                hi=np.full(len(z),.5) if k==len(centers)-1 else np.minimum(.5,theta+h-w*z[:,d.anchor])
                ok=lo<=hi
                x=w*z[ok][:,j]+lo[ok,None]-theta
                y=w*z[ok][:,j]+hi[ok,None]-theta
                assert (x>=lower[ok][:,j]-1e-12).all() and (y<=upper[ok][:,j]+1e-12).all()
                if w<1: assert np.all(~flags[int(w*4),ok] | np.where(s>0,y<s,x>s))
                else: assert np.all(~flags[0,ok] | np.where(s>0,x>s,y<s))
    return 'all anchor bins, endpoints, log interpolation, diminishing gain and group capacities'
if __name__=='__main__':print(tests())
