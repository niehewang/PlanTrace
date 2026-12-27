"""One-bit planning oracle and batched acquisition."""
import numpy as np
from scipy.special import logsumexp,ndtr
from contrast import Design
from benchmark_panels import _Transcript,evaluate_all

class Panel(Design):
    def order(self,k,alternate=True):
        return super().order(min(k,len(self.ix)-1),alternate)

class Service:
    """Each independent conversation is a row. Reset before every request."""
    def __init__(self,gaps,log_scale,B,stress,seed,step):
        self.size,self.B,self.step,self.n=len(gaps),B,step,0
        self.round=stress=='grid'
        self.__g=gaps
        rng=np.random.default_rng(seed)
        self.a=np.broadcast_to(log_scale[:,None],(self.size,B)).copy()
        if stress=='drift': self.a+=rng.uniform(-.1,.1,self.a.shape)
        self.flip=(rng.random(self.a.shape)<.05) & (stress=='noise')
        self.index=np.arange(self.size)
    def paid(self,t):
        return np.rint(t/self.step)*self.step if self.round else t
    def __call__(self,case,t):
        j=self.n%self.B
        self.n+=1
        return (np.exp(self.a[:,j])*self.__g[self.index,case]>self.paid(t))^self.flip[:,j]

def evidence(d,cases,tolls,bits):
    """Same grid as contrast.Design.scores, with identical questions evaluated once."""
    m,n=cases.shape
    lookup=np.full(len(d.d),-1)
    lookup[d.ix]=np.arange(len(d.ix))
    local=lookup[cases]
    assert (local>=0).all()
    x=np.log(tolls/d.d[cases])
    unique,inverse=np.unique(np.column_stack([local.ravel(),x.ravel()]),axis=0,return_inverse=True)
    j=unique[:,0].astype(int)
    q=np.linspace(-.5,.5,161)[None,:]-unique[:,1,None]
    def likelihood(frac):
        z=(q+frac*d.mu[j,None])/(d.sd[j,None]*max(.12,frac**.5))
        p=.006+.988*ndtr(z)
        logits=np.stack([np.log(1-p),np.log(p)],axis=0)
        values=logits[bits.ravel().astype(int),inverse.ravel()].reshape(m,n,-1)
        return logsumexp(values.sum(1),axis=1)
    return logsumexp([likelihood(t) for t in (0,.25,.5,.75)],axis=0)-np.log(4)-likelihood(1.)

def query(d,ask,B,policy='paired'):
    m=0 if policy=='open' else min(6,B//2)
    panel=_Transcript(d,ask,B,m)
    order={'random':d.random,'oneway':d.alt}.get(policy,d.chosen)
    items=order[:B-m]
    for k,j in enumerate(items):
        offset=(-1)**k*.006 if policy=='anchor' else .65*d.mu[j]
        panel.ask(d.ix[j],panel.theta+offset)
    votes=(panel.bits[:,m:]==(d.mu[items]<0)).mean(1)
    ll=evidence(d,panel.cases,panel.tolls,panel.bits)
    return panel.finish(votes+.01*np.arctan(ll)/np.pi),votes,ll

def pvalue(cal,score):
    return (1+len(cal)-np.searchsorted(np.sort(cal),score,side='left'))/(1+len(cal))
def auc(pos,neg):
    return float((pos[:,None]>neg).mean()+.5*(pos[:,None]==neg).mean())

def tests():
    from benchmark_panels import self_test
    from contrast import check_design
    rng=np.random.default_rng(9922)
    for n in (32,110):
        src=np.exp(rng.normal(size=n))
        ref=src*np.exp(rng.normal(.1,.13,size=(24,n)))
        ids=np.tile(np.arange(n)[:,None],(1,3))
        d=Panel(src,ref,ids,982);d.reference=ref
        g=np.vstack([src,ref])
        a=rng.uniform(-.5,.5,len(g))
        for B in (8,16,32):
            svc=Service(g,a,B,'clean',13,.1)
            for policy in (['paired','open','oneway','random','anchor'] if B==16 else ['paired']):
                (sc,c,t,b),v,ll=query(d,svc,B,policy)
                for i in range(len(g)):
                    p=d.make(B,policy,lambda j,h:np.exp(a[i])*g[i,j]>h)
                    s=d.scores(p)
                    assert np.array_equal(c[i],d.ix[p[0]]) and np.array_equal(b[i],p[2])
                    assert abs(s['evidence']-ll[i])<1e-8 and s['contrast']==v[i]
            assert svc.n==B*(5 if B==16 else 1)
            for stress in ('drift','grid','noise'):
                svc=Service(g,a,B,stress,14,.11)
                (sc,c,t,b),_,_=query(d,svc,B)
                assert np.array_equal(b,(np.exp(svc.a)*g[np.arange(len(g))[:,None],c]>svc.paid(t))^svc.flip)
    assert auc(np.array([1,2]),np.array([1,2]))==.5
    assert np.allclose(pvalue(np.array([1,1,2,2]),np.array([1,2,3])),[1,.6,.2])
    return check_design()+'; '+self_test()+'; batch and scalar parity, 32-item limit, noise, drift, quantization, ties'
if __name__=='__main__':print(tests())
