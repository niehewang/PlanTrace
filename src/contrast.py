"""Reference-calibrated planning tests. Only the callback sees black-box decisions."""
import numpy as np
from scipy.special import ndtr,logsumexp
from routing import compatible_errors

class Design:
    def __init__(self,d,reference,ids,seed):
        self.d=d
        self.ix=np.flatnonzero((d>1e-5)&(reference>1e-5).all(0))
        if len(self.ix)<32:raise ValueError('few eligible tasks')
        ix=self.ix
        z=np.log(reference[:,ix]/d[ix])
        self.mu=np.median(z,axis=0)
        self.sd=np.maximum(.003,1.4826*np.median(np.abs(z-self.mu),axis=0))
        self.edges=ids[ix,2]
        self.anchor=np.argmin(np.max(abs(z),axis=0))
        self.rank=np.abs(self.mu)/np.sqrt(self.sd**2+.012**2)
        self.rng=np.random.default_rng(seed)
        self.random=self.rng.permutation(len(ix))
        self.chosen=self.order(32)
        self.alt=self.order(32,False)
    def order(self,k,alternate=True):
        seq=[];seen=set()
        order=np.argsort(-self.rank,kind='stable')
        for step in range(k):
            direction=1 if step%2 else -1
            for prefer in [2,1,0]:
                item=next((j for j in order if j!=self.anchor and j not in seq
                    and (not prefer or self.edges[j] not in seen)
                    and (prefer<2 or not alternate or self.mu[j]*direction>0)),None)
                if item is not None:break
            seq.append(item);seen.add(self.edges[item])
        return np.asarray(seq)
    def make(self,b,policy,ask):
        m=0 if policy in ('boundary','open','scan') else min(6,b//2)
        left,right=-.5,.5
        ix=[];x=[];bits=[]
        def probe(j,h):
            v=self.ix[j]
            bit=bool(ask(int(v),float(self.d[v]*np.exp(h))))
            ix.append(j);x.append(h);bits.append(bit)
            return bit
        for _ in range(m):
            mid=.5*(left+right)
            if probe(self.anchor,mid):left=mid
            else:right=mid
        theta=.5*(left+right)
        order=self.random if policy=='random' else self.alt if policy=='oneway' else self.chosen
        for k,j in enumerate(order[:b-m]):
            if policy=='scan':h=-.5+(k+.5)/b
            elif policy in ('boundary','anchor'):h=theta+(-1)**k*.006
            else:h=theta+.65*self.mu[j]
            probe(j,h)
        assert len(ix)==b
        return np.asarray(ix),np.asarray(x),np.asarray(bits),m
    def scores(self,panel):
        ix,x,bits,m=panel
        # Profile the nuisance scale with a discrete integration rule.
        grid=np.linspace(-.5,.5,161)
        eps=.006
        def likelihood(frac):
            q=(grid[None,:]+frac*self.mu[ix,None]-x[:,None])/(self.sd[ix,None]*max(.12,frac**.5))
            p=eps+(1-2*eps)*ndtr(q)
            return logsumexp(np.log(np.where(bits[:,None],p,1-p)).sum(0))
        ll=logsumexp([likelihood(t) for t in (0,.25,.5,.75)])-np.log(4)-likelihood(1.)
        co=self.mu[ix[m:]]
        hit=np.mean(bits[m:]==(co<0))
        # A query made outside the nuisance interval can never be a legal cut.
        cuts=np.unique(np.r_[-.5,x[(x>=-.5)&(x<=.5)],.5])[:,None]
        err=((bits&(cuts<x))|(~bits&(cuts>x))).sum(1).min()
        return dict(evidence=float(ll),contrast=float(hit),profile=-int(err))
def check_design():
    n=100
    y=np.ones(n);ids=np.tile(np.arange(n)[:,None],(1,3))
    ref=np.exp(np.tile(np.linspace(-.25,.25,n),(12,1)))
    d=Design(y,ref,ids,129)
    for scale in [-.499,-.12,0,.32,.49]:
        a=d.make(16,'paired',lambda j,t:np.exp(scale)*y[j]>t)
        b=d.make(16,'paired',lambda j,t:np.exp(scale)*ref[0,j]>t)
        sa,sb=d.scores(a),d.scores(b)
        assert sa['profile']==0 and sa['evidence']>sb['evidence'] and sa['contrast']==1 and sb['contrast']==0
        assert len(set(d.edges[a[0][6:]]))==10
    try:Design(y,ref*0,ids,9)
    except ValueError:pass
    else:raise AssertionError("no common alternative")
    return 'five synthetic scales, two opposing profiles, no-common negative, budget and distinct-edge controls'
