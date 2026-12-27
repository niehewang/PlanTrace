"""Exact arbitrary-tie Hamming distance for one anchor and a fixed offset suffix."""
import numpy as np

def bounds(u,m):
    h=.5/2**m
    return np.maximum(-np.maximum(u,0)-h,-1+h),np.minimum(-np.minimum(u,0)+h,1-h)

def cuts(x,u,m):
    lo,hi=bounds(u,m)
    return np.concatenate([lo[:,None],hi[:,None],np.clip(x,lo[:,None],hi[:,None])],axis=1)

def distance(z,u,s,m,weight):
    # Each row is an independent reference. For the two anchor shifts
    # weight*u and u, their extremal prefix can always be chosen identical.
    x=s[None,:]-weight*z
    y=s[None,:]-z
    a=cuts(x,weight*u,m)
    b=cuts(y,u,m)
    # An interior point cannot remove more conflicts than one of its endpoints.
    left=np.sign(a[:,:,None]-x[:,None,:]).astype('int8')
    right=np.sign(b[:,:,None]-y[:,None,:]).astype('int8')
    return ((left[:,:,None,:]*right[:,None,:,:])<0).sum(-1).min((1,2))

def evaluate(d,B,local,offset,flags,standard_flags):
    from benchmark_panels import _menu
    m=min(6,B//2)
    n=B-m
    z=np.log(d.reference[:,d.ix]/d.d[d.ix])
    pos=d.chosen[:n]
    inv=np.full(len(d.d),-1,int);inv[d.ix]=np.arange(len(d.ix))
    static=inv[_menu(d,m)[-1]]
    paired=np.repeat(static[:n//2],2)
    signs=(-1.)**np.arange(n//2)
    shifts=np.column_stack((signs,-signs)).ravel()*(.006+.5/2**m)
    vals={'Proposed':(pos,.65*d.mu[pos],standard_flags),
          'Greedy':(local,offset,flags),
          'IPGuard':(static[:n],(-1.)**np.arange(n)*.006,None),
          'ModelDiff':(paired,shifts,None)}
    records={}
    for key,(j,s,lower) in vals.items():
        dist=np.stack([distance(z[:,j],z[:,d.anchor],s,m,w) for w in [0,.25,.50,.75]])
        if lower is not None:assert (dist>=lower.sum(2)).all()
        records[key]=dist
    return records

def tests():
    # Dyadic numbers, both choices at all exact ties. Enumerate complete
    # response strings independently to check the extremal-prefix theorem.
    from itertools import product
    def responses(z,u,s,m):
        thresholds=list(np.linspace(-.5,.5,2**m+1)[1:-1]-u)
        for center in -.5+(np.arange(2**m)+.5)/2**m:
            thresholds.extend(center+s-z)
        points=np.unique(np.clip([-.5,.5,*thresholds],-.5,.5))
        words=set()
        def bit(x):return [1] if x>0 else [0] if x<0 else [0,1]
        def branch(a,l,r,prefix):
            mid=(l+r)/2
            if len(prefix)==m:
                for p in product(*(bit(x) for x in a+z-mid-s)):words.add(prefix+tuple(p))
            else:
                for b in bit(a+u-mid):
                    branch(a,mid if b else l,r if b else mid,prefix+(b,))
        for a in np.r_[points,(points[1:]+points[:-1])/2]:
            branch(a,-.5,.5,())
        return np.asarray(sorted(words))
    rng=np.random.default_rng(1041)
    for m in [1,2,3]:
        for u in [-2,-.75,-.25,0,.25,.75,2]:
            for w in [0,.25,.5,.75]:
                for _ in range(3):
                    z=rng.integers(-8,9,4)/8
                    s=rng.integers(-4,5,4)/8
                    a=responses(z,u,s,m);b=responses(w*z,w*u,s,m)
                    expected=(a[:,None,:]!=b[None,:,:]).sum(2).min()
                    actual=distance(z[None,:],np.array([u]),s,m,w)[0]
                    assert expected==actual,(m,w,z,u,s,expected,actual)
    return '252 anchor trees with saturated endpoints, ties and varying offsets'
if __name__=='__main__':print(tests())
