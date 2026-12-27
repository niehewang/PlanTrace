"""One-bit tests for cost-sensitive planning. Offline oracle and development fixtures."""
import numpy as np
from scipy.sparse import csr_matrix
from scipy.sparse.csgraph import dijkstra
from network_data import read_city

def city_inputs(city):
    n,first,E,F=read_city(city)
    mask=(E[:,:2]>=first).all(axis=1)
    e=E[mask];y=F[mask,3];u,v=e[:,:2].astype(int).T-1
    assert np.all(y>0) and len(set(zip(u,v)))==len(u)
    # No flows, post-assignment information, or edge IDs in the predictor.
    deg=np.bincount(u,minlength=n)
    inc=np.bincount(v,minlength=n)
    X=np.column_stack((e[:,[2,3,4,5,6,9]],deg[u],deg[v],inc[u],inc[v]))
    for q in [u,v]:
        for col in [2,4]:
            avg=np.bincount(q,weights=e[:,col],minlength=n)/np.maximum(1,np.bincount(q,minlength=n))
            X=np.column_stack((X,avg[u],avg[v]))
    return n,u,v,X,y

def alternatives(n,u,v,cost,s,targets):
    # Remove the start from all suffixes. Any positive-cost optimum is simple.
    ix=np.flatnonzero(u==s)
    keep=(v!=s)&(u!=s)
    G=csr_matrix((cost[keep],(u[keep],v[keep])),shape=(n,n))
    value=dijkstra(G,indices=v[ix],directed=True)[:,targets]+cost[ix,None]
    return ix,value

def catalog(n,u,v,seed,origins=18,goals=50):
    rng=np.random.default_rng(seed)
    pool=np.flatnonzero(np.bincount(u,minlength=n)>=2)
    pairs=[]
    for s in rng.choice(pool,min(origins,len(pool)),replace=False):
        available=np.setdiff1d(np.unique(v),[s])
        pairs.append((int(s),rng.choice(available,min(goals,len(available)),replace=False)))
    return pairs

def margins(n,u,v,cost,pairs,with_ids=False):
    delta=[]; labels=[]
    for s,targets in pairs:
        ix,q=alternatives(n,u,v,cost,s,targets)
        valid=np.isfinite(q).sum(axis=0)>=2
        q=q[:,valid]; ts=targets[valid]
        a=np.partition(q,1,axis=0)
        best=a[0]; runner=a[1]
        m=np.where(q==best,runner,best)-q
        ok=np.isfinite(q)
        delta.extend(m[ok])
        if with_ids:
            i,j=np.nonzero(ok)
            labels.extend(zip(np.full(len(i),s),ts[j],ix[i]))
    out=np.array(delta)
    return (out,np.array(labels)) if with_ids else out

def compatible_errors(answers,x):
    """Minimum number of bit changes for one global log scale; all x in [-.5,.5]."""
    a=np.atleast_2d(answers).astype(int)
    if np.any(np.abs(x)>.5+1e-12):raise ValueError("outside scale interval")
    # For each possible cut x_j, both values legal at equality. Endpoints included.
    cuts=np.unique(np.r_[-.5,x,.5])[:,None]
    return ((1-a)@(cuts>x).T+a@(cuts<x).T).min(1)

def self_test():
    import networkx as nx
    n=6
    u=np.array([0,0,1,1,2,3,4,2]);v=np.array([1,2,0,3,3,4,1,5])
    c=np.array([1.,3.,.05,1.,3.,2.,1.,3.])
    delta,ids=margins(n,u,v,c,[(0,np.array([1,2,3,4,5]))],True)
    assert len(ids)==6 and len(set(map(tuple,ids)))==6
    for (s,t,e),gap in zip(ids,delta):
        for price in [0,0.1,4,4.01,20]:
            G=nx.DiGraph()
            G.add_weighted_edges_from((i,j,w+price*(h==e)) for h,(i,j,w) in enumerate(zip(u,v,c)))
            paths=list(nx.all_shortest_paths(G,s,t,weight='weight'))
            ans={p[1]==v[e] for p in paths}
            assert ans==({False,True} if price==gap else {price<gap}),(price,gap,ans)
    assert np.allclose(margins(n,u,v,c*3,[(0,np.array([1,2,3,4,5]))]),3*delta)
    assert compatible_errors([[1,1,0],[0,1,1],[0,0,0]],np.array([-.3,0,.3])).tolist()==[0,1,0]
    assert compatible_errors([[0,1]],np.array([0.,0.]))[0]==0
    try:compatible_errors([[0]],np.array([.51]))
    except ValueError:pass
    else:raise AssertionError('invalid scale not rejected')
    # Exhaustive Hamming comparison on all 32 signatures, independent enumeration.
    import itertools
    z=np.array([-.3,-.1,.1,.2,.4])
    for bits in itertools.product([False,True],repeat=5):
        expect=min(sum(a!=b for a,b in zip(bits,[True]*j+[False]*(5-j))) for j in range(6))
        assert compatible_errors([bits],z)[0]==expect
    return '30 independent graph tests incl. return loop and exact tie; 32 signatures; impossible, possible, equal threshold, invalid scale, monotone scaling and count controls'
if __name__=='__main__':print(self_test())
