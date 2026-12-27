"""A daily two-run scheduling task for day-ahead electricity price forecasts."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
BASE=Path(__file__).resolve().parents[1]/'data'/'EPF'

def dataset(market):
    item=next(k for k in json.loads((BASE/'manifest.json').read_text()) if k['name']==market+'.csv')
    path=BASE/item['name']
    if hashlib.sha256(path.read_bytes()).hexdigest()!=item['sha256']:raise ValueError('file changed')
    a=pd.read_csv(path,index_col=0,parse_dates=True)
    if not (a.shape==(52416,3) and a.index.equals(pd.date_range(a.index[0],periods=52416,freq='h')) and
            np.isfinite(a.to_numpy()).all() and a.index[0].hour==0):raise ValueError('unexpected data layout')
    return a

def inputs(market):
    a=dataset(market)
    y=a.iloc[:,0].to_numpy().reshape(-1,24)
    days=a.index[::24]; ix=np.arange(7,len(y))
    calendar=np.column_stack([np.eye(7)[days.dayofweek],np.sin(2*np.pi*days.dayofyear/365.25),np.cos(2*np.pi*days.dayofyear/365.25)])
    X=np.column_stack([calendar[ix],*(y[ix-lag] for lag in (1,2,3,7))])
    return X,y[ix],ix,days[ix].to_numpy()

def schedules():
    # Two non-interruptible three-hour runs, at least one idle hour in between.
    return np.array([[int((i<=h<i+3) or (j<=h<j+3)) for h in range(24)]
                     for i in range(22) for j in range(i+4,22)],float)

PLANS=schedules()
def solve(cost):
    totals=cost@PLANS.T
    # One winner per day and slot, conditioned on taking or avoiding that slot.
    best=np.argmin(totals,axis=1)
    v=np.empty_like(cost,dtype=float)
    for h in range(24):
        active=PLANS[:,h].astype(bool)
        v[:,h]=totals[:,~active].min(1)-totals[:,active].min(1)
    return v.ravel(),best
def labels(days):
    return np.array([(d,h,d) for d in days for h in range(24)],int)
def self_test_schedule():
    from itertools import combinations
    # Independent feasibility check by runs of selected hours.
    legal=[]
    for ix in combinations(range(24),6):
        if [ix[k+1]-ix[k] for k in (0,1,3,4)]==[1]*4 and ix[3]-ix[2]>1:legal.append(ix)
    assert len(legal)==len(PLANS)==171
    assert set(legal)=={tuple(np.flatnonzero(p)) for p in PLANS}
    for row in (np.zeros(24),np.arange(24)-3,((np.arange(24)**2+4)%13)-8):
        d,i=solve(row[None,:])
        for h in range(24):
            for extra in (0,1,20,50):
                costs=[sum(row[list(z)])+extra*(h in z) for z in legal]
                seen={h in z for z,c in zip(legal,costs) if c==min(costs)}
                assert seen==({True,False} if d[h]==extra else {d[h]>extra})
    return '171 plans independently enumerated, 288 brute-force tests including negative prices and ties'
