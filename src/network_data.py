"""Read TNTP network and assignment files by directed arc, preserving metadata."""
from pathlib import Path
import re, json, hashlib
import numpy as np
ROOT=Path(__file__).resolve().parents[1]
def verify_file(p):
    manifest=json.loads((ROOT/'data/manifest.json').read_text())
    entry=next(e for e in manifest if e['path']==p.relative_to(ROOT/'data').as_posix())
    raw=p.read_bytes()
    if hashlib.sha256(raw).hexdigest()!=entry['sha256']:raise ValueError(p)
    return raw.decode('utf-8-sig',errors='strict')
def read_city(city):
    folder=ROOT/'data'/city
    net,flow=[verify_file(next(folder.glob('*_'+k+'.tntp'))) for k in ('net','flow')]
    def metadata(field):return int(re.search('<'+field+r'>\s*(\d+)',net).group(1))
    def records(s):
        for line in s.splitlines():
            t=line.strip().split(';')[0].split()
            if t and t[0].isdigit():yield [float(x) for x in t]
    edges=np.array(list(records(net)))
    flows=np.array(list(records(flow)))
    if len(edges)!=metadata('NUMBER OF LINKS'):raise ValueError("edge count")
    def keys(a):return [tuple(x) for x in a[:,:2].astype(int)]
    if keys(edges)!=keys(flows):
        if len(set(keys(flows)))!=len(flows) or len(flows)!=len(edges):raise ValueError('ambiguous flow keys')
        index={k:i for i,k in enumerate(keys(flows))}
        flows=flows[[index[k] for k in keys(edges)]]
    assert np.array_equal(edges[:,:2],flows[:,:2])
    return metadata('NUMBER OF NODES'),metadata('FIRST THRU NODE'),edges,flows
