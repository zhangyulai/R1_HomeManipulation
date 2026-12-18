"""Freeze a two-shelf request schedule before any integration."""
import numpy as np
from v53.ten import ORDER,prep
from scripts.safety import inside,guard
from scripts.check_media import read_json,require,digest
from tasks.tabletop_cli import write
import re

RANDOM = 160653
LAYOUT = 8510

def paths(name):
    require(re.fullmatch('[a-z][a-z0-9]{0,16}',name),'bad name')
    return tuple(inside('outputs/'+folder+'/v6_relay_'+name+ext) for folder,ext in [('reports','.json'),('traces','.npz')])

def protocol():
    rng=np.random.default_rng(RANDOM)
    permutations=[rng.permutation(ORDER).tolist() for _ in range(2)]
    transfers=[]
    for p in permutations:
        for i in (0,2,4):
            batch=p[i:i+2]
            transfers.extend(batch+batch[::-1])
    return dict(seed=LAYOUT,random=RANDOM,initial_items=ORDER,pose=prep(LAYOUT,0).tolist(),permutations=permutations,transfers=transfers,
          reverse=[transfers[:i].count(x)%2==1 for i,x in enumerate(transfers)],
          scope='Two seeded random permutations. Send two distinct items then retrieve them last-in first-out. The odd fifth goes alone. No reset. Familiar physical apartment 8510, stored RGB-D map, passive moving chair.',
          thresholds=dict(lift_m=.08,hold_s=5,loaded_m=3,standing_s=3,placement_mm=30,closure_gaps=0,release_gaps=0),code=digest("v6/relay_plan.py"))

def locked():
    path=paths('plan')[0]
    if not path.exists():
        write(path,protocol())
    doc=read_json(path)
    require(doc==protocol(),'plan changed')
    return doc

if __name__=='__main__':
    guard()
    print(locked())
