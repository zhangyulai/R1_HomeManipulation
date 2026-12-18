"""Zero prior, one reset. Control sees neither placement nor initial pose."""
from unittest.mock import patch
import cv2,numpy as np
from v54 import cold,lock
from . import house
from .house import clean,path,read_json,write,require,release
from .navigator import Scout
from .pinch_install import attach

def build(c,net,archive=False,verbose=False):
    with patch.multiple(cold,setup=house.setup,Empty=Scout):
        t=attach(cold.create(c,net,archive,verbose))
    original=t.run
    def run():
        with patch.object(cold,'setup',house.setup):
            row=original()
        row.update(band=getattr(t,'band',None),transfers=t.transfers,finger_tests=t.finger_tests)
        return row
    t.run=run
    return t

def simulate(c,net,verbose=False,film=None):
    t=build(c,net,bool(film),verbose)
    if film:
        from .capture import capture
        row=capture(t,film)
    else:row=t.run()
    row.update(physical_success=row['success'],physical_reason=row['reason'])
    row['reason']=cold.assess(row)
    row['success']=row['reason'] is None
    return clean(row)

def dev(c,stage):
    name=path(stage+'_'+str(c['key']))
    if not name.exists():
        r=simulate(c,lock.NET,True)
        write(name,r)
        release()
    r=read_json(name)
    return c['key'],r['success'],r['reason'],r['duration_s'],r['collision'][:1],sum(len(q['missing']) for q in r['finger_tests'])
if __name__=='__main__':
    import sys
    data=read_json(path('development'))
    lock.execute([(data[int(i)],sys.argv[1]) for i in sys.argv[3:]],int(sys.argv[2]),dev)
