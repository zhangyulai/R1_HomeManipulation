"""Development-only evaluation of visibility after a physical panorama."""
import numpy as np, sys
from unittest.mock import patch
from .house import path,setup,read_json,release,write,clean
from v54 import cold, lock
from tasks.state_machine import Fault
from controllers.locomotion import rot
class Look(cold.Empty):
    def explore(self):
        self.s.begin('EXPLORE')
        self.panorama()
        raise Fault("end visibility probe")
def one(c):
    with patch.multiple(cold,setup=setup,Empty=Look):
        t=cold.create(c,lock.NET)
        r=t.run()
    x,y,a=c['pose']
    def point(p):
        return np.round(rot(a)@p+[x,y],2).tolist()
    g=t.nav.grid
    data=dict(case=c, desks=g.desks,track=g.track,reason=r["reason"])
    write(path('probe_'+str(c['key'])),clean(data))
    summary=(c['key'],np.round([x,y],1).tolist(),[(d['kind'][0],point(d['desk'][:2]),round((a+d['yaw']+np.pi)%(2*np.pi)-np.pi,1)) for d in g.desks],[point(q[1:]) for q in g.track[:5]],r['reason'])
    del t;release()
    return summary

if __name__=='__main__':
    data=read_json(path('development'))
    lock.execute([(c,) for c in data[:int(sys.argv[1])]],2,one)
