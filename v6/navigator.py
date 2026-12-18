"""Search and traffic staging from local, measured 3-D points only."""
from unittest.mock import patch
from scipy.ndimage import distance_transform_edt
import numpy as np
from tasks.state_machine import Fault
from v54.cold import Empty
from v54 import recenter_policy
from v52.mission import Mission as Transit
from v5.navigation import unit,across,norm,bearing
from whole_table.motion import angle

class Scout(Empty):
    transfer=Transit.transfer
    def __init__(self,*a,**kw):
        super().__init__(*a,**kw)
        self.transfers=[]
        self.s.limits.update(EXPLORE=510., NAV_SOURCE=215., YIELD=204., NAV_GOAL=325.)
        recenter_policy.install(self)

    def estimate(self):
        n=self.nav
        sources=self.sources()
        goals=n.target("goal")
        pts=np.array(n.grid.track)
        if not sources and not goals:return
        if len(pts)==0 and (not sources or not goals):return
        if sources:
            c=np.mean([d['desk'][:2] for d in sources],axis=0)
            forward=n.corridor()
            if forward is None:return
            sign=1
        else:
            c=np.array(goals[-1]['desk'][:2])
            forward=across(unit(goals[-1]['yaw']))
            sign=-1
        if not len(pts):return
        xy=pts[:,1:]
        mean=np.median(xy,axis=0)
        if len(xy)>1:
            _,s,v=np.linalg.svd(xy-xy.mean(axis=0),full_matrices=False)
            if s[0]>.068 and abs(v[-1]@forward)>.88 and s[1]<.13*s[0]:
                forward=v[-1]
        if sign*(forward@(mean-c))<0:forward=-forward
        right=-across(forward)
        line=np.median(xy@forward)
        # Room convention: the accessible long edge of each preparation
        # counter is on the left when looking toward cross traffic.
        for d in sources+goals:
            if unit(d['yaw'])@right<0:d['yaw']=angle(d['yaw']+np.pi)
        if sources:
            lead=max(sources,key=lambda d:forward@d['desk'][:2])
            x=right@(lead['desk'][:2]-unit(lead['yaw'])*(.5*lead['desk'][3]+.70))
        else:
            x=right@goals[-1]['desk'][:2]+.33
        landing=(right@max(goals,key=lambda d:d['quality'])['desk'][:2] if goals else x)
        self.band=dict(normal=forward.tolist(),line=float(line),span=[float(min(xy@right)),float(max(xy@right))],samples=len(xy))
        return forward,right,line,x,landing

    def shift(self,focus):
        # Translate existing measurements by integral cell offsets. No
        # change to odometry or to any point in the local planning frame.
        g=self.nav.grid
        delta=np.rint(np.clip(focus,-4.,4.)/g.resolution).astype(int)
        if np.max(abs(delta))<12:return
        def shift(a):
            b=np.roll(a,(-delta[1],-delta[0]),axis=(0,1))
            for axis,k in enumerate(delta[::-1]):
                if k: b.swapaxes(axis,0)[slice(-k,None) if k>0 else slice(0,-k)]=0
            return b
        g.static=shift(g.static)
        g.votes=shift(g.votes)
        g.snapshots=[(t,shift(a),p) for t,a,p in g.snapshots]
        g.origin=g.origin+delta*g.resolution
        g.distance=distance_transform_edt(g.static!=2)*g.resolution
        self.actions.append(dict(kind="recenter",cells=delta.tolist(),t=self.r.d.time))

    def explore(self):
        w,n=self.walker,self.nav
        self.s.begin('EXPLORE')
        self.panorama()
        for i in range(4):
            if self.estimate() is not None:break
            if i==0:
                for k in range(4):
                    n.turn(w.at[2]+np.pi/2)
                    self.adjust(0,-.135,'frontier')
            else:
                self.expand()
        params=self.estimate()
        if params is None:raise Fault('unconfirmed traffic or furniture after search')
        f,u,line,x,landing=params
        self.shift((line-.85)*f+x*u)
        self.actions.append(dict(kind='oriented',t=self.r.d.time,band=self.band,x=x,landing=landing,at=w.at.tolist()))
        n.log('oriented',f,u,line,x,landing)
        delta=float(w.at[:2]@f-line)
        lateral=float(w.at[:2]@u-x)
        # At a side entrance first establish a braking margin to the band.
        # No waiting in the actual sweep. The trajectory is observed again
        # before any crossing is authorized.
        if delta>0:
            candidates=[]
            for y in [.82,.75,.91,.69]:
                for off in np.arange(-.39,.40,.065):
                    pt=(landing+off)*u+(line+y)*f
                    gap=n.grid.clearance(pt)
                    if gap>=.36:candidates.append((min(.54,gap)-abs(off)*.4-abs(y-.84)*.5,pt))
            if not candidates:raise Fault('return staging blocked')
            stage=max(candidates,key=lambda a:a[0])[1]
            self.transfer(stage,f,line)
            yaw=bearing(-f)
            n.turn(yaw)
            self.scan('look_across')
            params=self.estimate()
            if params is not None:
                f,u,line,x,_=params
                yaw=bearing(-f)
            n.crossing(np.r_[x*u+(line-1.02)*f,yaw],yaw)
            self.transfers.append(dict(t=self.r.d.time,kind='empty_return',at=w.at.tolist()))
            self.scan('return_scan')
        elif lateral>.46 or lateral<-1.40 or delta>-.64:
            choices=[]
            for d in np.arange(.92,1.42,.055):
                for offset in np.arange(-.54,.37,.055):
                    pt=(x+offset)*u+(line-d)*f
                    gap=n.grid.clearance(pt)
                    if gap>.395:choices.append((min(.58,gap)-.31*abs(offset+.16)-.21*abs(d-1.12),pt))
            if not choices:raise Fault('no observed approach')
            self.transfer(max(choices,key=lambda x:x[0])[1],-f,-line)
        if delta>0 or lateral>.46 or lateral<-1.4 or len(self.sources())<2:
            self.panorama()
            self.estimate()
        if not self.sources():raise Fault('worktops not observed')
        # Drop obsolete velocity estimates; retain geometric observations.
        n.grid.track[:]=n.grid.track[-6:]
        self.finish('live survey of preparation counters and traffic')
