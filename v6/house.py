"""Apartment construction. Only the reset, independent scorer and film renderer import this."""
from contextlib import contextmanager
from unittest.mock import patch
import math
import numpy as np
from simulation.home_visuals import Flat
from simulation.house import fmt
from v5 import rooms
from v51 import rooms as catalogue
from dataclasses import replace
from v54.homes import release
from scripts.safety import inside
from scripts.check_media import digest, read_json, require
from tasks.tabletop_cli import write
from v51.survey import clean
from autonomy.benchmark import digest as canonical

# Dimensions measured to inside faces. The common circulation and worktable
# sizes are retained. Each wing has its own envelope and independent returns.
# W(est) depths: dining, vestibule, reading room. East lounge edge, north edge.
PROGRAMS = [
 ('深窗书屋', 3.82,2.52,4.68,4.52,6.32, .78,1.80,0),
 ('横厅小筑', 4.66,3.45,3.30,4.92,5.97, .36,1.54,1),
 ('西侧内院', 4.38,2.07,4.55,4.35,6.62, .96,1.36,0),
 ('折角客厅', 4.08,3.98,3.53,3.97,6.57, .26,1.84,1),
 ('双凹玄关', 4.56,2.86,4.07,4.86,6.13, .98,1.86,0),
 ('窄面长厅', 3.65,3.42,3.15,4.03,6.61, .43,1.52,1),
 ('错层窗湾', 4.64,3.69,4.66,4.76,6.56, .26,1.36,0),
 ('东南转厅', 3.83,2.26,3.61,4.30,6.49, .90,1.61,1),
 ('横向书廊', 4.19,3.00,4.70,4.65,6.05, .63,1.62,0),
 ('收进式书房', 4.63,3.19,3.05,4.44,6.46, .28,1.35,1),
]

def describe(i,nonce):
    name,d,e,s,l,n,u,v,axis=PROGRAMS[i]
    rng=np.random.default_rng([nonce,i,601])
    d,e,s,l,n=np.array([d,e,s,l,n])+rng.uniform(-.038,.038,5)
    h=float(rng.uniform(2.20,2.45))
    neck=float(rng.uniform(1.41,1.85))
    # Nonrectangular outer perimeter, with recessed entrance, reading wing,
    # living bay and a continuous galley in the south-east.
    outline=[(-d,-3.5),(5,-3.5),(5,h),(l,h),(l,n),(-s,n),(-s,v+1.2),(-neck,v+1.2),(-neck,u+1.15),(-e,u+1.15),(-e,-.62),(-d,-.62)]
    # Keep a full-width view through the traffic lane.
    outline[7]=(-max(2.10,neck+.59),v+1.2)
    outline[8]=(outline[7][0],u+1.15)
    if abs(e+outline[7][0])<.15: outline[7]=(-e,v+1.2);outline[8]=(-e,u+1.15)
    return clean(dict(index=i,name=name,outline=outline,d=d,e=e,s=s,l=l,n=n,axis=axis,h=h,nonce=nonce,
         paint=['sage','clay','ocean','almond','oak'][i%5],dining_yaw=[0,90,-5,0,90,0,90,4,0,90][i],desk_turn=s>3.8))

def dress(a,ap):
    w=a.w
    def remove(g):
        if g in list(w): w.remove(g)
    for g in list(w):
        if g.get('name','').removeprefix('home_') in ('west','east','north','south','entry_shelf','entry_partition','library_wall','library_shelf','library_inner','plant_l','plant_r','plant_h','armchair','tv','tv_wall','island'):
            remove(g)
    start=len(w)
    original_shell(a,None)
    seen=False
    for g in list(w)[start:]:
        if g.get('material')=='home_plaster':seen=True
        if seen and not g.get('material','').startswith('home_city_'):remove(g)
    coords=np.array(ap['outline'])
    for j,(p,q) in enumerate(zip(coords,np.roll(coords,-1,axis=0))):
        delta=q-p
        dist=np.linalg.norm(delta)
        if dist<.001:continue
        t=delta/dist
        facing=np.array([-t[1],t[0]])
        angle=np.degrees(math.atan2(*t[::-1]))
        def part(x,r,z,b,h,thick,mat):
            return a.box([*(p+t*x+facing*r),z],[b,thick,h],mat,yaw=angle)
        wall=part(dist/2,-.055,1.60,dist+.11,3.20,.11,'plaster')
        wall.attrib.update(name='outer_'+str(j),contype='1',conaffinity='1',friction='.8 .005 .0001',solref='.006 1')
        if j==4:
            # The visual windows remain open to sunlight. The pane and its
            # rail are solid in dynamics; no invisible shortcut to the city.
            wall.attrib.update(group='3',rgba='0 0 0 0')
            wall.attrib.pop('material')
            for z,d,m in [(.12,.24,'stone'),(2.94,.52,'cream'),(.27,.036,'walnut'),(2.68,.04,'walnut')]:
                part(dist/2,-.02,z,dist,d,.14,m)
            for x in np.linspace(0,dist,8):
                part(x,-.01,1.52,.056,2.45,.075,'metal')
            for x in (.40,dist*.4,dist-.46):
                a.g('mesh',(* (p+x*t+.164*facing),.033),'flax',mesh='home_drapery')
        else:
            part(dist/2,.004,.042,dist,.084,.018,'trim')
            if j in [5,11] and dist>.5:
                part(dist/2,.003,1.61,dist-.06,2.98,.01,ap['paint'])
            if j==9:
                for z,width,depth,thick,mat in [(1.12,1.07,.011,.028,'walnut'),(1.09,.99,.036,.026,'oak'),(1.05,.04,.070,.048,'brass')]:
                    part(dist*.62 if width<.1 else dist/2,depth,z,width,2*z if width>.1 else .29,thick,mat)
    # Veneered return at the dining threshold, with an independently
    # varying clear opening. A physical panel, not a navigation mask.
    length=ap['d']-ap['e']
    if length>.36:
        rooms._partition(w,120,(-ap['d']+length*.5,-.689,length-.025,0,2.92,ap['paint']))

original_shell=Flat.shell
original_dining=Flat.dining
original_lounge=Flat.lounge
original_kitchen=Flat.kitchen

def fixtures(a,c,p):
    w=a.w
    def named(*names):
        return [w.find("geom[@name='home_"+key+"']") for key in names]
    def find(nodes,mat,z=None):
        return next(i for i,g in enumerate(nodes) if g.get('material')=='home_'+mat and (z is None or abs(rooms._point(g)[2]-z)<.001))
    def cut(nodes):
        for g in nodes:w.remove(g)
    n=len(w)
    original_kitchen(a,c)
    kitchen=list(w)[n:]
    # Open galley: appliances stay on the service wall, no centre island.
    cut(kitchen[find(kitchen,'oak',.45):find(kitchen,'brown',1.58)])
    n=len(w)
    original_dining(a,c)
    d=list(w)[n:]
    art=find(d,'brown',1.65)
    plant=find(d,'piece_plant_a_0')
    cut(d[plant:])
    table=[g for g in w if g.get('name','').startswith(('home_dining','home_chair'))]
    loc=-p['d']+1.28
    rooms._move(d[:art]+table+[w.find("light[@name='home_spot0']")],(-1.95,-2.1),(loc,-2.09,p['dining_yaw']))
    rooms._move(d[art:plant],(-1.95,-2.1),(loc,-2.1,0))
    n=len(w)
    original_lounge(a,c)
    f=list(w)[n:]
    sofa=find(f,'walnut',.122)
    coffee=find(f,'piece_coffee_table_0')
    end=find(f,'piece_armchair_0')
    desk=find(f,'oak',.732)
    books=find(f,'walnut',1.149)
    vase=find(f,'piece_vase_b_0'); tv=find(f,'piece_console_0'); cut(f[end:vase]+f[tv:desk]+f[books:])
    # Seats face the centre of the bay. Wall-backed to avoid floating
    # furniture and keep the entrance clear in both room orientations.
    left=p['desk_turn']
    rota=-90 if left else 0
    station=(-p['s']+.405,p['n']-1.24,90) if left else (-p['s']+1.04,p['n']-.456,0)
    rooms._move(f[desk:books]+named('study_table','study_chair'),(-3.59,5.68),station)
    cx=p['l']-1.70
    cy=p['n']-1.96
    if p['axis']:
        sofa_pose=(p['l']-.584,cy,-90)
        coffee_pose=(p['l']-1.963,cy,0)
        rug_pose=(p['l']-1.67,cy,90)
    else:
        sofa_pose=(cx,p['n']-.575,0)
        coffee_pose=(cx,p['n']-1.96,0)
        rug_pose=(cx,p['n']-1.68,0)
    rooms._move(f[:sofa]+[w.find("light[@name='home_spot3']")],(2.8,4.19),rug_pose)
    rooms._move(f[sofa:coffee]+named('sofa'),(2.95,5.58),sofa_pose)
    rooms._move(f[coffee:end]+named('coffee'),(2.82,4.16),coffee_pose)
    # Art at the outer bay wall, opposite the reading corner.
    a.art(p['l']-.012,p['n']-1.8,1.66,.99,1.18,'W')
    a.art(-p['s']+.017,p['n']-1.63,1.81,.96,1.26,'E')
    a.art(-p['e']+.014,.03,1.52,.68,.98,'E')
    if p['index'] in (0,2,3,5,6,8):
        length=p['l']-2.05-(p['index']%3)*.24
        rooms._partition(w,127,(p['l']-length/2-.022,p['h']+.066,length-.045,0,1.2+.38*(p['index']%4),p['paint']))

@contextmanager
def setup(plan):
    p=replace(catalogue.PLANS[0],name=plan['name'])
    with patch.object(catalogue,'PLANS',(p,)),patch.object(rooms,'arrange',lambda root,seed:None),patch.multiple(Flat,shell=lambda a,c:dress(a,plan),kitchen=lambda a,c:fixtures(a,c,plan),dining=lambda a,c:None,lounge=lambda a,c:None):
        yield

def path(key):
    return inside("outputs/reports/v6_"+key+".json")

def folder(key):
    return inside("outputs/maps/v6_"+key)

if __name__=='__main__':
    from v5.test_rooms import links
    for i in range(10):
        try:
            with setup(describe(i,10)):
                m=catalogue.model(9600+i,['can'])
                print(i,links(m,9600+i))
                del m
        except Exception as e:
            if not i:raise
            print(i,str(e))
        release()
