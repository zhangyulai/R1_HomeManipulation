"""Shared residential collision layout. Static proxies keep task state size invariant."""
from pathlib import Path
from xml.etree import ElementTree as E
import math
import yaml
import os
ROOT=Path(__file__).resolve().parents[1]

def local(path):
    if '..' in Path(path).parts: raise ValueError(path)
    p=ROOT/path
    if Path.cwd()!=ROOT or ROOT.name!='R1_HomeManipulation' or not p.resolve().is_relative_to(ROOT) or p.resolve()!=p or (p.is_file() and p.stat().st_nlink != 1):raise ValueError(path)
    return p

def config():
    return yaml.safe_load(local('configs/scene.yaml').read_text())

def fmt(x):return ' '.join(f'{v:.9g}' for v in x)

def rot(degrees):
    a=math.radians(degrees)/2
    return fmt((math.cos(a),0.,0.,math.sin(a)))

def dining_chairs(c):
    dx,dy=c['dining_center']
    for y,angle in ((dy-.805,180),(dy+.805,0)):
        for x in (dx-.69,dx,dx+.69):yield (x,y,angle)

def proxies(c):
    """Yield object, centre and full size. Geometries are identical in both environments."""
    a,b=c['x_limits'];u,v=c['y_limits'];h=c['height']
    for side,x in (('west',a-.055),('east',b+.055)):
        yield side,(x,(v+u)/2,h/2),(.11,v-u,h)
    for side,y in (('south',u-.055),('north',v+.055)):
        yield side,((a+b)/2,y,h/2),(b-a,.11,h)
    yield 'kitchen_run',(4.63,-.6,.46),(.74,5.52,.92)
    yield 'fridge',(4.53,c['kitchen']['fridge_y'],.95),(.92,.94,1.90)
    yield 'island',(2.94,-.04,.46),(.86,2.24,.92)
    yield 'tv_wall',(3.66,2.14,1.60),(2.68,.14,3.20)
    yield 'sofa',(*c['living']['sofa_center'],.395),(2.95,1.04,.79)
    yield 'coffee',(*c['living']['coffee_center'],.232),(1.235,1.235,.464)
    yield 'tv',(*c['living']['screen_center'],.345),(2.44,.52,.69)
    yield 'armchair',(1.43,4.17,.50),(1.02,1.,1.0)
    yield 'library_wall',(-2.16,3.00,1.60),(.12,2.84,3.20)
    yield 'library_shelf',(-2.4,2.99,1.14),(.36,2.50,2.28)
    yield 'library_inner',(-3.58,1.65,1.60),(2.44,.14,3.20)
    yield 'study_table',(-3.59,5.68,.375),(1.60,.68,.75)
    yield 'study_chair',(-3.52,5.05,.49),(.46,.58,.98)
    yield 'entry_shelf',(-3.53,1.31,.34),(2.44,.52,.68)
    yield 'entry_partition',(-3.82,-.64,1.60),(1.96,.12,3.20)
    yield 'plant_l',(-1.9,4.91,.71),(.42,.42,1.42)
    yield 'plant_r',(4.55,3.12,.71),(.42,.42,1.42)
    yield 'plant_h',(-4.33,-1.18,.63),(.41,.41,1.26)
    x,y=c['dining_center']
    yield 'dining',(x,y,.731),(2.24,1.04,.048)
    for i,sx in enumerate((-1,1)):
        for j,sy in enumerate((-1,1)):
            yield f'dining_leg{i}_{j}',(x+.96*sx,y+.38*sy,.3535),(.082,.082,.707)
    for i,(x,y,a) in enumerate(dining_chairs(c)):
        yield f'chair{i}_base',(x,y,.229),(.434,.53,.458)
        yield f'chair{i}_back',(x,y+(.236 if a==0 else -.236),.715),(.434,.1,.51)

def add_house(root,full=True):
    c=config()
    w=root.find('worldbody')
    for name,p,size in proxies(c):
        E.SubElement(w,'geom',name='home_'+name,type='box',pos=fmt(p),
          size=fmt([d*.5 for d in size]),group='3',contype='1',conaffinity='1',
          rgba='0 0 0 0',friction='.8 .005 .0001',solref='.006 1')
    if full:
        from simulation.home_visuals import dress
        dress(root,c)
    return root
