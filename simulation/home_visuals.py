"""Native MJCF apartment. Materials and real furniture are packed in assets/.

Coordinates are in metres, the three art directions are charcoal, oak, and linen.
Detailed visual meshes never participate in contacts. Group 4 is the removable lid.
"""
import json
import math
from xml.etree import ElementTree as E
from functools import lru_cache
import numpy as np
from simulation.house import local, fmt, rot, dining_chairs


def rgba(hexcolor):
    return fmt([v/255 for v in bytes.fromhex(hexcolor)]+[1])


@lru_cache(128)
def upholstered(dim,rad,tile):
    """Sample bevels densely and broad faces sparsely. All UV distances use metres."""
    H=np.array(dim)*.5
    r=min(rad,min(H)*.8)
    B=H-r
    v,n,uv,f=[],[],[],[]
    for a in range(3):
        i,j=(a+1)%3,(a+2)%3
        grid=lambda d: np.array([-H[d],-B[d]-.56*r,-B[d],B[d],B[d]+.56*r,H[d]])
        us=grid(i);vs=grid(j)
        for sign in (-1,1):
            start=len(v)//3
            for row,y in enumerate(vs):
                for col,x in enumerate(us):
                    q=np.zeros(3)
                    q[a],q[i],q[j]=H[a]*sign,x,y
                    mid=np.clip(q,-B,B)
                    normal=q-mid
                    normal/=np.linalg.norm(normal)
                    n.extend(normal);v.extend(mid+r*normal)
                    uv.extend(((x+H[i])/tile,(y+H[j])/tile))
                    if row<5 and col<5:
                        idx=start+row*6+col
                        for t in ((idx,idx+1,idx+7),(idx,idx+7,idx+6)):f.extend(t[::sign])
    return dict(vertex=fmt(v),normal=fmt(n),texcoord=fmt(uv),face=fmt(f))


@lru_cache(1)
def drapery():
    """Gather a linen panel at the track and flare the hem."""
    v,n,uv,f=[],[],[],[]
    cols=96
    for j in range(10):
        h=j/9
        span=1.03-.25*h
        for i in range(cols+1):
            u=i/cols-.5
            t=2*math.pi*(7*u+.05*h*math.sin(10*u))
            a=.056+.011*math.cos(14*u)
            slope=-a*math.sin(t)*2*math.pi*7/span
            hem=.020*math.sin(6*math.pi*u)
            v.extend((u*span,a*math.cos(t),3.025*h+hem*(1-h)))
            n.extend((slope/math.hypot(1,slope),-1/math.hypot(1,slope),0))
            uv.extend((u*2.,h*4.3))
            if i<cols and j<9:
                k=j*(cols+1)+i
                f.extend((k,k+1,k+cols+2,k,k+cols+2,k+cols+1))
    return dict(vertex=fmt(v),normal=fmt(n),texcoord=fmt(uv),face=fmt(f))


class Flat:
    def __init__(self,root):
        self.root=root
        self.asset=root.find('asset')
        self.w=root.find('worldbody')
        self.data=json.loads(local('assets/furniture/library.json').read_text())
        self.used=set()
        self.materials=set()
        self.textures=set()
        self.shapes={}
        self.sky()
        for k,color in {
            'trim':'eee9df','stone':'e6e0d6','steel':'a6a9a5','inox':'c7cbc8','brass':'ae8651','metal':'373935',
            'black':'161918','walnut':'6a4329','maple':'ad7544','amber':'ca712a','red':'b93221','almond':'e1d1ac',
            'olive':'747e43','ink':'34464c','ocean':'3b6b6f','clay':'c8694e','blush':'f0c29d','lime':'91a64b',
            'cream':'fff8ef','white':'f6f8f2','leaf':'477b44','leaf2':'264e34','tv':'141e25','slate':'455862',
            'whiteware':'f5f0d8','berry':'6b4146','linen':'dfcbb3','coffee':'402411','night':'223039','sage':'637c72',
            'wheat':'eac580','brown':'392723','green':'1d4c42','charcoal':'262a2a','grid':'c8c3b7'}.items():
            self.mat(k,color,spec=.60 if k in ('steel','inox','brass','tv') else .075)
        self.mat('led','fff4cf',em=.95)
        self.mat('sunlit','fff1ca',em=.70)
        self.mat('leather','8e5033',spec=.19)
        self.mat('ceiling','fff9ef',em=.23)
        for k,tex,col in [('plaster','h3_plaster','fffbf4'),('oak','h3_oak_dark','ffffff'),('marble','h3_marble','faf7ee'),
                          ('rug','h3_rug','ffffff'),('cushion','h3_linen','ffefdd'),('couch','h3_linen','f1dfc8'),
                          ('flax','h3_linen','f8f1e8'),('onyx','h3_marble_blk','ffffff'),('limestone','h3_travertine','f0e7d7'),
                          ('craie','h3_linen','e7d7ba'),('teal','h3_linen','4d7f7c'),('kashmir','h3_linen','bb513b')]:
            self.mat(k,col,'textures/'+tex+'.png',em=.08 if k=='oak' else .03)
        self.mat('woodfloor','ffffff','textures/oak_day.png',spec=.06)
        self.mat('ink_tv','121d25',spec=.35)

    def sky(self):
        E.SubElement(self.asset,'texture',type='skybox',**{'file'+s:str(local('assets/textures/sky_file'+s+'.png')) for s in ['left','right','up','down','back','front']})
        for k in ['glass','limestone']:
            name='home_city_'+k
            E.SubElement(self.asset,'texture',name=name,type='cube',file=str(local(f'assets/textures/facade_{k}.png')),gridsize='3 4',gridlayout='.U..LFRB.D..')
            E.SubElement(self.asset,'material',name=name,texture=name,rgba='0.8 0.89 1 1',specular='.05',emission='.76')
    def mat(self,key,color,file=None,spec=.06,em=.01):
        if key in self.materials:return
        self.materials.add(key)
        kw={}
        if file:
            n='home_tex_'+file.split('/')[-1].split('.')[0]
            if n not in self.textures:
                E.SubElement(self.asset,'texture',type='2d',name=n,file=str(local('assets/'+file)))
                self.textures.add(n)
            kw['texture']=n
        E.SubElement(self.asset,'material',name='home_'+key,rgba=rgba(color),specular=str(spec),shininess='.35',emission=str(em),**kw)
    def g(self,kind,p,mat,d=None,group=2,**kw):
        if d is not None:kw['size']=fmt(d)
        if p is not None:kw['pos']=fmt(p)
        return E.SubElement(self.w,'geom',type=kind,material='home_'+mat,contype='0',conaffinity='0',group=str(group),**kw)
    def box(self,p,d,mat,yaw=0,r=0.,tile=1.,group=2):
        if r:
            key=(tuple(d),r,tile)
            if key not in self.shapes:
                tag='home_round_'+str(len(self.shapes))
                E.SubElement(self.asset,'mesh',name=tag,**upholstered(*key))
                self.shapes[key]=tag
            return self.g('mesh',p,mat,mesh=self.shapes[key],group=group,quat=rot(yaw))
        return self.g('box',p,mat,np.array(d)*.5,group=group,quat=rot(yaw))
    def cyl(self,p,r,h,mat):
        return self.g('cylinder',p,mat,(r,h*.5))
    def ell(self,p,r,mat):
        return self.g('ellipsoid',p,mat,r)
    def rod(self,p,q,r,mat):
        return self.g('cylinder',None,mat,(r,),fromto=fmt((*p,*q)))
    def obj(self,k,x,y,z=0,angle=0,s=1):
        """Place a calibrated NERV assembly on its supporting surface, not on its mesh COM."""
        item=self.data[k]
        theta=math.radians(angle)
        dx,dy,dz=np.array(item['center'])*s
        p=(x-dx*math.cos(theta)+dy*math.sin(theta),y-dy*math.cos(theta)-dx*math.sin(theta),z+.5*s*item['size'][2]-dz)
        for part in item['parts']:
            name=part['mesh'].split('.')[0]
            tag=f"home_{name}_{int(s*1000)}"
            if tag not in self.used:
                self.used.add(tag)
                E.SubElement(self.asset,'mesh',name=tag,file=str(local('assets/furniture/'+part['mesh'])),scale=fmt([s]*3),inertia='shell')
            mat='piece_'+name
            if k=='dining_chair':
                mat='leather'
            elif k=='rc_sink':
                mat='steel'
            elif k=='rc_fridge' and name not in ['rc_fridge_1','rc_fridge_4']:
                mat='inox'
            elif 'texture' in part:
                self.mat(mat,'ffffff','furniture/'+part['texture'],spec=.23 if k.startswith('rc_') else .05,em=.08)
            else:
                mat='cream'
            self.g('mesh',p,mat,mesh=tag,quat=rot(angle))
    def lighting(self):
        vis=self.root.find('visual')
        if vis is None:vis=E.SubElement(self.root,'visual')
        for k,attrs in (('global',dict(offwidth='1920',offheight='1080',fovy='49')),
                        ('quality',dict(offsamples='4',shadowsize='3072',numslices='18',numstacks='10')),
                        ('map',dict(znear='.0014',zfar='35',fogstart='1.2',fogend='6',shadowclip='3',shadowscale='1.15')),
                        ('headlight',dict(ambient='.45 .44 .425',diffuse='.28 .28 .28',specular='.14 .14 .14')),
                        ('rgba',dict(fog='.67 .79 .90 1'))):
            node=vis.find(k)
            if node is None:node=E.SubElement(vis,k)
            node.attrib.update(attrs)
        stat=self.root.find("statistic")
        if stat is None:stat=E.SubElement(self.root,'statistic')
        stat.attrib.update(center='0 1.6 1.4',extent='8.5',meansize='.08')
        E.SubElement(self.w,'light',name='home_sun',type='directional',pos='1 6 3',dir='-.34 -.92 -.52',castshadow='true',diffuse='.51 .47 .41',specular='.24 .23 .19')
        E.SubElement(self.w,'light',name='home_soft',type='directional',pos='-2 1 3',dir='.25 .33 -.88',castshadow='false',diffuse='.29 .302 .34',specular='.07 .08 .09')
        for i,(x,y) in enumerate([(-1.95,-2.10),(2.69,-.1),(.1,2.56),(2.9,4.15)]):
            E.SubElement(self.w,'light',name=f'home_spot{i}',pos=fmt((x,y,2.67)),dir='0 0 -1',cutoff='68',exponent='9',attenuation='.9 .04 .19',castshadow='false',diffuse='.39 .296 .185',specular='.05 .04 .035')
    def floor_tables(self):
        self.w.find("geom[@name='floor']").set('rgba','0 0 0 0')
        E.SubElement(self.asset,'mesh',name='home_floor',file=str(local('assets/furniture/oak_floor.obj')))
        self.g('mesh',(0,0,0),'woodfloor',mesh='home_floor')
        for key in ('table_A','table_B'):
            top=self.w.find(f"geom[@name='{key}']")
            if top is None:continue
            dims=np.fromstring(top.get('size'),sep=' ')*2
            mid=np.fromstring(top.get('pos'),sep=' ')
            top.set('rgba','0 0 0 0')
            self.box(mid,dims,'oak',r=.005,tile=.74)
            x,y,z=mid
            for i in range(4):
                leg=self.w.find(f"geom[@name='{key}_leg{i}']")
                if leg is None:continue
                leg.set('material','home_walnut')
                a,b,h=np.fromstring(leg.get('pos'),sep=' ')
                self.box((a,b,.034),(.057,.057,.068),'brass',r=.003)
            for sign in (-1,1):
                self.box((x,y+(dims[1]/2-.065)*sign,z-.049),(dims[0]-.14,.03,.055),'walnut')
                self.box((x+(dims[0]/2-.065)*sign,y,z-.049),(.03,dims[1]-.14,.055),'walnut')

    def shell(self,c):
        self.floor_tables()
        # Group 4 removes the top slab, pendant wires and ceiling spots for overhead views.
        self.box((.10,1.6,3.25),(10.02,10.42,.10),'ceiling',group=4)
        for x in (-3.8,-.75,1.65,4.03):
            for y in (-2.9,.46,2.97,5.98):
                self.g('cylinder',(x,y,3.185),'led',(.062,.014),group=4)
        for p,d in [((.1,-3.555,1.6),(10.02,.11,3.2)),((5.055,1.6,1.6),(.11,10.2,3.2)),((-4.855,-.37,1.6),(.11,6.26,3.2)),
                    ((-2.16,3.,1.6),(.12,2.84,3.20)),((-3.58,1.65,1.6),(2.44,.14,3.20)),((-3.82,-.64,1.6),(1.96,.12,3.20)),((3.66,2.14,1.60),(2.68,.14,3.20))]:
            self.box(p,d,'plaster',r=.004,tile=2)
            self.box((p[0],p[1],.046),(d[0]+.026,d[1]+.026,.092),'trim')
        # Entry door in the west partition and reeded oak panel.
        self.box((-4.765,.42,1.16),(.065,1.13,2.32),'walnut')
        self.box((-4.72,.42,1.12),(.05,1.02,2.24),'oak',r=.008)
        self.box((-4.68,.06,1.0),(.03,.04,.29),'metal')
        self.rod((-4.635,.05,1.01),(-4.635,.20,1.01),.014,'brass')
        self.box((-2.125,2.97,1.58),(.10,2.72,3.16),'oak')
        for y in np.linspace(1.65,4.30,37):
            self.box((-2.055,y,1.58),(.055,.033,3.16),'maple')
        # Window bays, transoms and linen drapery.
        E.SubElement(self.asset,'mesh',name='home_drapery',inertia='shell',**drapery())
        for west in (False,True):
            width=3.94 if west else 9.8
            a=2.76 if west else -4.8
            def place(t,z,inset=0.):
                return (-4.8+inset,a+t,z) if west else (a+t,6.70-inset,z)
            def shape(length,dep,h):return (dep,length,h) if west else (length,dep,h)
            for z,h,mat in ((.07,.14,'stone'),(.16,.04,'metal'),(3.03,.34,'trim'),(2.84,.05,'metal')):
                self.box(place(width/2,z),shape(width,.15,h),mat)
            for t in np.linspace(0,width,4 if west else 8):
                self.box(place(t,1.51),shape(.048,.092,2.69),'metal')
                self.box(place(t,1.51,.052),shape(.013,.015,2.69),'steel')
            self.box(place(width/2,3.082,.205),shape(width,.05,.05),'trim')
            for t in ([.50,3.40] if west else [.52,2.91,5.62,9.28]):
                self.g('mesh',place(t,.038,.205),'flax',mesh='home_drapery',quat=rot(90 if west else 0))
        # Day skyline stays outside all physical walls, no hidden matching room.
        rng=np.random.default_rng(4102)
        for west in (True,False):
            for idx in range(-3,4):
                shift=idx*8.75
                dep=rng.uniform(13,22)
                height=rng.uniform(-2,5.3)
                color='city_glass' if idx%3 else 'city_limestone'
                for floor in range(3):
                    mid=height-(floor+.5)*8.25
                    self.box((-dep-1,shift,mid) if west else (shift,dep+6,mid),(8.25,8.25,8.25),color,group=5).set("quat","0.70710678 0.70710678 0 0")

    def fruit(self,x,y,z):
        self.obj('bowl',x,y,z)
        for a,b,h,col in ((.04,.07,.069,'lime'),(-.049,.042,.068,'red'),(-.08,-.035,.069,'amber'),(0,-.055,.065,'lime'),(.074,-.027,.067,'red'),(.022,.006,.136,'amber')):
            self.ell((x+a,y+b,z+h),(.043,.043,.04),col)
            if col!='amber':self.rod((x+a,y+b,z+h+.03),(x+a+.01,y+b,z+h+.054),.0022,'coffee')

    def art(self,x,y,z,width,height,facing):
        # Abstract triptychs and screen prints built in their wall's local plane.
        def pos(u,v,d):
            if facing=='W':return (x-d,y+u,z+v)
            if facing=='E':return (x+d,y-u,z+v)
            return (x+u,y+d,z+v)
        def dim(w,h,d):return (d,w,h) if facing!='N' else (w,d,h)
        self.box(pos(0,0,.014),dim(width,height,.028),'brown')
        self.box(pos(0,0,.031),dim(.946*width,.954*height,.012),'cream')
        self.box(pos(0,0,.04),dim(.82*width,.842*height,.008),'almond')
        self.box(pos(-.152*width,-.153*height,.046),dim(.40*width,.53*height,.006),'clay')
        self.ell(pos(-.152*width,.110*height,.048),dim(.207*width,.207*width,.003),'clay')
        self.ell(pos(.203*width,.258*height,.052),dim(.106*width,.106*width,.003),'ocean')
        self.box(pos(.16*width,-.203*height,.053),dim(.48*width,.43*height,.004),'ink')
        for k in range(6):
            self.box(pos(.06*width,(-.16+k*.036)*height,.063),dim(.65*width,.006*height,.004),'cream')
    def kitchen(self,c):
        # Galley runs along +X. RoboCasa appliances were authored front=-Y.
        k=c['kitchen'];z=k['countertop_height'];s=k['stove_y'];b=k['sink_y'];a=k['fridge_y']
        self.obj('rc_fridge',4.53,a,0,-90)
        self.obj('rc_stove',4.61,s,0,-90)
        self.obj('rc_hood',4.853,s,1.60,-90)
        self.obj('rc_sink',4.615,b,z+.03-.408494*.5,-90)
        self.box((4.972,-.192,1.325),(.05,4.544,.824),'marble',r=.005,tile=.82)
        for low,high in ((a+.47,s-.387),(s+.387,2.063)):
            cent=(low+high)*.5
            length=high-low
            self.box((4.65,cent,.437),(.627,length,.864),'walnut')
            n=round(length/.54)
            for i in range(n):
                yy=low+(i+.5)*length/n
                self.box((4.324,yy,.484),(.039,length/n-.007,.781),'sage',r=.008)
                self.box((4.297,yy,.789),(.025,.19,.012),'brass')
            cuts=[(low,high)] if high<s else [(low,b-.358),(b+.358,high)]
            if high>s:
                for side in (-1,1):
                    self.box((4.615+side*.27,b,z-.018),(.18,.716,.036),'marble',r=.002)
            for l,r in cuts:
                self.box((4.615,(l+r)*.5,z-.018),(.72,r-l,.036),'marble',r=.004,tile=.79)
        for low,high in ((-2.423,s-.5),(s+.5,2.063)):
            n=max(1,round((high-low)/.51))
            for i in range(n):
                yy=low+(i+.5)*(high-low)/n
                self.box((4.802,yy,2.026),(.38,(high-low)/n-.008,1.024),'oak',r=.004,tile=.91)
                self.box((4.599,yy,1.608),(.025,.028,.112),'brass')
            self.box((4.684,(low+high)*.5,1.505),(.034,high-low,.012),'sunlit')
        # Espresso machine and dark glazed water kettle.
        self.box((4.62,1.59,1.09),(.32,.33,.342),'metal',r=.035)
        self.box((4.451,1.59,1.175),(.08,.334,.114),'inox',r=.018)
        for yy in (1.50,1.59,1.68):
            self.rod((4.399,yy,1.17),(4.41,yy,1.17),.022,'black')
        self.cyl((4.385,1.59,.969),.039,.094,'whiteware')
        self.ell((4.62,-.408,1.012),(.084,.084,.096),'ink')
        self.cyl((4.62,-.408,1.101),.041,.008,'brass')
        for j in range(3):
            self.cyl((4.641,-2.269+j*.139,1.031),.054,.222,'cream')
            self.cyl((4.641,-2.269+j*.139,1.15),.054,.016,'maple')
        # Free-standing prep island and pair of pendants.
        self.box((2.94,-.04,.45),(.779,2.175,.892),'oak',r=.011,tile=1.04)
        self.box((2.94,-.04,.898),(.86,2.24,.044),'marble',r=.006,tile=.88)
        for i in range(30):self.box((2.536,-1.081+i*.0714,.48),(.031,.045,.79),'maple',r=.004)
        self.box((2.536,-.04,.045),(.015,2.174,.09),'metal')
        for yy in (-.57,.49):
            self.obj('floor_lamp',2.94,yy,2.075,s=.79)
            self.rod((2.94,yy,2.50),(2.94,yy,3.19),.005,'black')
        self.fruit(2.94,-.41,.92)
        self.obj('vase_a',2.86,.78,.92,s=.79)
        self.obj('vase_c',3.02,.57,.92,s=.67)
        for i in range(3):
            x=2.77+i*.142
            self.cyl((x,-.925,1.024),.036,.208,('green','berry','green')[i])
            self.cyl((x,-.925,1.163),.015,.078,'amber')
            self.cyl((x,-.925,1.046),.0365,.08,'cream')
        # Place settings stay on the far half, beyond the manipulation volume.
        for i in range(3):self.cyl((.792,.366,.747+i*.013),.119,.014,'whiteware')
        self.cyl((.859,.155,.801),.037,.122,'sage')
        self.cyl((.859,.155,.859),.033,.008,'coffee')
        self.art(2.48,-3.49,1.58,1.28,1.59,'N')
        self.box((1.186,-3.38,1.32),(.051,.14,2.64),'walnut')
        self.box((.024,-3.467,1.311),(2.229,.054,2.62),'oak',r=.005)
        for x in (-.952,.018,.999):self.box((x,-3.417,1.31),(.021,.031,2.62),'metal')
        self.box((.46,-3.407,1.41),(.018,.035,1.24),'brass')

    def dining(self,c):
        x,y=c['dining_center']
        self.box((x,y,.731),(2.24,1.04,.048),'oak',r=.013)
        for i in (-1,1):
            for j in (-1,1):
                self.box((x+.96*i,y+.38*j,.3535),(.082,.082,.707),'walnut',r=.009)
        for a,b,angle in dining_chairs(c):
            self.obj('dining_chair',a,b,0,angle)
            s=1 if b>y else -1
            b=y+s*.323
            self.box((a,b,.757),(.448,.306,.004),'craie')
            self.cyl((a,b,.767),.119,.016,'whiteware')
            self.cyl((a,b,.778),.089,.011,'cream')
            self.cyl((a+.182*s,b-.066*s,.801),.032,.089,'ocean')
            self.cyl((a+.182*s,b-.066*s,.846),.028,.002,'coffee')
            self.box((a-.15,b,.763),(.012,.176,.008),'steel')
        self.obj('chandelier',x,y,2.023,s=1.21)
        self.rod((x,y,2.95),(x,y,3.20),.007,'black')
        self.obj('vase_b',x,y,.755,s=1.14)
        for j in range(7):
            a=j*2.4
            q=(x+.14*math.cos(a),y+.11*math.sin(a),1.24+.075*math.sin(4*a))
            self.rod((x,y,1.03),q,.003,'olive')
            self.ell(q,(.04,.04,.03),('blush','cream','clay')[j%3])
        self.art(-1.95,-3.49,1.65,1.09,1.32,'N')
        self.obj('plant_a',-4.33,-1.18,0,60)
        self.obj('console',-3.53,1.31)
        self.obj('vase_c',-2.71,1.33,.681)
        self.obj('bust',-4.30,1.32,.681,s=.85)

    def lounge(self,c):
        self.box((2.80,4.19,.008),(3.78,3.18,.016),'rug',r=.006,tile=1.17)
        for i in (-1,1):
            for j in (.0,.042):
                self.box((2.80+i*(1.8-j),4.19,.0168),(.017,3.042,.001),'almond')
                self.box((2.8,4.19+i*(1.51-j),.0168),(3.61,.017,.001),'almond')
        x,y=c['living']['sofa_center']
        self.box((x,y,.122),(2.755,.89,.208),'walnut',r=.042)
        self.box((x,y,.242),(2.95,1.04,.206),'couch',r=.058)
        self.box((x,y+.422,.56),(2.86,.196,.543),'couch',r=.056)
        for i in (-1,1):
            self.box((x+1.351*i,y,.446),(.248,1.036,.494),'cushion',r=.071)
        for i in (-1,0,1):
            self.box((x+i*.806,y-.084,.39),(.80,.844,.212),'cushion',r=.060)
            self.box((x+i*.806,y+.251,.664),(.80,.207,.512),'cushion',r=.081)
        self.obj('pillows',x-.743,y-.016,.496,s=.88)
        self.obj('pillows',x+.735,y-.016,.496,180,s=.88)
        x,y=c['living']['coffee_center']
        self.obj('coffee_table',x,y,.017,s=.947)
        self.obj('vase_a',x+.15,y,.482,s=.82)
        self.obj('vase_c',x+.323,y-.042,.482,s=.53)
        for j,mat in enumerate(('ink','cream','clay')):
            self.box((x-.235,y-.11,.496+j*.028),(.243,.33,.028),mat,yaw=8-j*3)
        self.obj('armchair',1.43,4.17,.017,88,s=.97)
        self.obj('plant_b',4.55,3.12,.368,32,s=.87)
        self.cyl((4.55,3.12,.19),.208,.38,'cream')
        self.cyl((4.55,3.12,.38),.191,.007,'coffee')
        self.obj('plant_a',-1.90,4.91)
        self.obj('vase_b',-.886,4.314,.74,s=.73)
        self.box((-.842,4.11,.757),(.189,.162,.034),'sage',yaw=-8)
        x,y=c['living']['screen_center']
        self.obj('console',x,y,0,180)
        self.box((x,2.237,1.48),(1.968,.048,1.129),'black',r=.018)
        self.box((x,2.266,1.484),(1.934,.014,1.086),'ink_tv',r=.006)
        self.box((x,2.508,.716),(1.089,.083,.067),'metal',r=.021)
        for i in (-1,1):
            self.box((x+i*1.058,2.484,.825),(.176,.166,.291),'metal',r=.013)
            for j in (-1,1):self.rod((x+i*1.058,2.572,.825+j*.071),(x+i*1.058,2.59,.825+j*.071),.054,'black')
        self.art(4.99,4.69,1.69,.887,1.235,'W')
        # Desk, reading corner and books behind the fluted divider.
        self.box((-3.59,5.68,.732),(1.6,.68,.036),'oak',r=.007)
        for i in (-1,1):self.box((-3.59+i*.69,5.68,.354),(.048,.574,.708),'metal')
        self.obj('dining_chair',-3.52,5.05,0,180)
        self.box((-3.58,5.80,1.084),(.706,.05,.408),'tv',r=.017)
        self.box((-3.58,5.80,.82),(.078,.034,.14),'steel')
        self.box((-3.58,5.48,.76),(.396,.129,.021),'steel')
        self.obj('vase_a',-4.135,5.81,.75,s=.76)
        self.box((-2.28,2.99,1.149),(.093,2.50,2.298),'walnut')
        for j in range(7):
            self.box((-2.40,2.99,.051+j*.369),(.35,2.50,.047),'oak')
            if j==6:continue
            for i in range(12):
                h=.217+.083*math.sin(i+j*j)
                self.box((-2.448,2.+(j%2)*.965+.073*i,.075+j*.369+h/2),(.177,.068,h),('ocean','cream','clay','brown','ink')[(i+j)%5])
        self.art(-3.60,1.73,1.42,1.216,1.51,'N')


def dress(root,c):
    apartment=Flat(root)
    apartment.lighting()
    apartment.shell(c)
    apartment.kitchen(c)
    apartment.dining(c)
    apartment.lounge(c)
