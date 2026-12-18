"""Pack calibrated NERV meshes and atlases without changing physics. Run after NERV calibration."""
from hashlib import sha256
import json
from PIL import Image, ImageDraw, ImageFilter
import numpy as np
from simulation.house import local,config,proxies

SOURCE='third_party/nerv-assets/'
OUT='assets/furniture/'
TEX='assets/textures/'

def pack():
    info=json.loads(local(SOURCE+'decor/decor.lock.json').read_text())
    library={}
    hashes={}
    for key in 'armchair bowl bust chandelier coffee_table console dining_chair floor_lamp pillows plant_a plant_b rc_fridge rc_hood rc_sink rc_stove vase_a vase_b vase_c'.split():
        source=info[key]
        item={k:v for k,v in source.items() if k in ('source','source_id','license','author','label')}
        item['parts']=[]
        selected=(0,4) if key=='plant_b' else range(len(source['parts']))
        for i in selected:
            p=source['parts'][i]
            where=SOURCE+'decor/assets/'+key+'/'
            data=local(where+p['obj']).read_bytes()
            name=f'{key}_{i}.obj'
            local(OUT+name).write_bytes(data)
            pinfo={'mesh':name,'triangles':data.count(b'\nf '),'sha256':sha256(data).hexdigest(),
                    'offset':p['offset'],'half':p['half']}
            if p.get('png'):
                imdata=local(where+p['png'])
                hash_id=sha256(imdata.read_bytes()).hexdigest()
                if hash_id not in hashes:
                    im=Image.open(imdata).convert('RGB')
                    dim=1024 if key in ('armchair','console','dining_chair','rc_fridge','rc_stove','plant_b','coffee_table') else 512
                    im.thumbnail((dim,dim),Image.Resampling.LANCZOS)
                    pngname=f'{key}_{i}.png'
                    im.save(local(OUT+pngname))
                    hashes[hash_id]=pngname
                pinfo['texture']=hashes[hash_id]
            item['parts'].append(pinfo)
        o=np.array([p['offset'] for p in item['parts']]);h=np.array([p['half'] for p in item['parts']])
        lo=(o-h).min(axis=0);hi=(o+h).max(axis=0)
        item['center']=((lo+hi)/2).tolist();item['size']=(hi-lo).tolist()
        library[key]=item
    for name in ['h3_linen','h3_travertine','h3_plaster','h3_marble','h3_marble_blk','h3_oak_dark','h3_rug',
                 'sky_fileright','sky_fileleft','sky_filefront','sky_fileback','sky_fileup','sky_filedown','facade_glass','facade_limestone']:
        im=Image.open(local(SOURCE+'textures/house3/'+name+'.png')).convert('RGB')
        im.thumbnail((1024,1024),Image.Resampling.LANCZOS)
        im.save(local(TEX+name+'.png'))
    local(OUT+'library.json').write_text(json.dumps(library,ensure_ascii=False,indent=2))
    print(len(library),'models',len(hashes),'material atlases')
    for f in ('LICENSE','decor/ATTRIBUTION.md','textures/house3/ATTRIBUTION.md','textures/house3/materials.lock.json'):
        local(OUT+'nerv_'+f.replace('/','_')).write_bytes(local(SOURCE+f).read_bytes())
    return library

def floor():
    c=config()
    w=2048
    im=Image.open(local(TEX+'wooden_floor_01.jpg')).convert('RGB').resize((512,512),Image.Resampling.LANCZOS)
    # Tile the 2 m material with quarter-offset strips. The floor OBJ uses [0,1] UV.
    base=Image.new('RGB',(w,w))
    for j in range(4):
        for i in range(-1,4):
            base.paste(im,(512*i+((j*317)%512),512*j))
    arr=np.float32(base)*.86 +np.array([48,52,55],dtype=np.float32)
    def xy(x,y):return ((x+4.8)/9.8*w,(6.7-y)/10.2*w)
    # Low-frequency ambient occlusion beneath fixed furniture, baked into the wood.
    def mask(spread):
        shade=Image.new('L',(w,w));draw=ImageDraw.Draw(shade)
        for n,p,size in proxies(c):
            x,y,z=p; dx,dy,dz=size
            if n.endswith('_back') or n.startswith('dining_leg'):continue
            k=135 if abs(z-.5*dz)>.02 else 240
            method=draw.ellipse if n.startswith(('coffee','plant')) else draw.rectangle
            method([xy(x-dx*.5,y+dy*.5),xy(x+dx*.5,y-dy*.5)],fill=k)
        for x,y,sx,sy in ((.66,0,.7,1.2),(-.55,4.13,1,.6)):
            draw.rectangle([xy(x-sx*.5,y+sy*.5),xy(x+sx*.5,y-sy*.5)],fill=160)
            for s in [-1,1]:
                for q in [-1,1]:
                    tx=x+s*(sx*.5-.065);ty=y+q*(sy*.5-.065)
                    draw.ellipse([xy(tx-.07,ty+.07),xy(tx+.07,ty-.07)],fill=255)
        return np.float32(shade.filter(ImageFilter.GaussianBlur(spread)))/255
    illum=.96-.28*mask(52)-.21*mask(9)
    X,Y=np.meshgrid(np.linspace(-4.8,5,w,dtype='f'),np.linspace(6.7,-3.5,w,dtype='f'))
    illum*=1+.085*np.clip(Y/6,0,1)
    arr*=illum[:,:,None]
    Image.fromarray(np.clip(arr,0,255).astype('uint8')).save(local(TEX+'oak_day.png'))
    # Thin watertight mesh with explicit top UV. Its top is coincident with the collision plane.
    pts=[(-4.8,-3.5),(5,-3.5),(5,6.7),(-4.8,6.7)]
    text=''.join(f'v {x} {y} {z}\n' for z in (0,-.025) for x,y in pts)
    text+='vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\n'
    for a,b,d in ((1,2,3),(1,3,4),(5,7,6),(5,8,7),(1,5,6),(1,6,2),(2,6,7),(2,7,3),(3,7,8),(3,8,4),(4,8,5),(4,5,1)):
        text+='f '+' '.join(f'{i}/{1+(i-1)%4}' for i in (a,b,d))+'\n'
    local(OUT+'oak_floor.obj').write_text(text)

if __name__=='__main__':
    pack()
    floor()
