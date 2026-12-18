"""Render a real delivery with the changing head and two wrist views."""
from argparse import ArgumentParser
from unittest.mock import patch
from scripts.safety import inside, guard
from v51 import film as core
from v53 import film as last, scene
from v54.film import Cold
from .house import path,setup,read_json,require

def sources(stem):
    files=last.sources(stem.replace('v51_','v6_',1))
    for key in ('house','film','trial','capture','navigator','pinch_install','pinch'):
        files['v6_'+key+'_sha256']='v6/'+key+'.py'
    files['cold_sha256']='v54/film.py'
    return files

class Feedback(Cold):
    def paste(self,image,now,q):
        super().paste(image,now,q)
        r=self.run
        servo=r['servo']
        snapshots=[x for a in servo['attempts'] for x in a['samples'] if x['t']<=now]
        s=next((x['state'] for x in r['events'] if x['start']<=now<x['end']),'STAND')
        if s in ('STAND','SUCCESS','VERIFY_DELIVERY'):title='Delivery complete' if now>=r['legs'][0]['end_s'] else 'Free standing'
        elif s=='EXPLORE':title='Mapping from scratch'
        elif s in ('NAV_SOURCE','SEARCH','REPOSITION'):title='Searching worktops'
        elif s in ('NAV_GOAL','YIELD','SURVEY_B','ALIGN_TABLE_B'):title='Yielding to traffic' if s=='YIELD' else 'Carrying to the lounge'
        elif s in ('RELEASE_CAN','RETRACT_ARM','FINAL_STAND'):title='Unloading and settling'
        else:title='Visual servo and grasp'
        visits=sum(x['camera']=='head' and x['t']<=now for x in r['observations'])
        tile=last.tile(title,'Head exposures   %d'%visits,'Wrist samples   %d'%len(snapshots),last.MINT)
        image.paste(tile,(28,108))

def render(name,limit=None):
    require(name.replace('_','').isalnum(),'invalid name')
    r=read_json(path(name))
    def local(p):return inside(str(p).replace('/v51_'+name,'/v6_'+name))
    with setup(r['home']),scene.assembly('visitor'),patch.multiple(core,sources=sources,inside=local,Dashboard=Feedback,sequence=last.sequence):
        return core.record(name,limit)

if __name__=='__main__':
    guard()
    p=ArgumentParser()
    p.add_argument('names',nargs='+')
    p.add_argument('--limit',type=int)
    a=p.parse_args()
    for n in a.names:render(n,a.limit)
