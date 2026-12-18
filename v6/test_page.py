"""Test local playback, all map selections, controls and layouts in offline Chromium."""

from unittest.mock import patch
from field.tests import page as browser
from scripts.safety import guard, inside
from scripts.check_media import require
from . import page

TEST = r"""(async()=>{
const el=id=>document.getElementById(id),all=s=>[...document.querySelectorAll(s)],check=(v,msg)=>{if(!v)throw Error(msg)};
const d=JSON.parse(el('data').textContent);
const wait=async (fn,msg)=>{const t=performance.now();while(!fn()){check(performance.now()-t<16000,msg);await new Promise(r=>setTimeout(r,40))}};
const size=()=>check(document.documentElement.scrollWidth<=innerWidth+1,'overflow');
const select=(item,value)=>{let c=el(item);c.value=value;c.onchange()};
size();let n=0;
for(let i=0;i<d.rows.length;i++){
 let b=el('matrix').children[i];b.click();let r=d.rows[i],t=el('trial').textContent;
 check(t.includes('#'+r.key)&&el('map').dataset.trial===String(r.key)&&b.getAttribute('aria-current')==='true'&&!t.match(/NaN|undefined/),'trial '+i);
 check(el('raw').href.endsWith(r.stem+'.json'),'report');
 size();n++
}
for(let [key,pred] of Object.entries({miss:r=>r.miss,errors:r=>!r.ok,gaps:r=>r.pinch+r.unload>0,cross:r=>r.return_trip,left:r=>r.ok&&r.arm==='left',right:r=>r.ok&&r.arm==='right',all:r=>true})){
 select('filter',key);check(all('.cell:enabled').length===d.rows.filter(pred).length,'filter '+key);
}
for(let k=0;k<d.homes.length;k++){
 select('floor',k);check(+el('map').dataset.trial===d.rows[10*k].key,'room');size()
}
el('play').click();await wait(()=>+el('clock').value>0&&+el('clock').value<4,'travel playback');el('play').click();
for(let x of [0,+el('cloudTime').max]){
 el('cloudTime').value=x;el('cloudTime').oninput();await wait(()=>+el('cloud').dataset.count===(x?atob(d.cloud).length/11:0),'cloud count');
}
let films=[];for(let i=0;i<d.films.length;i++){
 const f=d.films[i],v=el('movie');el('films').children[i].click();
 await wait(()=>v.readyState>=1&&v.videoWidth===1920&&v.videoHeight===1080,'movie '+i);
 check(Math.abs(v.duration-f.sec)<.115&&el('sync').disabled===(i!==0),'duration');let buttons=all('[data-sec]');
 check(buttons.length===f.chapters.length,'chapters');
 for(let b of [buttons[Math.floor(buttons.length/2)],buttons.at(-1)]){
 b.click();await wait(()=>!v.paused&&!v.seeking&&v.readyState>=2&&v.currentTime>=+b.dataset.sec-.04,'jump '+b.textContent);v.pause()
 }
 size();films.push([f.stem,buttons.length,v.duration])
}
return {width:innerWidth,n,films,points:+el('cloud').dataset.count,sections:all('#extra article').length}
})()"""


def check(view):
    with patch.object(browser, "CHECKS", TEST), browser.chrome() as client:
        for w, h in [(1440, 960), (390, 844)]:
            print("PASS", client.test(view.as_uri(), w, h, w < 600), flush=True)


if __name__ == "__main__":
    guard()
    view = inside("v6.html")
    require(view.read_text() == page.build()[0], "outdated HTML")
    check(view)
