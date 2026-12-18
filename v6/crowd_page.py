"""Interactive, offline timeline of the measured loaded crossings.

The plan view combines measured foot and can poses from the archive with
offline obstacle references. Dots overlay the actual RGB-D measurements. The
page contains no external resources or sensor images.
"""

from argparse import ArgumentParser
from dataclasses import asdict
import json
from contextlib import contextmanager
from secrets import token_hex
from shutil import rmtree
from unittest.mock import patch

import numpy as np

from scripts.safety import guard, inside
from scripts.check_media import digest, require, read_json
from v51.survey import clean
from v54.people import TRACKS
from . import crowd_campaign as campaign
from .crowd_verify import seed_case
from .crowd_trials import trace, target, scene

OUTPUT = inside("outputs/reports/v6_crowd_timeline.html")


def sample(key, p):
    raw = read_json(target(key))
    c = seed_case(p, key)
    require(
        clean(asdict(c)) == raw["case"] and digest(trace(key)) == raw["archive"],
        "stale trial",
    )
    row = raw["row"]
    begin = raw["onset"]
    actions = raw["log"]["actions"]
    end = actions[-1].get("end", row["duration_s"])
    left = round(begin * 50)
    step = lambda t: round(t * 50) - left
    with np.load(trace(key), allow_pickle=False) as z:
        idx = slice(left, round(end * 50) + 1)
        q = z["qpos"][idx]
        require(
            np.all(z["carry"][idx])
            and np.allclose(z["qpos"][0, 37:39], row["layout"]["can"][:2]),
            "wrong load",
        )
        t = z["time"][idx] - begin
        positions = [z["feet"][idx], q[:, 37:39]]
        for person in c.people:
            positions.append(np.array([next(scene.pose(person, x))[0][:2] for x in t]))
        positions.append(
            np.c_[np.full(len(t), c.chair_x), c.chair_y - np.sign(c.chair_y) * q[:, -1]]
        )
        path = np.rint(np.hstack(positions) * 1000).astype(int)
    dots = []
    for e in raw["log"]["observations"]:
        if begin <= e["t"] <= end + 1.0e-7:
            dots.append(
                [
                    step(e["t"]),
                    *[
                        (
                            np.rint(np.array(e["hits"][k]["xy"]) * 1000)
                            .astype(int)
                            .tolist()
                            if e["hits"][k]
                            else None
                        )
                        for k in TRACKS
                    ],
                ]
            )
    require(all(0 <= p[0] < len(path) for p in dots), "frame boundary")
    return dict(
        key=key,
        layout=row["design"],
        hand=row["legs"][0]["side"],
        arrival=round(begin, 2),
        passed=row["success"],
        reason=row["reason"],
        path=path.tolist(),
        rgbd=dots,
        stages=[
            [
                step(a["t"]),
                step(a.get("end", end)),
                a["kind"] == "yield",
                a.get("tracks") == ["seat"],
            ]
            for a in actions
        ],
        delay=round(c.people[1].second_pause, 3),
        withdrawal=round(c.withdraw, 3),
    )


def render(keys):
    plan = campaign.freeze()
    data = json.dumps(
        [sample(k, plan) for k in keys],
        ensure_ascii=False,
        allow_nan=False,
        separators=(",", ":"),
    ).replace("</", "<\\/")
    return TEMPLATE.replace("/*JSON*/", data)


TEMPLATE = """<!doctype html><html lang="zh-CN"><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>R1 · 带载让行记录</title>
<style>
:root{--ink:#113438;--dim:#506965;--line:#d3dfda;--bg:#f4f6f4;--o:#be4519;--v:#8558d2;--j:#098460;--b:#185ea7;--s:#c77700}
*{box-sizing:border-box}body{background:var(--bg);color:var(--ink);font:16px/1.62 system-ui,sans-serif;margin:auto;max-width:1240px;padding:25px 3%;font-variant-numeric:tabular-nums}
h1,p,h2{margin:0}h1{font-size:clamp(27px,3vw,45px);letter-spacing:-.03em}h2{font-size:18px}header,section,.toolbar,.legend,.jump,.line{display:flex;gap:12px;flex-wrap:wrap;align-items:center}header,section,.line{justify-content:space-between}header{border-bottom:1px solid var(--line);padding-bottom:17px}p,small{color:var(--dim)}small{font-size:13px}a{color:#006c5f}small.head{font-weight:750;letter-spacing:.17em;color:#087566}
button,select{font:600 14px/1.6 system-ui,sans-serif;color:var(--ink);cursor:pointer;border:1px solid #bfcec9;background:white;border-radius:9px;padding:8px 13px}button:focus-visible,button:hover,select:focus-visible{outline:2px solid #287e79}button[aria-pressed=true]{background:#133b41;color:white}select{max-width:100%}
section{padding:14px 0}.plots{display:grid;grid-template-columns:1.04fr 1fr;gap:15px}.panel{border:1px solid var(--line);border-radius:16px;padding:18px;background:white;min-width:0}.legend{margin-top:15px;font-size:13px;gap:9px}.legend b::before{content:"";display:inline-block;height:10px;width:10px;background:currentColor;border-radius:10px;margin-right:5px}.plot{display:block;width:100%;margin:8px 0}.line,.desc{margin-top:10px}.line span{color:var(--dim)}.line{border-bottom:1px solid var(--line);padding:0 0 6px}.clock{font-size:20px;font-weight:700}.clock small{font-weight:500}.time{display:grid;margin-top:16px;gap:15px;grid-template-columns:minmax(160px,auto) 1fr;align-items:center}.time input{width:100%;accent-color:#087566}.jump{margin-top:12px;gap:6px}.jump button{padding:6px 9px}.step{font-size:13px;color:#19715c;font-weight:650}.alert{color:#99451b}#chart{cursor:crosshair;touch-action:pan-y}footer{padding:18px 0 7px;font-size:14px}footer a{margin-right:15px}
@media(max-width:790px){.plots{grid-template-columns:1fr}.time{grid-template-columns:1fr;gap:7px}body{padding:16px 12px}.panel{padding:14px}section,.toolbar{gap:8px}button,select{font-size:13px;padding:7px 9px}}
</style><body><header><div><small class="head">R1　/　MUJOCO　/　V6.0</small><h1>夹着可乐，等过道清空</h1></div><p>双行人随机变速与临时封路<br>已知走廊的独立带载专项</p></header>
<section><div class="toolbar"><select id="picker" aria-label="选择试次"></select><button id="first">首趟</button><button id="block">办公椅不撤离</button></div><strong id="status"></strong></section>
<div class="plots">
<div class="panel"><div class="line" style="margin:0"><h2>过道俯视图</h2><small>位置单位为米</small></div>
<canvas class="plot" id="plan" width="1000" height="790" aria-label="机器人携带可乐经过两位行人与办公椅的实际轨迹"></canvas>
<div class="legend"><b style="color:var(--b)">R1 双足中心</b><b style="color:var(--o)">可乐</b><b style="color:var(--v)">行人甲</b><b style="color:var(--j)">行人乙</b><b style="color:var(--s)">椅座</b></div>
<div class="time"><div class="clock"><span id="time"></span> <small id="total"></small></div><input type="range" min="0" step="1" id="seek" aria-label="过道时间"></div><div class="jump" id="jumps"></div>
</div>
<div class="panel"><div class="line" style="margin:0"><h2>横向位置与视觉观测</h2><span class="step" id="label"></span></div>
<canvas class="plot" id="chart" width="1000" height="590" aria-label="横向位置变化与头部 RGB-D 检测对照"></canvas>
<p style="font-size:14px">曲线是离线复算的位置，圆点是头部 RGB-D 测量。灰色区域表示机器人停下等待。点选图表或拖动滑块，可核对放行的时刻。</p>
<div id="details"></div></div></div>
<footer><p>时间从机器人持罐回到过道入口起算。图上每格半米，图标只标示位置。足位和罐体来自 50 Hz 轨迹，行人按归档的外部步态参数复算，办公椅由滑轨弹簧驱动。感知使用已知衣色与形状，控制器看不到干扰时序。采样图仅供离线复核。</p>
<p class="desc">“办公椅不撤离”沿用首趟条件，只延迟椅子撤离的时刻。若视野中没有足够的通行证据，控制器会持物等待至超时。这项负对照单独计分。</p>
<div class="desc"><a id="row">查看本次原始记录</a><a href="v6_crowd_verify.json">核验汇总</a><a href="v6_crowd_plan.json">抽样方案</a></div></footer>
<script type="application/json" id="records">/*JSON*/</script>
<script>
const $=id=>document.getElementById(id),records=JSON.parse($('records').textContent),sel=$('picker'),seek=$('seek'),plan=$('plan').getContext('2d'),chart=$('chart').getContext('2d');
const colors=['#185ea7','#be4519','#8558d2','#098460','#c77700'],gray='#536e70',light='#dce6e2',ink='#143b41';
let row,stages;
function line(ctx,points,color,width,dash=[]){ctx.strokeStyle=color;ctx.lineWidth=width;ctx.setLineDash(dash);ctx.beginPath();points.forEach(([x,y],i)=>i?ctx.lineTo(x,y):ctx.moveTo(x,y));ctx.stroke();ctx.setLineDash([])}
function circle(ctx,x,y,r,fill,stroke='transparent',width=0){ctx.beginPath();ctx.arc(x,y,r,0,Math.PI*2);ctx.fillStyle=fill;ctx.fill();if(width){ctx.strokeStyle=stroke;ctx.lineWidth=width;ctx.stroke()}}
function text(ctx,x,y,s,align='center',color=gray,size=23){ctx.font='500 '+size+'px system-ui,sans-serif';ctx.textAlign=align;ctx.fillStyle=color;ctx.fillText(s,x,y)}
function action(i){const e=stages[i];return e[2]?(e[3]?'等椅子':'等行人'):i===0?'靠近':i===stages.length-1?'通行':'前移'}
function draw(){
 const k=+seek.value,N=row.path.length-1,state=stages.findIndex(s=>k<s[1]),j=state<0?stages.length-1:state;
 $('time').textContent=(k/50).toFixed(2)+' s';$('total').textContent='/ '+(N/50).toFixed(2)+' s';
 $('label').textContent=action(j);[...$('jumps').children].forEach((b,i)=>b.setAttribute('aria-pressed',i===j));
 const xx=x=>124+.26*x, yy=y=>385-.26*y, left=75,right=975, xg=t=>left+t*(right-left)/N, yg=(i,y)=>98+168*i-y*.063;
 plan.clearRect(0,0,1000,790);plan.fillStyle='#eef4f5';plan.fillRect(xx(-280),yy(305),xx(3200)-xx(-280),.26*610);
 for(let y=-1000;y<=1000;y+=500){line(plan,[[52,yy(y)],[956,yy(y)]],y===0?'#aec6c5':light,y===0?4:2);text(plan,38,yy(y)+8,y/1000,'right')}
 for(let x=0;x<=3000;x+=500){line(plan,[[xx(x),44],[xx(x),722]],light,2);text(plan,xx(x),758,x/1000)}
 for(let i=0;i<5;i++){
  const offset=2*i,trail=row.path.slice(0,k+1).map(p=>[xx(p[offset]),yy(p[offset+1])]);
  const [x,y]=trail.at(-1);line(plan,trail,colors[i]+'96',i===1?3:5);
  circle(plan,x,y,[55,14,39,39,54][i],colors[i]+'25',colors[i],4);circle(plan,x,y,i===1?10:6,colors[i]);
  if(i!==1)text(plan,x,y-13,['R1','','甲','乙','椅'][i],'center',colors[i],23)
 }
 const hit=row.rgbd.filter(x=>x[0]<=k).at(-1);
 if(hit&&k-hit[0]<=12)hit.slice(1).forEach((e,i)=>{if(e)circle(plan,xx(e[0]),yy(e[1]),11,'white',colors[i+2],5)});
 chart.clearRect(0,0,1000,590);chart.fillStyle='#f0f2f1';
 stages.filter(s=>s[2]).forEach(s=>chart.fillRect(xg(s[0]),15,xg(s[1])-xg(s[0]),503));
 for(let i=0;i<3;i++){
  const color=colors[i+2],idx=5+2*i;
  text(chart,15,yg(i,0)+8,['甲','乙','椅'][i],'left',color,26);
  for(let y of [-1000,0,1000]){line(chart,[[left,yg(i,y)],[right,yg(i,y)]],y===0?'#b7c8c4':light,2,y===0?[8,6]:[]);if(y)text(chart,61,yg(i,y)+7,(y>0?'+':'')+y/1000,'right',gray,20)}
  line(chart,row.path.map((p,t)=>[xg(t),yg(i,p[idx])]),color,4);
  for(let point of row.rgbd){let pos=point[i+1];if(pos)circle(chart,xg(point[0]),yg(i,pos[1]),4.6,'white',color,2.3)}
 }
 for(let t=0;t<=N;t+=250)text(chart,xg(t),553,t/50,'center');
 text(chart,974,584,'秒','right',gray,22);line(chart,[[xg(k),12],[xg(k),521]],ink,3);
}
function select(i,at){
 row=records[i];stages=row.stages;sel.value=i;seek.max=row.path.length-1;
 $('first').setAttribute('aria-pressed',i===0);$('block').setAttribute('aria-pressed',row.key==='blocked');
 $('row').href='v6_crowd_'+row.key+'.json';$('status').textContent=row.passed?'已送达客厅桌面':row.key==='blocked'?'负对照 · 未送达':'未送达';$('status').className=row.passed?'':'alert';
 $('jumps').replaceChildren();
 stages.forEach((s,n)=>{const b=document.createElement('button');b.textContent=action(n);b.onclick=()=>{seek.value=s[0];draw()};$('jumps').append(b)});
 const hold=stages.filter(s=>s[2]).map(s=>((s[1]-s[0])/50).toFixed(2)+' s');
 const details={'持物侧与过道起点':(row.hand==='left'?'左手':'右手')+' · '+row.arrival.toFixed(2)+' s','等行人 / 等椅子':hold.join(' / '),'过道头部观测':row.rgbd.length+' 帧','乙再次停步':row.delay?row.delay.toFixed(2)+' s':'无','椅子撤离指令':row.withdrawal>seek.max/50?'超出试验时长':row.withdrawal.toFixed(2)+' s'};
 $('details').innerHTML=Object.entries(details).map(([a,b])=>'<div class="line"><span>'+a+'</span><b>'+b+'</b></div>').join('');
 seek.value=at===undefined?Math.round(stages[1][0]*.5+stages[1][1]*.5):Math.min(+seek.max,at);draw()
}
records.forEach((r,i)=>sel.add(new Option((r.key==='blocked'?'负对照':'第 '+String(i+1).padStart(2,'0')+' 趟')+'　'+r.layout,i)));
sel.onchange=()=>select(+sel.value);
$('first').onclick=()=>select(0,+seek.value);
$('block').onclick=()=>select(records.length-1,Math.max(27*50,+seek.value));
seek.oninput=draw;
$('chart').onclick=e=>{const r=e.currentTarget.getBoundingClientRect();seek.value=(((e.clientX-r.left)*1000/r.width-75)/900)*seek.max;draw()};
select(0);
</script></body></html>"""


def test(view, expected):
    from field.tests import page as browser

    code = """(async()=>{
      const ok=(x,msg)=>{if(!x)throw Error(msg)};
      const p=document.getElementById('picker'),s=document.getElementById('seek');
      for(let i=0;i<p.options.length;i++){
        p.value=i;p.onchange();
        for(let x of [0,s.max]){s.value=x;s.oninput()}
        for(let b of document.querySelectorAll('#jumps button'))b.click();
        ok(!document.body.textContent.slice(0,500).includes('undefined'),'bad metric');
        ok(document.documentElement.scrollWidth<=innerWidth+1,'overflow');
      }
      for(let id of ['first','block'])document.getElementById(id).click()
      return {width:innerWidth,n:p.options.length}
    })()"""

    @contextmanager
    def sandbox(*args, **kwargs):
        # The browser's Unix socket path is limited to 107 bytes.
        folder = inside(".tmp/v6/crowd" + token_hex(2))
        folder.mkdir(mode=0o700)
        try:
            yield folder
        finally:
            rmtree(folder)

    with patch.multiple(
        browser, CHECKS=code, TemporaryDirectory=sandbox
    ), browser.chrome() as client:
        for w, h in [(1440, 960), (390, 844)]:
            r = client.test(view.as_uri(), w, h, w < 600)
            require(r["n"] == expected, "missing records")
            print("PASS", r, flush=True)


if __name__ == "__main__":
    guard()
    p = ArgumentParser()
    p.add_argument("--check", action="store_true")
    p.add_argument("--test", action="store_true")
    args = p.parse_args()
    keys = [campaign.name(i) for i in range(campaign.COUNT)] + ["blocked"]
    html = render(keys)
    if not args.check:
        tmp = inside(".tmp/v6/crowd_timeline.html")
        tmp.parent.mkdir(exist_ok=True)
        tmp.write_text(html)
        tmp.replace(OUTPUT)
    require(OUTPUT.read_text() == html, "page changed")
    if args.test:
        test(OUTPUT, len(keys))
