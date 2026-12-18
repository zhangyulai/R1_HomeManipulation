"""Offline inspection sheet. The PNGs decode pixel-for-pixel to sensor exposures."""

import argparse
from base64 import b64encode
from html import escape
import cv2
import numpy as np
from scripts.check_media import require, digest, read_json
from scripts.safety import inside, guard
from .clutter_run import path
from .clutter_verify import trace

NAMES = {"can": "可乐", "bottle": "水瓶", "box": "纸盒", "cup": "杯子", "apple": "苹果"}
SUPPORT = {"A": "厨房 A 台", "C": "厨房 C 台", "D": "餐桌 D", "B": "客厅 B 桌"}
HAND = {"left_wrist": "左腕", "right_wrist": "右腕", "head": "头部"}


def picture(z, record, index, title, metric=None):
    event = record["observations"][index]
    rgb = z[f"rgb_{index:04d}"]
    ok, encoded = cv2.imencode(
        ".png", rgb[:, :, ::-1], [cv2.IMWRITE_PNG_COMPRESSION, 3]
    )
    require(
        ok and np.array_equal(cv2.imdecode(encoded, cv2.IMREAD_COLOR)[:, :, ::-1], rgb),
        "lossy conversion",
    )
    data = b64encode(encoded).decode("ascii")
    objects = event.get("objects", [])
    labels = "、".join(NAMES.get(x["label"], x["label"]) for x in objects)
    boxes = ""
    for item in objects:
        if item["label"] != "can":
            continue
        x, y, w, h = item["box"]
        boxes += f'<rect x="{x-4}" y="{y-4}" width="{w+8}" height="{h+8}" rx="3" fill="none" stroke="#56f6c6" stroke-width="2.5"/>'
    if metric is not None:
        description = (
            f'可乐遮挡估计 {metric["occluded"]:.1%}　·　识别到{labels or "零件物品"}'
        )
    elif event["stage"] == "before_close":
        description = f'闭爪前腕部观测，工具中心残差 {record["servo"]["attempts"][-1]["close_error_mm"]:.2f} 毫米'
    else:
        description = f"松开后通过头部相机重新观测{labels}，更新位置记忆。"
    return f"""<figure><div class="caption"><strong>{title}</strong><span>{HAND[event["camera"]]}　#{index}　·　{event["t"]:.2f} 秒</span></div>
    <button type="button" class="photo" aria-label="放大{title}"><img loading="lazy" src="data:image/png;base64,{data}" alt="{title}的相机观测">
    <svg viewBox="0 0 960 540" aria-hidden="true">{boxes}</svg></button>
    <figcaption>{escape(description)}</figcaption></figure>"""


def section(case):
    key = case["key"]
    r = read_json(path(key))
    require(
        case["report_sha256"] == digest(path(key))
        and case["sensors_sha256"] == digest(trace(key)),
        "record changed",
    )
    origin = SUPPORT[key]
    route = (
        f'{origin} → {SUPPORT[case["destination"]]}'
        if case["success"]
        else f"{origin} · 任务未完成"
    )
    status = escape(r["reason"] or "")
    photos = []
    distance = ""
    with np.load(trace(key), allow_pickle=False) as z:
        for pair in case["views"]:
            distance = f'头部位置变化 {pair["motion_m"]*100:.1f} 厘米'
            for k, title in (("front", "正面观察"), ("side", "侧移后复查")):
                d = pair[k]
                photos.append(picture(z, r, d["frame"], title, d))
        if case["success"]:
            close = r["servo"]["attempts"][-1]["samples"][-1]
            after = read_json(path(key, "maps"))["frame"]
            photos.append(picture(z, r, close["frame"], "手腕精对准"))
            photos.append(picture(z, r, after, "放置后观察"))
            status = f'持物行走 {case["carry_m"]:.2f} 米，放置误差 {case["placement_mm"]:.2f} 毫米。'
    memory = "首次进入该组试验，未载入物品坐标。"
    if case.get("recall") == "stale":
        memory = f'旧坐标处测到 {case["bare_samples"]} 个桌面样本。机器人继续跨房间查找，在{origin}重新找到可乐。'
    elif case.get("recall") == "shifted":
        move = r["belief_events"][1]["delta_m"]
        memory = f"同一桌面上，可乐观测点偏离上次记忆 {move*100:.1f} 厘米。"
    elif case.get("recall") == "confirmed":
        memory = "在上轮放置位置附近再次确认目标。"
    lo, hi = case["neighbor_m"]
    detected = (
        "正面未检出，侧移后检出。"
        if any(not p["front"]["found"] and p["side"]["found"] for p in case["views"])
        else "侧移后复核目标。"
    )
    return f"""<section id="case{key}"><div class="row"><h2>{route}</h2><a href="{path(key).name}">原始报告 ↗</a></div>
    <p>{memory} {detected if case["views"] else ''}{status}</p>
    <div class="metrics"><span>{distance}</span><span>相邻物品中心距 {lo*100:.1f}–{hi*100:.1f} 厘米</span>
    <span>相邻物品最大位移 {case["max_distractor_motion_mm"]:.3f} 毫米</span></div>
    <div class="grid">{''.join(photos)}</div></section>"""


def render():
    result = read_json(path("verify"))
    page = """<!doctype html><html lang="zh-CN"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>R1 · 走到侧面再看一眼</title><style>
*{box-sizing:border-box}body{background:#f4f6f4;color:#162f36;margin:0;font:16px/1.72 system-ui,"Noto Sans CJK SC",sans-serif;font-variant-numeric:tabular-nums}main{width:min(1232px,94%);margin:auto}header{padding:35px 0 16px}strong,h1,h2{line-height:1.3}h1{font-size:clamp(27px,4.7vw,54px);margin:.36em 0}h2{font-size:clamp(22px,3vw,33px);margin:0}p{color:#4b6269;margin:10px 0;max-width:92ch}a{color:#006853;text-underline-offset:4px}small{font-weight:bold;color:#00735f;letter-spacing:.16em}
.row,.caption,.metrics,nav{display:flex;gap:12px;align-items:center;justify-content:space-between;flex-wrap:wrap}
nav{position:sticky;top:0;z-index:1;background:#f4f6f4ea;padding:10px 0;gap:12px;justify-content:flex-start;backdrop-filter:blur(10px)}nav a{padding:7px 13px;border:1px solid #c6d7d2;border-radius:7px;text-decoration:none;font-weight:600}nav a:hover,nav a:focus{color:white;background:#113c3c}nav label{margin-left:auto;cursor:pointer}input{accent-color:#006853}
.metrics,nav,.caption,figcaption{font-size:14px}.metrics{color:#31565a;justify-content:flex-start;gap:8px 20px;margin-bottom:14px}.grid{display:grid;grid-template-columns:repeat(2,minmax(0,1fr));gap:16px}figure{margin:0;background:white;border-radius:12px;border:1px solid #dbe4e0;overflow:hidden}figcaption,.caption{padding:9px 15px;color:#49646a}.caption strong{font-size:16px;color:#162f36}section{padding-top:24px;margin-bottom:32px;border-top:1px solid #c9dad4;scroll-margin-top:65px}.photo{display:block;border:0;padding:0;width:100%;position:relative;cursor:zoom-in}.photo img{display:block;width:100%;aspect-ratio:16/9}.photo svg{position:absolute;inset:0;width:100%;height:100%}body.raw .photo svg{display:none}dialog{padding:0;width:min(1300px,97%);border:none;background-color:transparent}dialog::backdrop{background:#05151ae8}dialog .photo{cursor:zoom-out}
@media(max-width:760px){.grid{grid-template-columns:1fr}nav{position:static;gap:7px}nav a{padding:5px 9px}nav label{margin-left:0}.metrics{gap:2px 12px}.caption{gap:6px}figcaption{font-size:13px}main{width:93%}}
</style></head><body><main><header><small>R1 EDU　 /　 MUJOCO　 /　 V6.0</small>
<h1>走到侧面再看一眼</h1>"""
    page += f"""<p>四件物品围在可乐旁边，厨房台面另有木质隔板。四次任务中，{result["hidden_then_detected"]} 次正面未检出可乐、侧移后找到了它。最终完成 {result["delivered"]}/{result["n"]} 次取送。</p>
<p>以下画面取自控制器读入的 RGB-D 数据。绿色方框由当帧识别结果生成。点击图片可放大，按 Esc 或点击大图关闭。</p></header>
<nav>{''.join(f'<a href="#case{k}">{SUPPORT[k]}</a>' for k in 'ACDB')}<label><input type="checkbox" checked id="overlay">显示可乐识别框</label></nav>"""
    page += "".join(section(r) for r in result["rows"])
    page += """<section><h2>测试条件与读法</h2>
<p>已知住宅 8510，每轮单独从相同站位初始化。机器人使用已有房间地图，跨轮仅继承先前放稳后测得的可乐坐标。目标位置在初始化时变动。左腕或右腕按实际抓取侧工作。专项结果独立于随机盲测。</p>
<p>遮挡率在仿真结束后估计。根据初始静止罐的中心，在半径 28 毫米、高 104 毫米的内圆柱上投影采样，若前景深度比对应罐面近至少 30 毫米，该射线计为遮挡。控制器只根据相机实测前景选择侧移位置。物品位移按 50 Hz 抽样，物理复核使用 500 Hz。</p>
<p>开发期的<a href="v6_clutter_dev1_D.json">餐桌</a>和<a href="v6_clutter_dev1_B.json">客厅</a>初始支撑误判，以及<a href="v6_clutter_dev2_B.json">客厅漏检</a>另存。修正限定为允许相邻物品正常触桌，并对聚类漏检增加红色圆柱面拟合。</p><p><a href="v6_clutter_verify.json">查看专项核验数据</a></p></section>
</main><dialog id="preview"></dialog><script>
const modal=document.getElementById('preview');
document.getElementById('overlay').onchange=e=>document.body.classList.toggle('raw',!e.target.checked);
for(const b of document.querySelectorAll('figure .photo'))b.onclick=()=>{modal.replaceChildren(b.cloneNode(true));modal.showModal()};
modal.onclick=()=>modal.close();
</script></body></html>"""
    return page


if __name__ == "__main__":
    guard()
    parser = argparse.ArgumentParser()
    parser.add_argument("--check", action="store_true")
    a = parser.parse_args()
    target = inside("outputs/reports/v6_clutter.html")
    html = render()
    if not a.check and not target.exists():
        tmp = inside(".tmp/v6/clutter.html")
        tmp.parent.mkdir(exist_ok=True)
        tmp.write_text(html)
        tmp.replace(target)
    require(target.read_text() == html, "page changed")
    print(target, len(html), digest(target))
