"""Build field.html from the recorded V4 film and independent V3.1/V4 batches."""

import json
from scripts.safety import guard, inside

REPORTS = {"v31": "v31_evaluation", "v4": "v4_evaluation"}


def read(key):
    return json.loads(inside(f"outputs/reports/{key}.json").read_text(encoding="utf-8"))


def subset(obj, *keys):
    return {k: obj[k] for k in keys if k in obj}


def pack(row):
    """Keep failures even when an exception prevented the first grasp."""
    result = subset(
        row,
        "seed",
        "success",
        "reason",
        "duration_s",
        "carry_m",
        "planned_distance_m",
        "placement_mm",
        "vision_error_mm",
        "localization_rms_mm",
        "localization_max_mm",
        "views",
        "wait_s",
        "settings",
        "steps",
        "warnings",
        "fall",
        "collision",
        "dropped",
        "replans",
        "completed",
    )
    first = next(iter(row.get("legs") or []), {})
    result["items"] = row.get("order") or [
        first.get("label") or row.get("target") or first.get("target")
    ]
    for key in ("side", "source", "placement_mm", "vision_error_mm", "open_slots"):
        if row.get(key) is not None:
            result[key] = row[key]
        elif first.get(key) is not None:
            result[key] = first[key]
    # Before arm selection V3.1 stores the reset pose's right arm.
    if (
        not row.get("success")
        and row.get("events")
        and not any(e["state"] in {"REPOSITION", "PRE_GRASP"} for e in row["events"])
    ):
        result["side"] = None
    if not row.get("success") and not result.get("reason"):
        result["reason"] = row.get("benchmark_exception") or None
    return result


def chapters(demo):
    out = []
    for i, leg in enumerate(demo["legs"]):
        item = subset(
            leg,
            "side",
            "start_s",
            "aligned_s",
            "end_s",
            "placement_mm",
            "carry_m",
            "open_slots",
        )
        item["label"] = leg.get("label") or demo["order"][i]
        item["events"] = [
            subset(e, "state", "start")
            for e in demo["events"]
            if item["start_s"] - 1e-5 <= e["start"] < item["end_s"] - 1e-5
        ]
        out.append(item)
    return out


def render(demo, groups, movie=None):
    if not demo.get("legs"):
        raise ValueError("No recorded film chapters")
    seeds = {}
    for key in REPORTS:
        rows = groups[key]["trials"]
        seeds[key] = {r["seed"] for r in rows}
        if not rows or len(seeds[key]) != len(rows):
            raise ValueError(f"Missing or duplicate seeds in {key}")
        if not all(isinstance(row.get("success"), bool) for row in rows):
            raise ValueError(f"Missing outcome in {key}")
        passed = sum(row["success"] for row in rows)
        stats = groups[key].get("summary") or {}
        if (
            stats.get("n", len(rows)) != len(rows)
            or stats.get("passed", passed) != passed
        ):
            raise ValueError(f"Trial outcomes disagree with {key} summary")
    if seeds["v31"] & seeds["v4"]:
        raise ValueError("V3.1 and V4.0 seeds are not disjoint")
    views = None
    if movie and movie.get("insets") and movie.get("grid"):
        if movie.get("seed") != demo["seed"] or movie.get("order") != demo["order"]:
            raise ValueError("Film metadata does not match v4_demo")
        feeds = {p["camera"]: p for p in movie["insets"]}
        boxes = [
            feeds[n + "_camera"] for n in ("head", "left_wrist", "right_wrist")
        ] + [movie["grid"]]
        views = [list(p["xy"]) + list(p["size"]) for p in boxes]
    payload = dict(
        demo={**pack(demo), "legs": chapters(demo)},
        views=views,
        batches={key: [pack(row) for row in groups[key]["trials"]] for key in REPORTS},
    )
    pair = [read("v4_" + k)["summary"] for k in ("sequence", "reserve")]
    replay = read("v4_replay")["summary"]
    payload["pair"] = [
        subset(v, "passed", "n", "completed", "scheduled_items") for v in pair
    ]
    payload["rgb"] = subset(
        replay,
        "exposures",
        "perception_matched",
        "thumbnails",
        "changed_pixels",
        "max_pixel_delta",
        "pixels_compared",
    )
    text = json.dumps(
        payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False
    )
    return TEMPLATE.replace(
        "%%PAIRDATA%%", json.dumps(subset(payload, "pair", "rgb"))
    ).replace("%%RESULTS%%", text.replace("<", "\\u003c"))


def main():
    guard()
    groups = {k: read(name) for k, name in REPORTS.items()}
    if len(groups["v31"]["trials"]) != 300:
        raise ValueError("Expected all 300 frozen V3.1 trials")
    film = (
        read("v4_demo_video")
        if inside("outputs/reports/v4_demo_video.json").is_file()
        else None
    )
    page = render(read("v4_demo"), groups, film)
    additional = [
        f"outputs/{folder}/v4_{name}.{suffix}"
        for name in ("variants", "recovery", "mixed")
        for folder, suffix in (("videos", "mp4"), ("images", "png"))
    ]
    for asset in (
        "v3.html",
        "outputs/videos/v4_demo.mp4",
        "outputs/images/v4_demo.png",
        *additional,
    ):
        if not inside(asset).is_file():
            raise FileNotFoundError(asset)
    output = inside("field.html")
    output.write_text(page, encoding="utf-8")
    print(
        output.name,
        " / ".join(f"{k} {len(r['trials'])} trials" for k, r in groups.items()),
    )


TEMPLATE = r"""<!doctype html>
<html lang="zh-CN">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<meta http-equiv="Content-Security-Policy" content="default-src 'none'; media-src 'self' file:; img-src 'self' file:; style-src 'unsafe-inline'; script-src 'unsafe-inline'; base-uri 'none'">
<title>R1 住家搬运 · 视觉定位与鲁棒性评测</title>
<style>
:root{--ink:#152e33;--sub:#52676a;--light:#e7edeb;--teal:#0c6858;--mint:#69efd0;--border:#d7dfda;--red:#a33a24;--paper:#f6f6f1;color-scheme:light}
*{box-sizing:border-box}
body{margin:0;background:var(--paper);font:15px/1.55 system-ui,"PingFang SC","Microsoft YaHei",sans-serif;color:var(--ink);font-variant-numeric:tabular-nums}
main{margin:auto;width:min(1450px,93%);padding:20px 0 35px}
header,nav,footer,.row,.tools,.camhead,.actions{display:flex;align-items:center;flex-wrap:wrap;gap:12px}
header,footer,.row,.camhead{justify-content:space-between}
header,footer{padding:8px 0 17px;font-size:14px;border-bottom:1px solid var(--border)}
header nav{gap:20px}
header b{letter-spacing:.06em}
header b:before{content:"";display:inline-block;background:var(--teal);width:11px;height:11px;border-radius:3px;transform:rotate(-10deg);margin-right:11px}
a{color:var(--teal);text-decoration-thickness:1px;text-underline-offset:4px}
header a,footer a{text-decoration:none}
h1,h2,h3,p{margin:0;line-height:1.32}
h1{font-size:clamp(28px,2.7vw,42px);letter-spacing:-.035em}
h2{font-size:clamp(23px,2.2vw,32px)}
h3{font-size:17px}
p{color:var(--sub);line-height:1.7;margin-top:6px}
.intro{padding:24px 0 20px}
input,button,select{font:inherit;color:inherit;border:1px solid var(--border);border-radius:9px;padding:9px 14px;background:white;min-width:0}
button,select,summary{cursor:pointer}
button:hover,select:hover{border-color:#478a7f}
:focus-visible{outline:3px solid #e59d4d;outline-offset:2px}
[hidden]{display:none!important}
.mono,time{font-family:ui-monospace,Consolas,monospace}
.view{display:grid;grid-template-columns:minmax(0,2.45fr) minmax(310px,1fr);background:#10282f;color:white;overflow:hidden;border-radius:19px}
.stage{align-self:center;min-width:0}
video{width:100%;aspect-ratio:16/9;display:block;background:#08191f}
#chapters{display:flex;gap:5px;flex-wrap:wrap;padding:10px 13px 13px}
#chapters:empty{display:none}
#chapters button{color:#deefe9;flex:1;border:0;border-top:2px solid #41656b;border-radius:0 0 7px 7px;background:transparent;padding:8px 3px;font-size:14px}
#chapters button:hover,#chapters button[aria-current=true]{border-color:var(--mint);background:#244950}
time{display:block;color:#a4dace;font-size:13px;margin-top:2px}
aside{min-width:0;background:#19383f;padding:20px;display:flex;flex-direction:column;justify-content:space-evenly;gap:15px}
.camhead span{font-size:12px;color:var(--mint);letter-spacing:.06em}
#switch{display:grid;grid-template-columns:repeat(4,minmax(0,1fr));gap:5px}
#switch button{border-color:#517279;border-radius:7px;font-size:14px;padding:7px 0;background:transparent;color:#dbebe9}
#switch button[aria-pressed=true],#switch button:hover{background:var(--mint);color:#103831;border-color:var(--mint)}
#screen{position:relative;background:#0d252c;border-radius:10px;overflow:hidden}
canvas{width:100%;height:auto;display:block}
#screen.map canvas{max-height:324px;width:auto;max-width:100%;margin:auto;object-fit:contain}
#loading{position:absolute;inset:0;display:grid;place-items:center;font-size:14px;color:#b6d4d4}
aside p{font-size:14px;color:#d0e1df;margin-top:0}
.key{display:flex;gap:12px;font-size:13px;color:#dbebe9;flex-wrap:wrap}
.key span:before{content:"";display:inline-block;background:var(--swatch);width:10px;height:10px;margin-right:6px;border-radius:2px}
#demoInfo{display:flex;flex-wrap:wrap;gap:5px 18px;justify-content:space-between;font-size:14px;margin-top:12px;color:var(--sub)}
#demoInfo strong{color:var(--ink)}
#evaluation{margin-top:35px;padding-top:25px;border-top:1px solid var(--border)}
.groups{display:grid;grid-template-columns:1fr 1fr;gap:14px;margin:17px 0 14px}
.groups button{text-align:left;padding:16px 20px;border-radius:14px;line-height:1.45}
.groups button[aria-pressed=true]{border-color:var(--teal);box-shadow:inset 0 0 0 1px var(--teal);background:#e8f4ed}
.groups strong{font-size:19px}.groups b{font-size:26px;color:var(--teal)}
.groups small{display:flex;flex-wrap:wrap;gap:1px 12px;color:var(--sub);font-size:14px}
.groups small span{white-space:nowrap}
dl>div:last-child{grid-column:span 2}
.bar{display:block;margin:10px 0;height:6px;border-radius:4px;overflow:hidden;background:#e09c82}
.bar i{display:block;height:100%;background:var(--teal)}
.bar.wait{background:var(--light)}
#numbers{display:grid;grid-template-columns:repeat(4,1fr);gap:10px}
#numbers div{border-radius:11px;background:#e6ece8;padding:12px 16px;color:#425d5c}
#numbers b{display:block;font-size:20px;color:var(--ink)}
.tools{margin:24px 0 12px;gap:9px}
.tools input{width:180px}
.tools button[aria-pressed=true]{background:#feece5;border-color:#c97559;color:var(--red)}
.tools span{margin-left:auto;color:var(--sub);font-size:14px}
.panel{background:white;border:1px solid var(--border);border-radius:15px;overflow:hidden}
.thead,summary{display:grid;align-items:center;grid-template-columns:1.12fr 1fr .9fr 1fr 1.05fr 1.16fr 1.15fr .93fr 18px;gap:12px;padding:12px 18px}
.thead{background:#e5ece8;color:#466061;font-size:14px;font-weight:600}
summary{list-style:none}
summary::-webkit-details-marker{display:none}
summary:after{content:"＋";color:var(--teal)}
details[open] summary:after{content:"−"}
summary:focus-visible{outline-offset:-3px}
details+details{border-top:1px solid #e4ebe7}
summary:hover,details[open] summary{background:#f0f7f4}
.status{background:#e2f3e9;color:var(--teal);width:max-content;padding:3px 10px;border-radius:7px;font-size:13px;font-weight:600}
.failed{background:#fcece6;color:var(--red)}
.more{padding:2px 18px 16px;background:#f0f7f4}
dl{display:grid;grid-template-columns:repeat(6,minmax(0,1fr));gap:11px 22px;margin:6px 0}
dt{color:var(--sub);font-size:13px}dd{margin:2px 0;font-weight:600}
.reason{border-radius:8px;background:#fff1ec;color:var(--red);padding:10px 13px;overflow-wrap:anywhere}
.note,.more p{font-size:14px}
#none{padding:32px 12px;text-align:center}
#paging{padding:10px 15px;display:flex;gap:14px;align-items:center;justify-content:flex-end;border-top:1px solid var(--border);font-size:14px}
#paging button{padding:6px 13px}
button:disabled{cursor:default;opacity:.42}
footer{border:0;border-top:1px solid var(--border);margin-top:26px;padding:18px 0 0;color:var(--sub)}
@media(max-width:1030px){
 .view{grid-template-columns:minmax(0,1.95fr) minmax(270px,1fr)}
 aside{padding:14px;gap:11px}
 #chapters button{font-size:13px}
 .thead,summary{gap:6px;font-size:14px}
 .tools span{margin:0}
 dl{grid-template-columns:repeat(4,minmax(0,1fr))}
}
@media(max-width:820px){
 .view{grid-template-columns:1fr}
 aside{display:grid;grid-template-columns:1fr 1fr;align-items:center;gap:8px 15px;padding:18px}
 #screen{grid-row:1/5;grid-column:1}
 .thead,summary{grid-template-columns:1fr 1fr 1fr 1fr 1fr .85fr 16px}
 .thead span:nth-child(3),.thead span:nth-child(7),summary span:nth-child(3),summary span:nth-child(7){display:none}
 #numbers{grid-template-columns:1fr 1fr}
 .groups .row{gap:3px}
 .groups button{padding:14px}
}
@media(max-width:610px){
 body{font-size:14px}
 main{padding-top:10px}
 header{gap:9px}
 header nav{gap:14px;font-size:13px}
 .intro{padding:17px 0 14px}
 #chapters{display:grid;grid-template-columns:repeat(3,1fr);gap:4px;padding:8px}
 #chapters button{padding:5px}
 aside{display:flex;align-items:stretch;padding:13px;gap:10px}
 .tools input{flex:1 1 100%;width:100%}
 .tools select{flex:1 1 43%;padding:8px 8px}.tools button{flex:1 1 43%}
 .tools span{flex-basis:100%}
 .groups{gap:8px}.groups strong{font-size:16px}.groups b{font-size:23px}
 .groups button{padding:12px}.groups small{font-size:12px;column-gap:9px}
 .groups small span:first-child{flex-basis:100%}
 #numbers div{padding:9px 11px}#numbers b{font-size:17px}
 .thead,summary{grid-template-columns:1.2fr 1.1fr 1.05fr 1fr 13px;gap:4px;padding:12px 10px;font-size:13px}
 .thead span:nth-child(4),.thead span:nth-child(6),summary span:nth-child(4),summary span:nth-child(6){display:none}
 .status{padding:3px 7px;font-size:12px}
 dl{grid-template-columns:1fr 1fr;gap:9px 14px}
 .more{padding:3px 12px 12px}
 #paging{justify-content:space-between}
 #evaluation{margin-top:21px;padding-top:19px}
 .actions{gap:12px}
}
#legs{display:grid;grid-template-columns:repeat(auto-fit,minmax(135px,1fr));gap:9px;margin-bottom:12px}
#legs button{display:flex;align-items:center;text-align:left;gap:12px;padding:11px 16px;border-radius:13px}
#legs [aria-current=true]{background:var(--teal);color:white;border-color:var(--teal)}
#legs button strong{display:block;font-size:16px}
#legs button small{display:block;font-size:13px;opacity:.85}
#legs button i{border-radius:50%;width:12px;height:12px;background:var(--tint);border:1px solid #fff6}
#filmNote{margin-top:14px;font-size:13px}
.titleActions{display:flex;flex-wrap:wrap;gap:16px}
#brief{margin:8px 0 16px;color:var(--sub)}
#brief b{color:var(--ink)}
#levels{display:grid;grid-template-columns:repeat(3,1fr);gap:10px;margin-top:12px}
#levels button{display:flex;justify-content:space-between;align-items:center;gap:8px;padding:11px 16px}
#levels button[aria-pressed=true]{border-color:var(--teal);background:#e1efe8;color:var(--teal);box-shadow:inset 0 0 0 1px var(--teal)}
#levels button b{font-size:14px}
#levels small{white-space:nowrap}
#numbers div{background:#e7edea}
#levels:empty{display:none}
#matched{margin:5px 0 14px}
.wrap{overflow-wrap:anywhere}
.sideNote{font-size:13px;margin:8px 0;color:var(--sub)}
.thead,summary{grid-template-columns:1.12fr 1.1fr .85fr 1.1fr 1.1fr 1.15fr 1.1fr .88fr 18px}
@media(max-width:960px){#levels button{display:block;padding:9px}#levels small{display:block}}
@media(max-width:820px){
 .thead,summary{grid-template-columns:1.12fr 1fr 1fr 1fr 1fr .8fr 16px}
 .thead span:nth-child(3),summary span:nth-child(3){display:block}
 .thead span:nth-child(6),summary span:nth-child(6){display:none}
 #legs{grid-template-columns:repeat(auto-fit,minmax(115px,1fr))}
}
@media(max-width:610px){
 #levels{gap:5px}
 #levels button{padding:9px 1px;font-size:13px}
 .thead,summary{grid-template-columns:1.31fr 1fr .87fr .87fr 15px}
 .thead span:nth-child(5),summary span:nth-child(5){display:none}
 #legs{grid-template-columns:repeat(auto-fit,minmax(86px,1fr));gap:5px}
 #legs button{padding:8px;gap:2px;justify-content:center;text-align:center}
 #legs button strong{font-size:14px}#legs button small{font-size:11px}
 #legs button i{display:none}
 #chapters{grid-template-columns:repeat(3,1fr)}
 .tools select,.tools button{flex-basis:43%}
}

#clips{margin:32px 0}
#clips>div{display:grid;grid-template-columns:1fr 1fr;gap:20px;margin:15px 0}
#clips article{min-width:0}
#clips video{display:block;width:100%;height:auto;aspect-ratio:16/9;object-fit:contain;background:#11262e;border-radius:12px;margin-bottom:12px}
#clips p{font-size:14px}
#clips h3{font-size:19px}
#series{padding:18px 21px;background:white;border:1px solid var(--border);border-radius:14px;margin:26px 0 8px}
#series nav{margin-top:10px}
@media(max-width:700px){#clips>div{grid-template-columns:1fr}}
</style>
</head>
<body>
<main id="top">
<header><b>UNITREE R1　/　家庭移动操作　4.0</b>
<nav><a href="#evaluation">实验结果 ↓</a><a href="#clips">更多录像 ↓</a><a href="v3.html">自主搬运 3.0 ↗</a></nav></header>
<section>
<div class="row intro">
<div><h1>从寻找物品到自主送达</h1><p id="intro"></p></div>
<div class="titleActions"><a href="outputs/reports/v4_demo.json" download>主片记录 ↓</a><a href="outputs/videos/v4_demo.mp4" download>下载完整演示 ↓</a></div>
</div>
<nav id="legs" aria-label="按搬运任务跳转"></nav>
<div class="view">
<div class="stage">
<video id="film" controls preload="metadata" playsinline poster="outputs/images/v4_demo.png" src="outputs/videos/v4_demo.mp4" aria-label="R1 家庭自主搬运仿真，含三路机载视角和在线地图"></video>
<nav id="chapters" aria-label="跳转至演示阶段"></nav>
</div>
<aside>
<div class="camhead"><h3>同步放大</h3><span>随主片播放</span></div>
<nav id="switch" aria-label="选择放大画面">
<button aria-pressed="true">头部</button><button aria-pressed="false">左腕</button><button aria-pressed="false">右腕</button><button aria-pressed="false">地图</button>
</nav>
<div id="screen"><canvas id="zoom" width="384" height="216" aria-label="视频中的机载画面"></canvas><span id="loading">播放后查看同步画面</span></div>
<p id="cameraInfo"></p>
<div id="legend" class="key" hidden>
<span style="--swatch:#69efd0">规划路线</span><span style="--swatch:#e7e9df">已占用</span><span style="--swatch:#ff795d">移动障碍</span>
</div>
</aside>
</div>
<div id="demoInfo"></div>
<p id="filmNote">右侧三路机载画面按记录姿态同步重放。首帧遮挡和深度噪声作用于控制器收到的观测。左下角地图来自在线建图，箭头表示机器人估计的位置与朝向。</p>
</section>
<nav><a href="outputs/images/v4_demo_control.png">查看用于控制的相机采样</a><a href="outputs/reports/v4_replay.json">查看视觉复算</a><a href="outputs/reports/v4_archive.json">查看独立采集记录</a></nav>
<section id="evaluation" aria-labelledby="expTitle">
<div class="row">
<div><h2 id="expTitle">两批独立种子的搬运评测</h2>
<p>两批实验使用互不重叠的种子。场景和样本量各自独立，成功率分别计算。</p></div>
<a id="report" download>下载本组报告 ↓</a></div>
<div id="groups" class="groups" role="group" aria-label="选择评测批次"></div>
<p id="brief"></p>
<div id="numbers" aria-live="polite"></div>
<p class="sideNote">分档统计按成功次数与实验总数显示。点击档位筛选，再次点击可取消。各档同时改变桌面偏航、光照、移动障碍速度、深度噪声和首次观测遮挡。</p>
<div id="levels" role="group" aria-label="选择扰动强度"></div>
<div class="tools">
<input type="search" id="seed" inputmode="numeric" placeholder="搜索种子编号" aria-label="搜索种子编号">
<select id="target" aria-label="目标物品"><option value="">全部物品</option></select>
<select id="hand" aria-label="执行手臂"><option value="">全部手臂</option><option value="left">左臂</option><option value="right">右臂</option><option value="none">未选臂</option></select>
<button id="fail" aria-pressed="false">只看失败</button><button id="clear">重置</button>
</div>
<p class="sideNote" id="matched" aria-live="polite"></p>
<div class="panel">
<div class="thead" aria-hidden="true"><span>种子</span><span>物品</span><span>档位</span><span>手臂</span><span>时长</span><span>持物距离</span><span>放置偏差</span><span>结果</span></div>
<div id="records"></div><p id="none" hidden>没有匹配记录，请调整筛选条件。</p>
<div id="paging"><button id="prev">上一页</button><span id="page"></span><button id="next">下一页</button></div>
</div>
<p class="note">展开记录可查看测量值、扰动参数和原始失败原因。缺失值用「—」表示。上方批次数据不随筛选改变。</p>
</section>
<section id="series">
<h3>三件物品连续搬运</h3>
<p id="seriesText"></p>
<nav><a href="outputs/videos/v4_mixed.mp4">播放改进版左右臂搬运　↗</a><a href="outputs/images/v4_mixed_control.png">查看纸盒、杯子与水瓶采样</a><a href="outputs/reports/v4_sequence.json">原放置策略</a><a href="outputs/reports/v4_reserve.json">多排放置策略</a></nav>
</section>
<section id="clips"><h2>左臂搬运与抓空恢复</h2>
<div>
<article><video controls preload="none" playsinline poster="outputs/images/v4_variants.png" src="outputs/videos/v4_variants.mp4" aria-label="果酱和柠檬连续搬运"></video>
<h3>连续两趟　·　果酱与柠檬</h3>
<p>两次都使用左臂。新增物品通过颜色和深度几何识别，分别沿用杯子与苹果的碰撞模型。</p>
<nav><a href="outputs/images/v4_variants_control.png">相机采样</a><a href="outputs/videos/v4_variants.mp4" download>下载录像 ↓</a></nav></article>
<article><video controls preload="none" playsinline poster="outputs/images/v4_recovery.png" src="outputs/videos/v4_recovery.mp4" aria-label="首次抓空与换位重试"></video>
<h3>抓取失败　·　重新观察与换位</h3>
<p>第一次闭合时注入张爪故障。约 37 秒，R1 检测到夹持不足，退开并移动约 8.6 厘米，随后再次抓取。</p>
<nav><a href="outputs/images/v4_recovery_control.png">相机采样</a><a href="outputs/videos/v4_recovery.mp4" download>下载录像 ↓</a></nav></article>
</div>
<p id="recheck"></p></section>
<footer><span>Unitree R1 EDU　·　MuJoCo 仿真</span><nav><a href="v3.html">自主搬运 3.0</a><a href="v21.html">全桌面搬运 2.1</a><a href="#top">回到顶部 ↑</a></nav></footer>
</main>
<script id="stats" type="application/json">%%RESULTS%%</script>
<script>
"use strict";
const $=id=>document.getElementById(id);
const results=%%PAIRDATA%%;
const pairSummary=r=>r.passed+" / "+r.n+" 次全程完成，累计送达 "+r.completed+" / "+r.scheduled_items+" 件";
$("seriesText").textContent="每次连续搬运三件，中间不重置。原放置策略有 "+pairSummary(results.pair[0])+"。增加多排候选和空间预留后，"+pairSummary(results.pair[1])+"。两次使用同一批种子，属于回归测试，单独统计。";
const rgb=results.rgb;
$("recheck").textContent="主片、果酱与恢复三段录像共 "+rgb.exposures+" 次控制观测，复算一致 "+rgb.perception_matched+" 次。重新渲染 "+rgb.thumbnails+" 张对照图，与首次采样对比有 "+rgb.changed_pixels+" 个像素不同，最大差值为 "+rgb.max_pixel_delta+" 个色阶。";
document.querySelectorAll("video").forEach(el=>el.addEventListener("play",()=>document.querySelectorAll("video").forEach(t=>{if(t!==el)t.pause()})));
const data=JSON.parse($("stats").textContent),demo=data.demo||Object.create(null);
const names={can:"红罐",bottle:"水瓶",apple:"苹果",box:"纸盒",jam:"果酱罐",lemon:"柠檬",cup:"咖啡杯"};
const arm={left:"左臂",right:"右臂"};
const safe=s=>String(s??"—").replaceAll("&","&amp;").replaceAll("<","&lt;").replaceAll(">","&gt;");
const fmt=(v,u="",places=2)=>Number.isFinite(v)?v.toFixed(places)+u:"—";

const clock=t=>String(Math.floor((t+.00001)/60)).padStart(2,"0")+":"+String(Math.floor(t+.00001)%60).padStart(2,"0");

// All four views sample the same decoded frame. No second decoder or network request.
const film=$("film"),canvas=$("zoom"),ctx=canvas.getContext("2d");
const windows=data.views||[[1508,380,384,216],[1508,608,384,216],[1508,836,384,216],[28,630,356,422]];
const captions=[
 "头部相机随头和腰转动。R1 用彩色图像识别目标，用深度估计桌面、物品和障碍的位置。",
 "左腕相机随左夹爪移动。左臂执行抓取时，腕部深度观测用于修正接近位置。",
 "右腕相机随右夹爪移动。右臂执行抓取时，腕部深度观测用于修正接近位置。",
 "地图随深度观测更新。三角形标出 R1 的位置和朝向，深色区域尚未观测。"
];
let crop=0,frameRequest=null;
const cover=new Image();
function paint(){
 const image=film.readyState>=2&&(!film.paused||film.currentTime>0||film.played.length)?film:cover;
 const scale=(image===film?film.videoWidth:image.naturalWidth)/1920;
 if(!scale)return;
 const [x,y,w,h]=windows[crop];
 ctx.drawImage(image,x*scale,y*scale,w*scale,h*scale,0,0,w,h);
 $("loading").hidden=true;
}
function refresh(){
 paint();
 if(!film.paused&&!film.ended)frameRequest=requestAnimationFrame(refresh);
 else frameRequest=null;
}
function showCamera(i){
 crop=i;
 for(const [index,b] of [...$("switch").children].entries())b.setAttribute("aria-pressed",index===crop);
 canvas.width=windows[i][2];canvas.height=windows[i][3];
 canvas.setAttribute("aria-label",$("switch").children[i].textContent+"同步放大画面");
 $("screen").classList.toggle("map",i===3);
 $("legend").hidden=i!==3;
 $("cameraInfo").textContent=captions[i];
 paint();
}
cover.onload=paint;
cover.src=film.poster;
$("switch").onclick=e=>{if(e.target.matches("button"))showCamera([...$("switch").children].indexOf(e.target))};
film.addEventListener("playing",()=>{if(frameRequest===null)refresh()});
for(const evt of ["seeked","pause","loadeddata","ended"])film.addEventListener(evt,paint);
showCamera(0);

const palette={can:"#e85b49",apple:"#74b554",box:"#9866cf",bottle:"#4692d8",cup:"#ef9137",lemon:"#efd551",jam:"#ac4363"};
const title=k=>names[k]||safe(k);
const legs=demo.legs;
const stageNames={EXPLORE:"环视",RETURN:"返回",SEARCH:"找物",PRE_GRASP:"抓取",NAV_GOAL:"搬运",YIELD:"通行",PRE_PLACE:"放置"};
const legEvents=l=>l.events.filter(e=>stageNames[e.state]&&
 (e.state!=="YIELD"||e.start>=l.aligned_s)).filter((e,i,a)=>a.findIndex(p=>p.state===e.state)===i);
const entry=l=>l.events.find(e=>e.state==="PRE_GRASP")?.start??l.start_s;
$("intro").textContent="演示种子 "+demo.seed+"，仿真时长 "+clock(demo.duration_s)+"，送达 "+demo.completed+" / "+demo.items.length+" 件。选择物品可跳至抓取时刻。";
$("legs").innerHTML=legs.map((l,i)=>'<button data-t="'+entry(l)+'"><i style="--tint:'+(palette[l.label]||"#f3be6a")+'"></i><span><strong>'+String(i+1).padStart(2,"0")+'　'+title(l.label)+'</strong><small>'+clock(entry(l))+' · '+(arm[l.side]||"未选臂")+'</small></span></button>').join("");
let current=-1,marks=[],pending=null;
function sync(t){
 const i=Math.max(0,legs.findLastIndex(l=>l.start_s<=t+.001));
 if(current!==i){
  current=i;
  const l=legs[i];
  [...$("legs").children].forEach((b,j)=>b.setAttribute("aria-current",i===j));
  marks=legEvents(l);
  $("chapters").innerHTML=marks.map(e=>'<button data-t="'+e.start+'">'+stageNames[e.state]+'<time>'+clock(e.start)+'</time></button>').join("");
  $("demoInfo").innerHTML=[["当前物品",title(l.label)],["机械臂",arm[l.side]||"—"],["持物行走",fmt(l.carry_m," m")],["可选放置点",fmt(l.open_slots,"",0)],["放置偏差",fmt(l.placement_mm," mm")]].map(([a,b])=>'<span>'+a+'　<strong>'+b+'</strong></span>').join("");
 }
 const j=marks.findLastIndex(e=>e.start<=t+.001);
 [...$("chapters").children].forEach((b,k)=>b.setAttribute("aria-current",k===j));
}
function jump(t){
 sync(t);
 if(!film.readyState){pending=t;return}
 pending=null;
 film.currentTime=t;
 film.play().catch(()=>null);
}
for(const key of ["legs","chapters"])$(key).onclick=e=>{const b=e.target.closest("button");if(b)jump(Number(b.dataset.t))};
film.addEventListener("loadedmetadata",()=>{if(pending!==null)jump(pending)});
film.addEventListener("timeupdate",()=>{if(pending===null)sync(film.currentTime)});
sync(0);

const groups={v31:"V3.1 · 冻结测试",v4:"V4.0 · 新批次"};
const levels=["低扰动","中扰动","高扰动"],size=12;
let mode,rows=[],selected=[],page=0,level=null,failed=false;
const won=rs=>rs.filter(r=>r.success).length;
const percent=rs=>rs.length?fmt(100*won(rs)/rs.length,"%",1):"—";
const band=r=>r.settings?.level;
const line=(k,v)=>'<div>'+k+'<b>'+v+'</b></div>';
function card(k){
 const rs=data.batches[k],ok=won(rs);
 return '<button data-mode="'+k+'"><span class="row"><strong>'+groups[k]+'</strong><b>'+percent(rs)+'</b></span>'+
 '<span class="bar"><i style="width:'+100*ok/rs.length+'%"></i></span><small><span>'+rs.length+' 次实验</span><span>成功 '+ok+'</span><span>失败 '+(rs.length-ok)+'</span></small></button>';
}
$("groups").innerHTML=Object.keys(groups).map(card).join("");
$("groups").onclick=e=>{const b=e.target.closest("button");if(b)choose(b.dataset.mode)};
function choose(k){
 mode=k;rows=data.batches[k];
 [...$("groups").children].forEach(b=>b.setAttribute("aria-pressed",b.dataset.mode===k));
 $("report").href="outputs/reports/"+mode+"_evaluation.json";
 $("report").textContent="下载 "+(k==="v31"?"V3.1":"V4.0")+" 数据 ↓";
 const ok=rows.filter(r=>r.success);
 function mean(key,unit){
  const vals=ok.map(r=>r[key]).filter(Number.isFinite);
  return vals.length?fmt(vals.reduce((s,v)=>s+v,0)/vals.length,unit):"—";
 }
 const target=rows.length===300?' 预设目标为成功率严格超过 90%，本批'+(ok.length>270?'达到':'未达到')+'目标。':'';
 $("brief").innerHTML="<b>"+groups[k]+"</b>　"+(k==="v31"?"固定 V3.0 控制程序，改变场景和传感器条件。":"由深度观测估计桌面，用惯性、关节和视觉观测更新定位。")+target;
 $("numbers").innerHTML=line("成功样本平均时长",mean("duration_s"," s"))+line("成功样本平均持物距离",mean("carry_m"," m"))+
  line("成功样本平均放置偏差",mean("placement_mm"," mm"))+line("跌倒 / 掉落次数",["fall","dropped"].map(f=>rows.some(r=>r[f]!=null)?rows.filter(r=>r[f]).length:"—").join(" / "));
 $("levels").innerHTML=levels.map((v,i)=>{
   const rs=rows.filter(r=>band(r)===i);
   return '<button data-level="'+i+'" '+(rs.length?"":"disabled")+'><b>'+v+'</b><small>'+won(rs)+' / '+rs.length+'　'+percent(rs)+'</small></button>';
 }).join("");
 $("target").options.length=1;
 for(const v of new Set(rows.flatMap(r=>r.items).filter(Boolean)))$("target").add(new Option(names[v]||v,v));
 reset();
}
const pos=v=>Array.isArray(v)?v.map(n=>fmt(n,"",3)).join(", "):"—";
function row(r){
 const k=r.settings||{},level=levels[k.level]||"—",items=r.items.map(title).join("、");
 const table=typeof r.source==="string"?safe(r.source):r.source?.desk?pos(r.source.desk.slice(0,2))+" m":"—";
 const facts=[
 ["机械臂",arm[r.side]||"—"],["取物桌 / 桌心坐标",table],["仿真时间",fmt(r.duration_s," s")],
 ["规划距离",fmt(r.planned_distance_m," m")],["持物距离",fmt(r.carry_m," m")],["放置偏差",fmt(r.placement_mm," mm")],
 ["等待时间",fmt(r.wait_s," s")],["观测次数",fmt(r.views,"",0)],["定位均方根误差",fmt(r.localization_rms_mm," mm")],
 ["深度噪声标准差",fmt(k.sigma_mm," mm",3)],["首帧遮挡宽度",fmt(k.occlusion*100,"%",1)],
 ["光照倍率",fmt(k.light," ×")],["障碍速度倍率",fmt(k.speed_scale," ×")],
 ["A / B / C 桌偏航",["A","B","C"].map(x=>fmt(k.angles?.[x]*180/Math.PI,"°",1)).join(" / ")]];
 return '<details><summary><span class="mono">'+safe(r.seed)+'</span><span>'+items+'</span><span>'+level+'</span><span>'+(arm[r.side]||"—")+'</span><span>'+fmt(r.duration_s," s",1)+'</span><span>'+fmt(r.carry_m," m")+'</span><span>'+fmt(r.placement_mm," mm")+'</span><span class="status '+(r.success?"":"failed")+'">'+(r.success?"成功":"失败")+'</span></summary>'+
 '<div class="more wrap">'+(!r.success?'<p class="reason"><b>失败原因　</b>'+safe(r.reason||"未记录原因")+'</p>':"")+
 '<dl>'+facts.map(([a,b])=>'<div><dt>'+a+'</dt><dd>'+b+'</dd></div>').join("")+'</dl></div></details>';
}
function display(){
 const count=Math.ceil(selected.length/size);
 $("none").hidden=selected.length>0;
 $("records").innerHTML=selected.slice(page*size,(page+1)*size).map(row).join("");
 $("matched").textContent=groups[mode]+"　匹配 "+selected.length+" / "+rows.length+" 条　成功 "+won(selected)+"　失败 "+(selected.length-won(selected));
 $("paging").hidden=count<2;
 $("prev").disabled=page===0;$("next").disabled=page>=count-1;
 $("page").textContent=(page+1)+" / "+count;
}
function filter(){
 const query=$("seed").value.trim(),target=$("target").value,hand=$("hand").value;
 selected=rows.filter(r=>String(r.seed).includes(query)&&(!target||r.items.includes(target))&&
 (!hand||(r.side||"none")===hand)&&(level===null||band(r)===level)&&(!failed||!r.success));
 [...$("levels").children].forEach((b,i)=>b.setAttribute("aria-pressed",i===level));
 $("fail").setAttribute("aria-pressed",failed);page=0;display();
}
function reset(){for(const k of ["seed","target","hand"])$(k).value="";level=null;failed=false;filter()}
$("levels").onclick=e=>{const b=e.target.closest("button");if(b){const i=Number(b.dataset.level);level=level===i?null:i;filter()}};
$("prev").onclick=()=>{page--;display()};
$("next").onclick=()=>{page++;display()};
for(const k of ["seed","target","hand"])$(k).oninput=filter;
$("fail").onclick=()=>{failed=!failed;filter()};
$("clear").onclick=reset;
choose("v31");
</script>
</body>
</html>"""

if __name__ == "__main__":
    main()
