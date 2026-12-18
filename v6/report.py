"""Generate the offline summary from scored records."""

from .page import get, NAMES
from .house import path, write, require
from . import retest
from scripts.safety import inside, guard


def marks(base):
    s = base["summary"]
    c = base["coverage"]
    targets = get("protocol")["thresholds"]
    return dict(
        delivery=s["passed"] / s["n"] >= targets["delivery"],
        found=s["found"] / s["n"] >= targets["found"],
        recovery=s["recovery"][0] / s["recovery"][1] >= targets["recovery"],
        each_floor=c["complete"] == 10 and min(c["rates"]) >= targets["each_floor"],
        person_steps=s["guest_contacts"] <= targets["person_steps"]
        and s["monitor"] == s["steps"],
        falls=s["fall"] <= targets["falls"],
    )


def summary(data):
    base = data["summary"]
    area = data["coverage"]
    return f"""**首轮送达 {base['passed']}/{base['n']}**，视觉确认 {base['found']}/{base['n']}，预设首次空抓后重试送达 {base['recovery'][0]}/{base['recovery'][1]}。人机接触 {base['guest_contacts']} 步，环境碰撞 {base['collision']} 趟，跌倒 {base['fall']} 次，掉落 {base['dropped']} 次。十套住宅分别完成独立建图，{area['over98']} 套达到 98%，最低 {min(area['rates']):.3%}。"""


def relay_text(key):
    r = get(key)
    proof = get(key + "_verify")
    replay = proof["replay"]
    return f"""一次初始化，{r['completed']}/20 趟完成，共 {r['duration_s']:.2f} 秒。按 500 Hz 重放 {replay['steps']:,} 步，逐项比对 {replay['identical_states']:,} 个 50 Hz 状态。首条指令开始后支撑中断 {len(replay['all_support_gaps'])} 步，夹紧异常 {len(replay['close_support_gaps'])} 步，卸力期间离桌 {len(replay['release_table_gaps'])} 步。严格检查{'通过' if proof['ok'] else '未通过'}。"""


def overview():
    crowd = get("crowd_verify")
    clutter = get("clutter_verify")
    checks = retest.review()
    prefix = get("relay_prefix")
    cold = get("newrelay_main")
    sections = [
        dict(
            title="双行人与临时封路",
            note=f"""五个已知布局，随机交通条件下 {crowd['passed']}/{crowd['trials']} 次完成。两人按预设轨迹移动，其中第二人二次停步 {crowd['second_pause_trials']} 次，视觉明确识别 {crowd['second_pauses_identified']} 次。持续封路对照中持物等待 {crowd['negative']['blocked_s']:.2f} 秒后超时，未送达。""",
            links=[
                ["查看 21 条时间轴", "v6_crowd_timeline.html"],
                ["核验记录", "v6_crowd_verify.json"],
            ],
        ),
        dict(
            title="遮挡与物品换位",
            note=f"""已知住宅内 {clutter['delivered']}/{clutter['n']} 次送达。每次重置物理场景，跨次保留观测记忆。正面未找到、侧移后检出 {clutter['hidden_then_detected']} 次，{clutter['stale']} 次排除了已腾空的位置，{clutter['shifted']} 次识别同桌换位。""",
            links=[
                ["查看相机原图与检测框", "v6_clutter.html"],
                ["核验记录", "v6_clutter_verify.json"],
            ],
        ),
        dict(
            title="已建图住宅连续取送",
            note=relay_text("relay_repeat")
            + f"""首跑完成 19 趟后进程中断。整轮重新启动，前 {prefix['steps']:,} 步电机指令与首跑逐字节一致。""",
            links=[
                ["完整重放", "v6_relay_repeat_verify.json"],
                ["中断记录", "v6_relay_interrupted.json"],
                ["前缀比对", "v6_relay_prefix.json"],
            ],
        ),
        dict(
            title="空地图连续取送 · " + cold["home"]["name"],
            note="固定起点和同一物品顺序，换用新外墙，初始地图为空。"
            + relay_text("newrelay_main"),
            links=[
                ["重放核验", "v6_newrelay_main_verify.json"],
                ["原始数据", "v6_newrelay_main.json"],
            ],
        ),
        dict(
            title="首轮未通过项复测",
            note=f"""保持原场景、起点和扰动条件，改进通道端点绕行、收臂净空与闭爪前对准。{sum(t['success'] for t in checks)}/{len(checks)} 次复测通过。修正基于已知失败，未计入盲测。""",
            links=[
                [
                    str(t["key"]) + (" 通过" if t["success"] else " 未通过"),
                    f"v6_retest_{t['key']}.json",
                ]
                for t in checks
            ],
        ),
    ]
    for obj in sections:
        for _, file in obj["links"]:
            require(inside("outputs/reports/" + file).is_file(), file)
    return dict(sections=sections)


README_BEGIN = "<!-- v6:results:start -->"
README_END = "<!-- v6:results:end -->"


def readme():
    """Generate only the measured results. Keep instructions editable in Markdown."""
    data = get("results")
    stats, area = data["summary"], data["coverage"]
    won, trials = stats["recovery"]
    return f"""{README_BEGIN}

| 首轮指标 | 结果 | 统计口径 |
| --- | ---: | --- |
| 整趟送达 | **{stats['passed']}/{stats['n']}** | 每个预先固定的任务计一次，保留失败 |
| 视觉确认 | {stats['found']}/{stats['n']} | 观察到的目标类别与指令一致 |
| 首次空抓后的送达 | {won}/{trials} | 预设空抓的任务子集，已计入首轮 |
| 平均放置误差 | {stats['placement_mm']:.2f} mm | 仅统计成功任务 |
| 碰撞与失稳 | {stats['collision']} 趟环境碰撞 | 人机接触 {stats['guest_contacts']} 步，跌倒 {stats['fall']} 次，掉落 {stats['dropped']} 次 |
| 可达地面召回率 | 最低 {min(area['rates']):.3%} | 独立扫描 {area['complete']} 户，逐户计算 |

{README_END}"""


def progress():
    data = get("results")
    s, area = data["summary"], data["coverage"]
    floors = get("plan")["surveys"]
    mapping = "\n".join(
        f"| {c['home']['name']} | {s['by_layout'][i][0]}/10 | {r:.3%} | [独立建图](outputs/reports/v6_floor_{c['key']}.json) |"
        for i, (c, r) in enumerate(zip(floors, area["rates"]))
    )
    items = "、".join(f"{NAMES[k]} {a}/{b}" for k, (a, b) in s["by_object"].items())
    runs = retest.review()
    fixes = "\n".join(
        f"| [{t['key']}](outputs/reports/v6_trial_{t['key']}.json) | {t['original']} | [{('通过' if t['success'] else t['reason'])}](outputs/reports/v6_retest_{t['key']}.json) | {t['seconds']:.2f} | {t['gaps']} |"
        for t in runs
    )
    flags = marks(data)
    cup = get("retest_600089")["row"]
    clear = get("retest_600044")["row"]
    shot = get("arrival")
    photos = get("arrival_audit")["images"]
    a = shot["legs"][0]
    crowd, clutter = get("crowd_verify"), get("clutter_verify")
    resume = get("relay_prefix")
    special = overview()["sections"]
    texts = []
    for label, name in [
        ("已建图住宅 8510", "relay_repeat"),
        ("新住宅、空地图", "newrelay_main"),
    ]:
        diag = get(name + "_verify")
        play = diag["replay"]
        texts.append(
            f"""**{label}**　{relay_text(name)}左右臂分别完成 {diag['arms'].get('left',0)} 和 {diag['arms'].get('right',0)} 次，最大放置误差 {diag['max_error_mm']:.2f} 毫米。初始化时物品距桌面约 50 微米，首条任务开始前单列 {len(play['startup_settling_steps'])} 个未接触采样。[逐步复核](outputs/reports/v6_{name}_verify.json)"""
        )
    return f"""## V6.0 · 全屋随机起步与长时间连续取送

[交互记录](v6.html) · [控制器与阈值](outputs/reports/v6_protocol.json) · [预先固定的任务](outputs/reports/v6_plan.json) · [原始汇总](outputs/reports/v6_results.json) · [逐次表](outputs/reports/v6_trials.csv) · [启动方式](README.md)

清理旧版文件后，核验程序将 V6 的实验统计、连续任务、复测及录像结果与[原始核验记录](outputs/reports/v6_verify_original.json)逐项比对。原路径仍用于标识各项输入，文件位置见[清单](v6/manifest.json)。

### 首轮 100 次

{summary(data)}

首轮按预先锁定的 100 个任务编号计数。整趟成功至少 95%，视觉确认至少 98%，首次空抓组至少 95%，每套住宅实测地面至少 98%，与人接触及跌倒均为零。预设六项门槛通过 {sum(flags.values())}/6。确认目标要求桌面检查记录的类别匹配指令。整趟成功另需实际抓取、带载通过、放置和站稳。空抓组分母包含所有预设故障，未走到首次抓取也计入。

十套住宅程序化生成，外墙、凹进、书房、玄关、软装和桌椅摆位有变化，仍沿用开放式主通道、两侧工作区的布置规则与已知物品类别。控制器利用工作台长边的可接近侧和横向人流估计朝向。每户以 4 厘米栅格在与入口连通、离静态障碍至少 59 厘米、离行人运动线段至少 82 厘米的区域分十层抽取位置，朝向全周均匀随机。起点筛选和评分能读场景几何，控制端从零里程计和空白地图出发。单个行人按随机初相运动。

每次独立重置。批量执行中两个工作进程收到终止信号，调度器按原清单补足无落盘结果的编号。已落盘失败全部保留。开发场景、复测和各专项均不进入这 100 次。

| 户型 | 首轮通过 | 独立扫描覆盖率 | 原始记录 |
| --- | ---: | ---: | --- |
{mapping}

按物品统计为{items}。成功任务中左手 {s['arms']['left']} 次、右手 {s['arms']['right']} 次，累计持物 {s['carry_m']:.2f} 米，平均放置误差 {s['placement_mm']:.2f} 毫米。全部任务监测 {s['monitor']:,}/{s['steps']:,} 个物理步。夹紧阶段 {s['closing']['samples']:,} 个采样中 {s['closing']['gaps']} 个缺乏桌面或双指支撑，卸力阶段 {s['release']['samples']:,} 个采样中 {s['release']['gaps']} 个无桌面支撑。此监测只涵盖两个窗口。

独立全屋扫描从入口附近单独出发，使用移动椅场景。头部深度反投影，地面高度容差 3.2 厘米，3×3 闭运算填补局部小孔。7 厘米网格内离静态障碍超过 34 厘米、与起点四连通的地面中，{area['marked']:,}/{area['total']:,} 格标记为可通行。该指标是可达地面召回率，不能代表家具识别准确率。取送不载入这些地图。网页回看采用重置坐标对齐测得的地图和规划站位，不作为控制输入。

### 失败定位与事后复测

| 首轮编号 | 首轮失败位置 | 同条件复测 | 秒 | 手指支撑异常采样 |
| --- | --- | --- | ---: | ---: |
{fixes}

通道侧端的起点会落在无限延长的禁行带内。复测在观测端点外先走一小段远离人流的路线，复扫后再进入常规路径。[开发场景 610012](outputs/reports/v6_refinement_development.json)中，原绕行段超出本地规划窗口，44.42 秒时停止。改用短段后，连同首次空抓重试在 217.92 秒内完成。600044 放稳罐子后左指垫擦碰客厅桌，复测在 42 厘米前伸时优先选择留出 35 厘米站位净空的可放置区域。600089 的杯心视觉估计趋于稳定，但末端仍有约 6.6 毫米偏差。复测将水平残差以每 100 毫秒至多 2.5 毫米的增量反馈给 IK，保持 5.5 毫米闭爪门槛。复测中，600044 的放置误差为 {clear['legs'][0]['placement_mm']:.2f} 毫米，600089 的闭爪前偏差为 {cup['servo']['attempts'][-1]['close_error_mm']:.2f} 毫米。以上修正基于已见失败，复测未替换首轮记录，不能据此推算新控制器的总体成功率。

### 连续 20 趟与严格接触审计

[任务顺序](outputs/reports/v6_relay_plan.json)使用两组带种子的五类物品排列。每次送出两件，反序取回，剩余一件单独往返。两组对比保留同一起点、物品和任务顺序，移动障碍为一把被动摆动的办公椅。随机性来自预先抽取的排列，运行中没有外部临时下单。每趟核对抬升、持物、移动、双指接触、松爪、站稳及位置误差。接触采样间隔 2 毫秒。夹爪按已识别物品的标称半径、编码器和分段目标控制，单指接触初期限制压紧力，再平滑增力。

{texts[0]}

[首次进程](outputs/reports/v6_relay_interrupted.json)在完成 19 趟后退出，状态 143。保留原始电机流和日志。重新开始的整轮有 {resume['steps']:,} 步与中断前逐字节一致，见[比对结果](outputs/reports/v6_relay_prefix.json)。长视频只用重跑的完整轨迹，分段编码共享同一仿真时钟，最终逐帧解码检查连续时间戳。

{texts[1]}

### 动态与遮挡专项

{special[0]['note']}独立重放 {crowd['replay_steps']:,} 个控制步，与人及移动椅分别接触 {crowd['person_contact_steps']} 和 {crowd['chair_contact_steps']} 步。[拥堵时间轴](outputs/reports/v6_crowd_timeline.html) · [复核](outputs/reports/v6_crowd_verify.json)

{special[1]['note']}核对 {clutter['steps']:,} 个物理步、{clutter['wrist_frames']} 帧腕部观测。开发阶段的失败记录另行保留。[相机证据](outputs/reports/v6_clutter.html) · [复核](outputs/reports/v6_clutter_verify.json)

### 视频与传感器

[从空地图取可乐](outputs/videos/v6_arrival.mp4)使用开发编号 610007，{shot['duration_s']:.2f} 秒，右臂持物 {a['carry_m']:.2f} 米，放置误差 {a['placement_mm']:.2f} 毫米。控制器按需取样，实际用到头部 {photos['cameras']['head']} 帧和右腕 {photos['cameras']['right_wrist']} 帧。三路画中画按当前姿态同步重绘，展示用左腕视角未参与本次闭环。[控制与图像复核](outputs/reports/v6_arrival_audit.json)

[已建图住宅连续取送](outputs/videos/v6_relay.mp4)左侧显示任务进度、两块指垫的法向力和桌面接触。画面采用 50 Hz 记录重绘为 30 fps。500 Hz 检查以原始控制流独立积分，详见[综合核验](outputs/reports/v6_verify.json)。

"""


def books():
    return {"README.md": readme(), "PROGRESS.md": progress()}


def document(original, section):
    """Preserve author-written README content and regenerate the experiment book."""
    if section.startswith(README_BEGIN):
        require(original.count(README_BEGIN) == original.count(README_END) == 1,
                "README needs exactly one results block")
        prefix, _, rest = original.partition(README_BEGIN)
        _, end, suffix = rest.partition(README_END)
        require(end and section.endswith(README_END), "invalid README results block")
        return prefix + section + suffix
    title = original.partition("\n")[0]
    require(title.startswith("# ") and title[2:].strip(), "missing document title")
    require(section.startswith("## V6.0"), "expected V6 release notes")
    return title + "\n\n" + section.rstrip() + "\n"


def insert(book, section):
    p = inside(book)
    original = p.read_text()
    text = document(original, section)
    if text != original:
        dest = inside(".tmp/v6/" + book)
        dest.parent.mkdir(exist_ok=True)
        dest.write_text(text)
        dest.replace(p)


if __name__ == "__main__":
    guard()
    obj = overview()
    docs = books()
    write(path("overview"), obj)
    for book, section in docs.items():
        insert(book, section)
