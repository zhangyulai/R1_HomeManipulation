"""Package a standalone HTML investigation view, plus a lossless UTF-8 trial sheet."""

import base64, csv, io, json
import cv2, numpy as np
from scripts.safety import inside, guard
from .house import path, folder, read_json, require
NAMES = {"can": "可乐", "cup": "杯子", "bottle": "水瓶", "box": "纸盒", "apple": "苹果"}
from v54.blind import found


def get(key):
    return read_json(path(key))


def samples(name):
    with np.load(inside("outputs/traces/v6_" + name + ".npz"), allow_pickle=False) as z:
        pts = z["cloud_xyzrgb"]
        tim = z["cloud_t"]
        require(
            len(tim) == len(pts) and np.all(np.diff(tim) >= 0) and tim[-1] < 655,
            "point time",
        )
        data = np.zeros((len(pts), 11), np.uint8)
        data[:, :6] = np.rint(pts[:, :3] * 1000).astype("<i2").view(np.uint8)
        data[:, 6:9] = np.clip(pts[:, 3:], 0, 255).astype(np.uint8)
        data[:, 9:] = np.ceil(tim * 100).astype("<u2").reshape(-1, 1).view(np.uint8)
        return base64.b64encode(data).decode()


def mapdata(c):
    stem = "floor_" + str(c["key"])
    r = get(stem)
    area = r["coverage"]
    with np.load(folder(stem) / "map.npz") as m, np.load(
        folder(stem) / "floor.npz"
    ) as f:
        grid = m["static"]
        rgb = np.full(grid.shape + (3,), [235, 235, 225], np.uint8)
        rgb[grid == 1] = [173, 217, 203]
        rgb[grid == 2] = [80, 104, 105]
        rgb[f["reference"] & (grid != 1)] = [241, 109, 64]
        ok, blob = cv2.imencode(".png", rgb[:, :, ::-1])
        require(ok, "map png")
        return dict(
            name=c["home"]["name"],
            outline=c["home"]["outline"],
            base=c["pose"],
            origin=m["origin"].tolist(),
            res=float(m["resolution"]),
            data="data:image/png;base64," + base64.b64encode(blob).decode(),
            coverage=area["free_recall"],
            count=area["marked_free"],
            total=area["total"],
            key=stem,
            success=r["success"],
        )


def transfer(c):
    stem = "trial_" + str(c["key"])
    r = get(stem)["row"]
    leg = (r.get("legs") or [{}])[0]
    fingers = r.get("finger_tests", [])
    track = [[0, 0, 0, False]] + [
        [q["end_s"], *q["pose"][:2], q["loaded"]] for q in r.get("route", [])
    ]
    guests = [
        [e["t"], *e["cart"]]
        for e in r.get("observations", [])
        if e.get("cart") is not None
    ]
    events = [[x.get("start", x["end"]), x["state"]] for x in r.get("events", [])]

    def count(k):
        return sum(len(x["missing"]) for x in fingers if x["phase"] == k)

    return dict(
        key=c["key"],
        stem=stem,
        house=c["index"],
        label=NAMES[c["order"][0]],
        initial=c["pose"],
        miss=c["miss"],
        ok=r["success"],
        why=r["reason"],
        found=found(r),
        fall=r.get("fall"),
        dropped=r.get("dropped"),
        collision=bool(r.get("collision")),
        guest=r.get("person_audit", {}).get("contact_steps"),
        sec=r.get("duration_s", 0),
        requests=r.get("views", 0),
        wrist=r.get("servo", {}).get("updates", 0),
        retry=r.get("servo", {}).get("retries", 0),
        arm=leg.get("side"),
        carry=leg.get("carry_m"),
        error=leg.get("placement_mm"),
        phase=events,
        track=track,
        guests=guests,
        crossings=len(r.get("guarded_crossings", [])),
        return_trip=bool(r.get("transfers")),
        pinch=count("CLOSE_GRIPPER"),
        unload=count("RELEASE_CAN"),
    )


def movies():
    one = get("arrival")
    label = {
        "EXPLORE": "空地图扫描",
        "NAV_SOURCE": "前往工作台",
        "SEARCH": "检查桌面",
        "APPROACH_CAN": "腕部相机对准",
        "LIFT_CAN": "夹取并抬起",
        "NAV_GOAL": "持物行走",
        "YIELD": "观察与通行",
        "LOWER_CAN": "放到桌面",
        "RELEASE_CAN": "松开手指",
        "FINAL_STAND": "恢复站立",
    }
    chapters = [[0, "从客厅出发"]]
    for e in one["events"]:
        if e["state"] in label:
            chapters.append([e["start"], label[e["state"]]])
    for e in one["visitors"]["passes"]:
        if not e["loaded"]:
            chapters.append([e["start"], "空手穿过通道"])
    chapters.sort()
    leg = one["legs"][0]
    hero = dict(
        stem="arrival",
        title="陌生住宅取可乐",
        sec=one["duration_s"],
        chapters=chapters,
        note=f"开发住宅 · 零历史地图 · 右手持罐行走 {leg['carry_m']:.2f} 米 · 放置误差 {leg['placement_mm']:.2f} 毫米",
        proof="arrival_audit",
    )
    relay = get("relay_repeat")
    chapters = [
        [
            leg["start_s"],
            f"{i+1:02d}　{NAMES[leg['label']]} · "
            + ("取回" if leg["reverse"] else "送出"),
        ]
        for i, leg in enumerate(relay["legs"])
    ]
    return [
        hero,
        dict(
            stem="relay",
            title="随机顺序连续 20 趟",
            sec=relay["duration_s"],
            chapters=chapters,
            note="已建图住宅 8510 · 单次初始化 · 交错往返 · 指垫力和桌面接触显示取自 50 Hz 归档",
            proof="relay_repeat_verify",
        ),
    ]


def spreadsheet(data, homes):
    s = io.StringIO(newline="")
    w = csv.writer(s)
    w.writerow(
        [
            "任务",
            "户型",
            "物品",
            "起点X(m)",
            "起点Y(m)",
            "朝向(rad)",
            "首次空抓预设",
            "视觉确认目标",
            "整趟成功",
            "失败原因",
            "环境碰撞",
            "与行人接触步数",
            "跌倒",
            "掉落",
            "秒",
            "曝光数",
            "腕部更新",
            "重抓次数",
            "机械臂",
            "持物距离(m)",
            "放置误差(mm)",
            "夹紧支撑异常样本",
            "卸力支撑异常样本",
            "原始文件",
        ]
    )
    for r in data:
        w.writerow(
            [
                r["key"],
                homes[r["house"]]["name"],
                r["label"],
                *r["initial"],
                int(r["miss"]),
                int(r["found"]),
                int(r["ok"]),
                r["why"],
                int(r["collision"]),
                r["guest"],
                r["fall"],
                r["dropped"],
                r["sec"],
                r["requests"],
                r["wrist"],
                r["retry"],
                r["arm"],
                r["carry"],
                r["error"],
                r["pinch"],
                r["unload"],
                f"v6_{r['stem']}.json",
            ]
        )
    return s.getvalue().encode("utf-8-sig")


def build():
    p = get("plan")
    runs = [transfer(c) for c in p["cases"]]
    homes = [mapdata(c) for c in p["surveys"]]
    s = get("results")["summary"]
    require(
        len(runs) == 100
        and sum(t["ok"] for t in runs) == s["passed"]
        and sum(t["found"] for t in runs) == s["found"]
        and sum(t["pinch"] for t in runs) == s["closing"]["gaps"]
        and sum(t["unload"] for t in runs) == s["release"]["gaps"],
        "display values",
    )
    overview = inside("outputs/reports/v6_overview.json")
    payload = dict(
        homes=homes,
        rows=runs,
        stats=s,
        films=movies(),
        cloud=samples("arrival"),
        overview=read_json(overview),
    )
    viewer = inside("v6/viewer.html").read_text()
    content = json.dumps(
        payload, ensure_ascii=False, allow_nan=False, separators=(",", ":")
    ).replace("</", "<\\/")
    return viewer.replace("/*DATA*/", content), spreadsheet(runs, homes)


if __name__ == "__main__":
    guard()
    data, csvdata = build()
    for name, body in [
        ("v6.html", data.encode()),
        ("outputs/reports/v6_trials.csv", csvdata),
    ]:
        dest = inside(name)
        tmp = inside(".tmp/v6/" + dest.name)
        tmp.write_bytes(body)
        tmp.replace(dest)
    print("Published", len(data), "chars", len(csvdata), "bytes")
