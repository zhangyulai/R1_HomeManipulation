"""One physically executed transfer, with no map loaded at startup."""

import re
from argparse import ArgumentParser
from datetime import datetime
from contextlib import nullcontext
from v5.cli import request
from v41.hand import select
from vision.yolo import Detector
from scripts.safety import guard, inside
from .house import read_json, path, write, require, folder, digest, clean
from .trial import build, cold
import cv2


def parse(text):
    text = re.sub("客厅的?(?:桌子|茶几|桌面|桌)(?:上)?", "客厅桌上", text)
    text = re.sub("帮我找一罐", "帮我找", text).replace("可乐易拉罐", "可乐")
    obj = request(text)
    require(
        len(obj) == 1 and obj[0] in ["can", "cup", "apple", "bottle", "box"],
        "请输入可乐、苹果、杯子、纸盒或水瓶中的一种",
    )
    return obj


def choose(key):
    if 610000 <= key < 610100:
        return read_json(path("development"))[key - 610000]
    require(600000 <= key < 600100, "case number")
    return read_json(path("plan"))["cases"][key - 600000]


def main():
    guard()
    p = ArgumentParser(description=__doc__)
    p.add_argument("--case", type=int, default=610007)
    p.add_argument("--request")
    p.add_argument(
        "--refined",
        action="store_true",
        help="Use the separate post-evaluation controller",
    )
    p.add_argument("--arm", choices=["left", "right", "auto"], default="auto")
    p.add_argument("--name", default=datetime.now().strftime("take_%Y%m%d_%H%M%S"))
    group = p.add_mutually_exclusive_group()
    for k in ["record", "fast", "live", "smoke", "capture"]:
        group.add_argument("--" + k, action="store_true")
    o = p.parse_args()
    cv2.setNumThreads(1)
    c = choose(o.case)
    if o.request:
        c = dict(c, order=parse(o.request))
    label = o.name
    require(
        re.fullmatch("[a-z][a-z0-9_]{0,32}", label) is not None,
        "use a unique lowercase English name",
    )
    store = not (o.fast or o.live or o.smoke)
    if store:
        require(
            not path(label).exists()
            and not inside("outputs/sensors/v6_" + label + ".npz").exists(),
            "choose a new name",
        )
    from .retest import controller

    with controller() if o.refined else nullcontext():
        execute(c, o, label, store)


def execute(c, o, label, store):
    t = build(c, Detector(), store, True)
    select(t, o.arm)
    if o.live or o.smoke:
        from whole_table.cli import live

        return live(t, o.smoke)
    if store:
        from .capture import capture

        r = capture(t, label)
    else:
        r = t.run()
    r.update(
        refinement=digest("v6/retest.py") if o.refined else None,
        physical_success=r["success"],
        physical_reason=r["reason"],
        arm_selection=o.arm,
    )
    r["reason"] = cold.assess(r)
    r["success"] = r["reason"] is None
    if store:
        out = folder(label)
        t.nav.memory.save(out, t.nav.grid, t.odom)
        r["map_sha256"] = {
            k: digest(out / k) for k in ["map.npz", "places.json", "slam.npz"]
        }
        write(path(label), clean(r))
    print(
        "RESULT",
        r["success"],
        r["reason"],
        r["duration_s"],
        r["collision"][:1],
        flush=True,
    )
    require(r["success"], "incomplete run")
    if store:
        require(r["physics"]["success"], "motor audit")
        if not o.capture:
            from .film import render

            render(label)


if __name__ == "__main__":
    main()
