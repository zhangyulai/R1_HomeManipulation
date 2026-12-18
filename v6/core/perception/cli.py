"""Run the combined film scenario or one matched evaluation start."""

from argparse import ArgumentParser
from datetime import datetime
from unittest.mock import patch
import re
import cv2
from scripts.safety import guard, inside
from scripts.check_media import require
from v41.hand import select
from v5.cli import request
from vision.yolo import Detector
from . import demo, film, timing
from .draw import draw, report


def choose(key, text):
    cases = draw()["cases"]
    if key is not None and not 530000 <= key <= 530099:
        raise ValueError("Choose a case in 530000..530099")
    c = demo.combined() if key is None else cases[key - 530000]
    if text is not None:
        order = request(text)
        if len(order) != 1 or order[0] not in ("can", "apple", "box", "bottle", "cup"):
            raise ValueError("Single-item mission requires one known target")
        if key is not None and c["order"] != order:
            raise ValueError(
                "The named trial uses another object. Omit --case for automatic selection."
            )
        if c["order"] != order:
            c = next(
                q
                for q in cases
                if q["order"] == order and not q["miss"] and not q["loss"]
            )
    return c


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--name", help="fresh label, saved as v53_run_<name>")
    p.add_argument("--case", type=int)
    p.add_argument("--request", help="one supported Chinese object command")
    p.add_argument("--arm", choices=("auto", "left", "right"), default="auto")
    g = p.add_mutually_exclusive_group()
    for s in ("smoke", "live", "record", "fast"):
        g.add_argument("--" + s, action="store_true")
    a = p.parse_args()
    guard()
    try:
        c = choose(a.case, a.request)
    except ValueError as e:
        p.error(str(e))
    tag = (
        a.name
        if a.name is not None
        else datetime.now().strftime("sample_%y%m%d_%H%M%S")
    )
    if not re.fullmatch("[a-z][a-z0-9_]{0,21}", tag) or tag.endswith(
        ("_video", "_control", "_controls")
    ):
        p.error("Use a short lowercase label")
    name = "run_" + tag
    orig = demo.create

    def build(case, verbose, audit):
        cv2.setRNGSeed(case["key"])
        if "chair" in case:
            t = orig(case, verbose, audit)
        else:
            t = timing.build(case, Detector(), verbose, audit, audit)
        select(t, a.arm)
        return t

    mode = "smoke" if a.smoke else "live" if a.live else False
    if not mode:
        for folder, ext in (
            ("reports", "json"),
            ("sensors", "npz"),
            ("traces", "npz"),
            ("videos", "mp4"),
        ):
            require(
                not inside(f"outputs/{folder}/v53_{name}.{ext}").exists(),
                "choose a fresh name",
            )
    print("Run", name, c["key"], c["order"], c["kind"], a.arm, flush=True)
    with patch.object(demo, "create", build):
        demo.run(c, name, mode, a.fast)
    if not mode:
        print(report(name))
        if a.record:
            film.record(name)
            print(inside("outputs/videos/v53_" + name + ".mp4"))


if __name__ == "__main__":
    main()
