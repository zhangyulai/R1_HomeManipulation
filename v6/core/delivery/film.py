"""Repaint the physical state at real time, including both robot-mounted wrist cameras."""

import argparse
from contextlib import ExitStack
from unittest.mock import patch
from v51 import film as core
from v51.hud import Dashboard
from v53 import film as last, scene
from scripts.safety import guard, inside
from scripts.check_media import read_json, require
from .homes import path, setup


def sources(stem):
    files = last.sources(stem.replace("v51_", "v54_", 1))
    for key in ("homes", "capture", "film", "survey", "mission", "clearance"):
        files["v54_" + key + "_sha256"] = "v54/" + key + ".py"
    return files


class Cold(Dashboard):
    def __init__(self, source, run, sensors, labels):
        items = []
        for frame in run["inventory_frames"]:
            items.extend(dict(f, t=frame["t"]) for f in frame["current"])
        super().__init__(source, dict(run, furniture=items), sensors, labels)
        self.run = run

    def paste(self, image, now, q):
        super().paste(image, now, q)
        state = next(
            (x["state"] for x in self.run["events"] if x["start"] <= now < x["end"]),
            "STAND",
        )
        leader = "Exploring from scratch"
        if now >= self.run["legs"][0]["end_s"]:
            leader = "Verifying the floor map"
        elif state in ("SEARCH", "NAV_SOURCE", "REPOSITION"):
            leader = "Locating the can"
        elif state in ("NAV_GOAL", "YIELD", "SURVEY_B"):
            leader = "Approaching the living room"
        elif state not in ("EXPLORE", "INIT", "STAND"):
            leader = "Wrist and gripper control"
        poses = sum(x["t"] <= now for x in self.run["inventory_frames"])
        count = sum(
            x["camera"] == "head" and x["t"] <= now for x in self.run["observations"]
        )
        panel = last.tile(
            leader,
            "Head exposures   %d" % count,
            "Map inventory updates   %d" % poses,
            last.MINT,
        )
        image.paste(panel, (28, 108))


def render(name, max_segments=None):
    require(name.replace("_", "").isalnum(), "invalid label")
    run = read_json(path(name))

    def local(p):
        return inside(str(p).replace("/v51_" + name, "/v54_" + name))

    with ExitStack() as s:
        s.enter_context(setup(run["home"]))
        if run["mode"] == "survey":
            s.enter_context(patch.object(core, "Dashboard", Cold))
        else:
            s.enter_context(scene.assembly(run["case"]["kind"]))
            s.enter_context(
                patch.multiple(core, Dashboard=last.Panel, sequence=last.sequence)
            )
        s.enter_context(patch.multiple(core, sources=sources, inside=local))
        return core.record(name, max_segments)


if __name__ == "__main__":
    guard()
    p = argparse.ArgumentParser()
    p.add_argument("name", nargs="+")
    p.add_argument("--max-segments", type=int)
    a = p.parse_args()
    for label in a.name:
        render(label, a.max_segments)
