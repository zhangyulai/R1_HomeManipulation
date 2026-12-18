"""Continuous four-camera renderer. Redraw the same walker from the saved slide state."""

from argparse import ArgumentParser
from unittest.mock import patch
from functools import lru_cache
from PIL import ImageDraw
import numpy as np
import mujoco as mj
from field import film as field
from v51 import film as base
from v52 import film as previous
from v5.hud import card, face, TEXT, ICE, MINT, GOLD
from scripts.safety import inside
from scripts.check_media import read_json, require
from .draw import report
from . import scene, obstacle, traffic

_original = base.sources


def sources(stem):
    name = stem.replace("v51_", "v53_", 1)
    p = _original(name)
    for s in (
        "scene",
        "traffic",
        "film",
        "mission",
        "wrist",
        "feedback",
        "obstacle",
        "demo",
    ):
        p["v53_" + s + "_sha256"] = "v53/" + s + ".py"
    p["v52_overlay_sha256"] = "v52/film.py"
    return p


@lru_cache(maxsize=512)
def tile(title, subtitle, third, accent):
    image = card((356, 123), "LIVE FEEDBACK", "R1  /  RGB-D", accent)
    d = ImageDraw.Draw(image)
    for i, (s, size, color) in enumerate(
        ((title, 18, TEXT), (subtitle, 15, ICE), (third, 14, accent))
    ):
        d.text((15, 53 + 25 * i), s, font=face(size), fill=color, anchor="lm")
    return image


class Panel(previous.Dashboard):
    def __init__(self, source, run, sensors, labels):
        self.run53 = run
        super().__init__(source, run, sensors, labels)

    def paste(self, image, now, q):
        super().paste(image, now, q)
        run = self.run53
        actor = "Pedestrian" if run["case"]["kind"] == "visitor" else "Office chair"
        tracking = run["tracking_faults"]
        crossing = next(
            (e for e in run["visitors"]["passes"] if e["start"] <= now < e["end"]), None
        )
        updates = [
            s
            for a in run["servo"]["attempts"]
            for s in a["samples"]
            if s["t"] <= now and "command" in s
        ]
        mode = next(
            (e["state"] for e in run["events"] if e["start"] <= now < e["end"]),
            "SUCCESS",
        )
        change = [c for c in run["receiver"]["changes"] if c["t"] <= now]
        accent = MINT
        status = (
            "Desk shift    %.1f cm" % (100 * change[-1]["distance_m"])
            if change
            else "Checking current scene"
        )
        subtitle = "Head camera   /   depth + odometry"
        title = "Mapping the route"
        if mode == "SUCCESS":
            title, subtitle = "Delivery confirmed", "Target supported on table"
        elif now < self.align_s:
            title, subtitle = "Finding initial position", "RGB-D place recognition"
        elif any(e["start"] <= now < e["end"] for e in tracking):
            title, subtitle, accent = (
                "Tracking interrupted",
                "Standing still   /   matching RGB-D",
                GOLD,
            )
        elif crossing:
            title = actor + (
                "   /   yielding" if now < crossing["t"] else "   /   crossing"
            )
            accent = GOLD if now < crossing["t"] else MINT
            subtitle = (
                "Holding payload" if crossing["loaded"] else "Empty-handed approach"
            )
        elif mode == "RETRY_GRASP":
            title, subtitle, accent = (
                "Empty grip detected",
                "Reobserving from a new stance",
                GOLD,
            )
        elif mode in ("APPROACH_CAN", "CLOSE_GRIPPER", "PRE_GRASP", "LIFT_CAN"):
            title, subtitle = "Wrist visual servo", "10 Hz wrist updates   /   50 Hz IK"
            status = f"{len(updates)} accepted corrections"
        elif mode in ("NAV_GOAL", "CARRY_POSE"):
            title = "Carrying to the living room"
            if any(
                e.get("action") == "retreat" and e["t"] <= now
                for e in run["recoveries"]
            ):
                subtitle = "Path replanned around obstacle"
            if tracking and tracking[0]["end"] <= now and now < tracking[0]["end"] + 4:
                status = "RGB-D tracking recovered"
        elif mode in (
            "SURVEY_B",
            "ALIGN_TABLE_B",
            "PLACE_CAN",
            "RELEASE_CAN",
            "RETRACT_ARM",
            "VERIFY_DELIVERY",
            "STAND",
        ):
            title = "Checking the receiving table"
            subtitle = "Visual alignment and placement"
        elif mode in ("NAV_SOURCE", "REPOSITION", "SEARCH"):
            title = "Looking for the target"
            subtitle = "Counter search   /   RGB-D"
        panel = tile(title, subtitle, status, accent)
        image.paste(panel, (28, 108))


_original_sequence = base.sequence
_base_mission = field.Mission


def sequence(model, run, trace, sensors):
    kind = run["case"]["kind"]
    with np.load(inside(trace), allow_pickle=False) as z:
        iv = model.joint("sweep").dofadr[0]
        velocity = z["qvel"][:, iv].copy()

    class Movie(_base_mission):
        def frame(self, i, draw):
            def synchronized(d, *a):
                d.qvel[iv] = np.interp(d.time, self.t, velocity)
                traffic.animate(self.m, d, run["seed"], np.zeros(3), d.time, kind)
                mj.mj_fwdPosition(self.m, d)
                return draw(d, *a)

            return super().frame(i, synchronized)

    with patch.object(field, "Mission", Movie):
        return _original_sequence(model, run, trace, sensors)


def record(name, max_segments=None):
    require(name.replace("_", "").isalnum(), "bad name")
    run = read_json(report(name))

    def local(path):
        return inside(str(path).replace("/v51_" + name, "/v53_" + name))

    with obstacle.fixture(run["case"]), scene.assembly(
        run["case"]["kind"]
    ), patch.multiple(
        base, sources=sources, inside=local, Dashboard=Panel, sequence=sequence
    ):
        return base.record(name, max_segments)


if __name__ == "__main__":
    p = ArgumentParser()
    p.add_argument("--name", default="delivery")
    p.add_argument("--max-segments", type=int)
    a = p.parse_args()
    record(a.name, a.max_segments)
