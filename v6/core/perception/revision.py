"""Run a complete matched second campaign. Never modify any prior score or checkpoint."""

from argparse import ArgumentParser
from unittest.mock import patch
import cv2
import numpy as np
from scripts.check_media import read_json, require, digest
from scripts.safety import guard, inside
from tasks.tabletop_cli import write
from vision.yolo import Detector
from . import benchmark as first
from . import feedback, hold, traffic
from tasks.state_machine import Fault
from .draw import draw, report

base_protocol = first.protocol
construct = first.build


def build(case, net, *args, **kw):
    task = feedback.install(construct(case, net, *args, **kw))
    grid = task.nav.grid
    observe = grid.courier
    detector = traffic.detect

    def seat(frame, points, radius, kind):
        hit = detector(frame, points, radius, kind)
        if hit is not None or kind != "chair":
            return hit
        r, g, b = frame.rgb[::4, ::4].reshape(-1, 3).astype(float).T
        z = points[:, 2]
        # Orange sidewall. Bright light clips the red channel; fit a known
        # radius to the remaining visible arc. Reject short or flat fragments.
        valid = (z > 0.409) & (z < 0.481) & (r > 1.35 * g) & (g > 1.5 * b) & (r > 87)
        xy = points[valid, :2]
        if len(xy) < 12:
            return
        mid = np.median(xy, axis=0)
        ray = mid - frame.origin[:2]
        center = mid + 0.84 * radius * ray / max(np.linalg.norm(ray), 0.10)
        for width in (0.063, 0.035, 0.018, 0.010, 0.007, 0.005):
            vec = center - xy
            d = np.linalg.norm(vec, axis=1)
            ok = abs(d - radius) < width
            if ok.sum() < 12:
                return
            a = vec[ok] / d[ok, None]
            if np.linalg.cond(a) > 4.3:
                return
            center -= np.linalg.lstsq(a, d[ok] - radius, rcond=None)[0]
        e = abs(np.linalg.norm(center - xy, axis=1) - radius)
        if (
            np.median(e[ok]) < 0.0021
            and np.ptp(xy[ok], axis=0).max() > 0.168
            and ok.mean() > 0.61
        ):
            return center, int(ok.sum()), float(np.median(e[ok]))

    def bounded(frame, points, v, u, t):
        if hasattr(task, "band"):
            # Historical RGB-D gives the normal of the corridor only. Reject
            # lookalikes well outside it without revealing actor position or phase.
            band = task.band
            points = points.copy()
            distance = np.abs(points[:, :2] @ np.asarray(band["normal"]) - band["line"])
            points[distance > 0.295, 2] = -1
        if case["kind"] == "chair":
            with patch.object(traffic, "detect", seat):
                return observe(frame, points, v, u, t)
        return observe(frame, points, v, u, t)

    grid.courier = bounded
    hold.install(task)
    travel = task.transfer

    def waypoint(goal, side, line):
        a = task.walker.at.copy()
        # The passage is finite. From outside its observed endpoints, first
        # move away from the extended centreline while preserving the end gap.
        current = a[:2] @ side - line
        if current < 0.48:
            unit = np.asarray(task.band["normal"])
            sideways = np.array([unit[1], -unit[0]])
            lo, hi = task.band["span"]
            lateral = a[:2] @ sideways
            if max(lo - lateral, lateral - hi) > 0.79:
                options = []
                for q in np.arange(-0.32, 0.33, 0.04):
                    pt = a[:2] + (0.74 - current) * side + q * sideways
                    path = np.linspace(a[:2], pt, 33)
                    gap = grid.clearance(path)
                    x = path @ sideways
                    if min(np.maximum(lo - x, x - hi)) > 0.72 and min(gap) > 0.34:
                        options.append((min(0.5, min(gap)) - 0.28 * abs(q), pt))
                if options:
                    pt = max(options, key=lambda item: item[0])[1]
                    yaw = np.arctan2(*(pt - a[:2])[::-1])
                    task.nav.turn(yaw)
                    task.scan("staging")
                    dest = np.r_[pt, yaw]
                    if (
                        task.nav.sweep.transit(task.walker.at, dest)
                        and min(grid.clearance(np.linspace(a[:2], pt, 27))) > 0.32
                    ):
                        task.nav.walk(dest)
                        task.scan("staging")
        try:
            return travel(goal, side, line)
        except Fault as exc:
            if (
                str(exc) != "staging route exhausted"
                or np.linalg.norm(a[:2] - task.walker.at[:2]) < 0.65
            ):
                raise
        task.nav.recovery.append(dict(t=task.r.d.time, action="continue_staging"))
        task.scan("staging")
        return travel(goal, side, line)

    task.transfer = waypoint
    # If partial views persist, collect one additional frame halfway through
    # the stationary waiting interval, keeping the original physics clock.
    rest = task.r.hold

    def hold_still(seconds, phase, update=None):
        if (
            update is None and seconds == 0.8
            and task.nav.wait >= 6.4
            and phase in ("YIELD", "EXPLORE", "RETURN")
        ):
            rest(0.4, phase)
            task.nav.observe("traffic")
            rest(0.4, phase)
            return
        return rest(seconds, phase, update)

    task.r.hold = hold_still
    return task


def protocol():
    p = base_protocol()
    for name in ("feedback", "revision", "hold"):
        key = "v53/" + name + ".py"
        p["sources"][key] = digest(key)
    p.update(
        retest=True,
        description="Same 100 starts; new dynamics run on every case. Changed foreground exclusion, stop for uncertain predictions and latest RGB-D keyframe retention.",
    )
    return p


def main():
    with patch.multiple(
        first,
        build=build,
        protocol=protocol,
        report=lambda key: (
            report("retest_" + key) if key in ("plan", "evaluation") else report(key)
        ),
    ):
        first.main()


if __name__ == "__main__":
    main()
