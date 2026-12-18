"""Post-hoc empty-handed recovery when a full traffic observation window expires."""

from unittest.mock import patch
import numpy as np
from scripts.safety import guard
from scripts.check_media import read_json, digest
from tasks.tabletop_cli import write
from tasks.state_machine import Fault
from vision.yolo import Detector
from v5.navigation import unit, across, norm
from v51.survey import clean
from field.verify import outcome
from .layouts import report
from .sequence import Sequence
from .benchmark import run_case


class Replan(Sequence):
    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        n = self.nav
        crossing = n.crossing

        def retry(goal, heading):
            try:
                return crossing(goal, heading)
            except Fault as e:
                if self.r.carrying or str(e) != "no measured safe crossing":
                    raise
            # Never step on the rail to get a better view. Use fresh floor
            # measurements to recheck local clearance, then change viewpoint.
            at = self.walker.at.copy()
            direction = unit(heading)
            right = across(direction)
            t = self.r.d.time
            before = float(n.grid.clearance(at[:2]))
            for yaw in (0.0, 0.37, -0.37):
                self.adjust(yaw, 0.33, "check_floor")
            clearance = float(n.grid.clearance(at[:2]))
            n.log("reconsider", before, clearance, at, goal)
            options = []
            tracks = np.array([q[1:] for q in n.grid.track[-30:]])
            if not len(tracks):
                raise Fault("lost cart trajectory")
            line = np.median(tracks @ direction)
            for offset in np.arange(-0.55, 0.56, 0.055):
                for distance in (0.69, 0.76, 0.84, 0.93):
                    stop = (
                        at[:2]
                        + offset * right
                        + direction * (line - at[:2] @ direction - distance)
                    )
                    path = np.linspace(at[:2], stop, 32)
                    clear = n.grid.clearance(path)
                    if min(clear) < min(0.31, clear[0] - 0.01) or clear[-1] < 0.35:
                        continue
                    if not n.sweep.transit(at, np.r_[stop, heading]):
                        continue
                    best = -1.0
                    for delta in np.arange(-0.8, 0.81, 0.16):
                        end = goal[:2] + right * delta
                        if norm(end - stop) > 2.48:
                            continue
                        gap = min(n.grid.clearance(np.linspace(stop, end, 54)))
                        if gap >= 0.31:
                            best = max(best, min(gap, 0.53) - abs(delta) * 0.10)
                    if best > 0:
                        options.append(
                            (best + min(0.54, clear[-1]) - 0.09 * abs(offset), stop)
                        )
            if not options:
                raise Fault("no safe alternate observation pose")
            _, stop = max(options, key=lambda p: p[0])
            n.recovery.append(
                dict(
                    action="reobserve_floor",
                    t=t,
                    clearance_before=before,
                    clearance_after=clearance,
                    start=at.tolist(),
                    stop=stop.tolist(),
                )
            )
            n.grid.record(self.r.d.time, [at[:2], stop])
            n.walk(np.r_[stop, heading])
            self.scan("return_scan")
            return crossing(goal, heading)

        n.crossing = retry

    def forward_lane(self):
        # Preserve the measured traffic strip even if A* wants to detour
        # through it to reach the pre-crossing viewpoint. Only crossing()
        # below is allowed to enter this strip with a fresh velocity fit.
        n, grid = self.nav, self.nav.grid
        normal = np.asarray(self.band["normal"])
        line = self.band["line"]
        j, i = np.indices(grid.static.shape)
        dist = line - grid.xy(np.stack([i, j], axis=-1)) @ normal
        original = n.go

        def approach(goal):
            # Prefer a nearby visible waiting pose over an excessively long
            # static detour. The controller checks the crossing from this pose.
            a = self.walker.at
            best = None
            n.log("approach", a, goal)
            with patch.object(
                grid, "distance", np.minimum(grid.distance, np.maximum(0, dist - 0.33))
            ):
                for side in np.arange(-1.25, 1.26, 0.05):
                    pt = goal[:2] + side * across(normal)
                    pt = pt + (line - 1.075 - pt @ normal) * normal
                    gaps = grid.clearance(np.linspace(a[:2], pt, 60))
                    if min(gaps) < 0.32 or gaps[-1] < 0.39:
                        continue
                    score = (
                        min(0.57, min(gaps)) + min(0.57, gaps[-1]) - abs(side) * 0.38
                    )
                    if best is None or score > best[0]:
                        best = score, np.r_[pt, goal[2]]
            if best is None:
                raise Fault("no safe pre-crossing approach")
            n.recovery.append(
                dict(
                    action="protect_traffic_strip",
                    t=float(self.r.d.time),
                    initial_goal=goal.tolist(),
                    wait_pose=best[1].tolist(),
                )
            )
            n.log("wait_pose", best[1])
            return original(best[1])

        def guard_walk(goal):
            if line - goal[:2] @ normal < 0.64:
                raise Fault("replan before entering traffic")
            return walk(goal)

        def guarded(goal):
            with patch.object(n, "walk", guard_walk):
                if line - goal[:2] @ normal >= 0.69:
                    try:
                        return original(goal)
                    except Fault as exc:
                        if str(exc) != "replan before entering traffic":
                            raise
                return approach(goal)

        walk = n.walk
        with patch.object(n, "go", guarded):
            return super().forward_lane()


def main():
    guard()
    data = read_json(report("evaluation"))
    net = Detector()
    rows = []
    for prev in data["trials"]:
        if prev["success"]:
            continue
        row = run_case(prev["case"], net, Replan, True)
        outcome(row, True)
        rows.append(row)
        print(
            "RESULT",
            row["key"],
            row["success"],
            row["reason"],
            row.get("recoveries", [])[:1],
            flush=True,
        )
    write(
        report("retry"),
        clean(
            dict(
                posthoc=True,
                source=digest("v52/retry.py"),
                baseline=digest(report("evaluation")),
                trials=rows,
            )
        ),
    )


if __name__ == "__main__":
    main()
