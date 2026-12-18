"""Follow-up checks only. Keep the precommitted first-pass scores intact."""

from argparse import ArgumentParser
from contextlib import contextmanager
from unittest.mock import patch
from field import packing
from v53 import wrist
import numpy as np
from controllers.locomotion import blend
from v54 import lock
from tasks.state_machine import Fault
from . import campaign, trial
from .house import path, canonical, digest, read_json, write, require, release
from scripts.safety import guard


class WideTurn(trial.Scout):
    def __init__(self, *args, **kw):
        super().__init__(*args, **kw)
        initial = self.transfer

        def stage(goal, side, line):
            n, w = self.nav, self.walker
            a = w.at.copy()
            depth = float(a[:2] @ side - line)
            tangent = np.asarray(self.band["normal"])[[1, 0]] * [1.0, -1.0]
            lo, hi = self.band["span"]
            u = float(a[:2] @ tangent)
            # Beyond a measured endpoint, move away from the line first.
            # A single short approach remains inside the local velocity window.
            if not self.r.carrying and depth < 0.48 and max(lo - u, u - hi) > 0.79:
                point = a[:2] + (0.73 - depth) * side
                chord = np.array([a[:2], point])
                yaw = float(np.arctan2(side[1], side[0]))

                def gap():
                    return float(min(n.grid.clearance(np.linspace(*chord, 72))))

                if gap() >= 0.45 and n.sweep.transit(a, np.r_[a[:2], yaw]):
                    n.turn(yaw)
                    self.scan("staging")
                    item = n.window(chord, yaw)
                    if item is None or gap() < 0.40:
                        raise Fault("unavailable endpoint clearance")
                    n.recovery.append(
                        dict(
                            action="move_off_line",
                            at=a,
                            depth=depth,
                            point=point,
                            t=self.r.d.time,
                            gap_m=gap(),
                        )
                    )
                    n.commit(chord, item)
                    self.scan("staging")
            return initial(goal, side, line)

        self.transfer = stage


rank = packing.rank


def margin(choices, remaining, side, reach, previous):
    ranked = rank(choices, remaining, side, reach, previous)
    # The original support, edge, obstacle and separation checks still
    # apply. A 42 cm reach permits 35 cm base clearance at 7 cm inset.
    if not remaining and reach >= 0.42:
        return sorted(ranked, key=lambda item: reach - item[2] < 0.34999)
    return ranked


approach = wrist.approach


def compensate(skill, xyz):
    """Separate the measurement estimate and visual-servo tracking error.

    Increment the IK goal only after the blob has converged, then demand
    another independent exposure. Pass the final IK reference to the lift.
    """
    offset = np.zeros(3)
    arm = skill.r.arm
    original = arm.path

    def path(q, targets):
        log = skill.task.wrist_log["attempts"][-1]["samples"][-1]
        if log["stage"] == "before_close":
            start = offset.copy()
            delta = np.asarray(log["measured"]) + skill.offset - log["tcp"]
            delta[2] = 0.0  # Preserve optical height and table clearance
            error = np.linalg.norm(delta)
            if (
                log["innovation_mm"] <= 1000 * wrist.CONVERGED_M
                and wrist.TCP_M < error <= wrist.GATE_M
            ):
                offset[:] += delta * min(0.6, wrist.BLOCK_M / error)
            log.update(ik_bias_start=start.tolist(), ik_bias_end=offset.tolist())
            targets = [
                (
                    point + start + blend(j / (len(targets) - 1)) * (offset - start),
                    ray,
                    pitch,
                )
                for j, (point, ray, pitch) in enumerate(targets)
            ]
        return original(q, targets)

    with patch.object(arm, "path", path):
        confirmed = approach(skill, xyz)
    return confirmed + offset


@contextmanager
def controller():
    with patch.object(trial, "Scout", WideTurn), patch.object(
        packing, "rank", margin
    ), patch.object(wrist, "approach", compensate):
        yield


def rerun(c):
    with controller():
        return trial.simulate(c, lock.NET, True)


def review(execute=False):
    spec = campaign.protocol()
    sig = canonical(spec)
    rows = []
    original = read_json(path("results"))
    require(original == campaign.result(spec), "original changed")
    for key, reason in original["summary"]["failures"]:
        c = next(x for x in spec["cases"] if x["key"] == key)
        dest = path("retest_" + str(key))
        identity = dict(
            source=digest(path(campaign.name(c))),
            controller=digest("v6/retest.py"),
            protocol=sig,
        )
        if execute and not dest.exists():
            row = rerun(c)
            write(dest, dict(**identity, row=row, sha256=canonical(row)))
            release()
        stored = read_json(dest)
        r = stored["row"]
        require(
            r["case"] == c
            and all(stored[k] == v for k, v in identity.items())
            and stored["sha256"] == canonical(r),
            "retest mismatch",
        )
        from .inspect import delivery

        delivery(r)
        rows.append(
            dict(
                key=key,
                original=reason,
                success=r["success"],
                reason=r["reason"],
                seconds=r["duration_s"],
                collision=r["collision"][:1],
                contacts=r["person_audit"]["contact_steps"],
                gaps=sum(len(q["missing"]) for q in r["finger_tests"]),
                sha256=digest(dest),
            )
        )
    return rows


if __name__ == "__main__":
    guard()
    p = ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    a = p.parse_args()
    if not a.check:
        from vision.yolo import Detector
        import cv2

        cv2.setNumThreads(1)
        lock.NET = Detector()
    print(review(not a.check))
