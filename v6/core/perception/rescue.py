"""Post-hoc retries on the failed retest rows only. No score substitution.

Keep every baseline guard and monitor. After a specific loaded waiting fault,
look again from double support. If the crossing was not observable, select
another swept, collision-screened stance on the same side of the traffic strip.
"""

from argparse import ArgumentParser
from concurrent.futures import ProcessPoolExecutor
import multiprocessing
from unittest.mock import patch

import cv2
import numpy as np
from autonomy.benchmark import digest as canonical
from scripts.check_media import digest, read_json, require
from scripts.safety import guard
from tasks.state_machine import Fault
from tasks.tabletop_cli import write
from vision.yolo import Detector
from . import benchmark, revision
from .draw import report

MISSING = "delivery table needs two measured views before crossing"
TIMEOUT = "no measured safe crossing"


def measured_pair(receiver, since, now):
    """Same geometric agreement as Adaptive; require two NEW timed exposures."""
    if receiver.published is None:
        return None
    fresh = [v for v in receiver.views if v["t"] >= max(since, now - 1.7)]
    if len(fresh) < 2:
        return None
    last = fresh[-1]
    for earlier in reversed(fresh[:-1]):
        if (
            last["t"] - earlier["t"] > 0.20
            and np.linalg.norm(np.subtract(last["desk"][:2], earlier["desk"][:2]))
            < 0.06
        ):
            return [earlier["t"], last["t"]]
    return None


def observe_receiver(task, log, frames):
    """Wait for occlusion to clear. Never move the loaded neck into the torso."""
    r, n = task.r, task.nav
    began = float(r.d.time)
    exposure = dict(start=began, pair=None, at=task.walker.at.tolist())
    log["receiver_scans"].append(exposure)
    for _ in range(frames):
        r.hold(0.38, r.phase)
        n.wait += 0.38
        n.observe("traffic")
        pair = measured_pair(task.receiver, began, float(r.d.time))
        if pair:
            exposure["pair"] = pair
            break
    exposure["stop"] = float(r.d.time)
    return bool(exposure["pair"])


def alternate(task, goal, heading, reason):
    """Find a second baseline without stepping into the measured traffic band.

    A low moving seat can leave the near part of the head camera's field.
    Prefer a slightly longer viewing range for that geometry. For a distant
    receiver, move closer instead, keeping the original stopping margin.
    """
    r, n = task.r, task.nav
    n.observe("rescue_stance")
    at = task.walker.at.copy()
    axis = np.asarray(task.band["normal"])
    side = np.array([axis[1], -axis[0]])
    gap = float(task.band["line"] - at[:2] @ axis)
    if gap < 0.72:
        return None
    desired = 1.02 if reason == MISSING else 1.38
    delta = np.asarray(goal[:2]) - at[:2]
    lateral = np.clip(float(delta @ side), -0.18, 0.18)
    options = []
    for separation in (desired, desired - 0.06, desired + 0.06, 1.16, gap):
        for offset in (0.0, 0.08, -0.08, 0.16, -0.16, 0.24, -0.24):
            pt = at[:2] + (gap - separation) * axis + offset * side
            length = np.linalg.norm(pt - at[:2])
            if not 0.065 <= length <= 0.46:
                continue
            path = np.linspace(at[:2], pt, 45)
            if np.min(task.band["line"] - path @ axis) < 0.72:
                continue
            clearance = n.grid.clearance(path)
            if min(clearance) < 0.34 or clearance[-1] < 0.39:
                continue
            # A feasible landing still needs the original traffic prediction
            # and clearance checks later. Do not authorize a crossing here.
            if (
                min(
                    np.linalg.norm(goal[:2] + v * side - pt)
                    for v in (0.0, 0.16, -0.16, 0.32, -0.32, 0.48, -0.48)
                )
                > 2.50
            ):
                continue
            score = (
                abs(separation - desired)
                + 0.45 * abs(offset - lateral)
                + 0.16 * length
                - 0.24 * min(0.54, min(clearance))
            )
            options.append((score, np.r_[pt, heading]))
    for _, stop in sorted(options, key=lambda p: p[0]):
        if not n.sweep.transit(at, stop):
            continue
        n.grid.record(r.d.time, [at[:2], stop[:2]])
        n.walk(stop)
        n.observe("rescue_stance")
        return dict(start=at.tolist(), end=stop.tolist(), t=float(r.d.time))
    return None


def build(c, net, *args, **kw):
    task = revision.build(c, net, *args, **kw)
    n, r = task.nav, task.r
    crossing = n.crossing

    def dense_wait(seconds, phase, update=None):
        if phase == "YIELD" and update is None and seconds == 0.8:
            # Four real integrations per interval, no simulated time skipped.
            for j in range(4):
                original_hold(0.2, phase)
                if j < 3:
                    n.observe("traffic")
            return
        return original_hold(seconds, phase, update)

    original_hold = r.hold

    def recover(goal, heading):
        try:
            return crossing(goal, heading)
        except Fault as exc:
            reason = str(exc)
            if not r.carrying or r.phase != "YIELD" or reason not in (MISSING, TIMEOUT):
                raise
        event = dict(
            action="loaded_observation_retry",
            reason=reason,
            t=float(r.d.time),
            receiver_scans=[],
            moved=None,
        )
        n.recovery.append(event)
        if reason == MISSING:
            ready = observe_receiver(task, event, 24)
        else:
            ready = False
        if not ready:
            event["moved"] = alternate(task, goal, heading, reason)
            ready = observe_receiver(task, event, 36)
        if not ready:
            raise Fault(MISSING)
        event["retry_s"] = float(r.d.time)
        # Go through the unmodified adaptive crossing, landing and uncertainty
        # guards again. The failed window, if present, stays in the raw log.
        with patch.object(r, "hold", dense_wait):
            return crossing(goal, heading)

    n.crossing = recover
    return task


def _one(case):
    cv2.setNumThreads(1)
    with patch.object(benchmark, "build", build):
        return benchmark.one(case, Detector())


def separate(case):
    # Deliberately one worker lifetime per trial. No persisted SLAM, renderer,
    # image model or controller state from an earlier run.
    with ProcessPoolExecutor(
        max_workers=1, mp_context=multiprocessing.get_context("spawn")
    ) as jobs:
        row = jobs.submit(_one, case).result()
    require(row["case"] == case and row["key"] == case["key"], "case mismatch")
    print(
        "RESCUE",
        row["key"],
        row["success"],
        row["reason"],
        row.get("collision", [])[:1],
        flush=True,
    )
    return row


def main():
    guard()
    p = ArgumentParser(description=__doc__)
    p.add_argument("--pilot", type=int)
    a = p.parse_args()
    plan = read_json(report("retest_plan"))
    if a.pilot is not None:
        matches = [c for c in plan["cases"] if c["key"] == a.pilot]
        if len(matches) != 1:
            p.error("Choose one case key in the retest plan")
        write(report(f"rescue_pilot_{a.pilot}"), separate(matches[0]))
        return
    path = report("retest_evaluation")
    if not path.is_file():
        p.error("Complete the matched retest first, or use --pilot KEY")
    source = digest("v53/rescue.py")
    baseline = digest(path)
    data = read_json(path)
    require(
        data["signature"] == canonical(plan)
        and data["trials_sha256"] == canonical(data["trials"])
        and [r["case"] for r in data["trials"]] == plan["cases"],
        "inconsistent retest archive",
    )
    failed = [r["case"] for r in data["trials"] if not r["success"]]
    rows = [separate(c) for c in failed]
    require(
        source == digest("v53/rescue.py") and baseline == digest(path),
        "inputs changed during post-hoc check",
    )
    write(
        report("rescue"),
        dict(source=source, baseline=baseline, trials=rows, posthoc=True),
    )


if __name__ == "__main__":
    main()
