"""Reset-only support assignment, contact monitoring and evidence export."""

import gc
from argparse import ArgumentParser
from unittest.mock import patch
import numpy as np
import cv2

from field.evaluation import _TRIM
from scripts.check_media import digest, read_json, require
from scripts.safety import guard, inside
from tasks.tabletop_cli import write
from v51 import survey, world
from v53 import find_run
from vision.yolo import Detector
from .seek import Delivery, remember


def path(label, group="reports", suffix="json", prefix=""):
    return inside(f"outputs/{group}/v54_seek_{prefix}{label}.{suffix}")


def build(net, key, previous, audit=True):
    # The V5.3 reset fixture owns all spawn coordinates and the extra 15 mm
    # dining surface. Only the controller class changes during construction.
    with patch.object(find_run, "Search", Delivery):
        task = find_run.build(net, key, audit)
    task.previous = previous
    r = task.r
    # Translate physical contacts into the existing [source, destination]
    # telemetry slots. Before the pick all four tables are possible sources.
    # After the lift, only the correct destination geom may register delivery.
    dest = {
        "living": r.m.geom("table_A").id,
        "dining": r.m.geom("table_B").id,
        "kitchen": r.m.geom("table_B").id,
    }

    def slot(geom):
        return int(task.found is not None and geom == dest[task.found["region"]])

    r.tables.index = slot
    return task


def trial(net, key, previous, prefix="", audit=True):
    cv2.setRNGSeed(8510)
    out = path(key, prefix=prefix)
    require(not out.exists(), "existing seek trial")
    task = build(net, key, previous, audit)
    r, v = task.r, task.vision
    initial = r.canpos.copy()
    observed = {}
    old = v.observe

    def capture(d, cam, stage):
        frame = old(d, cam, stage)
        if (
            not observed
            or stage in {"survey", "after_release", "place_scan"}
            or cam.endswith("_wrist")
        ):
            observed[len(v.events) - 1] = frame
        return frame

    v.observe = capture
    supports = []
    stationary = []
    monitor = r.monitor

    def sample():
        monitor()
        hits = sorted(
            {
                r.m.geom(h if g == r.can else g).name
                for g, h in r.d.contact.geom
                if r.can in (g, h) and (h if g == r.can else g) in r.tables
            }
        )
        if 0.62 < r.d.time < 0.68:
            stationary.extend(dict(geom=g, t=float(r.d.time)) for g in hits)
        if not supports or supports[-1]["geoms"] != hits:
            supports.append(dict(t=round(r.d.time, 5), geoms=hits))
        supports[-1].update(end=round(r.d.time, 5))

    r.monitor = sample
    row = task.run()
    row.update(
        scenario=key,
        initial=initial,
        final=r.canpos.copy(),
        support_log=supports,
        stationary_support=stationary,
        pilot=not audit,
        pose_error=world.score_pose(
            world.REFERENCE, task.reset_pose, task.registration
        ),
    )
    if row["found"]:
        before = [q for q in r.log if 0.62 < q["time"] < row["found"]["t"] + 1e-5]
        row["pre_detection"] = dict(
            max_motion_m=max(float(np.linalg.norm(q["can"] - initial)) for q in before),
            supported=sum(int(q["table"][0]) for q in before),
            samples=len(before),
            observed_can_at_detection=before[-1]["can"].tolist(),
        )
    if audit:
        archive = path(key, "traces", "npz", prefix)
        np.savez_compressed(
            archive,
            **{
                f"{field}_{i:04d}": getattr(frame, field)
                for i, frame in observed.items()
                for field in ("rgb", "depth", "K")
            },
        )
        row.update(
            sensors_sha256=digest(archive),
            recorded=list(observed),
            plan_sha256=digest(path("plan", prefix=prefix)),
        )
    row = survey.clean(row)
    write(out, row)
    print(
        "RESULT",
        key,
        row["success"],
        row["reason"],
        row["collision"],
        row.get("carry_m"),
        row["duration_s"],
        row["belief_events"],
        flush=True,
    )
    return row


def release():
    gc.collect()
    if _TRIM is not None:
        _TRIM(0)


def main():
    guard()
    cv2.setNumThreads(1)
    p = ArgumentParser()
    p.add_argument("label")
    p.add_argument("keys")
    p.add_argument("--from-file")
    a = p.parse_args()
    require(
        a.label.isalnum()
        and a.keys
        and set(a.keys) <= set("ACDB")
        and (not a.from_file or a.from_file.replace("_", "").isalnum()),
        "invalid pilot",
    )
    prior = read_json(path(a.from_file, "maps")) if a.from_file else None
    net = Detector()
    for key in a.keys:
        row = trial(net, key, prior, a.label + "_", audit=False)
        if row["success"]:
            prior = remember(row, prior)
            write(path(a.label + "_" + key, "maps"), prior)
        release()


if __name__ == "__main__":
    main()
