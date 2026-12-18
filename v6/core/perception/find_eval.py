"""Frozen, separate multi-room search challenge with visual and contact evidence."""

import gc
import cv2
import numpy as np
from scripts.safety import inside, guard
from scripts.check_media import digest, require, read_json
from tasks.tabletop_cli import write
from v51 import survey, world
from v52.layouts import plan
from vision.yolo import Detector
from .find_run import build


def file(key):
    return inside(f"outputs/reports/v53_find_{key}.json")


def archive(key):
    return inside(f"outputs/sensors/v53_find_{key}.npz")


def protocol():
    return dict(
        keys=["A", "C", "D", "B"],
        pose=plan()["cases"][5]["pose"],
        seed=8510,
        sources={
            s: digest(s)
            for s in [
                "v53/find.py",
                "v53/find_run.py",
                "v53/find_eval.py",
                "v53/wrist.py",
                "v52/retry.py",
                "v52/mission.py",
                "outputs/reports/v52_starts.json",
                "v51/revisit.py",
                "v51/world.py",
                "field/perception.py",
                "whole_table/skills.py",
            ]
        },
        description="Four reset-only assignments. A and C kitchen, D dining, B living. Identical mission, initial stance, detector and random seed. One physical pickup after active search, no delivery or credit in the independent integrated trials.",
    )


def trial(key, net, spec):
    cv2.setRNGSeed(spec["seed"])
    task = build(net, key, True)
    r, v = task.r, task.vision
    initial = r.canpos.copy()
    observed = {}
    old = v.observe

    def capture(d, cam, stage):
        f = old(d, cam, stage)
        if not observed or stage == "survey" or cam.endswith("_wrist"):
            observed[len(v.events) - 1] = f
        return f

    v.observe = capture
    contact = []
    previous = r.monitor

    def sample():
        previous()
        if 0.62 < r.d.time < 0.68:
            for g, h in r.d.contact.geom:
                if r.can in (g, h):
                    contact.append(
                        dict(
                            t=float(r.d.time),
                            geom=r.m.geom(h if g == r.can else g).name,
                        )
                    )

    r.monitor = sample
    row = task.run()
    path = archive(key)
    samples = {}
    for i, f in observed.items():
        for field in ("rgb", "depth", "K"):
            samples[f"{field}_{i:04d}"] = getattr(f, field)
    np.savez_compressed(path, **samples)
    row.update(
        scenario=key,
        initial=initial,
        final=r.canpos.copy(),
        stationary_support=contact,
        recorded=list(observed),
        sensors_sha256=digest(path),
        plan_sha256=digest(file("plan")),
        pose_error=world.score_pose(
            world.REFERENCE, task.reset_pose, task.registration
        ),
    )
    if row["found"]:
        t = row["found"]["t"]
        before = [q for q in r.log if 0.62 < q["time"] < t + 1e-5]
        row["pre_detection"] = dict(
            max_motion_m=max(float(np.linalg.norm(q["can"] - initial)) for q in before),
            supported=sum(int(q["table"][0]) for q in before),
            samples=len(before),
            observed_can_at_detection=before[-1]["can"].tolist(),
        )
    write(file(key), survey.clean(row))
    print(
        "RESULT",
        key,
        row["success"],
        row["reason"],
        len(row["stops"]),
        bool(row["found"]),
        row["physics"]["success"],
        row["duration_s"],
        flush=True,
    )


def main():
    guard()
    cv2.setNumThreads(1)
    spec = protocol()
    if not file("plan").exists():
        write(file("plan"), spec)
    require(spec == read_json(file("plan")), "different curriculum")
    print("PLAN", digest(file("plan")), flush=True)
    net = Detector()
    for key in spec["keys"]:
        if file(key).exists():
            require(
                read_json(file(key))["plan_sha256"] == digest(file("plan")),
                "stale trial",
            )
            continue
        print("BEGIN", key, flush=True)
        trial(key, net, spec)
        gc.collect()
    require(protocol() == spec, "changed controller")


if __name__ == "__main__":
    main()
