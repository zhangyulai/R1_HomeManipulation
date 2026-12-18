"""Re-fit the archived visual measurements and audit complete physical transfers.

Only the offline diagnostic can access a simulator target centre. The active
viewpoint and arm planners saw RGB-D images, odometry and the prior room atlas.
"""

from argparse import ArgumentParser
from unittest.mock import patch

import numpy as np
import cv2
from controllers.locomotion import rot
from field.mission import near
from field.verify import outcome
from scripts.check_media import digest, read_json, require
from scripts.safety import guard
from tasks.tabletop_cli import write
from v53 import find_verify
from v54 import seek_verify
from vision.yolo import Detector

from .clutter import identify, viewpoint
from .clutter_eval import belief, protocol
from .clutter_run import path, placement


def trace(key):
    return path(key, "traces", "npz")


def blocked(f, center):
    """Proportion of target rays stopped >=30 mm early by real foreground.

    Intersect pixel-centre rays analytically with an inner can cylinder
    (radius 28 mm and height 104 mm), leaving a margin at depth discontinuities.
    The archived first stationary centre is used for scoring only.
    """
    u0, v0 = f.project(center)
    h, w = f.depth.shape
    u0, v0 = int(round(u0)), int(round(v0))
    v, u = np.mgrid[
        max(0, v0 - 104) : min(h, v0 + 105), max(0, u0 - 104) : min(w, u0 + 105)
    ]
    u, v = u.ravel(), v.ravel()
    rays = (
        np.column_stack((u + 0.5, v + 0.5, np.ones(len(v)))) @ np.linalg.inv(f.K).T
    ) @ f.rotation.T
    offset = f.origin - center
    a = np.square(rays[:, :2]).sum(axis=1)
    b = rays[:, :2] @ offset[:2]
    c = offset[:2] @ offset[:2] - 0.028**2
    disc = b * b - a * c
    root = np.sqrt(np.maximum(0, disc))
    with np.errstate(divide="ignore", invalid="ignore"):
        enter = (-b - root) / a
        leave = (-b + root) / a
        low = (-0.052 - offset[2]) / rays[:, 2]
        high = (0.052 - offset[2]) / rays[:, 2]
    start = np.maximum(enter, np.minimum(low, high))
    end = np.minimum(leave, np.maximum(low, high))
    mask = (disc >= 0) & (start > 0) & (end >= start)
    count = int(mask.sum())
    require(count > 150, "target not projected in inspection")
    occluded = int(((f.depth[v, u] < start - 0.030) & mask).sum())
    return dict(rays=count, blocked=occluded, occluded=occluded / count)


def view_info(data, row, stop, net):
    idx = stop["frame"]
    f = find_verify.frame_at(data, row, idx)
    event = row["observations"][idx]
    hits = identify(f, net, stop["desk"])
    require(
        event["camera"] == "head"
        and event["stage"] == "survey"
        and event["objects"] == hits
        and [q["label"] for q in hits] == stop["objects"]
        and stop["found"] == ("can" in stop["objects"]),
        "changed survey",
    )
    truth = np.asarray(row["initial"])
    return dict(
        frame=idx,
        found=stop["found"],
        objects=stop["objects"],
        t=stop["t"],
        **find_verify.visibility(f, truth),
        **blocked(f, truth)
    )


def views(row, data, net):
    info = []
    for e in row["oblique"]:
        if "second" not in e:
            continue
        a, b = e["front"], e["second"]
        i, j = a["frame"], b["frame"]
        f0 = find_verify.frame_at(data, row, i)
        f1 = find_verify.frame_at(data, row, j)
        decision = viewpoint(f0, a["desk"])
        goal = near(a["desk"], dy=decision["lateral"])
        require(
            i < j
            and e["decision"] == decision
            and viewpoint(f1, b["desk"]) == e["check"]
            and np.allclose(goal, e["goal"])
            and np.linalg.norm(goal[:2] - b["at"][:2]) < 0.060,
            "viewpoint not explained by prior measurement",
        )
        if not row["found"] or j != row["found"]["frame"]:
            continue
        info.append(
            dict(
                front=view_info(data, row, a, net),
                side=view_info(data, row, b, net),
                motion_m=float(np.linalg.norm(f1.origin[:2] - f0.origin[:2])),
                foreground=decision,
                high_after_move="high_return" in e["check"],
            )
        )
    return info


def clutter(row):
    design = placement(row["seed"], row["scenario"])[1]
    origin = row["apartment_start"]
    evidence = row["distractors"]
    locs = evidence["positions"]
    require(
        len(locs) == 4
        and set(locs) == set(design) - {"can"}
        and set(locs) == set(evidence["peak_m"])
        and evidence["poses"] * 10 == row["steps"],
        "missing clutter observations",
    )
    for label, loc in locs.items():
        xy = rot(-origin[2]) @ np.subtract(design[label][:2], origin[:2])
        require(np.linalg.norm(xy - loc[:2]) < 1e-8, "clutter displaced before reset")
    space = [
        float(np.linalg.norm(np.subtract(loc[:2], row["initial"][:2])))
        for loc in locs.values()
    ]
    require(min(space) > 0.068 and max(space) < 0.225, "not a cluttered table")
    return dict(
        distractors=len(locs),
        neighbor_m=[min(space), max(space)],
        samples=evidence["poses"],
        max_distractor_motion_mm=max(evidence["peak_m"].values()) * 1000,
    )


def check(net=None, partial=False):
    guard()
    cv2.setNumThreads(1)
    spec = protocol()
    require(spec == read_json(path("plan")), "changed specification")
    if net is None:
        net = Detector()
    previous = None
    rows = []
    for key in spec["keys"]:
        if partial and not path(key).exists():
            break
        r = read_json(path(key))
        require(not r["pilot"], "development data")
        outcome(r, True)
        previous = belief(key, previous, r)
        with patch.multiple(
            find_verify,
            file=path,
            archive=trace,
            placement=placement,
            identify=identify,
        ):
            stats = find_verify.inspect(key, spec, net)
        with np.load(trace(key), allow_pickle=False) as data:
            seek_verify.verify_recall(r, data, stats)
            if r["success"]:
                with patch.multiple(seek_verify, path=path, identify=identify):
                    seek_verify.verify_delivery(
                        r, data, net, previous, spec["destinations"][key], stats
                    )
            stats.update(views=views(r, data, net), **clutter(r))
        rows.append(stats)
    pairs = [p for r in rows for p in r["views"]]
    return dict(
        scope=spec["description"],
        n=len(rows),
        found=sum(r["detected"] for r in rows),
        delivered=sum(r["success"] for r in rows),
        measured_pairs=len(pairs),
        hidden_then_detected=sum(
            not p["front"]["found"] and p["side"]["found"] for p in pairs
        ),
        stale=sum(r.get("recall") == "stale" for r in rows),
        shifted=sum(r.get("recall") == "shifted" for r in rows),
        collisions=sum(bool(r["collision"]) for r in rows),
        falls=sum(r["fall"] for r in rows),
        drops=sum(r["dropped"] for r in rows),
        steps=sum(r["steps"] for r in rows),
        wrist_frames=sum(r["wrist_replayed"] for r in rows),
        plan_sha256=digest(path("plan")),
        verifier=digest("v6/clutter_verify.py"),
        rows=rows,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    p.add_argument("--partial", action="store_true")
    a = p.parse_args()
    result = check(partial=a.partial)
    if not a.partial:
        if not a.check and not path("verify").exists():
            write(path("verify"), result)
        require(read_json(path("verify")) == result, "stale verification")
    for row in result["rows"]:
        print(
            row["key"],
            row["success"],
            row["reason"],
            row.get("recall"),
            row["steps"],
            row.get("carry_m"),
            row["max_distractor_motion_mm"],
            row["views"],
        )
    print("VERIFIED", {k: v for k, v in result.items() if k not in ("scope", "rows")})


if __name__ == "__main__":
    main()
