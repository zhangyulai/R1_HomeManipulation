"""Replay noisy RGB-D evidence, memory transitions and delivery checks."""

from argparse import ArgumentParser
from unittest.mock import patch

import cv2
import numpy as np
from field.packing import patches
from field.verify import outcome
from scripts.check_media import read_json, require, digest
from scripts.safety import guard
from tasks.tabletop_cli import write
from v41.objects import identify
from v51.revisit import into_local
from v53 import find_verify
from vision.yolo import Detector
from .seek import witness
from .seek_run import path
from .seek_eval import protocol, belief


def trace(key):
    return path(key, "traces", "npz")


def verify_recall(row, data, stats):
    history = row["belief_events"]
    prev = row["previous"]
    if not prev:
        require(
            not any(step["action"] == "consult" for step in history), "phantom recall"
        )
        return
    if row["success"]:
        require(
            history[0]["action"] == "consult" and len(history) == 3,
            "missing consultation",
        )
    if not history or history[0]["action"] != "consult":
        return
    consult = history[0]
    p = into_local(prev["xyz"][:2], np.asarray(row["registration"]["xytheta"]))
    local = np.r_[p, prev["xyz"][2]]
    require(
        np.linalg.norm(local - consult["local"]) < 1e-8
        and prev["version"] == consult["version"],
        "memory transformed incorrectly",
    )
    if not row["stops"]:
        return
    target = row["queue"][consult["table"]]
    first = row["stops"][0]
    idx = first["frame"]
    frame = find_verify.frame_at(data, row, idx)
    n = witness(frame, local, first["desk"])
    delta = None
    if first["found"]:
        delta = float(np.linalg.norm(local - row["found"]["hit"]["xyz"]))
        event = "confirmed" if delta < 0.045 else "shifted"
    else:
        event = "stale" if n >= 12 else "unconfirmed"
    require(
        np.linalg.norm(np.subtract(first["desk"]["desk"][:2], target["desk"][:2]))
        < 0.24
        and history[1]["action"] == event
        and history[1]["frame"] == idx
        and (delta is None or abs(history[1]["delta_m"] - delta) < 1e-8)
        and n == history[1]["bare_samples"],
        "memory inspection",
    )
    if event == "stale" and row["success"]:
        require(
            len(row["stops"]) >= 2
            and history[-1]["frame"] > idx
            and history[-1]["frame"] == row["found"]["frame"]
            and np.linalg.norm(local[:2] - row["found"]["hit"]["xyz"][:2]) > 0.5,
            "no physical reacquisition",
        )
    stats.update(
        recall=event,
        prior_frame=idx,
        bare_samples=n,
        prior_error_m=float(np.linalg.norm(local - row["initial"])),
    )


def verify_delivery(row, data, net, memory, dst, stats):
    leg = row["legs"][0]
    contacts = row["support_log"]
    first = "home_dining" if row["scenario"] == "D" else "table_" + row["scenario"]
    end = contacts[-1]
    require(
        contacts[0]["geoms"] == [first]
        and contacts[0]["end"] >= row["found"]["t"]
        and any(not item["geoms"] and item["end"] - item["t"] > 5 for item in contacts)
        and end["geoms"] == ["table_" + dst]
        and end["end"] == row["duration_s"]
        and end["end"] - end["t"] >= 3
        and all(
            abs(right["t"] - left["end"] - 0.02) < 1e-6
            for left, right in zip(contacts, contacts[1:])
        ),
        "support trace",
    )
    release = next(e for e in row["events"] if e["ok"] and e["state"] == "RELEASE_CAN")
    require(
        end["t"] <= release["start"]
        and any(
            q["loaded"] and q["success"] and q["predicted_clearance"] >= 0.695
            for q in row["crossings"]
        ),
        "loaded crossing or pre-release support",
    )
    # Confirm a fresh RGB-D measurement supports the actual placement slot.
    target = leg["goal"]
    visible = False
    for i, event in enumerate(row["observations"]):
        if event["stage"] != "place_scan":
            continue
        frame = find_verify.frame_at(data, row, i)
        if any(
            np.linalg.norm(xy - leg["destination"][:2]) < 1e-6
            for _, xy, _, _ in patches(frame, target, [])
        ):
            visible = True
    require(visible, "unsupported slot")
    idx = memory["frame"]
    event = row["observations"][idx]
    frame = find_verify.frame_at(data, row, idx)
    hits = [q for q in identify(frame, net, target) if q["label"] == "can"]
    require(
        len(hits) == 1
        and event["stage"] == "after_release"
        and event["camera"] == "head"
        and event["t"] > release["end"]
        and hits[0] in event["objects"],
        "release replay",
    )
    observed_mm = 1000 * float(
        np.linalg.norm(np.subtract(hits[0]["xyz"], row["final"]))
    )
    error_mm = 1000 * float(
        np.linalg.norm(np.subtract(leg["destination"], row["final"]))
    )
    require(
        abs(leg["placement_mm"] - error_mm) < 1e-6 and observed_mm < 30, "release error"
    )
    stats.update(
        destination=dst,
        carry_m=leg["carry_m"],
        placement_mm=error_mm,
        release_pose_error_mm=observed_mm,
        support_s=end["end"] - end["t"],
        crossing_passes=sum(q["success"] for q in row["crossings"]),
        memory_sha256=digest(path(row["scenario"], "maps")),
        memory_version=memory["version"],
    )


def check(net=None):
    guard()
    spec = protocol()
    require(read_json(path("plan")) == spec, "policy drift")
    cv2.setNumThreads(1)
    if net is None:
        net = Detector()
    rows = []
    previous = None
    for key in spec["keys"]:
        row = read_json(path(key))
        require(not row["pilot"], "pilot included")
        outcome(row, True)
        previous = belief(key, previous, row)
        # Reuse the exact pickup checks on all camera frames and physics.
        with patch.multiple(find_verify, file=path, archive=trace):
            stats = find_verify.inspect(key, spec, net)
        with np.load(trace(key), allow_pickle=False) as data:
            verify_recall(row, data, stats)
            if row["success"]:
                verify_delivery(
                    row, data, net, previous, spec["destinations"][key], stats
                )
        rows.append(stats)
    return dict(
        scope=spec["description"],
        n=len(rows),
        found=sum(r["detected"] for r in rows),
        lifted=sum(
            any(
                e["state"] == "LIFT_CAN" and e["ok"]
                for e in read_json(path(k))["events"]
            )
            for k in spec["keys"]
        ),
        delivered=sum(r["success"] for r in rows),
        stale=sum(r.get("recall") == "stale" for r in rows),
        recovered=sum(r.get("recall") == "stale" and r["success"] for r in rows),
        reacquired_first_stop=sum(
            r.get("recall") in ("shifted", "confirmed") for r in rows
        ),
        steps=sum(r["steps"] for r in rows),
        wrist_frames=sum(r["wrist_replayed"] for r in rows),
        plan_sha256=digest(path("plan")),
        verifier=digest("v54/seek_verify.py"),
        rows=rows,
    )


def main():
    p = ArgumentParser(description=__doc__)
    p.add_argument("--check", action="store_true")
    args = p.parse_args()
    result = check()
    if args.check:
        require(read_json(path("verify")) == result, "summary changed")
    else:
        write(path("verify"), result)
    for row in result["rows"]:
        print(
            row["key"],
            row["success"],
            row["reason"],
            row.get("recall"),
            row.get("carry_m"),
            row.get("placement_mm"),
        )
    print("VERIFIED", {k: v for k, v in result.items() if k not in ("scope", "rows")})


if __name__ == "__main__":
    main()
