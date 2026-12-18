"""Re-fit detections from archived RGB-D and compare actual support, lift and route."""

import cv2
import numpy as np
from controllers.locomotion import rot
from scripts.check_media import digest, read_json, require
from scripts.safety import guard
from tasks.tabletop_cli import write
from v41.objects import identify
from v51 import world
from vision.detector import Frame
from vision.yolo import Detector
from whole_table.survey import _inside
from .find_eval import protocol, file, archive
from .find_run import placement
from .wrist_replay import Archived
from .wrist_verify import review


def frame_at(a, row, i):
    event = row["observations"][i]
    f = Frame(
        *[a[f"{field}_{i:04d}"] for field in ("rgb", "depth", "K")],
        np.asarray(event["origin"]),
        np.asarray(event["rotation"]),
    )
    require(
        f.rgb.shape == (540, 960, 3)
        and f.depth.shape == (540, 960)
        and f.K.shape == (3, 3)
        and np.all(np.isfinite(f.depth)),
        "camera data",
    )
    return f


def visibility(f, truth):
    # Diagnostic only. Count pixels both red and physically on the can envelope.
    origin = np.asarray(f.origin)
    rgb = cv2.cvtColor(f.rgb, cv2.COLOR_RGB2HSV)
    v, u = np.nonzero(_inside(rgb.reshape(-1, 3), "can").reshape(f.depth.shape))
    points = f.world(v, u) - truth
    hits = (np.linalg.norm(points[:, :2], axis=1) < 0.043) & (
        np.abs(points[:, 2]) < 0.064
    )
    pix = f.project(truth)
    aimed = bool(
        ((truth - origin) @ f.rotation)[2] > 0.01
        and (pix >= 0).all()
        and (pix < [960, 540]).all()
    )
    return dict(
        screen_center=aimed,
        red_pixels=int(hits.sum()),
        range_m=float(np.linalg.norm(truth - origin)),
    )


def route(row, t):
    xy = np.array(
        [[0.0, 0.0]] + [r["pose"][:2] for r in row["route"] if r["end_s"] <= t + 1e-6]
    )
    return float(np.linalg.norm(np.diff(xy, axis=0), axis=1).sum())


def inspect(key, spec, net):
    r = read_json(file(key))
    require(
        r["scenario"] == key
        and r["order"] == ["can"]
        and r["apartment_start"] == spec["pose"]
        and r["plan_sha256"] == digest(file("plan"))
        and r["seed"] == spec["seed"],
        "trial identity",
    )
    a = r["physics"]
    require(
        a["success"]
        and a["live_steps"] == a["steps"] == r["steps"] == round(500 * r["duration_s"])
        and a["timestep_s"] == 0.002
        and a["gravity"] == [0.0, 0.0, -9.81],
        "dynamics",
    )
    require(
        r["pose_error"]
        == world.score_pose(world.REFERENCE, np.array(spec["pose"]), r["registration"]),
        "registration",
    )
    q = spec["pose"]
    xy = placement(r["seed"], key)[1]["can"][:2]
    local = rot(-q[2]) @ np.subtract(xy, q[:2])
    require(
        np.linalg.norm(np.subtract(local, r["initial"][:2])) < 1e-8,
        "wrong initial position",
    )
    expected = "home_dining" if key == "D" else "table_" + key
    require(
        set(e["geom"] for e in r["stationary_support"]) == {expected}, "can support"
    )
    require(digest(archive(key)) == r["sensors_sha256"], "changed exposures")
    stats = review(r)
    stops = []
    wrist = 0
    truth = np.array(r["initial"])
    with np.load(archive(key), allow_pickle=False) as data:
        require(len(data.files) == 3 * len(r["recorded"]), "archive size")
        initial = visibility(frame_at(data, r, 0), truth)
        for stop in r["stops"]:
            idx = stop["frame"]
            f = frame_at(data, r, idx)
            e = r["observations"][idx]
            results = identify(f, net, stop["desk"])
            require(
                e["camera"] == "head"
                and e["stage"] == "survey"
                and e["t"] == stop["t"]
                and [h["label"] for h in results] == stop["objects"]
                and stop["found"] == ("can" in stop["objects"]),
                "survey replay",
            )
            seen = visibility(f, truth)
            if stop["found"]:
                obj = next(item for item in results if item["label"] == "can")
                saved = r["found"]["hit"]
                require(
                    obj["source"] == saved["source"]
                    and obj["box"] == saved["box"]
                    and np.linalg.norm(np.subtract(obj["xyz"], saved["xyz"])) < 1e-8
                    and seen["red_pixels"] > 20,
                    "inconsistent detection",
                )
            stops.append(
                dict(
                    label=stop["region"],
                    index=idx,
                    t=stop["t"],
                    found=stop["found"],
                    route_m=route(r, stop["t"]),
                    **seen,
                )
            )
        if r["found"]:
            leg = r["legs"][0]
            eyes = Archived()
            eyes.name = eyes.label = "can"
            eyes.frames = {"A": leg["source"]}
            for attempt in r["servo"]["attempts"]:
                for sample in attempt["samples"]:
                    eyes.frame = frame_at(data, r, sample["frame"])
                    point = eyes.wrist(
                        None, leg["side"], np.array(sample["before"]), sample["stage"]
                    )
                    require(
                        np.linalg.norm(point - sample["measured"]) < 1e-8,
                        "wrist replay",
                    )
                    wrist += 1
    result = dict(
        key=key,
        seed=r["seed"],
        report_sha256=digest(file(key)),
        sensors_sha256=r["sensors_sha256"],
        success=r["success"],
        reason=r["reason"],
        steps=r["steps"],
        duration_s=r["duration_s"],
        collision=r["collision"],
        fall=r["fall"],
        dropped=r["dropped"],
        initial=initial,
        stops=stops,
        servo=stats,
        wrist_replayed=wrist,
        detected=bool(r["found"]),
    )
    if r["found"]:
        evidence = r["pre_detection"]
        found = r["found"]
        truth = np.array(evidence["observed_can_at_detection"])
        err = float(np.linalg.norm(np.subtract(truth, found["hit"]["xyz"])) * 1000)
        require(
            evidence["samples"] == evidence["supported"] > 0
            and evidence["max_motion_m"] < 0.001
            and err < 10
            and stops[-1]["found"]
            and not any(s["found"] for s in stops[:-1]),
            "target motion",
        )
        result.update(
            localization_mm=err,
            detector=found["hit"]["source"],
            detection_s=found["t"],
            route_m=stops[-1]["route_m"],
            camera_range_m=stops[-1]["range_m"],
            center_distance_m=float(np.linalg.norm(truth[:2])),
        )
    if r["success"]:
        lift = next(q for q in r["events"] if q["state"] == "LIFT_CAN" and q["ok"])
        require(
            r["found"]
            and r["completed"] == 1
            and not any((r["warnings"], r["collision"], r["fall"], r["dropped"]))
            and lift["lift_m"] >= 0.08
            and lift["hold_s"] >= 5
            and wrist >= 11
            and all(
                any(q["ok"] and q["state"] == state for q in r["events"])
                for state in ("VERIFY_GRASP", "CARRY_POSE", "SUCCESS")
            ),
            "grasp verification",
        )
        if key == "B":
            require(
                any(c["success"] and not c["loaded"] for c in r["crossings"]),
                "living room access",
            )
        result.update(
            lift_m=lift["lift_m"], hold_s=lift["hold_s"], side=r["legs"][0]["side"]
        )
    return result


def check():
    spec = protocol()
    require(spec == read_json(file("plan")), "search policy altered")
    cv2.setNumThreads(1)
    net = Detector()
    rows = [inspect(key, spec, net) for key in spec["keys"]]
    return dict(
        scope=spec["description"],
        n=len(rows),
        found=sum(int(r["detected"]) for r in rows),
        lifted=sum(int(r["success"]) for r in rows),
        steps=sum(r["steps"] for r in rows),
        wrist_frames=sum(r["wrist_replayed"] for r in rows),
        plan_sha256=digest(file("plan")),
        verifier=digest("v53/find_verify.py"),
        rows=rows,
    )


if __name__ == "__main__":
    guard()
    result = check()
    write(file("verify"), result)
    for row in result["rows"]:
        print(
            row["key"],
            row["detected"],
            row["success"],
            row.get("detection_s"),
            row.get("route_m"),
            row.get("camera_range_m"),
            row.get("localization_mm"),
            row["initial"]["red_pixels"],
        )
    print(
        "VERIFIED",
        result["found"],
        result["lifted"],
        result["steps"],
        result["wrist_frames"],
    )
