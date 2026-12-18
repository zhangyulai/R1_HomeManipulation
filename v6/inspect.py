"""Reconcile declared reset, measured visual decisions, scores and per-step checks."""

from unittest.mock import patch
from argparse import ArgumentParser
import numpy as np
from scipy.ndimage import label
from field.verify import outcome
from v53 import wrist_verify, traffic_verify
from controllers.locomotion import rot
from field.rig import settings
from field.scene import environment
from v54.cold import assess
from v5.benchmark import score
from .house import folder, path, digest, canonical, clean, require, read_json
from . import campaign


def motion(case):
    """Closed discrete recurrence for the nominal free sweep.

    MuJoCo's implicitfast integrator applies the velocity derivative of the
    viscous damping force, evaluating the spring force at the prior position.
    No observations or fitted parameters enter this reference.
    """
    seed = case["seed"]
    x, y, yaw = case["pose"]
    phase = case["phase"]
    k = 0.21 * settings(seed)["speed_scale"] ** 2
    dt, inertia, damping = 0.002, 6.0, 0.004
    start = np.array(
        [1.20 * np.sin(phase), 1.20 * np.sqrt(k / inertia) * np.cos(phase)]
    )
    den = inertia + dt * damping
    a, b = -dt * k / den, inertia / den
    update = np.array([[1 + dt * a, dt * b], [a, b]])
    base = np.array([-0.32 - x, environment(seed)["rail"] - y])
    frame = rot(-yaw)
    # The prescribed walker updates immediately before mj_step1 while a
    # passive chair's pose is recomputed by mj_forward at the exposure time.
    lag = int(case["kind"] == "visitor")

    def reference(t):
        count = max(0, round(500 * t) - lag)
        p, v = np.linalg.matrix_power(update, count) @ start
        return frame @ (base + [p, 0.0]), frame[:, 0] * v

    return reference


def delivery(r):
    outcome(r, True)
    if "exception" in r:
        require(not r["success"], "exception in successful mission")
        return
    c = r["case"]
    require(
        r["apartment_start"] == c["pose"]
        and r["order"] == c["order"]
        and r["seed"] == c["seed"]
        and r["home"] == c["home"]
        and not r["map_loaded"]
        and r["initial_cells"] == 0
        and r["registration"] is None,
        "start differs",
    )
    require(
        r["steps"] == r["person_audit"]["samples"] == round(r["duration_s"] * 500),
        "clock",
    )
    reason = assess(r)
    require(reason == r["reason"] and (reason is None) == r["success"], "score")
    if not r["success"]:
        return
    steps = r["finger_tests"]
    require(
        len(steps) >= 2
        and steps[-1]["phase"] == "RELEASE_CAN"
        and steps[-1]["count"] == 300
        and steps[-2]["phase"] == "CLOSE_GRIPPER"
        and not steps[-2]["open_fault"]
        and steps[-2]["count"] == 300,
        "incomplete hand log",
    )
    require(
        steps[0]["open_fault"] == c["miss"]
        and all(0 <= k < q["count"] for q in steps for k in q["missing"]),
        "contact records",
    )
    servo = wrist_verify.review(r)
    with patch.object(traffic_verify, "motion", motion):
        walk = traffic_verify.review(r)
    require(any(k["kind"] == "panorama" for k in r["actions"]), "no initial sweep")
    return dict(key=c["key"], servo=servo, traffic=walk)


def floor(r):
    c = r["case"]
    outcome(r, True)
    require(
        r["initial_cells"] == 0
        and not r["map_loaded"]
        and r["registration"] is None
        and r["apartment_start"] == c["pose"]
        and r["assessment"] == score(r),
        "survey has prior or changed score",
    )
    d = folder(campaign.name(c))
    for k, v in r["map_sha256"].items():
        require(digest(d / k) == v, "survey file changed")
    with np.load(d / "map.npz") as f, np.load(d / "floor.npz") as truth:
        g = f["static"]
        require(
            np.array_equal(f["origin"], truth["origin"])
            and f["resolution"] == truth["resolution"] == 0.07,
            "grid",
        )
        mask = truth["reference"]
        require(
            mask.shape == g.shape
            and label(mask)[1] == 1
            and not (
                mask[0].any() or mask[-1].any() or mask[:, 0].any() or mask[:, -1].any()
            ),
            "unbounded reference",
        )
        a = r["coverage"]
        require(
            a["marked_free"] == int((g[mask] == 1).sum())
            and a["known"] == int((g[mask] != 0).sum())
            and a["total"] == int(mask.sum())
            and a["free_recall"] == a["marked_free"] / a["total"],
            "floor recall",
        )
    return dict(
        key=c["key"],
        coverage=a,
        seconds=r["duration_s"],
        success=r["success"],
        collision=r["collision"],
        steps=r["steps"],
    )


def collect(partial=False):
    p = campaign.protocol()
    sig = canonical(p)
    results = []
    maps = []
    for c in p["surveys"] + p["cases"]:
        if partial and not path(campaign.name(c)).exists():
            continue
        try:
            row = campaign.read(c, sig)
            if c["kind"] == "cart":
                maps.append(floor(row))
            else:
                item = delivery(row)
                if item:
                    results.append(item)
        except Exception:
            print("check", c["key"], flush=True)
            raise
    report = campaign.result(p) if not partial else {}
    if not partial:
        require(report == read_json(path("results")), "stale total")
    return clean(
        dict(
            base=report,
            maps=maps,
            wrist_updates=sum(k["servo"]["updates"] for k in results),
            verified=len(results),
            checked_traffic=(
                traffic_verify.summary([k["traffic"] for k in results])
                if results
                else {}
            ),
            evidence=canonical(results),
        )
    )


if __name__ == "__main__":
    parser = ArgumentParser()
    parser.add_argument("--partial", action="store_true")
    args = parser.parse_args()
    r = collect(args.partial)
    print("Reviewed", r["verified"], len(r["maps"]), r["wrist_updates"])
