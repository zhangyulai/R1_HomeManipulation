"""Post-run traffic check. Never imported by the policy or the simulation fixtures.

The nominal oscillator is reconstructed in the apartment frame. Report errors
only on actual RGB-D detections, not on unseen frames. Independently re-fit
the logged image measurements for each committed crossing and recover its
decision-time predicted clearance. This is not a body surface distance.
"""

from argparse import ArgumentParser
from types import SimpleNamespace
import numpy as np
from field.rig import settings
from field.scene import environment
from field.navigation import Traffic
from v5.navigation import Routes
from controllers.locomotion import rot
from scripts.safety import guard
from scripts.check_media import read_json, digest, require
from tasks.tabletop_cli import write

SOURCE = "outputs/reports/v53_evaluation.json"
RESULT = "outputs/reports/v53_traffic_verify.json"


def motion(case):
    """Closed discrete recurrence for the nominal free sweep.

    MuJoCo's implicitfast integrator applies the velocity derivative of the
    viscous damping force, evaluating the spring force at the prior position.
    No observations or fitted parameters enter this reference.
    """
    seed = case["seed"]
    x, y, yaw = case["pose"]
    phase = np.random.default_rng(seed + 93).uniform(-np.pi, np.pi)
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


def replay(row, data, passed, reference):
    now = passed["t"]
    fit = next(q for q in row["traffic"] if abs(q["t"] - now) < 1e-5)
    points = [p for p in data if p[0] <= now + 1e-5 and now - p[0] <= 9.50001][
        -fit["samples"] :
    ]
    require(
        len(points) == fit["samples"] >= 5 and abs(now - points[-1][0]) < 0.6001,
        "no recent view",
    )
    # Stored observation timestamps may be rounded to a 500 Hz step, while
    # physics time accumulates tiny FP differences over a long run.
    local = [[max(round(now, 5) - 9.499999999, t), x, y] for t, x, y in points]
    nav = SimpleNamespace(grid=SimpleNamespace(track=local), traffic=Traffic())
    model = Routes.fit(nav, round(now, 5), np.asarray(passed["direction"]))
    require(model is not None, "image history could not explain crossing")
    freq, coef, line, side, through = model
    recomputed = nav.traffic.history[-1]
    require(
        all(
            abs(fit[k] - recomputed[k]) < 1e-5
            for k in ("omega", "amplitude", "center", "velocity", "rmse")
        ),
        "recorded fit differs",
    )
    window = next(
        w
        for w in row["windows"]
        if w["predicted_clearance_m"] is not None and abs(w["t"] - now) < 1e-5
    )
    steps = window["steps"]
    end = np.asarray(window["goal"][:2])
    diff = np.asarray(window["velocity"][:2]) * (steps * 0.5)
    time = np.arange(0, 2.35 + 0.5 * steps, 0.09)
    path = end - diff + np.clip((time - 0.8) / (0.5 * steps), 0, 1)[:, None] * diff
    theta = time * freq[:, None]
    x = (
        coef[:, 0, None]
        + coef[:, 1, None] * np.cos(theta)
        + coef[:, 2, None] * np.sin(theta)
    )
    predicted = float(np.hypot(path @ side - x, path @ through - line).min())
    require(
        abs(predicted - passed["clearance_m"]) < 1.0e-5
        and abs(predicted - window["predicted_clearance_m"]) < 1.0e-5
        and predicted >= 0.695 - 1.0e-5,
        "traffic clearance forecast",
    )
    _, v = reference(now)
    return dict(
        t=now,
        samples=len(points),
        exposure_times=len(set(q[0] for q in points)),
        predicted_center_m=passed["clearance_m"],
        speed_error_mm_s=float(1000 * abs(v @ side - fit["velocity"])),
    )


def stats(xs):
    if not xs:
        return dict(n=0)
    return dict(
        n=len(xs),
        median=float(np.median(xs)),
        mean=float(np.mean(xs)),
        p95=float(np.percentile(xs, 95)),
        maximum=float(max(xs)),
    )


def review(row):
    case = row["case"]
    kind = case["kind"]
    require(kind in ("visitor", "chair", "cart"), "unrecognised traffic")
    if row.get("exception") or "observations" not in row:
        require(not row["success"], "unrecorded successful case")
        return dict(key=case["key"], kind=kind, available=False, xy_mm=[], passes=[])
    require(
        case["seed"] == row["seed"] and row["apartment_start"] == case["pose"],
        "wrong reference",
    )
    ref = motion(case)
    data = []
    for item in row["observations"]:
        if item.get("cart") is None:
            continue
        require(
            item["camera"] == "head" and item["t"] <= row["duration_s"] + 0.001,
            "traffic exposure",
        )
        data.append([item["t"], *item["cart"]])
    if kind != "cart":
        measured = row["visitors"]
        require(
            measured["kind"] == kind and len(measured["observations"]) == len(data),
            "detector log length",
        )
        for hit, p in zip(measured["observations"], data, strict=True):
            require(
                hit["pixels"] >= 9
                and hit["residual"] <= 0.004
                and abs(hit["t"] - p[0]) < 1.0e-5
                and hit["xy"] == p[1:],
                "detection metadata",
            )
    errors = [
        float(1000 * np.linalg.norm(np.array([x, y]) - ref(t)[0])) for t, x, y in data
    ]
    require(all(np.isfinite(errors)), "invalid tracking error")
    passages = []
    for passed in row["traffic_passes"]:
        check = replay(row, data, passed, ref)
        gate = next(
            q
            for q in row["guarded_crossings"]
            if q["start"] - 1e-5 <= passed["t"] <= q["end"] + 1e-5
        )
        check.update(
            loaded=gate["loaded"],
            completed=gate["success"],
            wait_s=float(passed["t"] - gate["start"]),
        )
        passages.append(check)
    if row["success"]:
        require(
            any(p["completed"] and p["loaded"] for p in passages),
            "missing loaded passage",
        )
    return dict(
        key=case["key"], kind=kind, available=True, xy_mm=errors, passes=passages
    )


def summary(rows):
    pos = [x for r in rows for x in r["xy_mm"]]
    trips = [p for r in rows for p in r["passes"]]
    return dict(
        cases=len(rows),
        with_log=sum(r["available"] for r in rows),
        detected_xy_mm=stats(pos),
        above_50mm=sum(v > 50 for v in pos),
        committed=len(trips),
        loaded=sum(p["loaded"] for p in trips),
        completed=sum(p["completed"] for p in trips),
        speed_error_mm_s=stats([p["speed_error_mm_s"] for p in trips]),
        minimum_predicted_center_m=min(
            (p["predicted_center_m"] for p in trips), default=None
        ),
    )


def check():
    data = read_json(SOURCE)
    rows = [review(r) for r in data["trials"]]
    require(
        len(rows) == len(set(r["key"] for r in rows)) == 100, "incomplete evaluation"
    )
    return dict(
        source=digest(SOURCE),
        checker=digest("v53/traffic_verify.py"),
        scope="Independent post-run nominal oscillator reference at detected head RGB-D exposures only. Forecast center distances at committed crossings use fitted tracks, not ground truth and not surface distances. Uncommitted timeouts and failures remain in the primary trial report.",
        overall=summary(rows),
        by_kind={
            k: summary([r for r in rows if r["kind"] == k])
            for k in sorted(set(r["kind"] for r in rows))
        },
        rows=rows,
    )


if __name__ == "__main__":
    guard()
    p = ArgumentParser(description=__doc__)
    p.add_argument("--pilot", nargs="+")
    args = p.parse_args()
    if args.pilot:
        for name in args.pilot:
            require(name.isalnum(), "invalid name")
            print(
                name,
                summary(
                    [review(read_json("outputs/reports/v53_pilot_" + name + ".json"))]
                ),
            )
    else:
        result = check()
        write(RESULT, result)
        print(result["overall"])
