"""Onboard RGB-D crossing controller for a walking visitor and an uncharted parcel.

The visitor's shirt and the parcel's surfaces are distinctive in this fixture.
Perception sees only a noisy Frame reprojected by inertial and visual odometry.
The navigation command is in the initial stance frame, in metres. No world poses,
episode key, schedule or simulated scene geometry enter the route computation.
"""

import numpy as np
from tasks.state_machine import Fault
from autonomy.navigation import motion


def detect(frame):
    # Narrow-band clothing / shipping box proposals must also pass a metric
    # height, density, surface span and scene-scale test.
    v, u = np.mgrid[: frame.depth.shape[0] : 3, : frame.depth.shape[1] : 3]
    pts = frame.world(v.ravel(), u.ravel())
    x, y, z = pts.T
    rgb = frame.rgb[v, u].reshape(-1, 3).astype(float)
    r, g, b = rgb.T
    valid = (x > 0.48) & (x < 3.15) & (abs(y) < 1.95)
    shirt = (
        valid
        & (z > 0.935)
        & (z < 1.39)
        & (r > 2 * g)
        & (b > 2 * g)
        & (r > b * 0.63)
        & (b > r * 0.75)
        & (r > 35)
    )
    tape = valid & (z > 0.10) & (z < 0.59) & (r > 1.7 * g) & (g > 2 * b) & (g > 24)

    def extract(mask, body):
        samples = pts[mask]
        if len(samples) < 25:
            return None
        med = np.median(samples, axis=0)
        keep = np.linalg.norm(samples[:, :2] - med[:2], axis=1) < 0.345
        if keep.sum() < 23:
            return None
        samples = samples[keep]
        low, high = np.percentile(samples, [2, 98], axis=0)
        if high[1] - low[1] < 0.069 or high[2] - low[2] < (0.095 if body else 0.048):
            return None
        if body:
            # Robust centre of the shirt; do not treat the nearest surface
            # as the middle of the pedestrian.
            mid = (low[:2] + high[:2]) * 0.5
            mid[0] = np.median(samples[:, 0]) + 0.175
        else:
            mid = (low[:2] + high[:2]) * 0.5
            mid[0] = low[0] + 0.145
        return dict(
            xy=mid.tolist(), low=low.tolist(), high=high.tolist(), pixels=len(samples)
        )

    return dict(pedestrian=extract(shirt, True), parcel=extract(tape, False))


def bypass(parcel, target):
    """Short parallax-friendly dogleg around a parcel across the centre line."""
    if parcel is None:
        return [np.array([target, 0.0, 0.0])]
    x, y = parcel["xy"]
    if abs(y) > 0.47:
        return [np.array([target, 0.0, 0.0])]
    side = -1 if y > 0 else 1
    edge = parcel["low"][1] if side < 0 else parcel["high"][1]
    lateral = side * max(0.39, 0.444 + edge * side)
    return [
        np.array([x - 0.47, lateral, 0.0]),
        np.array([x + 0.31, lateral, 0.0]),
        np.array([target, 0.0, 0.0]),
    ]


def projection(history, now, route):
    # Only use recent views and require multiple confirmations. Slow or
    # stationary targets inside the projected walking tube cause a hold.
    obs = np.array(
        [
            [e["t"], *e["pedestrian"]["xy"]]
            for e in history
            if e["pedestrian"] and now - e["t"] < 2.65
        ]
    )
    if len(obs) < 3 or now - obs[-1, 0] > 0.95:
        return
    t, x, y = obs.T
    if np.ptp(t) < 0.6:
        return
    v, at = np.polyfit(t - now, y, 1)
    if abs(v) < 0.061 or abs(v) > 0.86:
        return
    crossing = np.median(x)
    # Predict the encounter using actual forward and side stride limits.
    start = np.zeros(3)
    clock = 0.0
    margin = np.inf
    for p in route:
        steps, _ = motion(start, p)
        dt = steps * 0.5
        path = np.linspace(start, p, 60)
        tt = np.linspace(clock + 0.7, clock + 0.7 + dt, len(path))
        sep = np.hypot(path[:, 0] - crossing, path[:, 1] - at - tt * v)
        margin = min(margin, sep.min())
        clock += dt + 1.7
        start = p
    # Do not commit until we have actually observed a receding pedestrian.
    # For a blocked opposite exit, inhibit motion even with a favourable fit.
    side = np.sign(v)
    farthest = max(max(side * p[1] for p in route), 0.0)
    clear = margin > 0.8 and side * at > 0.31 and side * at > farthest + 0.15
    return dict(
        velocity_m_s=v,
        intercept_m=at,
        crossing_m=crossing,
        projected_m=margin,
        observed_pass=bool(clear),
        samples=len(t),
    )


def cross(task, target=2.54, capture=None):
    """Walk across a local aisle after a measured crossing, fail closed on loss."""
    s, r, n, v = task.s, task.r, task.nav, task.vision
    log = task.traffic_log = dict(observations=[], walk=[], goal=target)
    history = log["observations"]
    s.finish(r.d.time == 0.0, "single reset")
    s.begin("STAND")
    r.hold(0.66, r.phase)
    task.finish("start stationary")
    s.begin("YIELD")
    v.cycle = 0
    v.label = "can"

    def acquire():
        f = v.observe(r.d, "head", "traffic")
        result = detect(f)
        history.append(dict(t=float(r.d.time), **result))
        if capture:
            capture(f, history[-1])
        return result

    parcel = None
    positives = 0
    for idx in range(44):
        seen = acquire()
        if seen["parcel"] and (
            parcel is None or seen["parcel"]["pixels"] > parcel["pixels"]
        ):
            parcel = seen["parcel"]
        route = bypass(parcel, target)
        state = projection(history, r.d.time, route)
        if state:
            history[-1]["model"] = state
        positives = positives + 1 if state and state["observed_pass"] else 0
        if positives >= 2:
            break
        r.hold(0.36, r.phase)
    else:
        raise Fault("crossing remains occupied or unconfirmed")
    log.update(released_s=r.d.time, parcel=parcel, model=state)
    task.finish("passing motion confirmed")
    s.begin("NAV_GOAL")
    for point in route:
        log["walk"].append(dict(t=r.d.time, goal=point))
        n.walk(point)
        if point[0] < target:
            acquire()
    task.finish("crossing complete")
    s.begin("FINAL_STAND")
    r.hold(3.1, r.phase)
    task.finish("stationary after corridor")
    return log
