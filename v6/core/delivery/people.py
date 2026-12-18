"""Head RGB-D crossing policy. No apartment poses, actor states or schedules."""

import numpy as np
from tasks.state_machine import Fault

PEOPLE = ("violet", "jade")
TRACKS = (*PEOPLE, "seat")


def fit_circle(samples, origin, radius):
    if len(samples) < 10:
        return
    mid = np.median(samples, axis=0)
    samples = samples[np.linalg.norm(samples - mid, axis=1) < 0.32]
    if len(samples) < 10:
        return
    mid = np.median(samples, axis=0)
    ray = mid - origin
    center = mid + radius * 0.84 * ray / max(np.linalg.norm(ray), 0.1)
    for width in (0.07, 0.042, 0.025, 0.012, 0.008, 0.006):
        vec = center - samples
        dist = np.linalg.norm(vec, axis=1)
        keep = abs(dist - radius) < width
        if keep.sum() < 10:
            return
        J = vec[keep] / dist[keep, None]
        if np.linalg.cond(J) > 5.4:
            return
        center -= np.linalg.lstsq(J, dist[keep] - radius, rcond=None)[0]
    residual = np.median(abs(np.linalg.norm(center - samples[keep], axis=1) - radius))
    if (
        residual > 0.0035
        or np.ptp(samples[keep], axis=0).max() < 0.055
        or keep.mean() < 0.36
    ):
        return
    return dict(xy=center.tolist(), pixels=int(keep.sum()), residual_m=float(residual))


def detect(frame):
    v, u = np.mgrid[: frame.depth.shape[0] : 3, : frame.depth.shape[1] : 3]
    world = frame.world(v.ravel(), u.ravel())
    x, y, z = world.T
    r, g, b = frame.rgb[v, u].reshape(-1, 3).astype(float).T
    relevant = (x > 0.48) & (x < 3.06) & (abs(y) < 1.68)
    human = relevant & (z > 0.993) & (z < 1.318)
    masks = dict(
        violet=human
        & (r > 2.05 * g)
        & (b > 2.05 * g)
        & (r > 0.64 * b)
        & (b > 0.72 * r)
        & (r > 32),
        jade=human
        & (g > 2.2 * r)
        & (b > 2 * r)
        & (g > 0.98 * b)
        & (b > 0.48 * g)
        & (g > 48),
        seat=relevant
        & (z > 0.406)
        & (z < 0.482)
        & (r > 1.39 * g)
        & (g > 1.55 * b)
        & (r > 90),
    )
    return {
        k: fit_circle(world[q, :2], frame.origin[:2], 0.208 if k == "seat" else 0.151)
        for k, q in masks.items()
    }


def estimate(history, k, now):
    points = np.asarray(
        [
            [q["t"], *q["hits"][k]["xy"]]
            for q in history[-8:]
            if q["hits"][k] and now - q["t"] < 1.26
        ]
    )
    if len(points) < 3 or now - points[-1, 0] > 0.34 or np.ptp(points[:, 0]) < 0.35:
        return
    t, x, y = points.T
    if np.ptp(x) > 0.12:
        return
    velocity, lat = np.polyfit(t - now, y, 1)
    residual = float(np.sqrt(np.mean((y - lat - velocity * (t - now)) ** 2)))
    if abs(velocity) > 1.1 or residual > 0.095:
        return
    # Require receding observations in addition to the extrapolation. A
    # stopped track on the centreline makes all timing optimisations invalid.
    farther = abs(lat) > 0.73 and abs(velocity) < 0.08
    predicted = abs(lat + 0.85 * velocity)
    clearing = (
        abs(lat) > 0.53 and lat * velocity > 0.07 and predicted > 0.825
    ) or farther
    if k == "seat":
        clearing = abs(lat) > 0.805 and lat * velocity > -0.003
    return dict(
        x=float(np.median(x)),
        y=float(lat),
        vy=float(velocity),
        residual_m=residual,
        clearing=bool(clearing),
        projected_y_m=float(predicted),
        stopped=bool(abs(lat) < 0.34 and abs(velocity) < 0.055),
        n=len(points),
    )


def navigate(task, on_frame=None):
    """Use bounded strides with RGB-D checks during walking and at double support."""
    r, nav, s, vision = task.r, task.nav, task.s, task.vision
    s.finish(r.d.time == 0, "single reset")
    s.begin("STAND")
    r.hold(0.66, r.phase)
    task.finish("start stationary")
    vision.cycle = 0
    vision.label = "can"
    history = []
    plans = []
    log = task.people_log = dict(observations=history, actions=plans, goal=2.45)
    count = {name: 0 for name in TRACKS}
    clear = {}
    entered = set()

    def acquire():
        now = float(r.d.time)
        if history and now - history[-1]["t"] < 0.055:
            return history[-1]
        f = vision.observe(r.d, "head", "traffic")
        item = dict(t=now, hits=detect(f), phase=r.phase)
        history.append(item)
        agents = {}
        for name in TRACKS:
            model = estimate(history, name, now)
            if model:
                agents[name] = model
            count[name] = count[name] + 1 if model and model["clearing"] else 0
            # A current observation in the lane always invalidates an old pass.
            # Require two consecutive estimates and fresh pixels for release.
            hit = item["hits"][name]
            if hit and abs(hit["xy"][1]) < 0.49:
                entered.add(name)
                clear.pop(name, None)
                count[name] = 0
            elif count[name] >= 2 and name in entered and hit:
                clear[name] = now
            elif model and model["y"] * model["vy"] < -0.05:
                clear.pop(name, None)
        item["estimates"] = agents
        if on_frame:
            on_frame(f, item)
        return item

    def advance(stop):
        s.begin("NAV_GOAL")
        event = dict(t=float(r.d.time), kind="walk", goal=float(stop))
        plans.append(event)
        before = r.monitor
        due = float(r.d.time) + 0.23

        def look():
            nonlocal due
            before()
            if r.d.time >= due:
                acquire()
                due += 0.24

        r.monitor = look
        try:
            nav.walk(np.array([stop, 0.0, 0.0]))
        finally:
            r.monitor = before
        task.finish("at a double-support observation point")
        event["end"] = float(r.d.time)

    def wait(names):
        s.begin("YIELD")
        event = dict(t=float(r.d.time), kind="yield", tracks=list(names))
        plans.append(event)
        for _ in range(116):
            acquire()
            if all(k in clear for k in names) and (
                "seat" not in names or clear["seat"] >= event["t"]
            ):
                event.update(end=float(r.d.time), observed={k: clear[k] for k in names})
                task.finish("observed movement away from the crossing")
                return
            r.hold(0.24, r.phase)
        raise Fault("crossing still blocked or insufficient visual evidence")

    s.begin("YIELD")
    for _ in range(17):
        item = acquire()
        visible = [
            hit["xy"][0] for k, hit in item["hits"].items() if k in PEOPLE and hit
        ]
        if visible:
            break
        r.hold(0.18, r.phase)
    else:
        raise Fault("no approaching person identified")
    task.finish("moving traffic in view")
    limit = min(0.28, min(visible) - 1.0)
    if limit > 0.11:
        advance(limit)
    wait(PEOPLE)
    # The approaching chair is a new occluder. Stop short of the observed
    # lane and update its motion from a different viewing baseline.
    seat_ranges = [e["hits"]["seat"]["xy"][0] for e in history if e["hits"]["seat"]]
    stop = (
        float(np.clip(np.median(seat_ranges[-10:]) - 1.356, 0.92, 1.14))
        if seat_ranges
        else 0.94
    )
    advance(stop)
    wait(("seat",))
    advance(log["goal"])
    s.begin("FINAL_STAND")
    r.hold(2.18, r.phase)
    task.finish("standing clear")
    return log
