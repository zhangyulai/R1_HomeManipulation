"""Receding-horizon A* and dynamic window over executable step sequences."""

import numpy as np
from controllers.locomotion import rot
from tasks.state_machine import Fault
from whole_table.motion import Walker, angle
from .mapping import Grid, norm

NORTH = np.pi / 2


def motion(start, goal):
    """Match Walker's maximum stride, lateral stride and turn per half second."""
    diff = goal - start
    diff[2] = angle(diff[2])
    dist = norm(diff[:2])
    yaw = start[2] + np.linspace(0, 1, 9) * diff[2]
    lateral = np.max(abs(-diff[0] * np.sin(yaw) + diff[1] * np.cos(yaw)))
    steps = max(
        1, int(np.ceil(max(dist / 0.154, lateral / 0.064, abs(diff[2]) / 0.234)))
    )
    return steps, diff / (steps * 0.50)


def predict(track, times):
    # Prior for this kind of rail device: harmonic motion, surveyed rail
    # midpoint x=-.32 and known natural frequency. Phase and amplitude unknown.
    t, x, y = track[-1]
    omega = np.sqrt(0.21 / 6)
    dt = times - t
    old = next((item for item in track[::-1] if 0.48 < t - item[0] < 4.0), None)
    if old is None:
        return None
    theta = omega * (t - old[0])
    v = ((x + 0.32) * np.cos(theta) - (old[1] + 0.32)) / np.sin(theta)
    return np.column_stack(
        [
            -0.32
            + (x + 0.32) * np.cos(omega * dt)
            + np.clip(v, -1.24, 1.24) * np.sin(omega * dt),
            np.full_like(dt, y),
        ]
    )


class Navigator:
    def __init__(self, r, start, vision, verbose=False):
        self.w = Walker(r, start)
        self.r, self.vision, self.verbose = r, vision, verbose
        self.grid = Grid()
        self.decisions = []
        self.wait = 0.0

    def log(self, *args):
        if self.verbose:
            print(round(self.r.d.time, 2), self.r.phase, *args, flush=True)

    def observe(self, stage="local_map"):
        r = self.r
        f = self.vision.observe(r.d, "head", stage)
        seen, bot = self.grid.update(f, r.footcenter, r.d.time)
        self.vision.events[-1].update(
            desks=seen, cart=None if bot is None else bot.tolist()
        )
        self.log(stage, [(i["kind"], np.round(i["desk"][:2], 2)) for i in seen], bot)
        return f, seen

    def walk(self, goal):
        self.log("walk", np.round(goal, 3))
        self.w.walk(goal)

    def turn(self, yaw):
        if abs(angle(yaw - self.w.at[2])) > 0.025:
            self.walk(np.r_[self.w.at[:2], yaw])

    def window(self, path, yaw, cross=False):
        # Each primitive starts and stops in double support. Sample the velocity
        # window reachable from rest in one 0.5s step, then roll out until braking.
        a = self.w.at
        t = self.r.d.time
        lengths = np.cumsum(np.r_[0.0, np.linalg.norm(np.diff(path, axis=0), axis=1)])
        options = []
        # Use the A* tangent and nearby headings at increasing lookahead.
        lim = 2.45 if cross else 1.32
        for k in range(len(path) - 1, 0, -1):
            direct = k == len(path) - 1
            if lengths[k] > lim or (not direct and (k % 3 or lengths[k] < 0.19)):
                continue
            if cross and not direct:
                continue
            delta = path[k] - a[:2]
            dist = norm(delta)
            head = np.arctan2(delta[1], delta[0])
            for offset in ([0.0] if direct else [0.0, 0.13, -0.13]):
                pt = a[:2] + rot(offset) @ delta
                direction = yaw if direct else head + offset
                goal = np.r_[pt, direction]
                n, vel = motion(a, goal)
                local = rot(a[2]).T @ vel[:2]
                if np.any(
                    np.abs(np.r_[local, vel[2]]) > 0.5 * np.array([0.62, 0.26, 0.94])
                ):
                    continue
                u = np.linspace(0.0, 1.0, max(5, n * 4 + 1))
                xy = a[:2] + u[:, None] * (pt - a[:2])
                clear = self.grid.clearance(xy)
                required = np.minimum(
                    0.354, np.minimum(clear[0] + u * dist, clear[-1] + (1 - u) * dist)
                )
                if np.min(clear - required) < -0.058 or (
                    not direct and clear[-1] < 0.32
                ):
                    continue
                margin = None
                if cross:
                    tt = np.arange(0.0, 2.3 + n * 0.5, 0.08)
                    x = a[:2] + np.clip((tt - 0.80) / (n * 0.5), 0.0, 1.0)[:, None] * (
                        pt - a[:2]
                    )
                    pred = predict(self.grid.track, t + tt)
                    if pred is None:
                        continue
                    margin = float(np.min(np.linalg.norm(x - pred, axis=1)))
                    if margin < 0.69:
                        continue
                score = (
                    lengths[k]
                    - 0.08 * abs(offset)
                    - 0.018 * n
                    + 0.28 * min(0.48, clear.min())
                )
                options.append((score, goal, vel, n, margin))
        if not options:
            return None
        return max(options, key=lambda item: item[0])

    def commit(self, path, item):
        _, goal, vel, n, margin = item
        self.grid.record(self.r.d.time, path)
        self.decisions.append(
            dict(
                t=round(self.r.d.time, 5),
                path_m=float(np.linalg.norm(np.diff(path, axis=0), axis=1).sum()),
                velocity=vel.tolist(),
                steps=n,
                goal=goal.tolist(),
                predicted_clearance_m=margin,
            )
        )
        self.walk(goal)

    def go(self, goal):
        goal = np.asarray(goal, float)
        a = self.w.at
        for _ in range(12):
            a = self.w.at
            if norm(a[:2] - goal[:2]) < 0.025:
                self.walk(goal)
                return
            path = self.grid.route(a[:2], goal[:2])
            self.grid.record(self.r.d.time, path)
            diff = goal[:2] - a[:2]
            direction = np.arctan2(diff[1], diff[0])
            if norm(diff) > 0.52 and abs(angle(direction - a[2])) > 0.56:
                self.turn(direction)
                self.observe()
                continue
            aim = goal[2]
            if norm(diff) > 0.5 and abs(angle(aim - direction)) > 0.35:
                aim = direction
            item = self.window(path, aim)
            if item is None:
                raise Fault("no safe local velocity")
            self.commit(path, item)
            if norm(self.w.at[:2] - goal[:2]) > 0.025:
                self.observe()
        raise Fault("navigation stalled")

    def cross(self, goal):
        # The through-motion must end on the far side. Stopping on the rail
        # would make a collision possible even at zero commanded speed.
        r = self.r
        for i in range(40):
            self.observe("traffic")
            if len(self.grid.track) >= 2 and r.d.time - self.grid.track[-1][0] < 0.95:
                candidates = []
                offsets = [0.0, 0.16, -0.16, 0.32, -0.32, 0.48, -0.48]
                # If a whole sequence of local windows is blocked, permit
                # a longer lateral approach. Keep the same safety margins.
                if i >= 10:
                    offsets.extend([0.64, -0.64, 0.80, -0.80, 0.96, -0.96])
                for offset in offsets:
                    pt = goal[:2] + [offset, 0]
                    if self.grid.clearance(pt) < 0.35:
                        continue
                    path = self.grid.route(self.w.at[:2], pt)
                    item = self.window(path, NORTH, True)
                    if item:
                        score = item[4] - 0.85 * abs(offset) - 0.04 * item[3]
                        candidates.append((score, path, item))
                if candidates:
                    _, path, item = max(candidates, key=lambda q: q[0])
                    check = r.monitor
                    exposure = r.d.time + 1.50

                    def monitor():
                        nonlocal exposure
                        check()
                        if r.d.time >= exposure:
                            self.observe("crossing")
                            exposure += 1.50

                    r.monitor = monitor
                    try:
                        self.commit(path, item)
                    finally:
                        r.monitor = check
                    return
            self.grid.record(r.d.time, [])
            self.wait += 0.8
            r.hold(0.8, r.phase)
        raise Fault("no gap in moving traffic")
