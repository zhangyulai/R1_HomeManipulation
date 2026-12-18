"""Loaded RGB-D crossing. Known outbound aisle, visually acquired traffic.

This is a dedicated movement test. The crossing corridor is defined relative
to the robot's start. The controller has no access to actor paths, motion
parameters, the disturbance clock, or object poses.
"""

import numpy as np
from hashlib import sha256
from controllers.locomotion import rot
from field.mission import near
from tasks.state_machine import Fault
from v51.core import Base
from v54.people import PEOPLE, TRACKS, detect, estimate


class Delivery(Base):
    def explore(self):
        # The task specifies a worktop in the rear right sector.
        self.s.begin("EXPLORE")
        self.nav.turn(-2.20)
        self.scan("explore")
        if not any(np.linalg.norm(d["desk"][:2]) < 1.85 for d in self.sources()):
            # The back counter may occlude the front one in a sparse frame.
            for yaw in (0.34, -0.41):
                self.adjust(yaw, 0.27)
                if self.vision.label in self.vision.memory:
                    break
        self.finish("visually acquire pickup counter")

    def forward_lane(self):
        r, w, n = self.r, self.walker, self.nav
        self.s.begin("NAV_GOAL")
        w.upper = r.q[r.body.iq[12:26]].copy()
        d = self.vision.frames["A"]
        dy = (rot(-d["yaw"]) @ (w.at[:2] - d["desk"][:2]))[1]
        n.walk(near(d, 0.48, dy))
        n.turn(0.0)
        n.walk(np.array([0.0, 0.0, 0.0]))
        self.finish("odometric return to corridor entry")
        self.crossing_start = float(r.d.time)

        def capture(frame, item):
            item["sensor_sha256"] = sha256(
                frame.rgb.tobytes() + frame.depth.tobytes()
            ).hexdigest()
            item["loaded"] = bool(r.carrying)

        navigate(self, capture)


def navigate(task, on_frame=None):
    """Use bounded strides with RGB-D checks during walking and at double support."""
    r, nav, s, vision = task.r, task.nav, task.s, task.vision
    if not r.carrying:
        raise Fault("payload absent")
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
    return log
