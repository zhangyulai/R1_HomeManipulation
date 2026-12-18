"""In-episode reobservation, full-house navigation, RGB-D loss recovery and servo."""

from contextlib import ExitStack
from dataclasses import replace
from unittest.mock import patch
import numpy as np
from field import scene as home
from tasks.state_machine import Fault
from v52.retry import Replan
from v52.adapt import Adaptive
from v52.adapt_test import relocate
from . import scene, wrist


class Mission(Adaptive, Replan):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.tracking = []
        self.blackout = False
        self.s.limits.update(NAV_GOAL=265.0, YIELD=155.0)
        # Withhold corrupt head frames from the planner until a fresh ORB +
        # metric depth match reacquires the live local map at double support.
        observe = self.nav.observe

        def watch(stage="local_map"):
            f, desks = observe(stage)
            if (
                self.r.carrying
                and stage in ("local_map", "lounge")
                and self.blackout
                and not self.tracking
            ):
                self.recover()
            if stage == "lounge" and self.r.carrying and not self.nav.grid.track:
                # A distant or occluded actor can disappear near the kitchen.
                # Never pitch/yaw the loaded head into the torso to force a view.
                normal = np.asarray(self.band["normal"])
                w = self.walker
                gap = self.band["line"] - normal @ w.at[:2]
                if gap > 1.42:
                    # Approach the historical traffic boundary on the kitchen side.
                    # Do not infer the current obstacle phase from this prior.
                    right = np.array([normal[1], -normal[0]])
                    options = []
                    for off in np.arange(-0.46, 0.47, 0.046):
                        pt = w.at[:2] + (gap - 1.10) * normal + right * off
                        clearance = self.nav.grid.clearance(
                            np.linspace(w.at[:2], pt, 65)
                        )
                        if min(clearance) > 0.31 and clearance[-1] > 0.36:
                            options.append(
                                (min(0.52, min(clearance)) - 0.35 * abs(off), pt)
                            )
                    if options:
                        pt = max(options, key=lambda p: p[0])[1]
                        self.nav.go(np.r_[pt, w.at[2]])
                        f, desks = observe("traffic")
                for _ in range(34):
                    if self.nav.grid.track:
                        break
                    self.r.hold(0.54, self.r.phase)
                    f, desks = observe("traffic")
                    if self.nav.grid.track:
                        break
                if not self.nav.grid.track:
                    raise Fault("no traffic in field of view at waiting point")
            return f, desks

        self.nav.observe = watch
        cross = self.nav.crossing
        self.inspections = []

        def confirm(goal, heading):
            if self.r.carrying:
                # Discard a stale goal, including one confirmed BEFORE loading.
                # Re-observe at the waiting line, outside moving traffic.
                start = float(self.r.d.time)
                last = self.receiver.views
                for j in range(12):
                    if (
                        len(last) >= 2
                        and last[-2]["t"] > start - 1.7
                        and np.linalg.norm(
                            np.subtract(last[-1]["desk"][:2], last[-2]["desk"][:2])
                        )
                        < 0.06
                    ):
                        break
                    self.r.hold(0.38, self.r.phase)
                    self.nav.observe("traffic")
                self.inspections.append(
                    dict(
                        t=start,
                        stop=float(self.r.d.time),
                        confirmations=sum(q["t"] > start - 1.7 for q in last),
                    )
                )
            return cross(goal, heading)

        self.nav.crossing = confirm

    def recover(self):
        r = self.r
        graph = self.odom.map
        evidence = dict(
            start=float(r.d.time),
            path_m=self.odom.path,
            loaded=bool(r.carrying),
            views=[],
            recovered=False,
        )
        self.tracking.append(evidence)
        for _ in range(6):
            r.hold(0.24, r.phase)
            self.vision.observe(r.d, "head", "check_tracking")
            evidence["views"].append(dict(t=float(r.d.time), lost=graph.lost))
            if not graph.lost:
                if graph.retrievals and graph.retrievals[-1]["recovered"]:
                    evidence.update(
                        recovered=True,
                        end=float(r.d.time),
                        match=graph.relocalizations[-1],
                    )
                return
        raise Fault("awaiting a verified local map match")

    def run(self):
        row = super().run()
        row.update(tracking_faults=self.tracking, receiver_checks=self.inspections)
        return row


def build(c, net, verbose=False, audit=False, archive=False):
    seed = c["seed"]
    kind = c["kind"]
    with ExitStack() as stack:
        if c.get("move_can"):
            _, episode = relocate(seed)
            stack.enter_context(
                patch.object(home, "episode", lambda s, target: episode)
            )
        stack.enter_context(scene.assembly(kind))
        stack.enter_context(scene.auditor(kind))
        t = Mission(
            seed, c["order"], net, np.asarray(c["pose"]), verbose, audit, archive
        )
    t.hide_first = c.get("hide", 0)
    t.fault_once = bool(c.get("miss"))
    t.blackout = bool(c.get("loss"))
    if t.blackout:
        sensor = t.vision.sensor
        missing = []

        def impair(f, stage):
            obs = sensor(f, stage)
            if stage == "check_tracking" and len(missing) < 2:
                missing.append(float(t.r.d.time))
                return replace(
                    obs,
                    rgb=np.zeros_like(obs.rgb),
                    depth=np.full_like(obs.depth, 0.025),
                )
            return obs

        t.vision.sensor = impair
    motion = scene.Motion(t, c["shift"], kind)
    if kind != "cart":
        from . import traffic

        traffic.install(t, kind)
    wrist.install(t)
    run = t.run

    def execute():
        with motion.active():
            row = run()
        row.update(perturbation=motion.result(), case=c)
        return row

    t.run = execute
    return t
