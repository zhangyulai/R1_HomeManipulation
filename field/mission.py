"""A perception-driven mobile mission. Multiple trips share one model and integration clock."""

from pathlib import Path
import json
import numpy as np
from unittest.mock import patch
from controllers.locomotion import rot, REST
from controllers.arm_ik import Arm
from simulation.tabletop import SPECS
from tasks.state_machine import Fault
from tasks.tabletop_cli import write
from scripts.safety import inside
from autonomy import mission as v3
from autonomy.benchmark import _canonical
from autonomy.perceive import ActiveTransfer
from whole_table.planning import folded
from . import scene, objects
from .objects import family
from .localization import Odometry
from .navigation import Routes, corner, norm, NORTH, angle
from .perception import Eyes
from .planes import free_slots
from .rig import settings


def layout(seed, order):
    start, points, first = scene.episode(seed, family(order[0]))
    if len(order) == 1:
        return start, points, first
    # At reset, distribute requested items along the accessible edges of both
    # counters. The controller receives neither these positions nor the assignment.
    rng = np.random.default_rng(seed + 24671)
    env = scene.environment(seed)
    cfg = settings(seed)
    keys = list(map(family, order))
    out = {}
    for i, name in enumerate(keys + [k for k in points if k not in keys]):
        desk = first if i % 2 == 0 else ("A" if first == "C" else "C")
        yaw = cfg["angles"][desk]
        for _ in range(2000):
            p = env[desk] + rot(yaw) @ [
                rng.uniform(-0.26, -0.085 if name in keys else 0.26),
                rng.uniform(-0.45, 0.45),
            ]
            if all(norm(p - v[:2]) > 0.239 for v in out.values()):
                break
        else:
            raise ValueError("no free start location")
        out[name] = [*p, yaw + rng.uniform(-0.24, 0.24) if name == "box" else 0.0]
    return start, out, first


def near(d, gap=0.402, dy=0.0):
    return np.r_[corner(d, -d["desk"][3] / 2 - gap, dy), d["yaw"]]


class Mission(v3.Mission):
    def __init__(self, seed, order, net, verbose=False, audit=False, archive=False):
        self.order = list(order)
        objects.catalogue(order)
        with patch.object(
            v3, "model", lambda s, m: objects.model(s, order)
        ), patch.object(v3, "initialize", scene.initialize), patch.object(
            v3, "episode", lambda s, n, m: layout(s, order)
        ):
            super().__init__(seed, family(order[0]), net, verbose=verbose, audit=audit)
        self.vision.camera.close()
        self.odom = Odometry(self.m, self.start)
        self.odom.update(self.r.d)
        self.poses = [self.odom.stance.copy()]
        self.vision = Eyes(self.m, net, seed, self.odom, archive)
        self.nav = Routes(self.r, self.start, self.vision, verbose)
        self.walker = self.nav.w
        self.s.limits.update(
            EXPLORE=150.0,
            NAV_SOURCE=150.0,
            NAV_GOAL=170.0,
            SEARCH=85.0,
            YIELD=95.0,
            RETURN=145.0,
            ALIGN_TABLE_B=45.0,
            RETRY_GRASP=60.0,
        )
        check = self.r.monitor

        def monitor():
            self.odom.update(self.r.d)
            self.poses.append(self.odom.stance.copy())
            check()

        self.r.monitor = monitor
        self.legs = []
        self.explored = []
        self.vantage = None
        self.deliveries = []
        self.fault_once = False

    def scan(self, stage):
        f, visible = self.nav.observe(stage)
        for d in visible:
            if d["kind"] == "source":
                self.vision.detect(f, d)
        return visible

    def explore(self):
        n, r, w, s = self.nav, self.r, self.walker, self.s
        s.begin("EXPLORE")
        self.scan("explore")
        a = w.at
        if n.grid.clearance(a[:2]) < 0.39:
            away = a[:2] - 0.23 * rot(a[2])[:, 0]
            if n.grid.clearance(away) > n.grid.clearance(a[:2]):
                n.grid.record(r.d.time, [a[:2], away])
                n.walk(np.r_[away, a[2]])
        home = r.q.copy()
        for yaw in [0.80, -0.80, 0.0]:
            q = home.copy()
            q[20] = yaw * 0.7
            q[35:37] = [0.05, yaw * 0.30]
            r.move(q, 1.55 if yaw < 0 else 1.05, r.phase)
            r.hold(0.12, r.phase)
            self.scan("explore")
            if len(self.sources()) >= 2 and self.vision.label in self.vision.memory:
                break
        r.move(home, 1.04, r.phase)
        self.finish("odometry and depth sweep")

    def sources(self):
        return [d for d in self.nav.grid.desks if d["kind"] == "source"]

    def inspect(self, d, stage):
        r, w, v, n = self.r, self.walker, self.vision, self.nav
        r.move(r.arm.inspect(w.at), 0.88, r.phase)
        r.hold(0.36, r.phase)
        f, seen = n.observe(stage)
        candidates = [
            p
            for p in seen
            if p["kind"] == "source"
            and norm(np.subtract(d["desk"][:2], p["desk"][:2])) < 0.52
        ]
        if candidates:
            d = max(candidates, key=lambda item: item["quality"])
        v.frames["A"] = d
        hits = v.detect(f, d)
        n.log("objects", [(h["label"], h["source"]) for h in hits])
        return d, hits

    def search(self):
        r, s, n, w, v = self.r, self.s, self.nav, self.walker, self.vision
        visited = self.legs[-1]["visited"]
        for _ in range(6):
            options = [
                p
                for p in self.sources()
                if all(norm(p["desk"][:2] - np.asarray(old)) > 0.52 for old in visited)
            ]
            if not options:
                s.begin("EXPLORE")
                # Look behind the robot before selecting a new free-space frontier.
                if len(visited) >= 2:
                    raise Fault("all observed worktops searched")
                if not self.explored:
                    n.turn(angle(w.at[2] + np.pi / 2))
                else:
                    goal = n.grid.frontier(self.odom.stance[:2], self.explored)
                    n.go(goal)
                self.explored.append(w.at[:2].copy())
                self.scan("frontier")
                self.finish("expanded free space")
                continue

            def priority(d):
                benefit = 0.0
                old = v.memory.get(v.label)
                if old and norm(np.subtract(old["xyz"][:2], d["desk"][:2])) < 0.69:
                    benefit = 5.0
                return (
                    norm(near(d)[:2] - self.odom.stance[:2])
                    - benefit
                    - d["confidence"] * 0.3
                )

            d = min(options, key=priority)
            s.begin("NAV_SOURCE")
            if visited:
                w.tuck()
            n.go(near(d))
            self.finish("arrived at observed surface")
            s.begin("SEARCH")
            for idx, dy in enumerate([0.0, 0.245, -0.245]):
                if idx:
                    w.tuck()
                    n.go(near(d, dy=dy))
                d, hits = self.inspect(d, "survey" if not idx else "search")
                hit = next((h for h in hits if h["label"] == v.label), None)
                if hit:
                    break
            visited.append(d["desk"][:2])
            self.finish("multi-view survey")
            if hit:
                v.hit = hit
                self.legs[-1].update(source=d, survey=hit)
                plan = v.choose(self.m, hits)
                return self.approach(plan)
        raise Fault("target unseen after exploration")

    def align_retry(self, skill):
        n, v = self.nav, self.vision
        old = skill.dock.copy()
        if hasattr(skill, "normal_close"):
            skill.closed = skill.normal_close
        d = v.frames["A"]
        n.walk(near(d))
        d, hits = self.inspect(d, "retry_search")
        v.hit = next((h for h in hits if h["label"] == v.label), None)
        if v.hit is None:
            raise Fault("target not observed after retreat")
        plan = self.approach(v.choose(self.m, hits, self.r.side, old), True)
        skill.approach_plan = plan
        skill.dock = np.array(plan["station"])

    def forward_lane(self):
        r, s, w, n, v = self.r, self.s, self.walker, self.nav, self.vision
        s.begin("NAV_GOAL")
        w.upper = r.q[r.body.iq[12:26]].copy()
        d = v.frames["A"]
        dy = (rot(-d["yaw"]) @ (w.at[:2] - d["desk"][:2]))[1]
        n.walk(near(d, 0.472, dy))
        n.turn(NORTH)
        n.observe("hall")
        # Access both worktops along the open aisle on their short-axis side.
        # Find the aisle centre and staging point from observed boundaries.
        most = max(self.sources(), key=lambda p: p["desk"][1])
        desk = most["desk"]
        left = corner(most, -0.5 * desk[3], 0.0)[0]
        end = corner(most, 0.0, 0.5 * desk[4])[1]
        x = left - 0.66
        if n.grid.track:
            line = n.grid.track[-1][2]
        else:
            line = end + 1.6
        y = line - 1.10
        if end + 0.31 > y:
            y = end + 0.31
        # Prefer well separated cells in the current map. Limited searches
        # along this aisle avoid setting a goal behind the next unseen counter.
        for _ in range(4):
            points = np.array([[x + u, y] for u in np.arange(-0.35, 0.36, 0.05)])
            clear = n.grid.clearance(points)
            merit = np.minimum(clear, 0.57) - 0.30 * abs(points[:, 0] - x)
            p = points[np.argmax(merit)]
            if p[1] - w.at[1] > 1.43 and not n.grid.track:
                p[1] = w.at[1] + 1.19
            n.go(np.r_[p, NORTH])
            n.observe("lounge")
            if n.grid.track:
                if abs(w.at[1] - n.grid.track[-1][2] + 1.10) < 0.18:
                    break
                y = n.grid.track[-1][2] - 1.1
            elif _ < 3:
                y = w.at[1] + 0.57
        if not n.grid.track:
            raise Fault("no cross-traffic landmark")
        self.vantage = w.at.copy()
        self.finish("clear approach to observed crossing")
        s.begin("YIELD")
        goals = [
            d
            for d in n.grid.desks
            if d["kind"] == "goal" and d["desk"][1] > n.grid.track[-1][2]
        ]
        aim = min(goals, key=lambda g: abs(g["desk"][0] - w.at[0])) if goals else None
        x = w.at[0] if aim is None else aim["desk"][0]
        y = n.grid.track[-1][2] + 0.85
        if aim:
            y = max(
                n.grid.track[-1][2] + 0.735,
                min(y, aim["desk"][1] - 0.5 * aim["desk"][4] - 0.65),
            )
        n.crossing(np.r_[x, y, NORTH])
        self.finish("crossed using estimated traffic")

    def deliver(self):
        self.forward_lane()
        r, s, w, v, n = self.r, self.s, self.walker, self.vision, self.nav
        s.begin("SURVEY_B")
        reach = {"apple": 0.382, "cup": 0.400}.get(r.prop, 0.42)
        inset = reach - 0.31
        choices = []
        for yaw in [0.0, -0.245, 0.245]:
            q = r.q.copy()
            q[35:37] = [0.14, yaw]
            r.move(q, 0.53, r.phase)
            f, seen = n.observe("place_scan")
            for d in seen:
                if d["kind"] != "goal":
                    continue
                b = d["desk"]
                if norm(w.at[:2] - b[:2]) > 2.15:
                    continue
                for u in free_slots(f, b, inset, d["yaw"]):
                    dest = corner(d, u - b[0], -0.5 * b[4] + inset)
                    if any(norm(dest - prev[:2]) < 0.18 for prev in self.deliveries):
                        continue
                    choices.append((d, dest))
                if choices:
                    break
            if choices:
                break
        if not choices:
            raise Fault("no measured placement patch")
        table, xy = choices[0]
        v.frames["B"] = table
        sign = 1 if r.side == "left" else -1
        yaw = NORTH + table["yaw"]
        dock = np.r_[xy - rot(yaw) @ [reach, sign * 0.20], yaw]
        dst = np.r_[xy, table["desk"][2] + self.skill.height / 2]
        self.finish("free patch selected")
        s.begin("ALIGN_TABLE_B")
        n.grid.record(r.d.time, [w.at[:2], dock[:2]])
        n.walk(dock)
        r.move(folded(r.arm, dock), 0.72, r.phase)
        r.hold(0.36, r.phase)
        self.finish("dock aligned with measured edge")
        self.skill.b = dock
        self.skill.destination = v.destination = dst
        self.skill.place()
        r.delivered[r.can] = (r.cq, dst)
        self.deliveries.append(dst.copy())
        self.legs[-1].update(
            goal=table,
            place=dock,
            destination=dst,
            open_slots=len(choices),
            placement_mm=1000 * norm(r.canpos - dst),
        )

    def return_trip(self):
        n, w, r, s = self.nav, self.walker, self.r, self.s
        s.begin("RETURN")
        w.upper = REST.copy()
        back = w.at[:2] - 0.47 * rot(w.at[2])[:, 0]
        n.walk(np.r_[back, w.at[2]])
        n.turn(-NORTH)
        self.finish("back away before turning")
        s.begin("YIELD")
        n.crossing(np.r_[self.vantage[:2], -NORTH], -NORTH)
        self.finish("return corridor clear")
        s.begin("RETURN")
        n.turn(-0.56)
        self.scan("return_scan")
        self.finish("rejoin work area")

    def run(self):
        r, s, w, n, v = self.r, self.s, self.walker, self.nav, self.vision
        try:
            s.finish(r.d.time == 0.0, "single reset")
            s.begin("STAND")
            r.hold(0.66, r.phase)
            self.finish("free standing")
            for i, label in enumerate(self.order):
                r.cycle = i
                v.cycle = i
                v.name = family(label)
                v.label = label
                s.released = False
                s.loss = 0
                r.subject(v.name)
                t0 = r.d.time
                leg = dict(index=i, target=v.name, label=label, start_s=t0, visited=[])
                self.legs.append(leg)
                if i:
                    self.return_trip()
                else:
                    self.explore()
                plan = self.search()
                r.hands[i] = r.side
                leg.update(plan=plan, side=r.side, aligned_s=r.d.time)
                self.skill = ActiveTransfer(self, plan)
                if self.fault_once and i == 0:

                    def miss(skill):
                        skill.normal_close = skill.closed
                        skill.closed = 0.084
                        skill.fault_hook = None

                    self.skill.fault_hook = miss
                self.skill.pick()
                leg.update(retries=self.skill.retries, updates=self.skill.updates)
                load0 = w.loaded
                self.deliver()
                leg.update(carry_m=w.loaded - load0, end_s=r.d.time)
            s.begin("VERIFY_DELIVERY")
            s.finish(
                len(r.delivered) == len(self.order)
                and all(
                    leg["placement_mm"] < 30 and leg["carry_m"] > 2.9
                    for leg in self.legs
                )
                and not r.bad
                and not np.any(r.d.warning.number)
                and s.stable(),
                "verified all payloads",
            )
            s.begin("SUCCESS")
            s.finish(True, "complete")
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            s.fail(exc)
        finally:
            v.camera.close()
        n.grid.record(r.d.time, [])
        if self.audit:
            self.info["physics"] = self.audit.finish()
        count = min(len(r.log), len(self.poses))
        err = np.linalg.norm(
            np.array(self.poses[:count])[:, :2]
            - np.array([x["stand_xy"] for x in r.log[:count]]),
            axis=1,
        )
        return json.loads(
            _canonical(
                dict(
                    seed=self.seed,
                    order=self.order,
                    success=s.failure is None,
                    reason=s.failure,
                    completed=len(r.delivered),
                    steps=r.steps,
                    duration_s=round(r.d.time, 5),
                    warnings=int(r.d.warning.number.sum()),
                    collision=r.bad,
                    fall=s.fell,
                    dropped=s.dropped,
                    legs=self.legs,
                    initial_stance=self.start,
                    layout=self.points,
                    friction=r.friction,
                    settings=settings(self.seed),
                    route=w.log,
                    carry_m=w.loaded,
                    planned_distance_m=w.length,
                    views=len(v.events),
                    wait_s=n.wait,
                    events=s.events,
                    windows=n.decisions,
                    observations=v.events,
                    odometry=self.odom.report(),
                    localization_max_mm=1000 * err.max(),
                    localization_rms_mm=1000 * np.mean(err**2) ** 0.5,
                    traffic=n.traffic.history,
                    **self.info
                )
            )
        )

    def save(self, row, name):
        r = self.r
        a = r.data()
        a["phase"][-1] = r.phase
        cycle, targets = zip(*([r.elapsed[0]] + r.elapsed))
        a.update(
            seed=self.seed,
            fps=50,
            target=targets,
            cycle=cycle,
            label=[self.order[k] for k in cycle],
            side=[
                r.hands.get(k, "") if t >= row["legs"][k].get("aligned_s", 1e8) else ""
                for k, t in zip(cycle, a["time"])
            ],
            odom=self.poses,
            **self.nav.grid.export()
        )
        stem = "v4_" + name
        np.savez_compressed(inside("outputs/traces/" + stem + ".npz"), **a)
        write("outputs/reports/" + stem + ".json", row)
