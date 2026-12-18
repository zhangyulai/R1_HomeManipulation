"""One continuous physics episode, including active search, locomotion and delivery."""

import json
import numpy as np
from controllers.arm_ik import Arm
from scripts.safety import inside
from tasks.state_machine import Fault
from whole_table.world import reset
from whole_table.protection import LiftGuard
from whole_table.planning import folded
from .scene import model, episode, initialize
from .navigation import Navigator, NORTH
from .mapping import norm
from .perceive import Observer, ActiveTransfer
from .surfaces import free_slots


class Mission:
    def __init__(
        self,
        seed,
        target,
        net,
        nav_only=False,
        moving=False,
        verbose=False,
        archive=False,
        audit=False,
        miss=False,
    ):
        self.seed = seed
        self.nav_only, self.moving, self.miss = nav_only, moving, miss
        self.m = m = model(seed, moving)
        self.start, self.points, self.source = episode(seed, target, moving)
        self.r = r = reset(m, seed, self.points, target, self.start)
        c = m.geom("table_C").id
        m.geom("table_C").friction[0] = r.friction["table"]
        for g in r.items:
            r.allowed[c, g] = r.allowed[g, c] = True

        # The safety instrumentation may score contact on either worktop.
        # The search policy receives only camera observations and proprioception.
        class Supports(list):
            def __contains__(self, geom):
                return geom == c or super().__contains__(geom)

            def index(self, geom):
                return 0 if geom == c else super().index(geom)

        r.tables = Supports(r.tables)
        if moving:
            for i in range(4):
                leg = m.geom(f"table_C_leg{i}").id
                r.allowed[leg, r.floor] = r.allowed[r.floor, leg] = True
        initialize(m, r.d, seed, moving)
        r.log.clear()
        r.sample()
        self.audit = None
        if audit:
            from .audit import Auditor

            self.audit = Auditor(r)
        self.s = LiftGuard(r)
        self.s.limits = dict(
            self.s.limits,
            EXPLORE=120.0,
            NAV_SOURCE=120.0,
            SEARCH=55.0,
            NAV_GOAL=160.0,
            YIELD=80.0,
            SURVEY_B=55.0,
            VERIFY_DELIVERY=3.0,
            REPOSITION=120.0,
            RETRY_GRASP=40.0,
        )
        self.vision = Observer(m, net, target, archive)
        self.nav = Navigator(r, self.start, self.vision, verbose)
        self.walker = self.nav.w
        self.visited = []
        self.info = {}
        self.skill = None

    def finish(self, label):
        self.s.finish(self.s.verify(self.s.stable, 0.55), label)

    def explore(self):
        s, r, n, v = self.s, self.r, self.nav, self.vision
        s.begin("EXPLORE")
        self.priors = {}

        def view():
            f, seen = n.observe("explore")
            if self.nav_only:
                return
            for d in seen:
                if d["kind"] != "source":
                    continue
                v.frames["A"] = d["desk"]
                for hit in v.identify(f):
                    if hit["name"] == r.prop:
                        self.priors[round(hit["xyz"][1])] = hit

        view()
        # A hanging gripper sweeps a larger radius than the support polygon
        # when the waist rotates. Back straight away from a close visible face
        # before scanning, preserving the body heading during the short retreat.
        if n.grid.clearance(n.w.at[:2]) < 0.38:
            a = n.w.at.copy()
            away = a[:2] - 0.22 * np.array([np.cos(a[2]), np.sin(a[2])])
            if n.grid.clearance(away) > n.grid.clearance(a[:2]):
                n.grid.record(r.d.time, [a[:2], away])
                n.walk(np.r_[away, a[2]])
                view()
        home = r.q.copy()
        # Head yaw alone is limited by shell clearance. Couple to the waist.
        for yaw in [0.81, -0.81]:
            q = home.copy()
            q[20] = 0.7 * yaw
            q[35:37] = [0.05, yaw * 0.30]
            r.move(q, 1.04 if yaw > 0 else 1.54, r.phase)
            r.hold(0.12, r.phase)
            view()
            if len(self.desks("source")) >= 2:
                break
        r.move(home, 1.0, r.phase)
        self.finish("active sweep complete")

    def desks(self, kind):
        return [np.array(d["desk"]) for d in self.nav.grid.desks if d["kind"] == kind]

    def inspect(self, desk, stage):
        n, r, w, v = self.nav, self.r, self.walker, self.vision
        r.move(r.arm.inspect(w.at), 0.88, r.phase)
        r.hold(0.36, r.phase)
        f, seen = n.observe(stage)
        desk = min(self.desks("source"), key=lambda p: norm(p[:2] - desk[:2]))
        v.frames["A"] = desk
        hits = v.identify(f) if not self.nav_only else []
        n.log("seen", [(h["name"], h["source"]) for h in hits])
        return desk, hits

    def search(self):
        s, r, n, w, v = self.s, self.r, self.nav, self.walker, self.vision
        for attempt in range(5):
            desks = [
                d
                for d in self.desks("source")
                if all(norm(d[:2] - p) > 0.62 for p in self.visited)
            ]
            if not desks:
                if len(self.visited) >= 2:
                    break
                s.begin("EXPLORE")
                # Room-level frontier prior. Turn towards the unseen half of
                # the kitchen, without knowing where either counter is placed.
                south = any(p[1] > -1 for p in self.visited)
                n.go([-0.26, -1.02, -0.92 if south else 0.91])
                n.observe("frontier")
                self.finish("expanded kitchen map")
                continue

            def rank(d):
                cost = norm(w.at[:2] - [d[0] - 0.75, d[1]])
                if any(norm(h["xyz"][:2] - d[:2]) < 0.62 for h in self.priors.values()):
                    cost -= 4
                return cost

            d = min(desks, key=rank)
            s.begin("NAV_SOURCE")
            if self.visited:
                w.tuck()
            n.go([d[0] - 0.745, d[1], 0.0])
            self.finish("arrived at observed counter")
            s.begin("SEARCH")
            for i, dy in enumerate([0.0, 0.26, -0.26]):
                if i:
                    w.tuck()
                    n.go([d[0] - 0.745, d[1] + dy, 0.0])
                d, hits = self.inspect(d, "survey" if not i else "search")
                found = next((h for h in hits if h["name"] == r.prop), None)
                if self.nav_only or found:
                    break
                if len(hits) >= 2 and i:
                    break
            self.visited.append(d[:2].tolist())
            self.finish("counter observed")
            if self.nav_only:
                if norm(w.at[:2] - [d[0] - 0.745, d[1]]) > 0.08:
                    raise Fault("survey pose drift")
                return
            if found:
                for h in self.priors.values():
                    if norm(h["xyz"][:2] - d[:2]) < 0.8:
                        self.info["rediscovery_shift_m"] = norm(
                            np.subtract(found["xyz"], h["xyz"])
                        )
                v.hit = found
                self.info["survey"] = found
                self.info["source_desk"] = d.tolist()
                return self.approach(v.choose(self.m, hits))
        raise Fault("requested object not observed on either counter")

    def approach(self, plan, retry=False):
        s, r, n, w, v = self.s, self.r, self.nav, self.walker, self.vision
        if not retry:
            s.begin("REPOSITION")
        r.select(Arm(self.m, plan["side"]))
        w.tuck()
        goal = np.asarray(plan["station"])
        n.grid.record(r.d.time, [w.at[:2].copy(), goal[:2]])
        n.walk(goal)
        r.move(folded(r.arm, goal), 0.68, r.phase)
        r.hold(0.32, r.phase)
        if not retry:
            self.finish("aligned to observed grasp")
        return plan

    def align_retry(self, skill):
        if hasattr(skill, "normal_close"):
            skill.closed = skill.normal_close
        v = self.vision
        d = v.frames["A"]
        self.nav.walk([d[0] - 0.745, d[1], 0.0])
        d, hits = self.inspect(d, "retry_search")
        v.hit = next((h for h in hits if h["name"] == v.name), None)
        if not v.hit:
            raise Fault("lost object after retreat")
        plan = self.approach(v.choose(self.m, hits, self.r.side, skill.dock), True)
        skill.approach_plan = plan
        skill.dock = np.array(plan["station"])

    def deliver(self):
        s, r, n, w, v = self.s, self.r, self.nav, self.walker, self.vision
        s.begin("NAV_GOAL")
        if self.skill:
            w.upper = r.q[r.body.iq[12:26]].copy()
        else:
            w.tuck()
        d = v.frames["A"]
        # First back out of the manipulation envelope while still facing the table.
        if self.skill:
            n.walk([d[0] - 0.83, w.at[1], 0.0])
        n.turn(NORTH)
        n.observe("hall")
        # A broad prior on the direction of the lounge supplies an exploration
        # frontier. Once seen, the actual destination replaces this prior.
        gate_x = np.clip(d[0] - 0.99, -0.29, -0.15)
        # Estimate a staging point relative to the observed crossing lane.
        line = n.grid.track[-1][2] if n.grid.track else 2.23
        n.go([gate_x, float(np.clip(line - 1.11, 1.075, 1.185)), NORTH])
        n.observe("lounge")
        self.finish("holding short of the crossing")
        s.begin("YIELD")
        goals = self.desks("goal")
        x, y = goals[0][:2] if goals else [-0.46, 4.1]
        n.cross(
            np.array([np.clip(x, -0.55, -0.25), np.clip(y - 1.11, 2.98, 3.12), NORTH])
        )
        self.finish("moving obstacle cleared")
        s.begin("SURVEY_B")
        slots = []
        for yaw in [0.0, -0.24, 0.24]:
            q = r.q.copy()
            q[35:37] = [0.14, yaw]
            r.move(q, 0.5, r.phase)
            f, seen = n.observe("place_scan")
            for desk in seen:
                if desk["kind"] != "goal":
                    continue
                b = np.array(desk["desk"])
                slots = free_slots(
                    f, b, {"apple": 0.072, "cup": 0.090}.get(r.prop, 0.11)
                )
                if slots:
                    break
            if slots:
                break
        if not slots:
            raise Fault("no observed free placement area")
        v.frames["B"] = b
        sign = 1 if r.side == "left" else -1
        forward = {"apple": 0.382, "cup": 0.400}.get(r.prop, 0.42)
        place = np.array([slots[0] + sign * 0.20, b[1] - 0.61, NORTH])
        self.info.update(
            slot_x=slots[0],
            slots=len(slots),
            goal_desk=b.tolist(),
            place=place.tolist(),
        )
        self.finish("verified empty support")
        s.begin("ALIGN_TABLE_B")
        s.limits["ALIGN_TABLE_B"] = 35.0
        n.grid.record(r.d.time, [w.at[:2].copy(), place[:2]])
        n.walk(place)
        r.move(folded(r.arm, place), 0.72, r.phase)
        r.hold(0.36, r.phase)
        self.finish("final alignment")
        if self.skill:
            self.skill.b = place
            dst = np.array([slots[0], place[1] + forward, b[2] + self.skill.height / 2])
            self.skill.destination = v.destination = dst
            self.skill.place()
            self.info.update(
                placement_mm=norm(r.canpos - dst) * 1000, destination=dst.tolist()
            )
        else:
            r.hold(0.36, r.phase)

    def run(self):
        s, r, w, n, v = self.s, self.r, self.walker, self.nav, self.vision
        try:
            s.finish(r.d.time == 0.0, "single initialization")
            s.begin("STAND")
            r.hold(0.66, r.phase)
            self.finish("unassisted double support")
            self.explore()
            plan = self.search()
            if not self.nav_only:
                self.info["plan"] = plan
                self.skill = ActiveTransfer(self, plan)
                if self.miss:

                    def miss(skill):
                        skill.normal_close = skill.closed
                        skill.closed = 0.084
                        skill.fault_hook = None

                    self.skill.fault_hook = miss
                self.skill.pick()
                self.info.update(
                    estimate=v.targets["approach"],
                    updates=self.skill.updates,
                    vision_error_mm=(
                        1000
                        * norm(
                            np.subtract(
                                v.targets["approach"][:2], self.points[r.prop][:2]
                            )
                        )
                        if not self.moving
                        else None
                    ),
                )
            self.deliver()
            s.begin("VERIFY_DELIVERY")
            s.finish(
                not r.bad
                and not np.any(r.d.warning.number)
                and s.stable()
                and norm(r.footcenter - self.info["place"][:2]) < 0.018
                and (
                    self.nav_only
                    or (
                        r.contact[1]
                        and w.loaded > 2.9
                        and self.info["placement_mm"] < 30
                    )
                ),
                "stable at destination",
            )
            s.begin("SUCCESS")
            s.finish(True, "complete")
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            s.fail(exc)
        finally:
            v.camera.close()
        if self.audit:
            self.info["physics"] = self.audit.finish()
        if self.moving:
            self.info["worktop_motion_m"] = float(r.d.joint("drawer").qpos[0])
        # Offline metrics are computed after the episode has terminated.
        if self.skill:
            transport = [
                log
                for log in r.log
                if log["phase"] in ("NAV_GOAL", "YIELD", "SURVEY_B", "ALIGN_TABLE_B")
            ]
            if transport:
                self.info.update(
                    max_transport_slip_mm=1000 * max(x["slip"] for x in transport),
                    max_transport_tilt_deg=max(x["tilt"] for x in transport),
                    min_transport_grip_N=min(min(x["force"]) for x in transport),
                )
        if self.skill:
            self.info["retries"] = self.skill.retries
        n.grid.record(r.d.time, [])
        return dict(
            seed=self.seed,
            target=r.prop,
            nav_only=self.nav_only,
            moving=self.moving,
            source=self.source,
            initial_stance=self.start.tolist(),
            layout=self.points,
            friction=r.friction,
            success=s.failure is None,
            reason=s.failure,
            duration_s=round(r.d.time, 5),
            steps=r.steps,
            side=r.side,
            collision=r.bad,
            fall=s.fell,
            dropped=s.dropped,
            warnings=int(r.d.warning.number.sum()),
            planned_distance_m=w.length,
            carry_m=w.loaded,
            replans=max(0, len(n.decisions) - 1),
            wait_s=n.wait,
            views=len(v.events),
            visited=self.visited,
            route=w.log,
            events=s.events,
            observations=v.events,
            windows=n.decisions,
            cart_track=n.grid.track,
            **self.info,
        )

    def save(self, row, label="demo"):
        r = self.r
        arrays = r.data()
        arrays["phase"][-1] = r.phase
        arrays.update(
            cycle=np.zeros(len(r.log), int),
            target=np.full(len(r.log), r.prop),
            side=np.array(
                [
                    (
                        r.side
                        if x["time"]
                        >= next(
                            (
                                e["start"]
                                for e in self.s.events
                                if e["state"] == "REPOSITION"
                            ),
                            float("inf"),
                        )
                        else ""
                    )
                    for x in r.log
                ]
            ),
            fps=50,
            seed=self.seed,
            **self.nav.grid.export(),
        )
        stem = "v3_" + label
        np.savez_compressed(inside("outputs/traces/" + stem + ".npz"), **arrays)
        inside("outputs/reports/" + stem + ".json").write_text(
            json.dumps(row, indent=2, allow_nan=False, default=lambda v: v.item())
        )
