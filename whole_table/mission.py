"""Single reset for N trips. All decisions about A use the onboard RGB-D survey."""

import json
import numpy as np
from simulation.scene_builder import TASK
from controllers.arm_ik import Arm
from controllers.locomotion import REST
from tasks.state_machine import Fault
from scripts.safety import inside
from .planning import candidates, PI, folded, reach
from .motion import Walker, route_to_a, retreat
from .world import random_table, reset, Guard, NAMES
from .skills import Perception, Transfer


class Mission:
    def __init__(self, m, net, seed, order, archive=False, duplicate=False, verbose=False):
        self.m, self.order, self.seed = m, list(order), seed
        self.duplicate = duplicate
        self.points = random_table(seed, order[0], duplicate)
        if duplicate and self.points["can"][1] < self.points["can2"][1]:
            self.points["can"], self.points["can2"] = self.points["can2"], self.points["can"]
        self.start = np.array(TASK["start"])
        self.r = reset(m, seed, self.points, order[0], self.start)
        self.s = Guard(self.r)
        self.walker = Walker(self.r, self.start)
        self.vision = Perception(m, net, archive)
        self.legs = []
        self.verbose = verbose
        self.marks = {}
        self.before_pick = None

    def announce(self, text):
        if self.verbose:
            print(self.seed, round(self.r.d.time, 3), self.r.cycle, self.r.prop, text, flush=True)

    def survey(self, name):
        s, r, w, v = self.s, self.r, self.walker, self.vision
        s.begin("SCAN")
        found = []
        for i, y in enumerate([0.0, 0.32, -0.32]):
            if i:
                w.tuck()
                w.walk([-0.095, y, 0.0])
            r.move(r.arm.inspect(w.at), 0.88, r.phase)
            r.hold(0.36, r.phase)
            fresh = v.scan(r.d, "survey" if not i else "search")
            for hit in fresh:
                match = next(
                    (
                        h
                        for h in found
                        if h["name"] == hit["name"]
                        and np.linalg.norm(np.subtract(h["xyz"], hit["xyz"])) < 0.04
                    ),
                    None,
                )
                if match is None:
                    found.append(hit)
                elif hit["score"] > match["score"]:
                    match.update(hit)
            visible = [h for h in found if h["name"] == name]
            if (
                len(visible) >= (2 if self.duplicate and name == "can" else 1)
                and len(found) >= len(self.points) - r.cycle
            ):
                break
        if not visible or (self.duplicate and name == "can" and len(visible) < 2):
            raise Fault("Visual instance not found")
        # For a repeated class the task asks for the leftmost one as viewed from the west.
        v.hit = max(visible, key=lambda h: h["xyz"][1])
        options = candidates(self.m, v.hit, found)
        if not options:
            raise Fault("No safe reach")
        plan = options[0]
        s.finish(
            s.stable(),
            "visual search and candidate ranking",
            count=len(found),
            views=i + 1,
            candidates=len(options),
        )
        return plan, options

    def trip(self, i, name):
        s, r, w, v = self.s, self.r, self.walker, self.vision
        r.cycle = i
        r.subject(name)
        v.name = name
        t0 = r.d.time
        here = len(r.log)
        firstobs = len(v.events)
        load0 = w.loaded
        leg = dict(target=name, start_s=round(t0, 5))
        self.legs.append(leg)
        self.announce("depart")
        if i:
            s.begin("RETURN")
            w.upper = REST.copy()
            bx = w.at[0]
            for pt in [
                [bx, 3.04, PI / 2],
                [bx, 3.04, -PI / 2],
                [-0.54, 0.0, -PI / 2],
                [-0.54, 0.0, 0.0],
            ]:
                w.walk(pt)
            s.finish(s.stable(), "back at kitchen lane")
        s.begin("NAVIGATE_TO_TABLE_A")
        w.walk(np.zeros(3))
        s.finish(s.stable(), "at survey position")
        plan, options = self.survey(name)
        self.announce(str(plan))
        leg.update(
            plan=plan,
            side=plan["side"],
            survey=v.hit,
            count_candidates=len(options),
            choices=[
                next((p for p in options if p["side"] == side), None) for side in ["left", "right"]
            ],
        )
        r.hands[i] = plan["side"]
        r.select(Arm(self.m, plan["side"]))
        s.begin("REPOSITION")
        w.tuck()
        for pt in route_to_a(plan):
            w.walk(pt)
        goal = np.array(plan["station"])
        r.move(folded(r.arm, goal), 0.68, r.phase)
        r.hold(0.32, r.phase)
        s.finish(
            s.stable() and np.linalg.norm(r.footcenter - goal[:2]) < 0.012, "selected stance stable"
        )
        self.announce("arrived")
        slot = -0.55 + (i - (len(self.order) - 1) / 2) * 0.19
        b = np.array([slot + (0.2 if r.side == "left" else -0.2), 3.52, PI / 2])
        skill = Transfer(r, s, v, plan, b)
        if self.before_pick:
            self.before_pick(skill)
        skill.pick()
        leg.update(
            updates=skill.updates,
            retries=skill.retries,
            estimate=v.targets["approach"],
            destination=skill.destination.tolist(),
        )
        self.announce("picked")
        w.upper = r.q[r.body.iq[12:26]].copy()
        s.begin("TURN_TO_TARGET")
        for pt in retreat(plan, b):
            w.walk(pt)
        s.finish(s.stable() and r.grip.get_grasp_status(r.side), "clear of table with secure hold")
        s.begin("NAVIGATE_TO_TABLE_B")
        w.walk(b)
        s.finish(s.stable() and r.grip.get_grasp_status(r.side), "corridor and destination")
        s.begin("ALIGN_TABLE_B")
        r.move(folded(r.arm, b), 0.72, r.phase)
        r.hold(0.36, r.phase)
        s.finish(
            s.stable() and np.linalg.norm(r.footcenter - b[:2]) < 0.015, "aligned to free B slot"
        )
        self.announce("at B")
        skill.place()
        r.delivered[r.can] = (r.cq, skill.destination)
        samples = r.log[here:]
        leg.update(
            end_s=round(r.d.time, 5),
            max_tilt_deg=float(max(k["tilt"] for k in samples)),
            max_slip_mm=float(max(k["slip"] for k in samples) * 1000),
            carry_m=w.loaded - load0,
            min_finger_N=float(
                min(min(k["force"]) for k in samples if k["phase"] == "NAVIGATE_TO_TABLE_B")
            ),
            vision_error_mm=float(
                1000 * np.linalg.norm(np.subtract(leg["estimate"][:2], self.points[name][:2]))
            ),
            placement_mm=float(1000 * np.linalg.norm(r.canpos[:2] - skill.destination[:2])),
            exposures=len(v.events) - firstobs,
        )
        self.announce("placed")

    def run(self):
        r, s = self.r, self.s
        try:
            s.finish(r.m.nu == 30 and r.d.time == 0.0, "one reset")
            s.begin("STAND")
            r.hold(0.66, r.phase)
            s.finish(s.stable(), "free stance")
            for i, name in enumerate(self.order):
                self.trip(i, name)
            s.begin("VERIFY_DELIVERY")
            s.finish(
                len(r.delivered) == len(self.order)
                and not r.bad
                and not np.any(r.d.warning.number)
                and all(
                    t["carry_m"] >= 3 and t["min_finger_N"] > 1.2 and t["placement_mm"] < 30
                    for t in self.legs
                ),
                "all delivered and stable",
            )
            s.begin("SUCCESS")
            s.finish(True, "mission complete")
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            s.fail(exc)
        finally:
            self.vision.camera.close()
        return dict(
            seed=self.seed,
            order=self.order,
            layout=self.points,
            friction=r.friction,
            initial_stance=self.start.tolist(),
            success=s.failure is None,
            reason=s.failure,
            duration_s=round(r.d.time, 5),
            steps=r.steps,
            completed=len(r.delivered),
            fall=s.fell,
            dropped=s.dropped,
            collision=r.bad,
            warnings=int(r.d.warning.number.sum()),
            route=self.walker.log,
            planned_distance_m=self.walker.length,
            legs=self.legs,
            events=s.events,
            observations=self.vision.events,
        )

    def save(self, row, label):
        stem = "v21_" + label
        r = self.r
        arrays = r.data()
        arrays["phase"][-1] = r.phase
        cycles, targets = zip(*([r.elapsed[0]] + r.elapsed))
        arrays.update(
            cycle=np.asarray(cycles),
            target=np.asarray(targets),
            side=np.asarray([r.hands.get(i, "") for i in cycles]),
            fps=50,
            seed=self.seed,
        )
        np.savez_compressed(inside("outputs/traces/" + stem + ".npz"), **arrays)
        if self.vision.images:
            obs = {
                k: np.stack([getattr(f, k) for f in self.vision.images])
                for k in ("rgb", "depth", "origin", "K", "rotation")
            }
            np.savez_compressed(inside("outputs/traces/" + stem + "_rgbd.npz"), **obs)
        inside("outputs/reports/" + stem + ".json").write_text(
            json.dumps(row, indent=2, allow_nan=False, default=lambda x: x.item())
        )
