"""Map-guided, multi-room RGB-D search and one physical pickup.

The search sees previously mapped horizontal surfaces, no archived object poses,
no source-table argument, and no simulator-frame target coordinates. Each stop
requires a new head image and a live detection before an arm may be selected.
"""

from copy import deepcopy
import numpy as np
from autonomy.perceive import ActiveTransfer
from field.mission import near
from tasks.state_machine import Fault
from v5.navigation import norm, bearing, unit, across
from v52.retry import Replan


class Search(Replan):
    def options(self):
        """Choose the exposed short end of the dining table and long worktop faces."""
        n = self.nav
        candidates = [dict(x, region="kitchen") for x in self.sources()]
        for d in self.prior_furniture:
            if d["label"] != "dining_table":
                continue
            x, y, z = d["xyz"]
            long, short = d["size"]
            yaw = d["yaw"] - self.registration["xytheta"][2]
            ends = [
                dict(kind="source", region="dining", desk=[x, y, z, long, short], yaw=a)
                for a in (yaw, yaw + np.pi)
            ]
            candidates.append(
                max(
                    ends,
                    key=lambda t: min(0.6, n.grid.clearance(near(t)[:2]))
                    - 0.08 * norm(near(t)[:2] - self.walker.at[:2]),
                )
            )
        g = max(n.target("goal"), key=lambda d: d["quality"])
        candidates.append(self.pick_face(g))
        return deepcopy(candidates)

    def pick_face(self, d):
        b = d["desk"]
        return dict(
            d,
            kind="source",
            region="living",
            yaw=d["yaw"] + np.pi / 2,
            desk=[*b[:3], b[4], b[3]],
        )

    def cross_to_lounge(self):
        n, w, s = self.nav, self.walker, self.s
        normal, right, line, x, landing = self.rail()
        stage = x * right + (line - 1.06) * normal
        yaw = bearing(normal)
        self.transfer(stage, -normal, -line)
        n.turn(yaw)
        self.scan("look_across")
        self.finish("at pre-crossing viewpoint")
        s.begin("YIELD")
        n.crossing(np.r_[landing * right + (line + 0.85) * normal, yaw], yaw)
        self.finish("unloaded visual crossing")
        s.begin("NAV_SOURCE")

    def scan_face(self, d):
        r, w, n, v = self.r, self.walker, self.nav, self.vision
        r.move(r.arm.inspect(w.at), 0.88, r.phase)
        r.hold(0.36, r.phase)
        f, seen = n.observe("survey")
        region = d["region"]
        fresh = [
            q for q in seen if norm(np.subtract(q["desk"][:2], d["desk"][:2])) < 0.24
        ]
        if region == "living":
            valid = [self.pick_face(q) for q in fresh if q["kind"] == "goal"]
            if valid:
                d = valid[0]
        if region == "kitchen":
            valid = [q for q in fresh if q["kind"] == "source"]
            if valid:
                d = dict(valid[0], region=region)
        v.frames["A"] = d
        hits = v.detect(f, d)
        index = len(v.events) - 1
        self.images[index] = f
        hit = next((h for h in hits if h["label"] == v.label), None)
        self.stops.append(
            dict(
                region=region,
                frame=index,
                at=w.at.tolist(),
                desk=d,
                t=round(r.d.time, 5),
                path_m=float(self.odom.path),
                objects=[h["label"] for h in hits],
                found=bool(hit),
            )
        )
        n.log("candidate", region, index, self.stops[-1]["objects"])
        return d, hits, hit

    def search(self):
        s, r, n, w, v = self.s, self.r, self.nav, self.walker, self.vision
        options = self.options()
        self.queue = deepcopy(options)
        while options:
            # Exhaust nearby worktops before crossing the moving traffic band.
            target = min(
                range(len(options)),
                key=lambda j: (
                    options[j]["region"] == "living",
                    norm(near(options[j])[:2] - w.at[:2]),
                ),
            )
            d = options.pop(target)
            s.begin("NAV_SOURCE")
            if self.stops:
                w.tuck()
            if d["region"] == "living":
                self.cross_to_lounge()
            n.go(near(d))
            self.finish("walked to mapped surface")
            s.begin("SEARCH")
            d, hits, hit = self.scan_face(d)
            self.legs[-1]["visited"].append(d["desk"][:2])
            self.finish("inspect live RGB-D")
            if hit is not None:
                v.hit = hit
                self.legs[-1].update(source=d, survey=hit)
                self.found = dict(self.stops[-1], hit=hit)
                return self.approach(v.choose(self.m, hits))
        raise Fault("no visual detection at mapped supports")

    def run(self):
        r, n, v, w, s = self.r, self.nav, self.vision, self.walker, self.s
        self.found = None
        self.stops = []
        self.images = {}
        self.queue = []
        try:
            s.finish(r.d.time == 0, "single reset")
            s.begin("STAND")
            r.hold(0.66, r.phase)
            self.finish("freestanding")
            r.cycle = v.cycle = 0
            v.name = v.label = self.order[0]
            leg = dict(index=0, label=v.label, target=v.name, visited=[])
            self.legs.append(leg)
            self.explore()
            plan = self.search()
            r.hands[0] = r.side
            leg.update(plan=plan, side=r.side, aligned_s=r.d.time)
            self.skill = ActiveTransfer(self, plan)
            self.skill.pick()
            leg.update(
                retries=self.skill.retries, updates=self.skill.updates, end_s=r.d.time
            )
            s.begin("SUCCESS")
            s.finish(
                s.stable() and r.grip.get_grasp_status(r.side),
                "verified lift, hold and carry pose",
            )
        except (ValueError, RuntimeError, np.linalg.LinAlgError) as exc:
            s.fail(exc)
        finally:
            v.camera.close()
        return dict(
            success=s.failure is None,
            reason=s.failure,
            seed=self.seed,
            order=self.order,
            steps=r.steps,
            duration_s=round(r.d.time, 5),
            completed=int(s.failure is None),
            found=self.found,
            queue=self.queue,
            stops=self.stops,
            legs=self.legs,
            observations=v.events,
            views=len(v.events),
            route=w.log,
            events=s.events,
            collision=r.bad,
            fall=s.fell,
            dropped=s.dropped,
            registration=self.registration,
            apartment_start=self.reset_pose.tolist(),
            odometry=self.odom.report(),
            crossings=self.guarded_crossings,
            reference=self.ref["name"],
            warnings=int(r.d.warning.number.sum()),
            physics=self.audit.finish() if self.audit else None,
        )
