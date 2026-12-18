"""Twenty batched physical deliveries under a single persistent map and clock."""

from argparse import ArgumentParser
from hashlib import sha256
import cv2
import numpy as np

from autonomy.perceive import ActiveTransfer
from field.mission import near
from scripts.check_media import digest, require
from scripts.safety import guard, inside
from tasks.state_machine import Fault
from tasks.tabletop_cli import write
from v41.audit import ARRAYS
from v5.navigation import norm
from v51 import revisit, survey
from v53.ten import ORDER
from v53.ten_gentle import GentleFruitRelease
from v53.ten_record import signature as legacy
from v53.wrist import install
from vision.yolo import Detector
from .relay_plan import locked, paths
from .pinch import pinch
from v54.unload import Smooth, PROFILE, signature as fruit_signature
from v53.ten import swap, ReturnMission
from controllers.locomotion import rot
from field import packing
from v5.navigation import bearing, unit
from unittest.mock import patch
from dataclasses import asdict


class RoundTrips(Smooth):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        r = self.r
        grip = r.grip
        standard = grip.drive
        tables = {self.m.geom("table_" + s).id for s in "ABC"}
        self.close_log = []
        self.launches = {}

        def motor():
            if r.phase != "CLOSE_GRIPPER":
                return standard()
            if not self.close_log or self.close_log[-1]["cycle"] != r.cycle:
                self.close_log.append(
                    dict(
                        cycle=r.cycle, start=r.d.time, label=r.prop, count=0, missing=[]
                    )
                )
            log = self.close_log[-1]
            step = log["count"]
            # Contacts are scored, not used by the servo.
            others = {
                int(b if a == r.can else a)
                for a, b in r.d.contact.geom
                if r.can in (a, b)
            }
            if not (others & tables or set(grip.pad[r.side]).issubset(others)):
                log["missing"].append(step)
            pinch(grip, r.side, r.prop, step)
            standard()
            log["count"] += 1
            if log["count"] == 300:
                print("PINCH", r.cycle + 1, r.prop, log["missing"], flush=True)

        grip.drive = motor

    def empty_out(self):
        # Return via the two visually measured staging points of the previous
        # loaded traversal. Require a new traffic clearance before crossing.
        s, n, w = self.s, self.nav, self.walker
        s.begin("RETURN")
        w.tuck()
        back = w.at[:2] - 0.23 * unit(w.at[2])
        if min(n.grid.clearance(np.linspace(w.at[:2], back, 20))) > 0.235:
            n.walk(np.r_[back, w.at[2]])
        self.scan("return_scan")
        n.go(self.vantage.copy())
        yaw = bearing(self.direction)
        n.turn(yaw)
        n.observe("lounge")
        self.finish("revisit staging point while empty")
        s.begin("YIELD")
        n.crossing(np.r_[self.landing[:2], yaw], yaw)
        self.finish("empty crossing to receiver")

    def reverse_search(self):
        r, n, v, w, s = self.r, self.nav, self.vision, self.walker, self.s
        previous = self.launches[self.r.prop]
        s.begin("SEARCH")
        table = swap(previous["goal"], True)
        self.legs[-1]["visited"].append(table["desk"][:2])
        for dy in (None, 0.0, 0.16, -0.16):
            if dy is not None:
                w.tuck()
                n.walk(near(table, dy=dy))
            r.move(r.arm.inspect(w.at), 0.88, r.phase)
            r.hold(0.36, r.phase)
            f, seen = n.observe("survey")
            tables = [
                q
                for q in seen
                if q["kind"] == "goal"
                and norm(np.subtract(q["desk"][:2], table["desk"][:2])) < 0.24
            ]
            if tables:
                table = swap(tables[0], True)
            v.frames["A"] = table
            hits = v.detect(f, table)
            hit = next((h for h in hits if h["label"] == v.label), None)
            if hit:
                self.finish("receiver object reacquired through RGB-D")
                v.hit = hit
                self.legs[-1].update(source=table, survey=hit)
                plan = v.choose(self.m, hits)
                return self.approach(plan)
        raise Fault("placed item not reacquired")

    def forward_lane(self):
        if not self.reverse:
            super(ReturnMission, self).forward_lane()
            self.landing = self.walker.at.copy()
            return
        r, n, v, w, s = self.r, self.nav, self.vision, self.walker, self.s
        s.begin("NAV_GOAL")
        w.upper = r.q[r.body.iq[12:26]].copy()
        d = v.frames["A"]
        dy = (rot(-d["yaw"]) @ (w.at[:2] - d["desk"][:2]))[1]
        n.walk(near(d, 0.76, dy))
        yaw = bearing(-self.direction)
        n.turn(yaw)
        n.observe("look_across")
        self.finish("clear of receiver")
        s.begin("YIELD")
        n.crossing(np.r_[self.vantage[:2], yaw], yaw)
        self.finish("return through traffic with payload")
        s.begin("NAV_GOAL")
        target = self.launches[self.r.prop]["source"]
        n.turn(bearing(np.subtract(target["desk"][:2], w.at[:2])))
        self.scan("return_scan")
        n.go(near(target, 0.54))
        self.finish("revisited kitchen counter")

    def deliver(self):
        n = self.nav
        orig = n.observe
        previous = self.launches[self.r.prop] if self.reverse else None

        def view(stage="local_map"):
            frame, seen = orig(stage)
            if stage == "place_scan" and self.reverse:
                d = previous["source"]
                seen = [
                    swap(q, False)
                    for q in seen
                    if q["kind"] == "source"
                    and norm(np.subtract(q["desk"][:2], d["desk"][:2])) < 0.30
                ]
            return frame, seen

        def rank(choices, remaining, side, reach, placed):
            def cost(t):
                table, xy, inset, u = t
                if self.reverse:
                    return norm(xy - previous["survey"]["xyz"][:2]) + abs(
                        inset - (reach - 0.31)
                    )
                # Keep two clean access lanes at the near edge.
                in_lounge = any(
                    q["region"] == "lounge" for q in self.last_view.values()
                )
                return abs(u - (0.18 if in_lounge else -0.12)) + abs(
                    inset - (reach - 0.31)
                )

            return sorted(choices, key=cost)

        self.deliveries = [pos.copy() for (_, pos) in self.r.delivered.values()]
        with patch.object(n, "observe", view), patch.object(packing, "rank", rank):
            super(ReturnMission, self).deliver()

    def remember(self, leg):
        v, n = self.vision, self.nav
        label = leg["label"]
        idx = next(
            i
            for i in range(len(v.events) - 1, -1, -1)
            if v.events[i]["stage"] == "after_release"
            and v.events[i]["cycle"] == leg["index"]
        )
        seen = v.events[idx]
        hit = min(
            (q for q in seen["objects"] if q["label"] == label),
            key=lambda q: norm(np.subtract(q["xyz"], leg["destination"])),
        )
        self.last_view[label] = dict(
            frame=idx,
            observed=hit,
            at=seen["t"],
            region="kitchen" if self.reverse else "lounge",
        )
        self.inventory.append(
            dict(
                cycle=leg["index"],
                frame=idx,
                t=seen["t"],
                known_grid=int(np.count_nonzero(n.grid.static)),
                memory=dict(self.last_view),
            )
        )
        if self.reverse:
            v.memory[label] = hit

    def search(self):
        r, s, n, w, v = self.r, self.s, self.nav, self.walker, self.vision
        if v.label in self.last_view:
            q = self.last_view[v.label]
            self.legs[-1]["remembered_frame"] = q["frame"]
            v.memory[v.label] = q["observed"]
        if r.cycle and not self.legs[-2]["reverse"]:
            self.return_trip()
        elif r.cycle:
            # Return to a clear view before turning to a different worktop.
            s.begin("RETURN")
            w.tuck()
            back = w.at[:2] - 0.22 * np.array([np.cos(w.at[2]), np.sin(w.at[2])])
            if min(
                n.grid.clearance(np.linspace(w.at[:2], back, 20))
            ) > 0.235 and n.sweep.transit(w.at, np.r_[back, w.at[2]]):
                n.walk(np.r_[back, w.at[2]])
            self.scan("return_scan")
            self.finish("reobserved after set-down")
        return super().search()

    def run(self):
        r, n, v, w, s = self.r, self.nav, self.vision, self.walker, self.s
        original = r.tables.index
        self.issued = locked()["transfers"]
        self.inventory = []
        self.last_view = {}
        try:
            s.finish(r.d.time == 0, "single reset")
            s.begin("STAND")
            r.hold(0.66, r.phase)
            self.finish("free standing")
            for i, label in enumerate(self.issued):
                self.reverse = locked()["reverse"][i]
                v.cycle = r.cycle = i
                v.name = v.label = label
                s.released = False
                s.loss = 0
                # Contact slots only designate source and destination. Actual geoms,
                # support contacts, the collision mask and dynamics are unchanged.
                r.tables.index = (
                    (lambda g: 1 - original(g)) if self.reverse else original
                )
                r.subject(label)
                leg = dict(
                    index=i,
                    label=label,
                    start_s=r.d.time,
                    reverse=self.reverse,
                    visited=[],
                )
                self.legs.append(leg)
                if i == 0:
                    self.explore()
                if self.reverse and self.legs[-2]["reverse"]:
                    self.empty_out()
                plan = self.reverse_search() if self.reverse else self.search()
                r.hands[i] = r.side
                leg.update(plan=plan, side=r.side, aligned_s=r.d.time)
                if self.reverse or i >= 10:
                    if not r.contact[0] or r.can not in r.delivered:
                        raise Fault("no support at the pickup surface")
                    # Release the prior stationarity check only for the new pickup.
                    r.delivered.pop(r.can)
                self.skill = ActiveTransfer(self, plan)
                self.skill.pick()
                leg.update(retries=self.skill.retries, updates=self.skill.updates)
                before = w.loaded
                self.deliver()
                if not self.reverse:
                    self.launches[label] = leg
                self.remember(leg)
                leg.update(carry_m=w.loaded - before, end_s=r.d.time)
                print(
                    "DONE",
                    i + 1,
                    label,
                    "back" if self.reverse else "out",
                    round(r.d.time, 3),
                    leg["placement_mm"],
                    leg["carry_m"],
                    flush=True,
                )
            s.begin("VERIFY_DELIVERY")
            s.finish(
                len(r.delivered) == len(self.order)
                and len(self.legs) == len(self.issued)
                and all(
                    l["placement_mm"] < 30 and l["carry_m"] >= 3.0 for l in self.legs
                )
                and not r.bad
                and not np.any(r.d.warning.number)
                and s.stable(),
                "all items returned",
            )
            s.begin("SUCCESS")
            s.finish(True, "twenty transfers completed")
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            s.fail(exc)
        finally:
            v.camera.close()
        if self.audit:
            self.info["physics"] = self.audit.finish()
        row = dict(
            seed=self.seed,
            apartment_start=self.reset_pose.tolist(),
            order=self.issued,
            registration=self.registration,
            inventory=self.inventory,
            closure=self.close_log,
            unload=dict(dt_s=0.002, profile=asdict(PROFILE), windows=self.release_log),
            landmarks=n.memory.landmarks,
            grid_resolution=n.grid.resolution,
            map_views=self.map_views,
            map_loaded=n.memory.recalled,
            registration_attempts=self.attempts,
            layout=self.points,
            legs=self.legs,
            steps=r.steps,
            duration_s=round(r.d.time, 6),
            events=s.events,
            route=w.log,
            views=len(v.events),
            observations=v.events,
            guarded_crossings=self.guarded_crossings,
            traffic_passes=n.crossings,
            warnings=int(r.d.warning.number.sum()),
            fall=s.fell,
            dropped=s.dropped,
            collision=r.bad,
            reason=s.failure,
            success=s.failure is None,
            completed=sum("end_s" in l for l in self.legs),
            odometry=self.odom.report(),
            **self.info
        )
        return survey.clean(revisit.assess(row))


def signature():
    return dict(
        fruit_signature(),
        **{p: digest(p) for p in ("v6/relay.py", "v6/relay_plan.py", "v6/pinch.py")}
    )


def record(name):
    guard()
    target, trace = paths(name)
    require(not target.exists() and not trace.exists(), "choose an unused trial name")
    folder = inside("outputs/traces")
    folder.mkdir(exist_ok=True)
    plan = locked()
    seed = plan["seed"]
    source = signature()
    cv2.setNumThreads(1)
    cv2.setRNGSeed(seed)
    mission = RoundTrips(
        seed, ORDER, Detector(), np.asarray(plan["pose"]), True, audit=True
    )
    mission.hide_first = 3
    audit = mission.audit
    robot = mission.r
    previous = audit.previous
    temp = inside(folder / ("v6_relay_" + name + ".ctrl.part"))
    with temp.open("wb") as writer:

        def observer(m, d):
            previous(m, d)
            writer.write(d.ctrl.tobytes())

        audit.previous = observer
        install(mission)
        row = mission.run()
    row.update(source=source, friction=robot.friction, plan=digest(paths("plan")[0]))
    for leg in row["legs"]:
        leg["target"] = leg["label"]
    print(
        "SOLVED",
        row["success"],
        row["completed"],
        row["reason"],
        row["collision"][:1],
        flush=True,
    )
    require(source == signature(), "control revision changed")
    require(
        row["physics"]["controls_sha256"] == digest(temp), "incomplete motor archive"
    )
    if row["success"]:
        motor = np.memmap(temp, np.float64, "r", shape=(robot.steps, mission.m.nu))
        data = robot.data()
        data["phase"][-1] = robot.phase
        cycle, targets = zip(*([robot.elapsed[0]] + robot.elapsed))
        data.update(
            cycle=cycle,
            target=targets,
            label=[row["order"][i] for i in cycle],
            side=[
                robot.hands.get(i, "") if tm >= row["legs"][i]["aligned_s"] else ""
                for i, tm in zip(cycle, data["time"])
            ],
        )
        with inside(str(trace) + ".part").open("wb") as out:
            np.savez_compressed(
                out,
                **{k: data[k] for k in ARRAYS},
                seed=seed,
                fps=50,
                commands=motor,
                final_grid=mission.nav.grid.static,
                prior_grid=mission.prior_grid
            )
        inside(str(trace) + ".part").replace(trace)
        row.update(trace_sha256=digest(trace), trace=trace.name)
        del motor
    write(target, row)
    temp.unlink()
    return row


if __name__ == "__main__":
    p = ArgumentParser(description=__doc__)
    p.add_argument("--name", default="main")
    row = record(p.parse_args().name)
    require(
        row["success"] and row["physics"]["success"],
        "twenty-delivery mission did not pass",
    )
