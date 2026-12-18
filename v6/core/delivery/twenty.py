"""Twenty alternating physical deliveries under a single persistent map and clock."""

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
from .twenty_plan import locked, paths


class RoundTrips(GentleFruitRelease):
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
        if r.cycle:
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
                self.reverse = bool(i % 2)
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
                    l["placement_mm"] < 30 and l["carry_m"] > 2.9 for l in self.legs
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
        legacy(),
        **{
            p: digest(p)
            for p in ("v53/ten_gentle.py", "v54/twenty.py", "v54/twenty_plan.py")
        }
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
    temp = inside(folder / ("v54_twenty_" + name + ".ctrl.part"))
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
