"""Ten real transfers in one integration. The robot returns each item to its source counter."""

from argparse import ArgumentParser
from copy import deepcopy
from unittest.mock import patch
import cv2
import numpy as np
from autonomy.perceive import ActiveTransfer
from controllers.locomotion import rot
from field import packing
from field.mission import near
from scripts.check_media import digest, require
from scripts.safety import guard, inside
from tasks.state_machine import Fault
from tasks.tabletop_cli import write
from v5.navigation import bearing, norm, unit
from v51 import revisit, survey
from v52.mission import Mission
from v52.pilot import prep
from vision.yolo import Detector

ORDER = ["can", "bottle", "apple", "cup", "box"]


def swap(d, to_pick):
    b = d["desk"]
    a = np.pi / 2 * (1 if to_pick else -1)
    return dict(
        d,
        kind="source" if to_pick else "goal",
        yaw=d["yaw"] + a,
        desk=[*b[:3], b[4], b[3]],
    )


class ReturnMission(Mission):
    def reverse_search(self):
        r, n, v, w, s = self.r, self.nav, self.vision, self.walker, self.s
        previous = self.legs[-2]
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
            return super().forward_lane()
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
        target = self.legs[-2]["source"]
        n.turn(bearing(np.subtract(target["desk"][:2], w.at[:2])))
        self.scan("return_scan")
        n.go(near(target, 0.54))
        self.finish("revisited kitchen counter")

    def deliver(self):
        n = self.nav
        orig = n.observe
        previous = self.legs[-2] if self.reverse else None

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
                return abs(u + 0.12) + abs(inset - (reach - 0.31))

            return sorted(choices, key=cost)

        self.deliveries = [pos.copy() for (_, pos) in self.r.delivered.values()]
        with patch.object(n, "observe", view), patch.object(packing, "rank", rank):
            super().deliver()

    def run_ten(self):
        r, n, v, w, s = self.r, self.nav, self.vision, self.walker, self.s
        original = r.tables.index
        self.issued = [label for label in self.order for _ in range(2)]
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
                if self.reverse:
                    if not r.contact[0] or r.can not in r.delivered:
                        raise Fault("no item on the receiver")
                    # Release the prior stationarity check only for the new pickup.
                    r.delivered.pop(r.can)
                self.skill = ActiveTransfer(self, plan)
                self.skill.pick()
                leg.update(retries=self.skill.retries, updates=self.skill.updates)
                before = w.loaded
                self.deliver()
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
            s.finish(True, "ten transfers completed")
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


def main():
    guard()
    parser = ArgumentParser()
    parser.add_argument("--name", default="main")
    parser.add_argument("--audit", action="store_true")
    parser.add_argument("--count", type=int, default=5, choices=range(1, 6))
    args = parser.parse_args()
    if not args.name.isalnum():
        parser.error("choose an alphanumeric label")
    dest = inside("outputs/reports/v53_ten_" + args.name + ".json")
    require(not dest.exists(), "already recorded")
    seed = 8510
    cv2.setNumThreads(1)
    cv2.setRNGSeed(seed)
    task = ReturnMission(seed, ORDER, Detector(), prep(seed, 0), True, audit=args.audit)
    task.hide_first = 3
    task.order = ORDER[: args.count]
    row = task.run_ten()
    row["source"] = digest("v53/ten.py")
    print(
        "FINAL",
        row["success"],
        row["completed"],
        row["reason"],
        row["collision"][:1],
        flush=True,
    )
    write(dest, row)


if __name__ == "__main__":
    main()
