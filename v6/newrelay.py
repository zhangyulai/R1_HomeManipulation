"""One zero-prior, twenty-leg integration in a previously unseen envelope.

The schedule, robot start, initial task tables and oscillator are held
constant for a controlled comparison. The robot acquires every map cell
through current-session RGB-D. No atlas or prior landmarks are opened.
"""

from argparse import ArgumentParser
from pathlib import Path
from unittest.mock import patch

import numpy as np

from controllers.locomotion import rot
from field import packing
from field.mission import near
from scripts.safety import inside, guard
from scripts.check_media import require, digest, read_json
from tasks.tabletop_cli import write
from v5.navigation import bearing, norm
from v53.ten import swap
from v51.survey import clean
from . import relay, relay_plan, house
from .relay import signature as shared_signature
from .navigator import Scout
from .pinch_install import attach


def paths(label):
    return tuple(
        inside(p.with_name(p.name.replace("v6_relay_", "v6_newrelay_")))
        for p in relay_plan.paths(label)
    )


def signature():
    return dict(
        shared_signature(),
        **{
            p: digest(p)
            for p in (
                "v6/newrelay.py",
                "v6/house.py",
                "v6/navigator.py",
                "v6/pinch_install.py",
                "v54/cold.py",
                "v54/recenter_policy.py",
                "v54/recenter_safe.py",
                "v51/core.py",
                "v51/stream.py",
                "checkpoints/leg_policy.npz",
                "checkpoints/tabletop_yolo.pt",
            )
        }
    )


def locked():
    prior = relay_plan.locked()
    p = dict(
        prior,
        scope="Zero historical grid, atlas or images. Same robot start, schedule, task fixtures and initial object arrangement as the reference run. New envelope and room geometry. Independent test, not pooled with random one-item missions.",
        home=house.describe(6, 613004),
        schedule=prior["code"],
        code=signature(),
    )
    f = paths("plan")[0]
    if not f.exists():
        write(f, p)
    require(read_json(f) == p, "protocol changed")
    return p


class Fresh(Scout):
    empty_out = relay.RoundTrips.empty_out
    reverse_search = relay.RoundTrips.reverse_search
    remember = relay.RoundTrips.remember
    execute = relay.RoundTrips.run

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.attempts = []
        self.launches = {}
        self.close_log = []
        self.release_log = []
        self.guarded_crossings = []
        n, r = self.nav, self.r
        self.start_grid = int(np.count_nonzero(n.grid.static))
        require(
            not self.start_grid
            and self.atlas is None
            and not n.memory.recalled
            and not self.prior_grid.any()
            and not n.memory.landmarks,
            "not an empty map",
        )
        cross = n.crossing

        def guarded(goal, heading):
            e = dict(start=r.d.time, loaded=bool(r.carrying), success=False)
            self.guarded_crossings.append(e)
            try:
                cross(goal, heading)
                e.update(
                    success=True, predicted_clearance=n.crossings[-1]["clearance_m"]
                )
            finally:
                e["end"] = r.d.time

        n.crossing = guarded
        attach(self)
        original = r.grip.drive

        def drive():
            if r.phase not in ("RELEASE_CAN", "CLOSE_GRIPPER"):
                return original()
            prev = r.d.ctrl[26:].copy()
            original()
            log = self.finger_tests[-1]
            if log["count"] == 1:
                log.update(
                    peak_change_n=0.0,
                    cycle=int(r.cycle),
                    smoothed=r.phase == "RELEASE_CAN" and r.prop == "apple",
                )
                (
                    self.close_log if r.phase == "CLOSE_GRIPPER" else self.release_log
                ).append(log)
            log["peak_change_n"] = max(
                log["peak_change_n"], float(np.max(abs(r.d.ctrl[26:] - prev)))
            )
            if log["count"] == 300:
                print(r.phase, r.cycle + 1, r.prop, log["missing"], flush=True)

        r.grip.drive = drive

    def run(self):
        row = self.execute()
        row.update(
            home=house.describe(6, 613004),
            initial_cells=self.start_grid,
            actions=clean(self.actions),
            inventory_frames=clean(self.stream),
            new_furniture=clean(self.layer),
            frame="current_session",
            mode="zero_prior",
        )
        require(
            not row["map_loaded"]
            and row["registration"] is None
            and not self.prior_grid.any(),
            "unexpected recall",
        )
        return row

    def forward_lane(self):
        if not self.reverse:
            super().forward_lane()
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
            super().deliver()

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


def record(name):
    guard()
    require(name != "plan", "reserved name")
    report, trace = paths(name)
    scratch = trace.with_suffix(".ctrl.part")
    require(
        not any(p.exists() for p in (report, trace, scratch)), "choose an unused name"
    )

    def project_path(p):
        return (
            inside(scratch)
            if Path(p).name == "v6_relay_" + name + ".ctrl.part"
            else inside(p)
        )

    spec = locked()
    with house.setup(spec["home"]), patch.multiple(
        relay,
        RoundTrips=Fresh,
        signature=signature,
        paths=paths,
        inside=project_path,
        locked=lambda: spec,
    ):
        return relay.record(name)


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="main")
    result = record(parser.parse_args().name)
    require(result["success"] and result["physics"]["success"], "failed cold relay")
