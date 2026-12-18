"""Rerun every physical start. Guard against start-delay variation during double support."""

from unittest.mock import patch
import numpy as np
from autonomy.navigation import motion
from v5.navigation import unit, norm, Routes
from tasks.state_machine import Fault
from scripts.check_media import digest, read_json
from . import revision, rescue, benchmark
from .draw import report

GUARD = 0.715
DELAYS = np.array([0.8, 1.05, 1.3, 1.55, 1.8, 2.05, 2.30])


def envelope(tau, start, delta, steps, traces, lateral, transverse, line):
    # Check all harmonic trajectories. The actor coordinate is bounded by
    # the min/max of the viable fits at each instant. A filled interval also
    # covers every interpolated position inside this sampled range.
    progress = np.clip((tau[None, :] - DELAYS[:, None]) / (0.50 * steps), 0, 1)
    along = start @ lateral + progress * (delta @ lateral)
    across = start @ transverse + progress * (delta @ transverse) - line
    separation = np.maximum(
        0, np.maximum(traces.min(axis=0) - along, along - traces.max(axis=0))
    )
    return float(np.hypot(separation, across).min())


# Derived from v5.navigation.Routes.crossing. Keep its nominal diagnostic for
# the existing independent event replay, and separately log the timing bound.
def crossing(self, goal, heading=None):
    """Retain V5 image fitting, static clearance checks and walk execution."""
    r = self.r
    forward = unit(heading)
    for _ in range(58):
        self.observe("traffic")
        model = self.fit(r.d.time, forward)
        options = []
        if model is not None:
            freq, coef, y, lateral, transverse = model
            for offset in [
                0.0,
                0.16,
                -0.16,
                0.32,
                -0.32,
                0.48,
                -0.48,
                0.64,
                -0.64,
                0.8,
                -0.8,
                0.96,
                -0.96,
            ]:
                pt = goal[:2] + offset * lateral
                pose = np.r_[pt, heading]
                a = self.w.at
                delta = pt - a[:2]
                if norm(delta) > 2.52 or self.grid.clearance(pt) < 0.34:
                    continue
                if np.min(self.grid.clearance(np.linspace(a[:2], pt, 45))) < 0.305:
                    continue
                steps, vel = motion(a, pose)
                tau = np.arange(0.0, 2.35 + 0.50 * steps, 0.09)
                path = (
                    a[:2] + np.clip((tau - 0.8) / (0.50 * steps), 0, 1)[:, None] * delta
                )
                theta = tau * freq[:, None]
                x = (
                    coef[:, 0, None]
                    + coef[:, 1, None] * np.cos(theta)
                    + coef[:, 2, None] * np.sin(theta)
                )
                clear = float(np.hypot(path @ lateral - x, path @ transverse - y).min())
                if clear < 0.695:
                    continue
                worst = envelope(tau, a[:2], delta, steps, x, lateral, transverse, y)
                if worst < GUARD:
                    self.time_guard["discarded"] += 1
                    continue
                score = min(clear, 1.05) - 0.80 * abs(offset) - 0.025 * steps
                options.append((score, pose, vel, steps, clear, worst))
        if options:
            selected = max(options, key=lambda s: s[0])
            item = selected[:5]
            self.time_guard["commits"].append(
                dict(t=float(r.d.time), nominal=item[4], bound=selected[5])
            )
            check = r.monitor
            trigger = r.d.time + 1.4

            def monitor():
                nonlocal trigger
                check()
                if r.d.time >= trigger:
                    self.observe("crossing")
                    trigger += 1.4

            self.crossings.append(
                dict(
                    t=float(r.d.time),
                    direction=forward.tolist(),
                    clearance_m=item[4],
                    tangent=lateral.tolist(),
                )
            )
            r.monitor = monitor
            try:
                self.commit(np.linspace(self.w.at[:2], item[1][:2], 30), item)
            finally:
                r.monitor = check
            return
        self.grid.record(r.d.time, [])
        self.wait += 0.8
        r.hold(0.8, r.phase)
    raise Fault("no measured safe crossing")


def build(c, net, *args, **kw):
    if c["kind"] != "visitor":
        return revision.build(c, net, *args, **kw)
    with patch.object(Routes, "crossing", crossing):
        task = rescue.build(c, net, *args, **kw)
    log = dict(discarded=0, commits=[])
    task.nav.time_guard = log
    run = task.run

    def recorded():
        row = run()
        row["timing"] = log
        return row

    task.run = recorded
    return task


def protocol():
    plan = revision.protocol()
    for key in ("v53/timing.py", "v53/rescue.py"):
        plan["sources"][key] = digest(key)
    plan.update(
        description="Third matched physical integration of all 100 cases. Unchanged chair policy. Visitor trials check start latency and repeat observations if needed. Schedule previously failed episodes first, then all other trials.",
        delays=DELAYS.tolist(),
        guard_m=GUARD,
        prior_sha256=digest(report("retest_evaluation")),
    )
    failed = {
        k for k, _ in read_json(report("retest_evaluation"))["summary"]["failures"]
    }
    plan["cases"] = sorted(
        plan["cases"], key=lambda c: (c["key"] not in failed, c["key"])
    )
    return plan


def main():
    with patch.multiple(
        benchmark,
        protocol=protocol,
        build=build,
        report=lambda key: (
            report("timed_" + key) if key in ("plan", "evaluation") else report(key)
        ),
    ):
        benchmark.main()


if __name__ == "__main__":
    main()
