"""Continuous five-metre carry in the residential collision model.

One reset from a dynamic grasp. Planning references are concatenated, physical
states and the policy filter remain continuous throughout the trial.
"""

from hashlib import sha256
import argparse
import math
import numpy as np

from controllers.locomotion import Walk
from simulation.scene_builder import model
from training.env import Episode, variations
from training.policy import config, safe, save_json, Residual
from training.preflight import geometry_hash

# Move 1.015 m away from A, turn, travel 3.52 m along the hall, then
# sidestep 0.465 m to the standard B approach stance.
ROUTE = np.array(
    [
        [0.0, 0.0, 0.0],
        [-1.015, 0.0, 0.0],
        [-1.015, 0.0, np.pi / 2],
        [-1.015, 3.52, np.pi / 2],
        [-0.55, 3.52, np.pi / 2],
    ]
)


class FiveMeters(Episode):
    def plan(self, r):
        with np.load(safe("training/carry_reset.npz")) as trace:
            self.q0, self.v0 = trace["qpos"][0], trace["qvel"][0]
        self.kind = "back_turn_straight_side"
        upper = self.q0[self.servo.iq[12:26]]
        segs = [
            Walk(self.m, p, q, upper=upper, load=0.35, swing=True, step=0.06 if i == 3 else 0.155)
            for i, (p, q) in enumerate(zip(ROUTE, ROUTE[1:]))
        ]
        self.stops = np.cumsum([s.n - 1 for s in segs])
        walk = segs[0]
        for name in ("q", "v", "a", "weight", "command", "yaw", "feet", "err"):
            setattr(
                walk,
                name,
                np.concatenate(
                    [getattr(seg, name)[:-1] for seg in segs[:-1]] + [getattr(segs[-1], name)]
                ),
            )
        walk.n = len(walk.q)
        walk.duration = (walk.n - 1) * 0.02
        self.pulses = []
        # First test is unforced. Further tests include short lateral
        # disturbances on the torso only. No force is ever applied to the can.
        if self.id != 720001:
            for start in (90, 360, 740):
                self.pulses.append((start, float(r.choice([-1, 1]) * r.uniform(2, 6))))
        return walk

    def step(self, a):
        for start, force in self.pulses:
            if self.i == start:
                self.d.xfrc_applied[self.sensor.base, 1] = force
            elif self.i == start + 4:
                self.d.xfrc_applied[self.sensor.base, 1] = 0.0
        super().step(a)


def measure(m, c, seed, domain, policy):
    e = FiveMeters(m, c, seed, 8, domain)

    def local_offset():
        return e.d.site_xmat[e.sensor.tcp].reshape(3, 3).T @ (
            e.d.xpos[e.sensor.can] - e.d.site_xpos[e.sensor.tcp]
        )

    ref = local_offset()
    peak = 0.0
    waypoints = [e.d.site_xpos[e.sensor.soles, :2].mean(axis=0)]
    while not e.done:
        e.step(policy.mean(e.obs))
        peak = max(peak, float(np.linalg.norm(local_offset() - ref)))
        if e.i in e.stops:
            waypoints.append(e.d.site_xpos[e.sensor.soles, :2].mean(axis=0))
    error = float(np.linalg.norm(waypoints[-1] - ROUTE[-1, :2]))
    R = e.d.xmat[e.sensor.base]
    delta = abs(math.degrees(math.remainder(math.atan2(R[3], R[0]) - ROUTE[-1, 2], 2 * math.pi)))
    success = (
        e.status == "reached" and error < 0.03 and delta < 5.0 and e.min_force > 0 and peak < 0.02
    )
    return dict(
        **e.metrics(),
        success=bool(success),
        domain=domain,
        perturbations_tick_lateral_newtons=e.pulses,
        pulses_duration_s=0.08,
        delay_ticks=e.delay,
        peak_gripper_frame_drift_m=peak,
        elapsed_s=float(e.d.time),
        waypoints_xy_m=np.asarray(waypoints).tolist(),
        measured_waypoint_distance_m=float(
            np.linalg.norm(np.diff(waypoints, axis=0), axis=1).sum()
        ),
        final_footcenter_error_m=error,
        final_yaw_error_deg=delta
    )


def run(n):
    m = model(house=True)
    policy = Residual(m)
    c = config()
    results = []
    for seed in range(720001, 720001 + n):
        [(mi, domain)] = variations(m, 1, seed, 8)
        row = measure(mi, c, seed, domain, policy)
        print(
            seed,
            row["status"],
            row["success"],
            row["measured_waypoint_distance_m"],
            row["min_finger_force_N"],
            row["peak_gripper_frame_drift_m"],
            flush=True,
        )
        results.append(row)
    save_json(
        "outputs/reports/training_level8.json",
        dict(
            checkpoint_sha256=sha256(safe("checkpoints/leg_policy.npz").read_bytes()).hexdigest(),
            geometry_sha256=geometry_hash(m),
            route_xy_yaw=ROUTE.tolist(),
            count=n,
            successes=sum(r["success"] for r in results),
            trials=results,
        ),
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seeds", type=int, default=10)
    args = p.parse_args()
    if args.seeds < 1:
        p.error("Positive seeds required")
    run(args.seeds)
