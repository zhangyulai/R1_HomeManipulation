"""Household transport from an unassisted, floating-base reset."""

import argparse, json, time
import yaml
import numpy as np
import mujoco as mj
from simulation.scene_builder import TASK, model
from simulation.environment import Robot
from tasks.state_machine import Monitor, Fault
from controllers.locomotion import Walk, REST
from controllers.arm_ik import Arm
from manipulation.skills import Manipulation
from navigation.planner import Grid
from scripts.safety import inside
from vision.guidance import Guidance

RANDOM = yaml.safe_load(inside("configs/evaluation.yaml").read_text())


def heading(d):
    R = d.xmat[1].reshape(3, 3)
    return np.arctan2(R[1, 0], R[0, 0])


class Transport:
    def __init__(self, m, stage="demo", seed=None, ppo=True, observer=None):
        self.m = m
        self.stage = stage
        self.seed = seed
        self.start, self.a, self.turn, self.b = [
            np.array(TASK[k]) for k in ("start", "pick", "turn", "place")
        ]
        self.grid = Grid(m)
        self.grid.segment(self.start, self.a)
        self.grid.segment(self.a, self.turn)
        self.grid.segment(self.turn, self.b)
        cans = np.array(TASK["can"])
        if seed is not None:
            rng = np.random.default_rng(seed)
            cans[:2] += rng.uniform(-1.0, 1.0, 2) * RANDOM["can_xy_range_m"]
            self.start[:2] += rng.uniform(-0.025, 0.025, 2)
            self.start[2] += rng.uniform(-0.03, 0.03)
        self.can_start = cans.copy()
        arm = Arm(m)
        for pose, obj in [(self.b, np.array(TASK["target"]))]:
            arm.solve(arm.stand(pose), obj, 0.0)
            arm.solve(arm.stand(pose), obj, 0.105)
        self.w0 = Walk(m, self.start, self.a, swing=True)
        q0 = arm.stand(self.a, x=-0.066) if stage == "grasp" else self.w0.q[0].copy()
        q0[arm.iq[26:]] = 0.019
        policy = None
        if ppo and stage != "grasp":
            from training.policy import Residual

            policy = Residual(m)
            policy.reset()
        self.r = Robot(m, q0, cans, policy)
        self.r.observer = observer
        self.s = Monitor(self.r)
        self.vision = Guidance(m)
        self.arm = Manipulation(self.r, self.s, self.vision)
        self.placements = {}

    def align(self, target, station, ready):
        r, s = self.r, self.s
        s.begin("ALIGN_TABLE_" + station)
        poserr = np.linalg.norm(r.footcenter - target[:2])
        yawerr = abs(heading(r.d) - target[2])
        if 0.03 < poserr < 0.085 or 0.087 < yawerr < 0.14:
            start = np.r_[r.footcenter, heading(r.d)]
            w = Walk(
                self.m, start, target, upper=r.q[r.body.iq[12:26]], load=r.load, load_side=r.side
            )
            r.run(w, r.phase)
        r.move(ready, 0.68, r.phase)
        r.hold(0.30, r.phase)
        poserr = float(np.linalg.norm(r.footcenter - target[:2]))
        yawerr = float(abs(heading(r.d) - target[2]))
        self.placements[station] = dict(foot_midpoint_error_m=poserr, yaw_error_rad=yawerr)
        s.finish(
            s.verify(s.stable) and poserr < 0.03 and yawerr < 0.08727,
            "station error below 30 mm / 5 deg and stable support",
            **self.placements[station]
        )

    def perform(self):
        r, s = self.r, self.s
        s.finish(r.m.nu == 30 and r.d.qpos[2] > 0.58, "robot ready")
        s.begin("STAND")
        r.hold(0.66, r.phase)
        s.finish(s.verify(s.stable) and r.contact[0], "quiet stance and can on table A")
        if self.stage != "grasp":
            s.begin("NAVIGATE_TO_TABLE_A")
            r.run(self.w0, r.phase)
            s.finish(np.linalg.norm(r.footcenter - self.a[:2]) < 0.085, "reached docking zone A")
        survey = self.stage not in ("walk", "navigate")
        self.align(self.a, "A", r.arm.inspect(self.a) if survey else r.arm.stand(self.a, x=-0.066))
        if self.stage == "walk":
            return
        if self.stage != "navigate":
            self.arm.pick()
        if self.stage == "grasp":
            return
        s.begin("TURN_TO_TARGET")
        if self.stage != "navigate" and (not r.carrying or not r.grip.get_grasp_status(r.side)):
            raise Fault("unsecured can")
        upper = r.q[r.body.iq[12:26]].copy()
        w1 = Walk(
            self.m,
            self.a,
            self.turn,
            upper=upper,
            load=r.load,
            swing=not r.carrying,
            load_side=r.side,
        )
        r.move(w1.q[0], 0.72, r.phase)
        r.run(w1, r.phase)
        if np.linalg.norm(r.footcenter - self.turn[:2]) > 0.03:
            raise Fault("not clear of table edge")
        heading_goal = self.turn.copy()
        heading_goal[2] = self.b[2]
        w2 = Walk(
            self.m,
            self.turn,
            heading_goal,
            upper=upper,
            load=r.load,
            swing=not r.carrying,
            load_side=r.side,
        )
        r.run(w2, r.phase)
        s.finish(
            abs(heading(r.d) - self.b[2]) < 0.08727 and s.verify(s.stable), "turned and stabilized"
        )
        s.begin("NAVIGATE_TO_TABLE_B")
        w3 = Walk(
            self.m,
            heading_goal,
            self.b,
            upper=upper,
            load=r.load,
            swing=not r.carrying,
            load_side=r.side,
        )
        r.run(w3, r.phase)
        s.finish(
            np.linalg.norm(r.footcenter - self.b[:2]) < 0.085
            and (self.stage == "navigate" or r.grip.get_grasp_status(r.side)),
            "crossed corridor and reached docking zone B",
        )
        ready = r.arm.stand(self.b)
        ready[r.body.iq[12:26]] = upper
        self.align(self.b, "B", ready)
        if self.stage in ("navigate", "carry"):
            return
        self.arm.place()

    def run(self):
        try:
            self.perform()
            self.s.begin("SUCCESS")
            self.s.finish(True, "all requested stage checks passed")
        except (RuntimeError, ValueError, np.linalg.LinAlgError) as exc:
            self.s.fail(exc)
        finally:
            self.vision.close()
        self.r.sample()
        out = self.metrics()
        return out

    def metrics(self):
        r, s = self.r, self.s
        a = r.data()
        goal = np.array(getattr(self.arm, "destination", TASK["target"]))
        pick = "VERIFY_GRASP" in s.achieved
        lift = "LIFT_CAN" in s.achieved
        arrive = "ALIGN_TABLE_B" in s.achieved
        placed = "FINAL_STAND" in s.achieved
        moving = np.isin(a["phase"], ("TURN_TO_TARGET", "NAVIGATE_TO_TABLE_B"))
        carry = a["carry"] & moving

        def distance(mask):
            x = a["stand_xy"][mask]
            if len(x) < 2:
                return 0.0
            return float(np.linalg.norm(np.diff(x, axis=0), axis=1).sum())

        def leg(k):
            rows = a["stand_xy"][a["phase"] == k]
            return float(np.linalg.norm(rows[-1] - rows[0])) if len(rows) > 1 else 0.0

        transport = sum(leg(k) for k in ["TURN_TO_TARGET", "NAVIGATE_TO_TABLE_B"])
        # Ground truth is compared *after* control for scoring, never sent to the detector.
        estimates = self.vision.targets
        fit_error = (
            float(np.linalg.norm(np.subtract(estimates["approach"], self.can_start)))
            if "approach" in estimates
            else None
        )
        return dict(
            stage=self.stage,
            vision_error_m=fit_error,
            vision=self.vision.report(),
            seed=self.seed,
            policy=r.policy is not None,
            finished=s.failure is None,
            success=bool(placed and self.stage in ["demo", "place"] and s.failure is None),
            reason=s.failure,
            grasp=pick,
            lift=lift,
            carry=bool(lift and transport >= 3 and arrive),
            arrive=arrive,
            place=placed,
            duration_s=round(r.d.time, 4),
            walking_m=transport + leg("NAVIGATE_TO_TABLE_A"),
            carrying_m=transport if lift else 0.0,
            straight_corridor_m=leg("NAVIGATE_TO_TABLE_B"),
            max_tilt_deg=float(a["tilt"].max()),
            max_slip_m=float(a["slip"].max()),
            min_force_carry_N=float(a["force"][carry].min()) if np.any(carry) else None,
            final_tilt_deg=float(r.tilt),
            placement_error_m=float(np.linalg.norm(r.canpos[:2] - goal[:2])),
            final_position=r.canpos.tolist(),
            initial_can=self.can_start.tolist(),
            initial_stance=self.start.tolist(),
            fall=s.fell,
            dropped=s.dropped,
            environment_collision=bool(r.bad),
            first_collision=r.bad[:1],
            max_self_overlap_m=float(r.self_depth),
            target_errors=self.placements,
            peak_leg_residual_rad=float(np.max(abs(a["residual"]))),
            min_base_height_m=float(a["qpos"][:, 2].min()),
        )

    def save(self, metrics, stem=None):
        name = stem or self.stage
        if name == "demo":
            self.vision.save()
        data = self.r.data()
        data = {k: v[:-1] for k, v in data.items()}
        data["phase"][-1] = self.r.phase
        np.savez_compressed(
            inside("outputs/traces/" + name + ".npz"),
            **data,
            fps=50,
            seed=-1 if self.seed is None else self.seed
        )
        inside("outputs/reports/" + name + ".json").write_text(
            json.dumps(dict(metrics=metrics, events=self.s.events), indent=2, allow_nan=False)
        )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--stage", choices=["grasp", "walk", "navigate", "carry", "place", "demo"], default="demo"
    )
    parser.add_argument("--seed", type=int)
    parser.add_argument("--home", action="store_true")
    parser.add_argument("--baseline", action="store_true")
    parser.add_argument("--out")
    opt = parser.parse_args()
    m = model(opt.home or opt.stage not in ("walk", "navigate"))
    run = Transport(m, opt.stage, opt.seed, not opt.baseline)
    score = run.run()
    run.save(score, opt.out)
    print(json.dumps(score, indent=2))
    if not score["finished"]:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
