"""Wrist RGB-D position servo with bounded corrections and guarded contact retries.

Local coordinates come from depth and odometry. The close guard computes TCP
through the same encoder FK as the camera, not through a simulated object pose.
"""

from types import MethodType
import numpy as np
from controllers.locomotion import blend
from simulation.environment import Segment
from vision.detector import NotFound

GAIN = 0.76
BLOCK_M = 0.0025
CONVERGED_M = 0.0012
GATE_M = 0.012
TCP_M = 0.0055


def norm(x):
    return float(np.linalg.norm(x))


def tool(transfer):
    odom = transfer.task.odom
    m, fk, site = odom.m, odom.fk, transfer.r.arm.site
    b = m.site_bodyid[site]
    p = fk.xpos[b] + fk.xmat[b].reshape(3, 3) @ m.site_pos[site]
    return odom.position + odom.rotation @ p


def measure(skill, target, stage, record):
    """Stop approach motion when a depth fit fails or the selected blob jumps."""
    r, eyes = skill.r, skill.vision
    for count in range(3):
        try:
            point = eyes.wrist(r.d, r.side, target, stage)
            if not np.all(np.isfinite(point)) or norm(point - target) > GATE_M:
                raise NotFound("wrist innovation outside capture region")
            return point
        except NotFound as exc:
            record["rejected"].append(
                dict(frame=len(eyes.events) - 1, t=round(r.d.time, 6), reason=str(exc))
            )
            if count == 2:
                raise
            # An invalid exposure never moves the reference toward a guessed pose.
            r.hold(0.10, r.phase)
    raise RuntimeError("wrist retry count")


def approach(skill, xyz):
    report = skill.task.wrist_log
    r = skill.r
    attempt = dict(
        cycle=int(r.cycle),
        label=skill.vision.label,
        side=r.side,
        start_s=round(r.d.time, 6),
        samples=[],
        rejected=[],
        ready=False,
    )
    report["attempts"].append(attempt)
    for k in range(13):
        stage = "approach" if k < 10 else "before_close"
        seen = measure(skill, xyz, stage, attempt)
        delta = seen - xyz
        diff = norm(delta)
        tcp = tool(skill)
        sample = dict(
            t=round(r.d.time, 6),
            frame=len(skill.vision.events) - 1,
            stage=stage,
            before=xyz.tolist(),
            measured=seen.tolist(),
            tcp=tcp.tolist(),
            innovation_mm=1000 * diff,
        )
        attempt["samples"].append(sample)
        if k >= 10:
            error = norm(seen + skill.offset - tcp)
            sample["tcp_error_mm"] = 1000 * error
            if diff <= CONVERGED_M and error <= TCP_M:
                skill.vision.targets["approach"] = xyz.tolist()
                attempt.update(
                    ready=True, close_s=sample["t"], close_error_mm=1000 * error
                )
                return xyz
            if k == 12 or error > GATE_M:
                raise NotFound("TCP/vision disagreement before closing")
        gain = min(GAIN, BLOCK_M / max(diff, 1e-9))
        new = xyz + gain * delta
        path = []
        for j in range(6):
            z = xyz + (new - xyz) * blend(j / 5)
            ray = 0.105 * (1 - blend(min(1.0, (k * 5 + j) / 50)))
            path.append((z + skill.offset, ray, skill.pitch))
        # The six configurations include the initial one, i.e. five 20ms steps.
        joints = list(r.arm.path(r.q, path))
        sample.update(
            gain=gain, command=new.tolist(), joint_goal=joints[-1][r.arm.axes].tolist()
        )
        skill.updates.append(
            {key: sample[key] for key in ("t", "before", "measured", "command")}
        )
        r.run(Segment(joints), r.phase)
        xyz = new
    raise RuntimeError("wrist servo exhausted")


def install(task):
    """Attach to one constructed mission. Multiple missions share no mutable hooks."""
    if hasattr(task, "wrist_log"):
        raise ValueError("wrist controller already installed")
    task.wrist_log = dict(
        attempts=[],
        hz=10,
        ik_hz=50,
        block_mm=1000 * BLOCK_M,
        convergence_mm=1000 * CONVERGED_M,
        tcp_limit_mm=1000 * TCP_M,
    )
    begin, run = task.s.begin, task.run

    def stage(state):
        result = begin(state)
        if state == "APPROACH_CAN":
            task.skill.servo = MethodType(approach, task.skill)
        return result

    def execute():
        row = run()
        trace = task.wrist_log
        attempts = trace["attempts"]
        trace.update(
            updates=sum("command" in q for rec in attempts for q in rec["samples"]),
            failures=sum(not rec["ready"] for rec in attempts),
            rejected=sum(len(rec["rejected"]) for rec in attempts),
            retries=sum(event["state"] == "RETRY_GRASP" for event in row["events"]),
            closures=sum(
                event["state"] == "CLOSE_GRIPPER" and event["ok"]
                for event in row["events"]
            ),
        )
        row["servo"] = trace
        return row

    task.s.begin = stage
    task.run = execute
    return task
