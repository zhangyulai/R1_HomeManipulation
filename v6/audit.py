"""Independently rebuild the apartment, then replay only actuators and environmental events."""

from hashlib import sha256
from argparse import ArgumentParser
from contextlib import nullcontext
from autonomy import audit as physical
from unittest.mock import patch
import numpy as np
import mujoco as mj
from scripts.safety import inside, guard
from scripts.check_media import digest, require, read_json
from tasks.tabletop_cli import write
from field import scene as home
from field.verify import outcome
from whole_table.world import reset
from v41 import sensors
from v51 import world, survey
from v52.adapt_test import relocate
from v53 import scene, traffic, wrist_verify, wrist_replay
from . import capture
from v54 import mission
from .house import path as report, setup

TRACE = "outputs/traces/v6_delivery.npz"
MOTOR = "outputs/traces/v6_delivery_controls.npy"
SENSOR = "outputs/sensors/v6_delivery.npz"


def paths(name):
    return [p.replace("v6_delivery", "v6_" + name) for p in (TRACE, MOTOR, SENSOR)]


def sources(name="delivery"):
    return {
        str(p): digest(p)
        for p in (
            *paths(name),
            "outputs/reports/v6_" + name + ".json",
            "v53/cli.py",
            "v53/timing.py",
            "v53/rescue.py",
            "v53/revision.py",
            "v53/hold.py",
            "v6/audit.py","v6/navigator.py","v6/trial.py","v6/pinch_install.py","v6/pinch.py",
            "v54/mission.py",
            "v6/house.py",
            "v6/capture.py",
            "v53/traffic_verify.py",
            "v53/wrist_replay.py",
            "v53/wrist_verify.py",
            "v53/scene.py",
            "v53/traffic.py",
            "v53/obstacle.py",
            "v52/adapt_test.py",
            "v51/world.py",
            "whole_table/world.py",
        )
    }


def run(name="delivery"):
    trace, motor, sensor = paths(name)
    row = read_json(report(name))
    outcome(row, True)
    h = row["home"]
    c = row.get("case")
    require(row["success"] and row["physics"]["success"], "not an audited delivery")
    seed, order, pose = row["seed"], row["order"], np.array(row["apartment_start"])
    fixture = nullcontext()
    if c and c.get("move_can",False):
        _, episode = relocate(seed)
        fixture = patch.object(home, "episode", lambda s, t: episode)
    base = world.Reset(pose)
    with setup(h), fixture, scene.assembly(c["kind"]) if c else nullcontext():
        m = base.model(seed, order)
        start, pts, _ = base.points(seed, order)
    with scene.auditor(c["kind"]) if c else nullcontext():
        free, rails = physical._validate(m)
    require(survey.clean(pts) == row["layout"], "reset positions")
    robot = reset(m, seed, pts, order[0], start)
    d = robot.d
    with mission.oscillator(c["phase"]) if c else nullcontext():
        home.initialize(m, d, seed)
    require(robot.friction == row["friction"], "materials")
    if c:
        traffic.animate(m, d, seed, pose, 0, c["kind"])
    mj.mj_forward(m, d)
    controls = np.load(inside(motor), allow_pickle=False, mmap_mode="r")
    require(
        controls.shape == (row["steps"], m.nu)
        and digest(motor) == row["motor_sha256"]
        and sha256(controls).hexdigest() == row["physics"]["controls_sha256"],
        "actuators",
    )
    require(digest(trace) == row["trace_sha256"], "trace")
    with np.load(inside(trace), allow_pickle=False) as a:
        q, v, t, u = [a[k] for k in ("qpos", "qvel", "time", "ctrl")]
    require(
        len(t) * 10 == len(controls) + 10 and np.array_equal(u[1:], controls[9::10]),
        "sample count",
    )
    require(
        np.array_equal(d.qpos, q[0]) and np.array_equal(d.qvel, v[0]) and t[0] == 0,
        "initial state",
    )
    changes = {}
    if c:
        changes[round(row["perturbation"]["trigger"] * 500)] = ("drawer", c.get("shift",0.))
        require(0 < min(changes) < len(controls), "trigger")
    print("Replaying", len(controls), changes, flush=True)
    for i, a in enumerate(controls):
        if i in changes:
            joint, value = changes[i]
            m.qpos_spring[m.joint(joint).qposadr[0]] = value
        if c:
            traffic.animate(m, d, seed, pose, d.time, c["kind"])
        d.ctrl[:] = a
        mj.mj_step(m, d)
        if (i + 1) % 10 == 0:
            mj.mj_forward(m, d)
            j = (i + 1) // 10
            require(
                np.array_equal(q[j], d.qpos)
                and np.array_equal(v[j], d.qvel)
                and t[j] == d.time,
                f"motor mismatch {i+1}, q {np.abs(q[j]-d.qpos).max()}, v {np.abs(v[j]-d.qvel).max()}",
            )
    require(not d.warning.number.any(), "warning")
    with patch.object(sensors, "inside", capture.sensor):
        cameras = sensors.check(name, row)
    return survey.clean(
        dict(
            ok=True,
            steps=len(controls),
            identical_states=len(t),
            free=free,
            rails=rails,
            images=cameras,
            wrist=wrist_replay.check(row, sensor),
            servo=wrist_verify.review(row),
            inputs=sources(name),
        )
    )


if __name__ == "__main__":
    guard()
    p = ArgumentParser()
    p.add_argument("names", nargs="+")
    for name in p.parse_args().names:
        require(name.replace("_", "").isalnum(), "name")
        result = run(name)
        out = report(name + "_audit")
        if out.exists():
            require(read_json(out) == result, "inconsistent replay")
        else:
            write(out, result)
        print(
            name,
            result["identical_states"],
            result["images"],
            result["wrist"],
            flush=True,
        )
