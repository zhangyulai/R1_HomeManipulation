"""Extra physical chair that rolls into the aisle between the two counter visits."""

from xml.etree import ElementTree as ET
from contextlib import contextmanager
from unittest.mock import patch
import numpy as np
import mujoco as mj
from controllers.locomotion import rot
from autonomy import audit
from . import scene, traffic
from .scene import fmt


def add(root, seed, pose, xy):
    # Copy the existing solid rolling chair into a separate passive joint.
    temp = ET.fromstring(
        '<mujoco><worldbody><body name="courier"/></worldbody></mujoco>'
    )
    traffic.inject(temp, seed, pose, "chair")
    p = rot(-pose[2]) @ (np.asarray(xy) - pose[:2])
    body = ET.SubElement(
        root.find("worldbody"),
        "body",
        name="aisle_chair",
        pos=fmt([*p, 0]),
        quat=fmt([np.cos(pose[2] / 2), 0, 0, -np.sin(pose[2] / 2)]),
    )
    ET.SubElement(
        body,
        "joint",
        name="chair_slide",
        type="slide",
        limited="true",
        axis="1 0 0",
        range="-.02 1.65",
        stiffness="16",
        damping="24",
    )
    ET.SubElement(body, "inertial", mass="9", diaginertia=".8 .8 .55", pos="0 0 .4")
    for g in temp.findall(".//geom"):
        body.append(g)


@contextmanager
def fixture(c):
    if "chair" not in c:
        yield
        return
    inject = scene.inject

    def construct(root, seed, pose, kind):
        inject(root, seed, pose, kind)
        add(root, seed, pose, c["chair"]["start"])

    with patch.object(scene, "inject", construct), patch.object(
        scene, "auditor", validate
    ):
        yield


@contextmanager
def validate(kind):
    with patch.object(audit, "_validate", check_model):
        yield


def install(task, c):
    if "chair" not in c:
        return
    a = task.m.joint("chair_slide").qposadr[0]
    shift = c["chair"]["travel"]
    r = task.r
    hook = r.monitor
    events = dict(start=None, samples=[])

    def tick():
        hook()
        if events["start"] is None and r.carrying and r.phase == "CARRY_POSE":
            events["start"] = r.d.time
            task.m.qpos_spring[a] = shift
            if task.audit:
                task.audit.model.qpos_spring[a] = shift
        if events["start"] and r.d.time < events["start"] + 12 and r.steps % 100 == 0:
            events["samples"].append([r.d.time, r.d.qpos[a]])

    r.monitor = tick
    run = task.run

    def collect():
        row = run()
        row.update(chair_motion=dict(**events, final=float(r.d.qpos[a])))
        return row

    task.run = collect


def check_model(m):
    free = [
        m.body(m.jnt_bodyid[j]).name
        for j in np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_FREE)
    ]
    joints = m.actuator_trnid[:, 0]
    passive = sorted(set(range(m.njnt)) - set(joints))
    rails = {
        m.joint(j).name: m.body(m.jnt_bodyid[j]).name
        for j in passive
        if m.jnt_type[j] == mj.mjtJoint.mjJNT_SLIDE
    }
    if (
        set(free) != {"pelvis", "can", "bottle", "cup", "apple", "box"}
        or rails
        != {
            "sweep": "courier",
            "drawer": "moving_counter",
            "chair_slide": "aisle_chair",
        }
        or len(passive) != len(free) + len(rails)
        or m.nu != 30
        or len(set(joints)) != m.nu
        or not np.all(m.actuator_trntype == mj.mjtTrn.mjTRN_JOINT)
        or not np.all(m.jnt_limited[joints] & m.actuator_ctrllimited)
        or not np.all(m.actuator_gear[:, 0] == 1)
        or not np.all(m.actuator_gainprm[:, 0] == 1)
        or m.na
        or m.neq
        or m.ntendon
        or {m.body(i).name for i in np.flatnonzero(m.body_mocapid >= 0)}
        != {f"guest_part_{i}" for i in range(9)}
        or m.nplugin
        or np.any(m.body_gravcomp)
        or m.opt.disableflags
        or not np.array_equal(m.opt.gravity, [0, 0, -9.81])
        or m.opt.timestep != 0.002
        or any(
            callback()
            for callback in (
                mj.get_mjcb_control,
                mj.get_mjcb_passive,
                mj.get_mjcb_contactfilter,
                mj.get_mjcb_act_gain,
                mj.get_mjcb_act_bias,
                mj.get_mjcb_act_dyn,
            )
        )
    ):
        raise ValueError(
            "Unexpected V5.3 constraints, actuators, free bodies or dynamics"
        )
    return free, list(rails)
