"""Track a 50 Hz R1 reference clip in CPU MuJoCo using the fused robot-reference ONNX."""
import argparse
import json
from pathlib import Path
import xml.etree.ElementTree as ET

import mujoco
import numpy as np
import onnxruntime as ort

from r1_port.runtime.export import load_policy_export
from r1_port.runtime.observations import History, command_input, rotation

ROOT = Path(__file__).resolve().parents[2]
DEPLOY = ROOT / "gear_sonic_deploy"
XML = ROOT / "gear_sonic/data/assets/robot_description/mjcf/r1.xml"


def load_model():
    tree = ET.parse(XML)
    compiler = tree.find("compiler")
    compiler.set("meshdir", str((XML.parent / compiler.get("meshdir")).resolve()))
    ET.SubElement(tree.find("worldbody"), "geom", type="plane", size="0 0 .1", name="ground")
    return mujoco.MjModel.from_xml_string(ET.tostring(tree.getroot(), encoding="unicode"))


def reference(directory):
    def read(name):
        return np.loadtxt(directory / (name + ".csv"), delimiter=",", skiprows=1, ndmin=2)

    q, dq = read("joint_pos"), read("joint_vel")
    root, quat = read("body_pos")[:, :3], read("body_quat")[:, :4]
    if q.shape[1] != 26 or dq.shape != q.shape or len(root) != len(q) or len(quat) != len(q):
        raise ValueError("Expected synchronized R1 joint and pelvis frames")
    if not all(np.isfinite(x).all() for x in (q, dq, root, quat)):
        raise ValueError("Reference contains nonfinite samples")
    return q, dq, root, quat, read("body_lin_vel")[0, :3], read("body_ang_vel")[0, :3]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--bundle", type=Path, default=DEPLOY / "policy/r1")
    parser.add_argument("--motion", type=Path, default=DEPLOY / "reference/r1_stand/stand_default")
    args = parser.parse_args()
    export = args.bundle / "exports/100000"
    contract = json.loads((args.bundle / "validation/r1_deployment_contract.json").read_text())
    proof = json.loads((export / "provenance.json").read_text())
    options = ort.SessionOptions()
    options.intra_op_num_threads = 4
    config = "model/r1_runtime_config.json"
    bundle = load_policy_export(export / config, expected_config_sha256=proof["files"][config],
                                mode="g1", session_options=options)
    model = load_model()
    names = [model.joint(i).name for i in range(1, model.njnt)]
    if names != contract["mujoco_joint_order"] or not np.array_equal(model.actuator_trnid[:, 0], np.arange(1, 27)):
        raise ValueError("Robot joint or actuator order differs from the model contract")
    gather = [bundle.joint_names.index(name) for name in names]
    inverse = np.argsort(gather)
    params = {joint["name"]: joint for joint in contract["joint_parameters_in_isaaclab_order"]}
    kp, kd, effort, armature = (np.array([params[n][key] for n in names])
                                for key in ("kp", "kd", "effort_limit_nm", "armature"))
    model.opt.timestep = contract["timing"]["physics_dt_s"]
    decimation = contract["timing"]["decimation"]
    if not np.isclose(model.opt.timestep * decimation, bundle.control_dt_s):
        raise ValueError("Policy and simulator control periods differ")
    model.opt.integrator = mujoco.mjtIntegrator.mjINT_IMPLICITFAST
    model.dof_armature[6:], model.dof_damping[6:] = armature, 0
    q, dq, root, quat, linear, angular = reference(args.motion)
    data = mujoco.MjData(model)
    data.qpos[:3], data.qpos[3:7], data.qpos[7:] = root[0], quat[0], q[0, gather]
    data.qvel[:3], data.qvel[3:6], data.qvel[6:] = linear, rotation(quat[0]).inv().apply(angular), dq[0, gather]
    mujoco.mj_forward(model, data)
    history, previous = History(), np.zeros(26)
    max_tilt = 0
    for step in range(len(q)):
        base = data.qpos[3:7]
        prop = history.append(dict(base_ang_vel=data.qvel[3:6], joint_pos=data.qpos[7:][inverse] - bundle.default_joint_positions,
                                   joint_vel=data.qvel[6:][inverse], actions=previous,
                                   gravity_dir=rotation(base).inv().apply([0, 0, -1])))
        indices = np.minimum(step + 5 * np.arange(10), len(q) - 1)
        decision = bundle.policy.infer(command_input(q[indices], dq[indices], quat[indices], base), prop)
        previous = decision.normalized_action
        for _ in range(decimation):
            torque = kp * (decision.joint_position[gather] - data.qpos[7:]) - kd * data.qvel[6:]
            data.ctrl[:] = np.clip(torque, -effort, effort)
            mujoco.mj_step(model, data)
        if not np.isfinite(data.qpos).all() or not np.isfinite(data.qvel).all():
            raise RuntimeError(f"Nonfinite simulator state at tick {step}")
        tilt = np.degrees(np.arccos(np.clip(rotation(data.qpos[3:7]).as_matrix()[2, 2], -1, 1)))
        max_tilt = max(max_tilt, tilt)
        if data.qpos[2] < 0.3 or tilt > 60:
            raise RuntimeError(f"Posture limit reached at {data.time:.2f} s")
    print(f"{len(q)} policy ticks, {data.time:.2f} s, final pelvis height {data.qpos[2]:.3f} m, max tilt {max_tilt:.2f} deg")


if __name__ == "__main__":
    main()
