"""Replay R1 and the free can from a fresh reset using recorded motor commands.
No qpos/qvel or external force injection. The only exogenous signals are the
two pedestrian fixtures and the spring rest length of the passive chair.
"""

from collections import defaultdict
from hashlib import sha256
import cv2
import mujoco as mj
import numpy as np
from scripts.check_media import require
from v51.survey import clean
from v54 import people
from v54.people_verify import Clearance
from . import crowd_scene as scene


def commands(m, r, d, z):
    q = z["qpos"]
    v = z["qvel"]
    t = z["time"]
    ctrl = z["ctrl"]
    require(
        m.nmocap == 18
        and m.neq == m.na == m.ntendon == m.nplugin == m.opt.disableflags == 0
        and not np.any(m.body_gravcomp)
        and np.array_equal(m.opt.gravity, [0, 0, -9.81])
        and m.opt.timestep == 0.002,
        "model",
    )
    driven = m.actuator_trnid[:, 0]
    require(
        len(set(driven)) == m.nu == 30
        and np.all(m.actuator_trntype == mj.mjtTrn.mjTRN_JOINT)
        and np.all(m.jnt_limited[driven])
        and np.all(m.actuator_ctrllimited),
        "drives",
    )
    free = {
        m.body(m.jnt_bodyid[j]).name
        for j in np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_FREE)
    }
    require(
        free == {"pelvis", "can", "bottle", "cup", "apple", "box"}
        and m.joint("chair_slide").qposadr[0] == m.nq - 1,
        "free bodies",
    )
    require(
        len(ctrl) == (len(t) - 1) * 10 == r["steps"] == round(500 * r["duration_s"])
        and ctrl.shape[1] == m.nu
        and np.all(np.isfinite(ctrl))
        and np.allclose(t, np.arange(len(t)) * 0.02, atol=2.0e-8, rtol=0),
        "clock",
    )
    require(
        q.shape == (len(t), m.nq)
        and v.shape == (len(t), m.nv)
        and np.array_equal(q[0], d.qpos)
        and np.array_equal(v[0], d.qvel),
        "reset",
    )
    require(
        np.all(ctrl >= m.actuator_ctrlrange[:, 0] - 1.0e-10)
        and np.all(ctrl <= m.actuator_ctrlrange[:, 1] + 1.0e-10),
        "control range",
    )
    return ctrl, q, v, t


def replay(case, trial, z, camera):
    cv2.setRNGSeed(case.seed)
    task = scene.build(case, None)
    m = task.m
    robot = task.r
    d = robot.d
    if not camera:
        task.vision.camera.close()
    row = trial["row"]
    u, q, v, t = commands(m, row, d, z)
    animate = scene.Disturbance(case, m, d)
    lane = trial["log"]
    onset = trial["onset"]
    first = round(onset * 500) if onset is not None else len(u)
    traffic_end = (
        round(500 * lane["actions"][-1]["end"])
        if lane
        and lane["actions"]
        and lane["actions"][-1].get("end")
        and row["success"]
        else len(u)
    )
    inspect = Clearance(m)
    owner = m.body_rootid[m.geom_bodyid]
    person = m.body_mocapid[m.geom_bodyid] >= 0
    chair = owner == m.body("aisle_chair").id
    base = owner == m.body("pelvis").id
    can = m.geom("can_collision").id
    table = m.geom("table_B").id
    source = m.geom("table_A").id
    cargo = np.arange(m.ngeom) == can
    active = base | cargo
    masks = {}
    for name, geom in [("person", person), ("chair", chair)]:
        mask = geom[:, None] & active[None, :]
        masks[name] = mask | mask.T
        a = np.array([can])
        b = np.flatnonzero(geom & (m.geom_contype != 0))
        pair = "can_" + name
        inspect.pairs[pair] = (a, b, m.geom_rbound[a, None] + m.geom_rbound[b])
        inspect.data[pair] = dict(min_m=4.0, time=None)
    hand = row["legs"][0].get("side", "right")
    pads = set(robot.grip.pad[hand])
    crossing_steps = human = seat = gaps = stand_gaps = release_gaps = close_gaps = 0
    standing_samples = opening_samples = closing_samples = 0
    start_hits = 0
    phase = z["phase"]
    traffic = {round(obs["t"] * 500): obs for obs in lane.get("observations", [])}
    exposures = defaultdict(list)
    if camera:
        task.vision.cycle = 0
        task.vision.label = "can"
        for event in row["observations"]:
            exposures[round(event["t"] * 500)].append(event)
    rgbd = hits = nr = 0
    min_air = 10.0
    low = float(q[0, m.joint("can_free").qposadr[0] + 2])
    archive_equal = 1
    for j, torque in enumerate(u):
        mj.mj_step1(m, d)
        d.ctrl[:] = torque
        if j == first:
            animate.start = onset
        animate.update(d.time + 0.002)
        mj.mj_step2(m, d)
        # Contact records at the beginning of this step, independently of controller flags.
        a, b = d.contact.geom.T
        human += int(masks["person"][a, b].any())
        seat += int(masks["chair"][a, b].any())
        state = phase[j // 10 + 1]
        crossing = first <= j < traffic_end
        if (
            crossing
            or state in ("CLOSE_GRIPPER", "RELEASE_CAN", "FINAL_STAND")
            or j < 320
        ):
            others = {
                int(b if a == can else a) for a, b in d.contact.geom if can in (a, b)
            }
            if j < 320:
                start_hits += int(source in others)
            if crossing:
                crossing_steps += 1
                min_air = min(min_air, float(d.geom_xpos[can, 2] - low))
                gaps += int(
                    not pads.issubset(others) or source in others or table in others
                )
            if state == "CLOSE_GRIPPER":
                closing_samples += 1
                close_gaps += int(source not in others and not pads.issubset(others))
            if state == "RELEASE_CAN":
                opening_samples += 1
                release_gaps += int(table not in others)
            if state == "FINAL_STAND":
                standing_samples += 1
                stand_gaps += int(table not in others or bool(pads & others))
        if (j + 1) % 10 == 0:
            mj.mj_forward(m, d)
            i = (j + 1) // 10
            require(
                np.array_equal(d.qpos, q[i])
                and np.array_equal(d.qvel, v[i])
                and d.time == t[i],
                f"replay mismatch at {i}",
            )
            archive_equal += 1
            if i % 2 == 0:
                inspect.observe(d)
            if camera:
                task.odom.update(d)
                for event in exposures[j + 1]:
                    f = task.vision.observe(d, event["camera"], event["stage"])
                    if event["stage"] == "traffic":
                        recorded = traffic[j + 1]
                        nr += 1
                        rgbd += int(
                            sha256(f.rgb.tobytes() + f.depth.tobytes()).hexdigest()
                            == recorded["sensor_sha256"]
                        )
                        hits += int(people.detect(f) == recorded["hits"])
    if camera:
        task.vision.camera.close()
        require(nr == len(traffic), "camera coverage")
    final_error = None
    if row["success"]:
        leg = row["legs"][0]
        final_error = float(1000 * np.linalg.norm(robot.canpos - leg["destination"]))
        require(abs(final_error - leg["placement_mm"]) < 1.0e-6, "placement mismatch")
    return clean(
        dict(
            steps=len(u),
            states=archive_equal,
            warnings=int(d.warning.number.sum()),
            person_contact_steps=human,
            chair_contact_steps=seat,
            source_samples=start_hits,
            loaded_lane_samples=crossing_steps,
            pad_missing_samples=gaps,
            minimum_lift_in_lane_m=min_air if crossing_steps else None,
            final_stand_samples=standing_samples,
            final_stand_gaps=stand_gaps,
            release_samples=opening_samples,
            release_table_gaps=release_gaps,
            closure_samples=closing_samples,
            closure_support_gaps=close_gaps,
            placement_mm=final_error,
            sampled_gap_m=inspect.data,
            traffic_frames_rerendered=nr,
            matching_rgbd=rgbd,
            matching_detection_sets=hits,
        )
    )
