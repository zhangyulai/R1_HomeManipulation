"""Physical R1 corridor trial. The traffic fixture is separate from the delivery benchmark.

The regular rail courier is replaced before scene compilation by a per-limb
mocap pedestrian. Only the pedestrian bodies have prescribed motion. The R1
still moves by the original joint torques, friction, and contact integration.
A parcel placed after the prior survey remains solid and stationary for a trial.
"""

from xml.etree import ElementTree as ET
from unittest.mock import patch
from argparse import ArgumentParser
from dataclasses import dataclass, asdict
from math import pi, cos, sin, acos, hypot, atan2
from hashlib import sha256
import gc
import cv2
import numpy as np
import mujoco as mj
from scripts.safety import inside, guard
from scripts.check_media import digest, read_json, require
from tasks.tabletop_cli import write
from simulation.scene_builder import fmt
from v51 import rooms, core, survey
from field import scene
from field.evaluation import _TRIM
from .traffic import cross

START = np.array([-0.145, 0.805, pi / 2])


@dataclass
class Fixture:
    seed: int
    direction: int
    speed: float
    start: float
    line: float
    box_xy: tuple | None


def configuration(k, key):
    gen = np.random.default_rng(key + k * 947)
    return Fixture(
        8510 + k % 10,
        (-1) ** (k % 2),
        float(gen.uniform(0.161, 0.229)),
        float(gen.uniform(1.017, 1.174)),
        float(gen.uniform(1.13, 1.235)),
        (
            float(gen.uniform(1.78, 1.855)),
            float(gen.uniform(0.093, 0.163) * (-1) ** ((k // 2) % 2)),
        ),
    )


def actor(c, t):
    """Analytic biped gait. Each foot is planted for half of a stride."""
    sign = c.direction
    distance = min(c.speed * t, c.start + 1.285)
    y = sign * (distance - c.start)
    gait = 0.215
    phase = distance / gait
    ramp = min(1.0, (c.start + 1.285 - distance) / gait)
    ramp = ramp * ramp * (3 - 2 * ramp)
    x = c.line + 0.009 * sin(phase * pi) * ramp
    z = 0.914 + 0.004 * cos(phase * 2 * pi) * ramp
    # Body frames are axis-aligned, with rotations about the walking person's transverse axis X.
    yield (x, y, z), (1, 0, 0, 0)
    for side in (-1, 1):
        p = phase + (side > 0)
        u = p % 2
        # Swing sweeps from heel strike to the subsequent flat support location.
        swing = min(u, 1.0)
        dy = gait * (2 * (swing * swing * (3 - 2 * swing)) - u - 0.5)
        dy *= ramp
        h = 0.047 * sin(pi * swing) ** 2 * ramp
        ankle = 0.085 + h
        dx = x + side * 0.097
        depth = z - ankle
        half = acos(min(1, hypot(dy, depth) / 0.842))
        base = atan2(sign * dy, depth)
        a = base + sign * half
        b = base - sign * half
        yield (dx, y, z), (cos(a / 2), sin(a / 2), 0, 0)
        yield (dx, y + 0.421 * sin(a), z - 0.421 * cos(a)), (
            cos(b / 2),
            sin(b / 2),
            0,
            0,
        )
        yield (dx, y + sign * dy, ankle), (1, 0, 0, 0)
        phi = -sign * dy * 1.62
        yield (x + side * 0.202, y, z + 0.453), (cos(phi / 2), sin(phi / 2), 0, 0)


def inject(root, c):
    w = root.find("worldbody")

    def geom(b, kind, xyz, size, color, name, solid=True):
        ET.SubElement(
            b,
            "geom",
            type=kind,
            name="visitor_" + name,
            pos=fmt(xyz),
            size=fmt(size),
            rgba=color + " 1",
            contype=str(int(solid)),
            conaffinity=str(int(solid)),
        )

    bodies = []
    for i, (p, q) in enumerate(actor(c, 0)):
        bodies.append(
            ET.SubElement(
                w,
                "body",
                name="guest_part_" + str(i),
                mocap="true",
                pos=fmt(p),
                quat=fmt(q),
            )
        )
    skin = ".73 .48 .30"
    shirt = ".62 .047 .58"
    denim = ".063 .109 .19"
    hair = ".113 .079 .065"
    b = bodies[0]
    geom(b, "ellipsoid", [0, 0, 0.072], [0.173, 0.113, 0.135], denim, "pelvis")
    geom(b, "ellipsoid", [0, 0, 0.281], [0.208, 0.129, 0.305], shirt, "shirt")
    geom(b, "capsule", [0, 0, 0.565], [0.063, 0.032], skin, "neck")
    geom(b, "ellipsoid", [0, 0, 0.685], [0.102, 0.106, 0.134], skin, "head")
    geom(
        b,
        "ellipsoid",
        [0, -0.022 * c.direction, 0.752],
        [0.113, 0.106, 0.084],
        hair,
        "hair",
    )
    for s, idx in [(-1, 1), (1, 5)]:
        geom(
            b,
            "sphere",
            [s * 0.043, 0.097 * c.direction, 0.702],
            [0.009],
            hair,
            "eye" + str(s),
            False,
        )
        geom(
            bodies[idx],
            "capsule",
            [0, 0, -0.207],
            [0.077, 0.184],
            denim,
            "thigh" + str(s),
        )
        geom(
            bodies[idx + 1],
            "capsule",
            [0, 0, -0.205],
            [0.059, 0.181],
            denim,
            "calf" + str(s),
        )
        geom(
            bodies[idx + 2],
            "ellipsoid",
            [0, 0.05 * c.direction, -0.032],
            [0.066, 0.139, 0.052],
            ".105 .114 .137",
            "shoe" + str(s),
        )
        a = bodies[idx + 3]
        geom(a, "capsule", [0, 0, -0.137], [0.063, 0.148], shirt, "sleeve" + str(s))
        geom(
            a,
            "capsule",
            [0, c.direction * 0.038, -0.405],
            [0.047, 0.137],
            skin,
            "arm" + str(s),
        )
        geom(
            a,
            "ellipsoid",
            [0, c.direction * 0.059, -0.583],
            [0.045, 0.056, 0.09],
            skin,
            "hand" + str(s),
        )
    if c.box_xy:
        x, y = c.box_xy
        geom(w, "box", [x, y, 0.226], [0.145, 0.143, 0.226], ".97 .264 .027", "parcel")
        geom(w, "box", [x, y, 0.45], [0.149, 0.148, 0.018], ".90 .201 .032", "lid")
        geom(
            w,
            "box",
            [x, y, 0.469],
            [0.034, 0.145, 0.0018],
            ".99 .925 .746",
            "tape",
            False,
        )


def build(c):
    original = rooms.model

    def with_guest(seed, order, transform):
        def assemble(root):
            w = root.find("worldbody")
            w.remove(w.find("body[@name='courier']"))
            transform(root)
            inject(root, c)

        return original(seed, order, transform=assemble)

    with patch.object(rooms, "model", with_guest), patch.object(
        scene, "initialize", lambda m, d, *args: mj.mj_forward(m, d)
    ):
        task = core.Base(c.seed, ["can"], None, START)
    return task


def trial(c, snapshot=False, trace=None):
    t = build(c)
    r = t.r
    m = r.m
    d = r.d
    score = {"min_visitor_xy_m": 99.0, "min_parcel_xy_m": 99.0}
    robot = np.flatnonzero(
        (m.body_rootid[m.geom_bodyid] == m.body("pelvis").id) & (m.geom_contype != 0)
    )
    other = np.flatnonzero((m.body_mocapid[m.geom_bodyid] >= 0) & (m.geom_contype != 0))
    obstacles = (
        np.array([m.geom("visitor_parcel").id, m.geom("visitor_lid").id])
        if c.box_xy
        else np.empty(0, dtype=int)
    )
    ids = np.r_[other, obstacles]
    radii = m.geom_rbound[robot, None] + m.geom_rbound[ids]
    closest = np.full(len(ids), 3.0)
    recorded = []
    original = r.observer

    def physics(m, d):
        original(m, d)
        if trace is not None:
            recorded.append(d.ctrl.copy())
        if r.steps % 10 == 0:
            # Broad-phase sphere bound, then exact closest distance on
            # potentially closer collision pairs. These are evaluation only.
            delta = d.geom_xpos[robot, None, :] - d.geom_xpos[ids]
            mins = np.sqrt((delta * delta).sum(2)) - radii
            for j in range(len(ids)):
                if j >= len(other):
                    prev = closest[len(other) :].min()
                else:
                    prev = closest[: len(other)].min()
                for i in np.flatnonzero(mins[:, j] < prev):
                    prev = min(
                        prev,
                        mj.mj_geomDistance(
                            m, d, int(robot[i]), int(ids[j]), float(prev), None
                        ),
                    )
                closest[j] = prev
            p = r.footcenter
            score["min_visitor_xy_m"] = min(
                score["min_visitor_xy_m"], float(np.linalg.norm(p - d.mocap_pos[0, :2]))
            )
            if c.box_xy:
                score["min_parcel_xy_m"] = min(
                    score["min_parcel_xy_m"], float(np.linalg.norm(p - c.box_xy))
                )
        # Move the external prescribed bodies only, before the next mj_step1.
        for i, (p, q) in enumerate(actor(c, d.time + m.opt.timestep)):
            d.mocap_pos[i] = p
            d.mocap_quat[i] = q

    r.observer = physics
    frames = []

    def capture(f, row):
        if snapshot and len(frames) in (1, 9, 18, 27):
            cv2.imwrite(
                str(inside(".tmp/v52/traffic" + str(len(frames)) + ".png")),
                f.rgb[:, :, ::-1],
            )
        frames.append(sha256(f.rgb.tobytes() + f.depth.tobytes()).hexdigest())

    fault = None
    try:
        cross(t, capture=capture)
    except (RuntimeError, ValueError) as error:
        fault = str(error)
    finally:
        t.vision.camera.close()
    score.update(
        visitor_surface_m=float(closest[: len(other)].min()),
        parcel_surface_m=float(closest[len(other) :].min()) if len(obstacles) else None,
    )
    log = t.traffic_log
    xy = r.footcenter
    distance = float(np.linalg.norm(xy - [log["goal"], 0]))
    parcel = log.get("parcel")
    if c.box_xy:
        score["parcel_error_m"] = (
            float(np.linalg.norm(np.subtract(parcel["xy"], c.box_xy)))
            if parcel
            else None
        )
    seen = [e for e in log["observations"] if e["pedestrian"]]
    duration = round(d.time, 5)
    ok = bool(
        fault is None
        and not r.bad
        and not d.warning.number.sum()
        and not t.s.fell
        and t.s.stable()
        and distance < 0.05
        and len(seen) >= 4
        and (not c.box_xy or (parcel and score["parcel_error_m"] < 0.11))
        and score["min_visitor_xy_m"] > 0.58
    )
    result = dict(
        fixture=asdict(c),
        trajectory=log,
        frames=frames,
        success=ok,
        fault=fault,
        collision=r.bad,
        steps=r.steps,
        elapsed=duration,
        fall=t.s.fell,
        stability=t.s.stable(),
        warnings=int(d.warning.number.sum()),
        end_xy=xy,
        error_m=distance,
        score=score,
    )
    if trace is not None:
        data = r.data()
        np.savez_compressed(
            inside(trace),
            time=data["time"],
            qpos=data["qpos"],
            ctrl=np.asarray(recorded),
            feet=data["stand_xy"],
        )
        result.update(trace=trace, trace_sha256=digest(trace))
    print(
        c.seed,
        ok,
        fault,
        log.get("released_s"),
        len(seen),
        distance,
        r.bad,
        score,
        flush=True,
    )
    return survey.clean(result)


def main():
    guard()
    cv2.setNumThreads(1)
    p = ArgumentParser()
    p.add_argument("--pilot", type=int)
    opt = p.parse_args()
    pilot = opt.pilot is not None
    dest = "outputs/reports/v52_traffic" + ("_pilot" if pilot else "") + ".json"
    fixtures = [
        configuration(i, 750432 if pilot else 586397)
        for i in range(opt.pilot if pilot else 20)
    ]
    plan = dest[:-5] + "_plan.json"
    spec = dict(
        pilot=pilot,
        plan=[asdict(f) for f in fixtures],
        command="python -m v52.test_traffic",
        scope="Unloaded 2.54 m forward crossing with RGB-D, per-segment mocap pedestrian and fixed parcel added at scene compilation. Ten same-shell apartments. No courier in these trials. 500 Hz contact audit, 50 Hz surface distances. The sensor model assumes distinctive colours. The final visitor pose remains static after passing.",
        code={
            f: digest(f)
            for f in (
                "v52/traffic.py",
                "v52/test_traffic.py",
                "v51/core.py",
                "v51/rooms.py",
                "v5/world.py",
                "field/perception.py",
                "whole_table/motion.py",
                "field/rig.py",
            )
        },
    )
    if inside(plan).exists() and not pilot:
        require(read_json(plan) == survey.clean(spec), "plan changed")
    else:
        write(plan, spec)
    sig = digest(plan)
    rows = []
    if not pilot and inside(dest).exists():
        state = read_json(dest)
        require(state["plan_sha256"] == sig, "other plan")
        rows = state["rows"]
        for i, r in enumerate(rows):
            require(
                r["fixture"] == survey.clean(asdict(fixtures[i])),
                "configuration changed",
            )
    for i, c in enumerate(fixtures):
        if i < len(rows):
            continue
        trace = "outputs/traces/v52_traffic.npz" if i == 0 and not pilot else None
        rows.append(trial(c, snapshot=pilot and i == 0, trace=trace))
        gc.collect()
        if _TRIM is not None:
            _TRIM(0)
        require(
            digest(plan) == sig
            and all(digest(k) == h for k, h in spec["code"].items()),
            "changed source",
        )
        write(
            dest,
            dict(
                pilot=pilot,
                plan_sha256=sig,
                rows=rows,
                success=sum(r["success"] for r in rows),
                cases=len(rows),
                complete=len(rows) == len(fixtures),
            ),
        )


if __name__ == "__main__":
    main()
