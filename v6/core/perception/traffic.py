"""Two physically solid cross-traffic scenarios and their head RGB-D tracker.

The visual tracker and controller do not get the crossing clock, simulator frame or
the true transverse axis. Only the environment animator reads the passive rail.
"""

from xml.etree import ElementTree as ET
from math import cos, sin, hypot, atan2, acos, pi
from weakref import WeakKeyDictionary
import numpy as np
from simulation.scene_builder import fmt
from v52.test_traffic import Fixture, inject as pedestrian


def inject(root, seed, pose, kind="visitor"):
    """Call after localising a standard apartment. Retain the passive oscillator."""
    if kind not in ("visitor", "chair"):
        raise ValueError(kind)
    w = root.find("worldbody")
    rail = w.find(".//body[@name='courier']")
    for g in rail.findall("geom"):
        rail.remove(g)
    if kind == "chair":

        def shape(name, geom, pos, size, color):
            ET.SubElement(
                rail,
                "geom",
                name="office_" + name,
                type=geom,
                pos=fmt(pos),
                size=fmt(size),
                rgba=color + " 1",
                contype="1",
                conaffinity="1",
            )

        grey = ".12 .125 .15"
        frame = ".45 .47 .49"
        shape("hub", "cylinder", [0, 0, 0.226], [0.032, 0.176], frame)
        shape("seat", "cylinder", [0, 0, 0.445], [0.208, 0.052], ".98 .235 .024")
        shape("spine", "box", [0, 0.17, 0.595], [0.061, 0.021, 0.13], grey)
        shape("back", "box", [0, 0.166, 0.785], [0.185, 0.039, 0.115], ".151 .172 .235")
        for i in range(5):
            a = i * 2 * pi / 5
            shape(
                "roller" + str(i),
                "sphere",
                [0.161 * cos(a), 0.161 * sin(a), 0.038],
                [0.037],
                grey,
            )
            shape(
                "brace" + str(i),
                "capsule",
                [0.08 * cos(a), 0.08 * sin(a), 0.071],
                [0.014, 0.081],
                frame,
            )
            rail[-1].set(
                "quat",
                fmt([cos(pi / 4), -sin(a) * sin(pi / 4), cos(a) * sin(pi / 4), 0]),
            )
        return
    # The former cart no longer has any render or collision geoms. Its scalar
    # free oscillation supplies only the prescribed step phase of the actor.
    pedestrian(root, Fixture(seed, 1, 0.2, 1.2, 0, None))
    for i in range(9):
        b = w.find("body[@name='guest_part_" + str(i) + "']")
        b.set("pos", fmt([-2.5, 2, 0.913]))
        for g in b.findall("geom"):
            name = g.get("name")
            if name == "visitor_shirt":
                g.set("type", "capsule")
                g.set("size", ".151 .171")
                g.set("pos", "0 0 .246")
                g.set("rgba", ".69 .027 .65 1")
            elif "sleeve" in name:
                g.set("rgba", ".102 .131 .228 1")


_bindings = WeakKeyDictionary()


def animate(m, d, seed, pose, t, kind="visitor"):
    """External prescribed walker only. A chair moves by passive dynamics."""
    if kind != "visitor":
        return
    params = _bindings.get(m)
    if params is None:
        j = m.joint("sweep").id
        b = m.body("courier")
        first = int(m.body("guest_part_0").mocapid[0])
        yaw = 2 * atan2(b.quat[3], b.quat[0])
        params = (
            slice(first, first + 9),
            int(m.jnt_qposadr[j]),
            int(m.jnt_dofadr[j]),
            float(b.pos[0]),
            float(b.pos[1]),
            cos(yaw),
            sin(yaw),
            yaw,
        )
        _bindings[m] = params
    indices, q, v, x, y, c, s, yaw = params
    dx = float(d.qpos[q])
    vel = float(d.qvel[v])
    # Face across the aisle at a reversal, with a continuous quarter turn
    # into and out of each endpoint. Halt the stride as horizontal speed falls.
    heading = yaw - atan2(vel, 0.002 + max(0.0, 0.046 - abs(vel)))
    ch, sh = cos(heading), sin(heading)
    cw, sw = cos(heading / 2), sin(heading / 2)
    turn = (cw, 0, 0, sw)

    def quat(a):
        u, l = cos(a * 0.5), sin(a * 0.5)
        return (cw * u, cw * l, sw * l, sw * u)

    xx, yy = x + c * dx, y + s * dx
    ramp = min(1, abs(vel) / 0.055)
    gait = 0.182
    phase = dx / gait * (1 if vel >= 0 else -1)
    z = 0.914 + 0.004 * cos(2 * pi * phase) * ramp
    pos = [(xx, yy, z)]
    qs = [turn]
    for side in (-1, 1):
        u = (phase + (side > 0)) % 2
        swing = min(1.0, u)
        dy = gait * (2 * (swing * swing * (3 - 2 * swing)) - u - 0.5) * ramp
        h = 0.085 + 0.043 * sin(pi * swing) ** 2 * ramp
        depth = z - h
        half = acos(min(1, hypot(dy, depth) / 0.842))
        base = atan2(dy, depth)
        a = base + half
        b = base - half
        x0, y0 = xx + side * 0.096 * ch, yy + side * 0.096 * sh
        knee = 0.421 * sin(a)
        pos.extend(
            (
                (x0, y0, z),
                (x0 - sh * knee, y0 + ch * knee, z - 0.421 * cos(a)),
                (x0 - sh * dy, y0 + ch * dy, h),
                (xx + side * 0.197 * ch, yy + side * 0.197 * sh, z + 0.414),
            )
        )
        qs.extend((quat(a), quat(b), turn, quat(-dy * 1.62)))
    d.mocap_pos[indices] = pos
    d.mocap_quat[indices] = qs


def detect(frame, cloud, radius, kind):
    """Cylinder consensus on the moving seat or the visible torso side."""
    r, g, b = frame.rgb[::4, ::4].reshape(-1, 3).astype(float).T
    z = cloud[:, 2]
    if kind == "visitor":
        mask = (
            (z > 0.993)
            & (z < 1.320)
            & (r > 2.05 * g)
            & (b > 2.05 * g)
            & (r > 0.64 * b)
            & (b > 0.72 * r)
            & (r > 32)
        )
    else:
        mask = (z > 0.399) & (z < 0.489) & (r > 1.65 * g) & (g > 1.95 * b) & (g > 20)
    points = cloud[mask, :2]
    if len(points) < 9:
        return
    med = np.median(points, axis=0)
    points = points[np.linalg.norm(points - med, axis=1) < 0.33]
    if len(points) < 9 or np.ptp(points, axis=0).max() < 0.051:
        return
    ray = med - frame.origin[:2]
    center = med + 0.81 * radius * ray / max(0.1, np.linalg.norm(ray))
    for i in range(7):
        vec = center - points
        rad = np.maximum(0.0001, np.linalg.norm(vec, axis=1))
        delta = rad - radius
        keep = abs(delta) < (0.07 if i < 2 else 0.011)
        if np.count_nonzero(keep) < 9:
            return
        center -= np.linalg.lstsq((vec / rad[:, None])[keep], delta[keep], rcond=None)[
            0
        ]
    if np.median(abs(delta)) > 0.004 or np.linalg.norm(center - med) > radius + 0.018:
        return
    return center, len(points), float(np.median(abs(delta)))


def install(task, kind="visitor"):
    if kind not in ("visitor", "chair"):
        raise ValueError(kind)
    radius = 0.151 if kind == "visitor" else 0.208
    log = dict(kind=kind, observations=[], passes=[])
    n = task.nav
    r = task.r

    def tracker(frame, cloud, v, u, t):
        hit = detect(frame, cloud, radius, kind)
        if hit is None:
            return
        center, pixels, error = hit
        n.grid.track.append((float(t), *center))
        log["observations"].append(
            dict(
                t=float(t),
                xy=center.tolist(),
                pixels=pixels,
                loaded=bool(r.carrying),
                residual=error,
            )
        )
        return center

    n.grid.courier = tracker
    cross = n.crossing

    def crossing(goal, heading):
        t = r.d.time
        before = n.wait
        loaded = bool(r.carrying)
        cross(goal, heading)
        p = n.crossings[-1]
        log["passes"].append(
            dict(
                t=p["t"],
                end=float(r.d.time),
                start=float(t),
                clearance_m=float(p["clearance_m"]),
                loaded=loaded,
                wait_s=float(n.wait - before),
                offset_m=float(np.linalg.norm(n.w.at[:2] - goal[:2])),
            )
        )

    n.crossing = crossing
    original = task.run

    def run():
        row = original()
        row["visitors"] = log
        return row

    task.run = run
    return log
