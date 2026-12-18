"""Static V5 layout audit. No walking, transport, state estimation or dynamics."""

import gc
from hashlib import sha256
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree as ET

import cv2
import mujoco as mj
import numpy as np

from controllers.arm_ik import Arm
from controllers.locomotion import rot
from field import scene
from field.planes import surfaces
from field.rig import settings
from scripts.check_media import digest, require
from scripts.safety import guard
from simulation.tabletop import SPECS
from tasks.tabletop_cli import write
from v41 import objects
from vision.camera import Cameras
from . import rooms

ORDER = ("tea", "shampoo", "plum", "honey", "milk")
SEEDS = range(954205, 954210)


def protected(root):
    """The robot, cameras, props, all three tables, trolley, and their parameters."""
    world = root.find("worldbody")
    nodes = [e for e in root if e.tag != "worldbody"]
    nodes.extend(
        g
        for g in world
        if g.tag in ("body", "camera")
        or g.get("name", "").startswith(("table_", "receiver_pot", "floor"))
    )
    return sha256(b"".join(ET.tostring(n) for n in nodes)).hexdigest()


def validate_xml(root, seed):
    # Quit before compiling the unmodified scene to avoid a second model.
    raw = SimpleNamespace(MjModel=SimpleNamespace(from_xml_string=ET.fromstring))
    with patch.object(scene, "mj", raw):
        baseline = objects.model(seed, ORDER)
    require(protected(baseline) == protected(root), "A non-residential component changed")
    geoms = root.findall("worldbody/geom")

    def anchor(name, material, z):
        p = rooms._point(next(g for g in geoms if g.get("name") == "home_" + name))
        candidates = [
            rooms._point(g)
            for g in geoms
            if g.get("material") == "home_" + material and "pos" in g.attrib
        ]
        return min(np.linalg.norm(v[:2] - p[:2]) for v in candidates if abs(v[2] - z) < 0.002)

    errors = [
        anchor(*key)
        for key in (
            ("island", "marble", 0.898),
            ("sofa", "walnut", 0.122),
            ("coffee", "piece_coffee_table_0", 0.24949),
            ("armchair", "piece_armchair_0", 0.51308),
            ("dining", "oak", 0.731),
            ("study_table", "oak", 0.732),
            ("tv", "piece_console_0", 0.34007),
            ("tv_wall", "plaster", 1.6),
            ("plant_r", "cream", 0.19),
        )
    ]
    require(max(errors) < 0.0001, "Fixture/proxy separation")
    return dict(
        protected_sha256=protected(root),
        visual_proxy_checks=len(errors),
        max_visual_proxy_offset_mm=float(max(errors) * 1000),
    )


def footprint(m):
    # Signed planar distance to static collision geometry, including the pouffe.
    static = []
    furniture = {}
    for i in np.flatnonzero((m.geom_bodyid == 0) & (m.geom_contype != 0)):
        g = m.geom(i)
        if g.name == "floor":
            continue
        R = np.empty(9)
        mj.mju_quat2Mat(R, m.geom_quat[i])
        R = R.reshape(3, 3)[:2, :2]
        size = m.geom_size[i, :2]
        box = m.geom_type[i] == mj.mjtGeom.mjGEOM_BOX
        static.append((m.geom_pos[i, :2], R, size, box))
        if g.name.startswith(("home_", "v5_divider_")):
            furniture[g.name] = (
                tuple(m.geom_pos[i, :2]),
                tuple(2 * size),
                float(np.rad2deg(np.arctan2(R[1, 0], R[0, 0]))),
            )

    def clearance(xy):
        result = np.full(len(xy), np.inf)
        for p, R, s, box in static:
            if box:
                v = np.abs((xy - p) @ R) - s
                d = np.hypot(*np.maximum(v, 0).T) + np.minimum(v.max(axis=1), 0)
            else:
                d = np.linalg.norm(xy - p, axis=1) - s[0]
            np.minimum(result, d, out=result)
        return result

    # The kitchen run contains the fridge, and the media console adjoins its
    # back wall. Those two intentional original proxy overlaps are unchanged.
    for i, (a, box_a) in enumerate(furniture.items()):
        for b, box_b in list(furniture.items())[:i]:
            if {a, b} in ({"home_kitchen_run", "home_fridge"}, {"home_tv", "home_tv_wall"}):
                continue
            if a.startswith("home_dining_leg") and b == "home_dining":
                continue
            if (
                a.startswith("home_chair")
                and b.startswith("home_chair")
                and a.split("_")[1] == b.split("_")[1]
            ):
                continue
            overlap, poly = cv2.rotatedRectangleIntersection(box_a, box_b)
            require(not overlap or cv2.contourArea(poly) < 0.0001, f"Furniture overlap: {a}, {b}")
    return clearance, furniture


def links(m, seed):
    env = scene.environment(seed)
    angles = settings(seed)["angles"]
    clearance, solids = footprint(m)
    rail = np.column_stack((np.linspace(-1.52, 0.88, 481), np.full(481, env["rail"])))
    gap = float(clearance(rail).min() - 0.192)
    require(gap > 0.001, "Swept trolley intersects static fixture")
    points = np.array(
        [env[s] - rot(angles[s])[:, 0] * 0.752 for s in "AC"]
        + [env["B"] + rot(angles["B"]) @ [0, sign * 0.76] for sign in [-1, 1]]
    )
    pitch = 0.04
    origin = np.array([-4.8, -3.5])
    xy = np.mgrid[0:246, 0:256].reshape(2, -1).T * pitch + origin
    free = clearance(xy) > 0.32
    for endpoint in (rail[0], rail[-1]):
        mask = free & (np.linalg.norm(xy - endpoint, axis=1) > 0.32 + 0.192)
        labels = cv2.connectedComponents(mask.reshape(246, 256).astype(np.uint8), connectivity=4)[1]
        ids = labels[tuple(np.rint((points - origin) / pitch).astype(int).T)]
        require(ids[0] != 0 and (ids == ids[0]).all(), "A/C west and B north/south disconnected")
    return dict(
        furniture_count=len(solids),
        furniture_sha256=sha256(str(solids).encode()).hexdigest(),
        rail_gap_m=gap,
        min_approach_clearance_m=float(clearance(points).min()),
        connected_radius_m=0.32,
        parked_cart_endpoints=2,
    )


def frames(m, seed):
    d = mj.MjData(m)
    arm = Arm(m)
    env = scene.environment(seed)
    angles = settings(seed)["angles"]
    root = m.body_rootid[m.geom_bodyid] == m.body("pelvis").id
    floor = m.geom("floor").id
    points = scene.episode(seed, "can")[1]
    views = []
    with Cameras(m) as camera:
        for s in "ACB":
            yaw = angles[s] + (np.pi / 2 if s == "B" else 0.0)
            pose = np.r_[env[s] - rot(yaw)[:, 0] * 0.752, yaw]
            d.qpos[:] = arm.inspect(pose)
            for name, (x, y, theta) in points.items():
                d.joint(name + "_free").qpos[:] = [
                    x,
                    y,
                    0.74005 + SPECS[name][1] / 2,
                    np.cos(theta / 2),
                    0.0,
                    0.0,
                    np.sin(theta / 2),
                ]
            mj.mj_forward(m, d)
            require(
                not any((root[a] or root[b]) and floor not in (a, b) for a, b in d.contact.geom),
                "Robot intersects furniture at inspection pose",
            )
            f = camera.capture(d, "head_camera")
            fits = [p for p in surfaces(f) if p["kind"] == ("goal" if s == "B" else "source")]
            dist = min((np.linalg.norm(item["desk"][:2] - env[s]) for item in fits), default=np.inf)
            require(dist < 0.03, f"{s} table not visible")
            views.append(
                dict(
                    table=s,
                    center_error_mm=float(1000 * dist),
                    rgb_sha256=sha256(f.rgb.tobytes()).hexdigest(),
                )
            )
    return views


def sample(seed):
    callbacks = []

    def inspect(root):
        callbacks.append(validate_xml(root, seed))

    m = rooms.model(seed, ORDER, transform=inspect)
    require(len(callbacks) == 1, "Final XML hook")
    require((m.nq, m.nv, m.nu) == (73, 67, 30), "Configuration dimensions")
    return dict(
        seed=seed,
        layout=seed % 5,
        name=rooms.layout_name(seed),
        ngeom=m.ngeom,
        **callbacks[0],
        **links(m, seed),
        views=frames(m, seed),
    )


def main():
    guard()
    results = []
    for seed in SEEDS:
        item = sample(seed)
        results.append(item)
        print(seed, item["name"], "rail gap", round(item["rail_gap_m"], 3), flush=True)
        gc.collect()
    require(
        len({r["furniture_sha256"] for r in results}) == 5, "Duplicate furniture configurations"
    )
    write(
        "outputs/reports/v5_rooms.json",
        dict(
            ok=True,
            rooms_sha256=digest("v5/rooms.py"),
            test_sha256=digest("v5/test_rooms.py"),
            layouts=results,
            scope="Fixed-pose RGB-D and contact checks, 4 cm occupancy grid with the trolley parked at either extreme. No locomotion or delivery run.",
        ),
    )


if __name__ == "__main__":
    main()
