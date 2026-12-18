"""Episode construction only. Scene labels and randomized poses are never sent to navigation."""

from xml.etree import ElementTree as E
import mujoco as mj
import numpy as np
from simulation.tabletop import build, SPECS
from simulation.scene_builder import fmt, TASK
from .rig import settings, turn
from controllers.locomotion import rot
from autonomy.tables import shift, clone, _parts


def environment(seed):
    rng = np.random.default_rng(seed)
    a = rng.uniform([0.56, -0.23], [0.94, 0.24])
    b = rng.uniform([-0.76, 3.985], [-0.32, 4.25])
    c = rng.uniform([0.78, -2.38], [1.36, -2.05])
    stool = rng.uniform([-1.62, 1.25], [-0.90, 1.68])
    # The foot ring sweeps a 192 mm radius. Leave at least 6 mm beyond
    # the widest 249 mm part of the pouffe over the complete rail travel.
    rail = max(rng.uniform(2.08, 2.39), stool[1] + 0.192 + 0.249 + 0.006)
    lamp = rng.uniform(-0.12, 0.32)
    return dict(A=a, B=b, C=c, stool=stool, rail=rail, lamp=lamp)


def episode(seed, target, moving=False):
    env = environment(seed)
    cfg = settings(seed)
    rng = np.random.default_rng(seed + 179)
    source = "C" if moving or rng.integers(2) else "A"
    other = "C" if source == "A" else "A"
    # Both counters carry objects. The assignment is internal to the physics reset.
    names = [k for k in SPECS if k != target]
    rng.shuffle(names)
    points = {}
    for name, which in [
        (target, source),
        (names[0], source),
        (names[1], other),
        (names[2], other),
        (names[3], source),
    ]:
        for _ in range(200):
            forward = (
                rng.uniform(0.065, 0.275)
                if name == target
                else rng.uniform(0.075, 0.625)
            )
            p = env[which] + rot(cfg["angles"][which]) @ [
                forward - 0.35,
                rng.uniform(-0.455, 0.455),
            ]
            if all(np.linalg.norm(p - k[:2]) > 0.232 for k in points.values()):
                break
        else:
            raise ValueError("crowded episode")
        points[name] = [
            *p,
            (
                float(rng.uniform(-0.36, 0.36)) + cfg["angles"][which]
                if name == "box"
                else 0.0
            ),
        ]
    z = seed % 4
    lo, hi = [
        ([-0.96, -0.47], [-0.42, 0.42]),
        ([-1.73, -0.46], [-1.10, 0.54]),
        ([-0.33, 0.94], [0.53, 1.45]),
        ([-0.22, -2.73], [0.095, -1.17]),
    ][z]
    xy = rng.uniform(lo, hi)
    yaw = np.arctan2(-1.0 - xy[1], 1.0 - xy[0]) + rng.uniform(-0.61, 0.61)
    return np.r_[xy, yaw], points, source


def model(seed, moving=False, version=4):
    cfg = settings(seed)
    env = environment(seed)
    root = build()
    world = root.find("worldbody")
    clone(root, "A", env["C"] - TASK["table_A"][:2], "C")
    for name in ("A", "B"):
        shift(root, name, env[name] - TASK["table_" + name][:2])

    def shape(parent, kind, xyz, size, rgba, solid=False, **kw):
        E.SubElement(
            parent,
            "geom",
            type=kind,
            pos=fmt(xyz),
            size=fmt(size),
            rgba=rgba,
            contype=str(int(solid)),
            conaffinity=str(int(solid)),
            **kw
        )

    # A low fabric pouffe. Its two cushions and a contrasting cord move together.
    x, y = env["stool"]
    for z, r, h, color in [
        (0.025, 0.225, 0.024, ".21 .15 .09 1"),
        (0.217, 0.247, 0.171, ".46 .34 .245 1"),
        (0.39, 0.249, 0.005, ".81 .67 .48 1"),
        (0.438, 0.246, 0.043, ".62 .49 .37 1"),
    ]:
        shape(world, "cylinder", [x, y, z], [r, h], color, True)
    # A real keep-clear object occupies part of the front edge of the receiving table.
    previous = len(world)
    x, y = env["B"] + [env["lamp"], -0.158]
    shape(
        world,
        "cylinder",
        [x, y, 0.775],
        [0.052, 0.035],
        ".84 .805 .68 1",
        True,
        name="receiver_pot",
    )
    shape(world, "cylinder", [x, y, 0.810], [0.051, 0.004], ".20 .115 .066 1")
    for t in np.linspace(0, 2 * np.pi, 8, endpoint=False):
        shape(
            world,
            "ellipsoid",
            [x + 0.023 * np.cos(t), y + 0.023 * np.sin(t), 0.832],
            [0.031, 0.014, 0.011],
            ".18 .37 .17 1",
            euler=fmt([0.0, -0.45, t]),
        )
    for tab in "ABC":
        geoms = _parts(root, tab)
        if tab == "B":
            geoms.extend(list(world)[previous:])
        turn(geoms, env[tab], cfg["angles"][tab])
    for light in root.findall(".//light") + root.findall(".//headlight"):
        for key in ["diffuse", "ambient", "specular"]:
            if key in light.attrib:
                light.set(
                    key, fmt(np.fromstring(light.get(key), sep=" ") * cfg["light"])
                )
    if version == 4:
        E.SubElement(
            world.find(".//body[@name='pelvis']"),
            "site",
            name="pelvis_imu",
            pos="0.0762025 0.0000219914 -0.0884315",
            size=".002",
            rgba="0 0 0 0",
        )
        sensors = root.find("sensor")
        if sensors is None:
            sensors = E.SubElement(root, "sensor")
        for tag, key in [("gyro", "imu_gyro"), ("accelerometer", "imu_accel")]:
            E.SubElement(sensors, tag, name=key, site="pelvis_imu")
    # A powered-looking trolley on a passive, spring-centred rail. No controller
    # knows its phase. Prismatic dynamics drive the scanner test obstacle.
    rail = E.SubElement(
        world, "body", name="courier", pos=fmt([-0.32, env["rail"], 0.0])
    )
    E.SubElement(
        rail,
        "joint",
        name="sweep",
        type="slide",
        axis="1 0 0",
        stiffness=str(0.21 * cfg["speed_scale"] ** 2),
        damping=".004",
        limited="false",
    )
    E.SubElement(rail, "inertial", pos="0 0 .21", mass="6", diaginertia=".18 .18 .17")
    shape(
        rail,
        "cylinder",
        [0, 0, 0.235],
        [0.178, 0.194],
        ".025 .60 .615 1",
        True,
        name="courier_shell",
    )
    for z, r, h, c in [
        (0.041, 0.192, 0.032, ".052 .067 .082 1"),
        (0.09, 0.185, 0.012, ".87 .88 .88 1"),
        (0.422, 0.18, 0.016, ".035 .086 .10 1"),
        (0.45, 0.159, 0.016, ".92 .93 .89 1"),
        (0.482, 0.058, 0.022, ".027 .082 .088 1"),
    ]:
        shape(rail, "cylinder", [0, 0, z], [r, h], c, True)
    if moving:
        # An independent, damped sliding worktop carries loose objects by friction.
        parts = _parts(root, "C")
        cart = E.SubElement(
            world, "body", name="moving_counter", pos=fmt([*env["C"], 0.0])
        )
        E.SubElement(
            cart,
            "joint",
            name="drawer",
            type="slide",
            axis="1 0 0",
            limited="false",
            damping="2.0",
            stiffness="0",
        )
        E.SubElement(cart, "inertial", pos="0 0 .4", mass="12", diaginertia="2 2 2")
        for g in parts:
            world.remove(g)
            g.set("pos", fmt(np.fromstring(g.get("pos"), sep=" ") - [*env["C"], 0.0]))
            cart.append(g)
    return mj.MjModel.from_xml_string(E.tostring(root, encoding="unicode"))


def initialize(m, d, seed, moving=False):
    # Initial conditions. This runs exactly once before integration starts.
    phase = float(np.random.default_rng(seed + 93).uniform(-np.pi, np.pi))
    d.joint("sweep").qpos[0] = 1.20 * np.sin(phase)
    d.joint("sweep").qvel[0] = (
        1.20 * np.sqrt(0.21 / 6) * settings(seed)["speed_scale"] * np.cos(phase)
    )
    if moving:
        d.joint("drawer").qvel[0] = 0.047
    mj.mj_forward(m, d)
