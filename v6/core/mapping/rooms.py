"""Five room plans assembled from the original residential geometry.

The mutable objects are XML elements local to this compilation. A furniture
move acts on the collision proxies, all visible parts, and the small objects
standing on that furniture. No transforms depend on the robot's trajectory.
"""

from dataclasses import dataclass
from types import SimpleNamespace
from unittest.mock import patch
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from field import scene
from simulation.house import fmt
from v41 import objects


@dataclass(frozen=True)
class Plan:
    name: str
    # x, y in metres, counterclockwise degrees relative to the original fixture.
    dining: tuple
    kitchen: tuple
    tv: tuple
    sofa: tuple
    coffee: tuple
    armchair: tuple
    rug: tuple
    plant: tuple
    study: tuple
    # Centre, length along wall, angle, height, material.
    walls: tuple = ()


PLANS = (
    Plan(
        "开放式客餐厅",
        (-2.25, -2.12, 0),
        (2.82, 0.03, 0),
        (3.66, 2.24, 0),
        (3.03, 5.67, 0),
        (3.09, 4.1, 0),
        (1.71, 4.12, 2),
        (2.98, 4.31, 0),
        (4.56, 3.12, 0),
        (-3.59, 5.68, 0),
    ),
    Plan(
        "半岛厨房与侧餐厅",
        (-2.8, -2.09, 90),
        (3.13, -0.52, 90),
        (3.66, 2.24, 0),
        (2.94, 5.76, 0),
        (2.55, 4.12, 0),
        (4.14, 4.13, 178),
        (2.91, 4.4, 0),
        (4.57, 3.07, 0),
        (-3.05, 5.42, -90),
        ((2.12, -2.78, 1.44, 90, 2.45, "sage"), (-2.62, -0.64, 0.44, 0, 3.2, "plaster")),
    ),
    Plan(
        "书房回廊与侧厅",
        (-2.41, -2.08, -6),
        (2.86, 0.42, 0),
        (1.46, 4.31, -90),
        (4.16, 4.67, -90),
        (2.87, 4.31, -90),
        (2.76, 5.85, -90),
        (3.18, 4.48, -90),
        (4.54, 2.77, 0),
        (-3.62, 5.89, 0),
        (
            (-2.65, -0.64, 0.38, 0, 3.2, "plaster"),
            (-2.52, -0.325, 0.51, 90, 2.4, "walnut"),
            (3.78, 2.235, 2.44, 0, 1.32, "oak"),
        ),
    ),
    Plan(
        "东向横厅与早餐吧",
        (-2.22, -2.1, 6),
        (3.13, 1.16, 90),
        (4.89, 4.58, 90),
        (1.95, 4.53, 90),
        (3.33, 4.42, 90),
        (3.74, 5.87, -109),
        (3.07, 4.49, 90),
        (3.78, 2.86, 0),
        (-4.04, 5.41, 90),
        ((3.42, 2.235, 3.16, 0, 1.22, "sage"), (2.12, -2.87, 1.26, 90, 1.46, "walnut")),
    ),
    Plan(
        "北向起居室与斜岛厨房",
        (-2.63, -2.1, 90),
        (2.90, -0.16, 10),
        (2.90, 6.16, 180),
        (3.07, 3.17, 180),
        (3.29, 4.64, 180),
        (1.81, 4.54, 5),
        (3.01, 4.39, 180),
        (4.59, 5.08, 0),
        (-3.58, 5.54, 0),
        (
            (2.08, -2.62, 1.76, 90, 2.88, "clay"),
            (3.78, 2.235, 2.44, 0, 1.10, "walnut"),
            (-2.57, -0.64, 0.54, 0, 2.4, "oak"),
        ),
    ),
)


def layout_name(seed):
    return PLANS[seed % 5].name


def _point(geom):
    return np.fromstring(geom.get("pos", ""), sep=" ")


def _move(nodes, pivot, pose):
    x, y, degrees = pose
    a = np.deg2rad(degrees)
    c, s = np.cos(a), np.sin(a)
    R = np.array([[c, -s], [s, c]])
    translation = np.array([x, y]) - R @ pivot
    q = np.array([np.cos(a / 2), 0.0, 0.0, np.sin(a / 2)])

    def position(p):
        p[:2] = R @ p[:2] + translation
        return p

    for elem in nodes:
        if "fromto" in elem.attrib:
            p = np.fromstring(elem.get("fromto"), sep=" ").reshape(2, 3)
            elem.set("fromto", fmt(np.concatenate([position(end) for end in p])))
            continue
        elem.set("pos", fmt(position(_point(elem))))
        if elem.tag == "light":
            continue
        if any(k in elem.attrib for k in ("euler", "axisangle", "xyaxes", "zaxis")):
            raise ValueError("Unexpected fixture orientation encoding")
        old = np.fromstring(elem.get("quat", "1 0 0 0"), sep=" ")
        new = np.empty(4)
        mj.mju_mulQuat(new, q, old)
        elem.set("quat", fmt(new))


def _partition(world, number, wall):
    """A solid panel with a visible timber cap and brass inlay on both faces."""
    x, y, length, angle, height, paint = wall
    a = np.deg2rad(angle)

    def block(tag, dx, dy, z, w, b, h, material, solid=False):
        ET.SubElement(
            world,
            "geom",
            name=f"v5_divider_{number}_{tag}",
            type="box",
            pos=fmt([x + dx * np.cos(a) - dy * np.sin(a), y + dx * np.sin(a) + dy * np.cos(a), z]),
            size=fmt([w / 2, b / 2, h / 2]),
            quat=fmt([np.cos(a / 2), 0, 0, np.sin(a / 2)]),
            group="2",
            material="home_" + material,
            contype=str(int(solid)),
            conaffinity=str(int(solid)),
        )

    block("wall", 0, 0, height / 2, length, 0.12, height, paint, True)
    for j, sign in enumerate((-1, 1)):
        block(f"rail{j}", 0, sign * 0.061, height - 0.031, length, 0.003, 0.059, "maple")
        block(f"base{j}", 0, sign * 0.061, 0.043, length, 0.003, 0.086, "walnut")
        for k in range(3):
            block(
                f"detail{j}_{k}",
                -0.5 * length + 0.04 + k * 0.032,
                sign * 0.061,
                height / 2,
                0.012,
                0.003,
                height - 0.18,
                "brass" if k == 1 else "maple",
            )


def arrange(root, seed):
    world = root.find("worldbody")
    plan = PLANS[seed % 5]
    nodes = list(world)
    named = {e.get("name"): e for e in nodes if e.get("name")}

    # Use semantic landmarks in the generated apartment, never geom IDs.
    # This keeps all drapery, tabletop decoration and injected objects separate.
    def marker(mat, x=None, y=None, z=None):
        choices = []
        for i, g in enumerate(nodes):
            if g.get("material") != "home_" + mat:
                continue
            p = _point(g)
            if len(p) == 3 and all(
                t is None or abs(p[j] - t) < 0.002 for j, t in enumerate((x, y, z))
            ):
                choices.append(i)
        if len(choices) != 1:
            raise ValueError(f"Ambiguous room anchor: {mat}, {x}, {y}, {z}")
        return choices[0]

    island = marker("oak", 2.94, -0.04, 0.45)
    artwork = marker("brown", 2.48, -3.476, 1.58)
    dining = marker("oak", -1.95, -2.1, 0.731)
    print_frame = marker("brown", -1.95, -3.476, 1.65)
    rug = marker("rug", 2.8, 4.19, 0.008)
    sofa = marker("walnut", 2.95, 5.58, 0.122)
    coffee = marker("piece_coffee_table_0")
    chair = marker("piece_armchair_0")
    fern = marker("piece_plant_b_0")
    fig = marker("piece_plant_a_0", -1.896, 4.922)
    tv = marker("piece_console_0", 3.25, 2.38)
    painting = marker("brown", 4.976, 4.69, 1.69)
    desk = marker("oak", -3.59, 5.68, 0.732)
    books = marker("walnut", -2.28, 2.99, 1.149)
    wall = marker("plaster", 3.66, 2.14, 1.6)
    base = marker("trim", 3.66, 2.14, 0.046)
    table = [
        g
        for n, g in named.items()
        if n == "home_dining" or n.startswith(("home_dining_leg", "home_chair"))
    ]

    _move(
        nodes[island:artwork] + [named["home_island"], named["home_spot1"]],
        (2.94, -0.04),
        plan.kitchen,
    )
    _move(nodes[dining:print_frame] + table + [named["home_spot0"]], (-1.95, -2.1), plan.dining)
    _move(nodes[rug:sofa] + [named["home_spot3"]], (2.8, 4.19), plan.rug)
    _move(nodes[sofa:coffee] + [named["home_sofa"]], (2.95, 5.58), plan.sofa)
    _move(nodes[coffee:chair] + [named["home_coffee"]], (2.82, 4.16), plan.coffee)
    _move(nodes[chair:fern] + [named["home_armchair"]], (1.43, 4.17), plan.armchair)
    _move(nodes[fern:fig] + [named["home_plant_r"]], (4.55, 3.12), plan.plant)
    _move(
        nodes[tv:painting] + [nodes[wall], nodes[base], named["home_tv_wall"], named["home_tv"]],
        (3.66, 2.14),
        plan.tv,
    )
    _move(
        nodes[desk:books] + [named["home_study_table"], named["home_study_chair"]],
        (-3.59, 5.68),
        plan.study,
    )

    if plan.tv[2] == 90:
        # The east feature wall is occupied by the screen in this layout.
        for g in nodes[painting:desk]:
            world.remove(g)
    for i, partition in enumerate(plan.walls):
        _partition(world, i, partition)


def model(seed, order, transform=None):
    """Assemble the V4.1 scene, then call transform(root) once just before compilation."""

    def compile_mjcf(xml):
        root = ET.fromstring(xml)
        arrange(root, seed)
        if transform is not None:
            transform(root)
        return mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))

    delegate = SimpleNamespace(MjModel=SimpleNamespace(from_xml_string=compile_mjcf))
    with patch.object(scene, "mj", delegate):
        return objects.model(seed, order)
