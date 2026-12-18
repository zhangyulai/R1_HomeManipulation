"""Original 330 mL cola artwork and free-body can with a separate contact cylinder.

Generate by running python -m simulation.cola from the project root.
The mesh is stored in metres, and all parts share the same rigid transform.
"""

import xml.etree.ElementTree as ET
import math
import json

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scripts.safety import ROOT, inside

ASSETS = ROOT / "assets/objects/cola_can"
RADIUS, HEIGHT, MASS = 0.033, 0.115, 0.35


def path(file):
    return inside(ASSETS / file)


def paint():
    # Three panels around the can keep the hand-lettered mark visible when it rotates.
    W, H = 2160, 1120
    u, v = np.meshgrid(np.arange(W) / W, np.arange(H) / H)
    film = (
        0.96
        + 0.025 * np.cos(12 * np.pi * u + 0.18 * np.sin(v * 6))
        + 0.045 * np.sin(v * 4)
        - 0.09 * np.exp(-(((v - 0.93) / 0.06) ** 2))
    )
    rgb = np.dstack([208 * film + 14, 11 * film + 2.5, 21 * film + 4 + 11 * v**3])
    img = Image.fromarray(np.uint8(np.clip(rgb, 0, 255)))
    d = ImageDraw.Draw(img)
    cream = "#fff7e3"
    light = "#ffffff"
    shadow = "#940c24"
    gold = "#ffdb89"

    def wave(offset, depth, ink, phase=0):
        x = np.linspace(0, W, 800)
        y = (
            offset
            + 41 * np.sin(6 * np.pi * x / W + phase)
            + 16 * np.sin(12 * np.pi * x / W + 0.6 + phase)
        )
        bottom = y + depth * (1 + 0.55 * np.cos(6 * np.pi * x / W + phase))
        d.polygon(list(zip(x, y)) + list(zip(x[::-1], bottom[::-1])), ink)

    def letters(x, y, s, size, color, tracking=0, face="Sans-Bold"):
        font = ImageFont.truetype("/usr/share/fonts/truetype/dejavu/DejaVu" + face + ".ttf", size)
        start = x - (sum(font.getlength(c) for c in s) + tracking * (len(s) - 1)) / 2
        for c in s:
            d.text((start, y), c, font=font, fill=color, anchor="lm")
            start += font.getlength(c) + tracking

    def star(x, y, rad, color):
        d.polygon(
            [
                (
                    x + rad * (1 if i % 2 == 0 else 0.4) * math.sin(i * math.pi / 5),
                    y - rad * (1 if i % 2 == 0 else 0.4) * math.cos(i * math.pi / 5),
                )
                for i in range(10)
            ],
            color,
        )

    for y in [36, 1073]:
        d.rectangle((0, y, W, y + 6), gold)
        d.rectangle((0, y + 8, W, y + 10), shadow)
    wave(706, 112, "#f2392c")
    wave(737, 67, "#f57751")
    wave(742, 51, light)
    wave(724, 6, cream)
    wave(810, 7, gold, 0.72)
    for panel in range(3):
        x = 360 + 720 * panel
        letters(x, 102, "S P A R K L I N G", 23, cream, 5)
        for i in range(-1, 2):
            star(x + i * 60, 174 + abs(i) * 7, 22 if not i else 13, gold)
        d.line((x - 200, 182, x - 102, 182), fill=gold, width=3)
        d.line((x + 102, 182, x + 200, 182), fill=gold, width=3)
        letters(x, 901, "CLASSIC", 46, cream, 9)
        letters(x, 965, "330 mL", 34, light, 3)
        letters(x, 1021, "ORIGINAL  TASTE", 18, gold, 5)

        # Draw an expressive script with smooth cubic curves and varying stroke width.
        def ink(coords, width, color, dx, dy):
            pieces = []
            points = np.array(coords, float)
            for i in range(0, len(points) - 1, 3):
                p0, p1, p2, p3 = points[i : i + 4]
                t = np.linspace(0, 1, 54)[:, None]
                pieces.extend(
                    (1 - t) ** 3 * p0
                    + 3 * t * (1 - t) ** 2 * p1
                    + 3 * t**2 * (1 - t) * p2
                    + t**3 * p3
                )
            pp = np.array(pieces)
            radius = np.interp(np.linspace(0, 1, len(pp)), np.linspace(0, 1, len(width)), width) / 2
            xx = x + (pp[:, 0] - 304) * 1.04 + dx
            yy = pp[:, 1] * 1.13 + 242 - 0.18 * (pp[:, 0] - 304) + dy
            for a, b, r in zip(xx, yy, radius):
                d.ellipse((a - r, b - r, a + r, b + r), color)

        strokes = [
            (
                [
                    (189, 129),
                    (257, 89),
                    (236, 0),
                    (154, 26),
                    (81, 50),
                    (4, 214),
                    (37, 264),
                    (87, 339),
                    (180, 238),
                    (204, 200),
                ],
                [14, 29, 20, 28, 61, 64, 24, 15],
            ),
            (
                [
                    (303, 144),
                    (248, 109),
                    (170, 230),
                    (211, 264),
                    (247, 296),
                    (313, 221),
                    (308, 162),
                    (302, 133),
                    (266, 162),
                    (290, 187),
                    (332, 217),
                    (425, 94),
                    (427, 53),
                    (429, 20),
                    (399, 27),
                    (376, 72),
                    (333, 148),
                    (303, 275),
                    (361, 263),
                    (390, 255),
                    (417, 209),
                    (434, 186),
                ],
                [21, 49, 46, 20, 30, 15, 18, 13, 21, 45, 50, 14, 15],
            ),
            (
                [(521, 151), (472, 93), (383, 237), (426, 264), (470, 291), (515, 190), (532, 145)],
                [16, 29, 48, 47, 19, 17],
            ),
            (
                [
                    (542, 136),
                    (535, 159),
                    (486, 259),
                    (521, 263),
                    (548, 270),
                    (577, 228),
                    (585, 210),
                ],
                [37, 47, 44, 20, 14],
            ),
            (
                [(63, 337), (187, 249), (368, 326), (524, 314), (579, 310), (575, 282), (590, 280)],
                [4, 28, 21, 11, 4],
            ),
        ]
        for dx, dy, color in [(5, 9, shadow), (0, 0, light)]:
            for coords, width in strokes:
                ink(coords, width, color, dx, dy)
    img.save(path("cola.png"))


def write_mesh(name, verts, faces, uv=None):
    data = ["# Original geometry, metres"]
    data.extend("v %.9f %.9f %.9f" % tuple(p) for p in verts)
    if uv is not None:
        data.extend("vt %.8f %.8f" % tuple(t) for t in uv)
    for tri in faces:
        data.append("f " + " ".join(f"{i+1}/{i+1}" if uv is not None else str(i + 1) for i in tri))
    path(name + ".obj").write_text("\n".join(data) + "\n")


def lathe(name, profile, wrap=False, n=96):
    v, uv, f = [], [], []
    m = n + 1 if wrap else n
    for j, (radius, z) in enumerate(profile):
        for i in range(m):
            a = 2 * np.pi * i / n - np.pi * 5 / 6
            v.append((radius * np.cos(a) * 1e-3, radius * np.sin(a) * 1e-3, z * 1e-3))
            uv.append((i / n, (z + 54.5) / 109))
            if j:
                x = (j - 1) * m + i
                if i < n:
                    y = (j - 1) * m + (i + 1) % m
                    f.extend([(x, y, y + m), (y + m, x + m, x)])
    if wrap:
        for off, step in [(0, -1), ((len(profile) - 1) * m, 1)]:
            for k in range(1, n - 1):
                tri = (off, off + k, off + k + 1)
                f.append(tri if step == 1 else tri[::-1])
    else:
        off = (len(profile) - 1) * m
        for i in range(n):
            j = (i + 1) % m
            f.extend([(i + off, j + off, j), (j, i, i + off)])
    write_mesh(name, v, f, uv if wrap else None)


def pull_tab():
    # Rounded metal ring above the recessed lid, with a true central aperture.
    verts, faces = [], []
    n = 56
    for rx, ry, z in [
        (8.0, 12.0, 55.15),
        (8.2, 12.2, 55.55),
        (7.8, 11.8, 55.95),
        (4.9, 7.5, 55.95),
        (4.5, 7.1, 55.6),
        (4.8, 7.4, 55.15),
    ]:
        for i in range(n):
            a = 2 * math.pi * i / n
            verts.append((rx * math.cos(a) * 0.001, (0.001 * (8.8 + ry * math.sin(a))), z * 0.001))
    for j in range(6):
        for i in range(n):
            x = j * n + i
            y = j * n + (i + 1) % n
            z = (y + n) % len(verts)
            w = (x + n) % len(verts)
            faces.extend([(x, y, z), (x, z, w)])
    write_mesh("tab", verts, faces)


def prepare():
    paint()
    lathe(
        "body",
        [
            (27.5, -54.5),
            (28.6, -54),
            (31.3, -52.7),
            (32.5, -51.8),
            (32.9, -50.6),
            (33.0, -49.5),
            (33.0, 47.8),
            (32.8, 49.2),
            (32.2, 50.3),
            (30.2, 52.2),
            (28.0, 53.8),
            (27.4, 54.5),
        ],
        True,
    )
    lathe(
        "lip",
        [
            (27.2, 53.8),
            (28.2, 54.45),
            (28.3, 56.4),
            (28.1, 57.1),
            (27.5, 57.5),
            (26.45, 57.5),
            (25.95, 57.1),
            (25.7, 55.1),
            (25.0, 54.3),
            (23.7, 54.2),
            (23.7, 53.6),
        ],
    )
    lathe(
        "heel",
        [
            (25.5, -57.5),
            (26.8, -57.5),
            (27.45, -57.2),
            (28.0, -55.5),
            (28.7, -53.9),
            (23.4, -53.9),
            (24.8, -57.1),
        ],
    )
    pull_tab()


def add_can(root, mass=MASS):
    """Add a single free body with a single cylindrical collision geom."""
    if not all(
        path(f).is_file() for f in ("cola.png", "body.obj", "lip.obj", "heel.obj", "tab.obj")
    ):
        prepare()
    asset = root.find("asset")
    if asset is None:
        asset = ET.SubElement(root, "asset")
    for name in ("body", "lip", "heel", "tab"):
        ET.SubElement(asset, "mesh", name="cola_" + name, file=str(path(name + ".obj")))
    ET.SubElement(asset, "texture", name="cola_art", type="2d", file=str(path("cola.png")))
    ET.SubElement(
        asset, "material", name="cola_wrap", texture="cola_art", specular=".38", shininess=".55"
    )
    ET.SubElement(
        asset,
        "material",
        name="cola_chrome",
        rgba=".78 .815 .845 1",
        specular=".96",
        shininess=".48",
    )
    ET.SubElement(
        asset, "material", name="cola_cap", rgba=".52 .56 .60 1", specular=".72", shininess=".35"
    )
    ET.SubElement(
        asset, "material", name="cola_score", rgba=".24 .26 .28 1", specular=".65", shininess=".26"
    )
    b = ET.SubElement(root.find("worldbody"), "body", name="can", pos=".42 -.20 .79755")
    ET.SubElement(b, "freejoint", name="can_free")
    transverse = mass * (3 * RADIUS**2 + HEIGHT**2) / 12
    axial = mass * RADIUS**2 / 2
    ET.SubElement(
        b, "inertial", mass=str(mass), pos="0 0 0", diaginertia=f"{transverse} {transverse} {axial}"
    )
    ET.SubElement(
        b,
        "geom",
        name="can_collision",
        type="cylinder",
        size=".033 .0575",
        group="3",
        rgba="0 0 0 0",
        condim="4",
        friction=".82 .002 .0003",
        priority="1",
        solref=".005 1",
        solimp=".96 .995 .0005",
    )

    def visual(material, **kwargs):
        ET.SubElement(
            b,
            "geom",
            group="1",
            contype="0",
            conaffinity="0",
            density="0",
            material="cola_" + material,
            **kwargs,
        )

    for part in ("body", "lip", "heel", "tab"):
        visual("wrap" if part == "body" else "chrome", type="mesh", mesh="cola_" + part)
    visual("cap", type="cylinder", size=".026 .00048", pos="0 0 .05417")
    visual("cap", type="cylinder", size=".025 .00026", pos="0 0 -.055")
    visual("score", type="ellipsoid", pos="0 -.0115 .05462", size=".0096 .0109 .00019")
    visual("cap", type="ellipsoid", pos="0 -.0115 .05486", size=".009 .0103 .0002")
    visual("chrome", type="box", pos="0 -.0027 .05541", size=".005 .0049 .00027")
    visual("chrome", type="cylinder", pos="0 0 .0558", size=".002 .00043")
    return b


def validate():
    """Fixture-only tests. Initialize qpos and qvel once per independent case."""
    import mujoco as mj

    root = ET.fromstring("""
    <mujoco>
      <option cone="elliptic" impratio="30" timestep=".002" integrator="implicitfast"/>
      <statistic extent=".65" meansize=".02" center=".42 -.2 .8"/>
      <visual>
        <global offwidth="1440" offheight="900"/>
        <quality offsamples="4" shadowsize="2048"/>
        <map znear=".004" zfar="8" shadowscale="1.3" shadowclip="2"/>
        <headlight diffuse=".4 .4 .4" specular=".12 .12 .12" ambient=".4 .4 .4"/>
      </visual>
      <asset>
        <texture type="skybox" builtin="gradient" rgb1=".64 .76 .8" rgb2=".95 .93 .91" width="256" height="1536"/>
      </asset>
      <worldbody>
        <light pos=".95 -.7 2" dir="-.5 .5 -1" type="directional" diffuse=".64 .58 .51" specular=".65 .59 .57"/>
        <light pos=".15 .3 1.2" dir=".5 -.5 -.7" type="directional" diffuse=".34 .37 .44" castshadow="false"/>
        <geom name="table_A" type="box" pos=".66 0 .718" size=".35 .6 .022" friction=".83 .006 .0002" solref=".006 1" solimp=".95 .995 .0006" rgba=".74 .65 .54 1"/>
        <geom name="floor" type="plane" size="2 2 .1" rgba=".32 .47 .50 1"/>
      </worldbody></mujoco>
    """)
    add_can(root)
    m = mj.MjModel.from_xml_string(ET.tostring(root, encoding="unicode"))
    assert m.nq == 7 and m.nv == 6 and not m.nu and not m.neq and m.body("can").parentid[0] == 0
    assert np.count_nonzero(m.geom_contype[m.geom_bodyid == m.body("can").id]) == 1
    assert m.body_mass[1] == MASS
    report = {
        "mass_kg": MASS,
        "gravity_m_s2": m.opt.gravity.tolist(),
        "inertia_kg_m2": m.body_inertia[1].tolist(),
        "timestep": m.opt.timestep,
        "collision_geoms": 1,
        "visual_geoms": m.ngeom - 3,
        "cases": {},
    }
    for name in ["stand", "fall", "slide", "tip", "roll", "edge"]:
        d = mj.MjData(m)
        if name == "fall":
            d.qpos[2] += 0.15
        if name == "slide":
            d.qvel[0] = 0.35
        if name == "tip":
            d.qpos[3:7] = [np.cos(0.45), 0, np.sin(0.45), 0]
            d.qpos[2] = 0.807
        if name == "roll":
            d.qpos[3:7] = [2**-0.5, -(2**-0.5), 0, 0]
            d.qpos[2] = 0.7732
            d.qvel[0] = 0.3
            d.qvel[5] = 0.30 / 0.033
        if name == "edge":
            d.qvel[0] = -1.75
        row = {
            "initial_position": d.qpos[:3].tolist(),
            "initial_quaternion": d.qpos[3:].tolist(),
            "initial_velocity": d.qvel.tolist(),
        }
        for i in range(1000 if name != "roll" else 250):
            mj.mj_step(m, d)
            if i == 49 and name == "fall":
                row["vz_0.1s"] = float(d.qvel[2])
                assert abs(d.qvel[2] + 0.981) < 1e-6 and d.ncon == 0
            if i == 4 and name == "slide":
                row["vx_0.01s"] = float(d.qvel[0])
                assert 0 < d.qvel[0] < 0.35
            if np.any(d.warning.number) or np.any(d.xfrc_applied) or np.any(d.qfrc_applied):
                raise RuntimeError("Numerical instability or nonzero direct external force")
        contact = sorted({m.geom(int(g)).name for c in d.contact for g in c.geom})
        row.update(
            time_s=d.time,
            end_position=d.qpos[:3].tolist(),
            end_velocity=d.qvel.tolist(),
            inclination_deg=float(np.degrees(np.arccos(np.clip(d.xmat[1, 8], -1, 1)))),
            contacts=contact,
        )
        if name in ("stand", "fall"):
            assert (
                "table_A" in contact
                and abs(d.qpos[2] - 0.7975) < 0.0001
                and row["inclination_deg"] < 0.3
            )
        elif name == "tip":
            assert abs(d.xmat[1, 8]) < 0.05 and "table_A" in contact
        elif name == "roll":
            assert d.qpos[0] > 0.55 and abs(d.qvel[0] - RADIUS * d.qvel[5]) < 0.002
        elif name == "edge":
            assert "floor" in contact and d.qpos[2] < 0.06
        report["cases"][name] = row
        if name == "stand":
            cam = mj.MjvCamera()
            mj.mjv_defaultCamera(cam)
            cam.lookat[:] = d.body("can").xpos
            cam.azimuth = 72
            cam.elevation = -33
            cam.distance = 0.21
            with mj.Renderer(m, width=1440, height=900) as render:
                render.update_scene(d, camera=cam)
                frame = Image.fromarray(render.render())
                frame.save(inside("outputs/images/cola_detail.png"))
                frame.resize((720, 450), Image.Resampling.LANCZOS).save(path("preview.png"))
    inside("outputs/reports/cola.json").write_text(json.dumps(report, indent=2))
    print("Validated", list(report["cases"]))


if __name__ == "__main__":
    prepare()
    validate()
