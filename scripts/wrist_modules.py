"""Rigid camera modules. Coordinates below are in mm in the Dex1 base or optical frame."""

import xml.etree.ElementTree as ET
import numpy as np

# MuJoCo looks down local -Z. Camera, bezel and lens share one MJCF frame.
# Both Dex1 bases have +X along the fingers and +Z on top of the housing.
# Centre the module on each base. Mirror the face details across the midline.
MOUNT = ([49, 0, 71], "0 -1 0 .73 0 .68", 87, [42, 0, 31])
FINISH = {
    "shell": ".71 .75 .8",
    "edge": ".37 .42 .48",
    "mount": ".21 .24 .28",
    "black": ".049 .061 .077",
    "glass": ".045 .14 .235",
    "pupil": ".009 .025 .043",
    "led": ".1 .93 .70",
    "glint": ".32 .70 .93",
}


def mm(v):
    return " ".join(f"{x * .001:.10g}" for x in v)


def assets(root, store):
    import trimesh
    from itertools import product

    asset = root.find("asset")
    for name, color in FINISH.items():
        glass = name in ("glass", "pupil", "glint")
        ET.SubElement(
            asset,
            "material",
            name="optics_" + name,
            rgba=color + " 1",
            specular=".8" if glass else ".34",
            shininess=".65" if glass else ".32",
            emission=".52" if name == "led" else "0",
        )
    # Rounded die-cast case and recessed face. Keep a small fillet on every edge.
    sphere = trimesh.creation.icosphere(subdivisions=2).vertices
    for name, half, radius in (("case", (20, 11, 8), 3.5), ("bezel", (18.8, 9.8, 2.2), 2.1)):
        cloud = np.concatenate(
            [
                (np.array(half) - radius) * sign + radius * sphere
                for sign in product((-1, 1), repeat=3)
            ]
        )
        solid = trimesh.convex.convex_hull(cloud * 0.001)
        filename = "wrist_" + name + ".STL"
        store("assets/robots/r1/meshes/" + filename, solid.export(file_type="stl"))
        ET.SubElement(asset, "mesh", name="optics_" + name, file=filename)


def attach(base, side):
    center, axes, fovy, foot = MOUNT
    hand = {"right": 1, "left": -1}[side]
    prefix = side + "_optics_"

    def part(parent, name, color, pos, size=None, geom="box", **kwargs):
        if size is not None:
            kwargs["size"] = mm(size)
        return ET.SubElement(
            parent,
            "geom",
            name=prefix + name,
            type=geom,
            pos=mm(pos),
            material="optics_" + color,
            group="1",
            density="0",
            contype="0",
            conaffinity="0",
            **kwargs,
        )

    # Support on the wrist housing, independent of the sliding fingers.
    a = np.array(foot, dtype=float)
    x, y = np.fromstring(axes, sep=" ").reshape(2, 3)
    x /= np.linalg.norm(x)
    z = np.cross(x, y)
    z /= np.linalg.norm(z)
    joint = [0, -5.8, 21.5]
    b = center + np.column_stack((x, np.cross(z, x), z)) @ joint
    part(base, "foot", "mount", a, [7.0, 12, 3.6])
    part(base, "shoe", "edge", a + [0, 0, 3.6], [6.5, 11, 1.25])
    for i, y in enumerate([-8.8, 8.8]):
        part(base, "bolt" + str(i), "black", a + [0, y, 5], [1.45, 0.75], "cylinder")
    length = np.linalg.norm(b - a)
    part(base, "strut", "mount", (a + b) / 2, [4.3, 6.0, length / 2], zaxis=mm(b - a))
    optical = ET.SubElement(base, "frame", name=prefix + "frame", pos=mm(center), xyaxes=axes)
    ET.SubElement(optical, "camera", name=side + "_wrist_camera", mode="fixed", fovy=str(fovy))
    part(optical, "pivot", "mount", joint, [5.7, 9.2], "cylinder", zaxis="1 0 0")
    part(optical, "axle", "black", joint, [3.4, 9.5], "cylinder", zaxis="1 0 0")
    part(optical, "pin", "edge", joint, [1.95, 9.8], "cylinder", zaxis="1 0 0")
    part(optical, "hex", "black", joint, [0.86, 10], "cylinder", zaxis="1 0 0")
    for i in (-1, 1):
        part(optical, "fastener" + str(i), "mount", [i * 15.1, 5.8, 21], [1.03, 0.23], "cylinder")
    part(optical, "indicator", "led", [0, 4.5, 21], [2.9, 0.62, 0.2])
    part(optical, "housing", "shell", [0, 0, 13], geom="mesh", mesh="optics_case")
    part(optical, "window", "black", [0, 0, 5.55], geom="mesh", mesh="optics_bezel")
    # Optical centre at the exit face of the glass. The housing lies behind it.
    for i, x in enumerate((0, -12, 12)):
        radius = 5.95 if i == 0 else 3.15
        part(optical, f"ring{i}", "edge", [x, 0, 3.4], [radius, 1.25], "cylinder")
        part(optical, f"barrel{i}", "pupil", [x, 0, 2.25], [radius * 0.85, 0.93], "cylinder")
        part(
            optical,
            f"lens{i}",
            "glass",
            [x, 0, 1.4],
            [radius * 0.67, radius * 0.67, 1.4],
            "ellipsoid",
        )
        part(
            optical,
            f"iris{i}",
            "pupil",
            [x, 0, 0.49],
            [radius * 0.38, radius * 0.38, 0.435],
            "ellipsoid",
        )
        part(
            optical,
            f"reflex{i}",
            "glint",
            [x - hand * radius * 0.28, radius * 0.31, 0.17],
            [0.135 * radius, 0.082 * radius, 0.12],
            "ellipsoid",
        )
    part(optical, "status", "led", [-14.7 * hand, 5.7, 3.25], [1.05, 0.36], "cylinder")
    for i in range(4):
        part(optical, "vent" + str(i), "mount", [-3 + i * 2, 10.96, 13], [0.43, 0.11, 3.25])
