"""Five tabletop targets. Cartesian dimensions in metres and masses in kilograms."""

from xml.etree import ElementTree as ET
import mujoco as mj
from scripts.safety import inside
from simulation import scene_builder

# Radius (box half-width), height, mass. Body origins are the grasp centres.
SPECS = {
    "can": (0.033, 0.115, 0.35),
    "bottle": (0.031, 0.148, 0.25),
    "cup": (0.034, 0.100, 0.19),
    "apple": (0.034, 0.058, 0.14),
    "box": (0.030, 0.112, 0.20),
}
DEFAULT_XY = {
    "can": (0.42, -0.20),
    "bottle": (0.70, 0.21),
    "cup": (0.48, 0.19),
    "apple": (0.69, -0.10),
    "box": (0.63, -0.36),
}


def appearance(asset, b, name):
    """Render surfaces are massless. Collision remains a single conservative primitive."""

    def detail(color, kind, **kw):
        ET.SubElement(
            b,
            "geom",
            group="1",
            contype="0",
            conaffinity="0",
            density="0",
            rgba=color + " 1",
            type=kind,
            **kw,
        )

    def wrapped(part, spec, paint=None):
        label = "pantry_" + part
        path = "assets/objects/tabletop/" + part
        ET.SubElement(asset, "mesh", name=label, file=str(inside(path + ".obj")))
        if paint:
            surface = dict(rgba=paint + " 1")
        else:
            ET.SubElement(asset, "texture", type="2d", name=label, file=str(inside(path + ".png")))
            surface = dict(texture=label)
        ET.SubElement(asset, "material", name=label, specular=str(spec), shininess=".47", **surface)
        ET.SubElement(
            b,
            "geom",
            group="1",
            contype="0",
            conaffinity="0",
            density="0",
            type="mesh",
            mesh=label,
            material=label,
        )

    if name == "bottle":
        wrapped("bottle", 0.38)
        wrapped("cap", 0.20, ".11 .53 .96")
    elif name == "cup":
        wrapped("cup", 0.24)
        wrapped("coffee", 0.12)
    elif name == "apple":
        wrapped("apple", 0.23)
        detail(".26 .135 .035", "capsule", size=".0016", fromto="0 0 .02 -.004 0 .039")
        detail(
            ".13 .52 .048",
            "ellipsoid",
            size=".014 .006 .001",
            pos=".010 0 .036",
            euler=".31 -.22 .29",
        )
        detail(".36 .71 .08", "capsule", size=".00031", fromto="-.002 -.003 .034 .022 .003 .040")
    else:
        wrapped("box", 0.06)
        detail(".57 .203 .804", "box", size=".030 .030 .00025", pos="0 0 .05580")
        for x, y in [(0, 0.0174), (0.0174, 0)]:
            detail(
                ".96 .758 .36",
                "box",
                size=(".030 .00371 .00012" if x == 0 else ".00371 .030 .00013"),
                pos=f"{x} {y} .0561",
            )


def build():
    root = scene_builder.build(full=True)
    world = root.find("worldbody")
    # Remove just the decorative dishes and tumbler on A from this in-memory
    # scene. Otherwise randomized free objects could overlap these visual props.
    for geom in world.findall("geom[@type='cylinder'][@contype='0'][@conaffinity='0']"):
        xy = tuple(map(float, geom.get("pos", "").split()[:2]))
        if xy in ((0.792, 0.366), (0.859, 0.155)):
            world.remove(geom)
    original = world.find("body[@name='can']/geom[@name='can_collision']")
    for name, (r, h, mass) in list(SPECS.items())[1:]:
        x, y = DEFAULT_XY[name]
        b = ET.SubElement(world, "body", name=name, pos=f"{x} {y} {.74005+h/2}")
        ET.SubElement(b, "freejoint", name=name + "_free")
        box = name == "box"
        cross = mass * ((4 if box else 3) * r**2 + h**2) / 12
        axis = mass * r**2 * (2 / 3 if box else 0.5)
        ET.SubElement(
            b, "inertial", mass=str(mass), pos="0 0 0", diaginertia=f"{cross} {cross} {axis}"
        )
        ET.SubElement(
            b,
            "geom",
            dict(
                original.attrib,
                name=name + "_collision",
                type="box" if box else "cylinder",
                size=f"{r} {r} {h/2}" if box else f"{r} {h/2}",
            ),
        )
        appearance(root.find("asset"), b, name)
    return root


def model():
    return mj.MjModel.from_xml_string(ET.tostring(build(), encoding="unicode"))
