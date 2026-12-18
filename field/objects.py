"""Extra household props, using the existing grasp-width and inertia families."""

from xml.etree import ElementTree as E
from unittest.mock import patch
from simulation.tabletop import build
from . import scene
from vision.yolo import NAMES

FAMILY = {"jam": "cup", "lemon": "apple"}
CLASSES = (*NAMES, *FAMILY)


def family(name):
    return FAMILY.get(name, name)


def catalogue(order):
    if (
        any(k not in CLASSES for k in order)
        or not order
        or len(set(map(family, order))) != len(order)
    ):
        raise ValueError(
            "Choose one instance per family. Lemon replaces apple and jam replaces cup."
        )
    return {family(name): name for name in order}


def build_props(order):
    xml = build()
    for variant in order:
        if variant not in FAMILY:
            continue
        body = xml.find(".//body[@name='" + family(variant) + "']")
        for g in list(body.findall("geom")):
            if not g.get("name", "").endswith("_collision"):
                body.remove(g)

        def detail(kind, size, pos, color):
            E.SubElement(
                body,
                "geom",
                type=kind,
                size=size,
                pos=pos,
                rgba=color + " 1",
                density="0",
                contype="0",
                conaffinity="0",
                group="1",
            )

        if variant == "jam":
            detail("cylinder", ".034 .044", "0 0 -.006", ".29 .014 .061")
            detail("cylinder", ".0342 .031", "0 0 -.006", ".94 .04 .40")
            detail("cylinder", ".032 .006", "0 0 .044", ".82 .045 .33")
            for h in ("-.036", ".024"):
                detail("cylinder", ".0344 .001", "0 0 " + h, ".97 .52 .71")
        else:
            detail("ellipsoid", ".034 .034 .029", "0 0 0", "1 .83 .028")
            for x in [".031", "-.031"]:
                detail("ellipsoid", ".004 .008 .008", x + " 0 0", "1 .79 .026")
    return xml


def model(seed, order):
    catalogue(order)
    with patch.object(scene, "build", lambda: build_props(order)):
        return scene.model(seed, version=4)
