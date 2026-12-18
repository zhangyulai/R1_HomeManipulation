"""V4.1 household variants with unchanged V4 collision, mass and reach families."""

from unittest.mock import patch
from xml.etree import ElementTree as ET

import cv2
import numpy as np

from field import objects as legacy
from field import perception, scene
from field.perception import local_frame
from simulation.tabletop import SPECS
from vision.detector import NotFound
from vision.yolo import iou
from whole_table.survey import _box, _circle, _clusters

NEW = dict(tea="can", shampoo="bottle", honey="cup", plum="apple", milk="box")
FAMILY = {**legacy.FAMILY, **NEW}
CLASSES = (*legacy.CLASSES, *NEW)
WORDS = {
    "茶叶罐": "tea",
    "茶罐": "tea",
    "洗发水": "shampoo",
    "洗发露": "shampoo",
    "蜂蜜罐": "honey",
    "蜂蜜": "honey",
    "李子": "plum",
    "紫李": "plum",
    "牛奶盒": "milk",
    "牛奶": "milk",
}
LABELS = dict(
    tea=("Tea tin", "#14c4b0"),
    shampoo=("Shampoo", "#f067db"),
    honey=("Honey jar", "#ffa81b"),
    plum=("Plum", "#7e61ec"),
    milk=("Milk carton", "#37c880"),
)


def family(name):
    return FAMILY.get(name, name)


def catalogue(order):
    if (
        not order
        or any(k not in CLASSES for k in order)
        or len(set(map(family, order))) != len(order)
    ):
        raise ValueError("Choose at most one object from each collision family.")
    return {family(label): label for label in order}


def _surface(body, label):
    """Build a millimetre-scale shell. The original inertial and collider stay intact."""
    for geom in list(body.findall("geom")):
        if not geom.get("name", "").endswith("_collision"):
            body.remove(geom)

    def mm(v):
        return " ".join(f"{x*.001:.8g}" for x in v)

    def detail(primitive, dims, xyz, paint, **extra):
        ET.SubElement(
            body,
            "geom",
            type=primitive,
            size=mm(dims),
            pos=mm(xyz),
            rgba=paint + " 1",
            group="1",
            density="0",
            contype="0",
            conaffinity="0",
            **extra,
        )

    def disc(r, z0, z1, paint):
        detail("cylinder", [r, (z1 - z0) / 2], (0, 0, (z0 + z1) / 2), paint)

    def oval(dims, xyz, paint, angle=0):
        detail("ellipsoid", dims, xyz, paint, euler=f"{angle} 0 0")

    pearl = ".99 .96 .84"
    gold = ".93 .68 .24"
    if label == "tea":
        jade = ".02 .72 .64"
        dark = ".01 .29 .26"
        disc(32.1, -57.5, -54, gold)
        disc(33, -55, 42, jade)
        for z in (-50, -46, 35):
            disc(33.15, z, z + 1, gold)
        disc(32.5, 42, 43, dark)
        disc(33, 43, 55, dark)
        disc(32.5, 55, 57.5, gold)
        disc(30.5, 57, 57.6, jade)
        disc(27, 57.55, 57.7, dark)
        # Two lacquered leaves on the front and a brass seam on the lid.
        for y in (-5, 5):
            oval((1.35, 4.1, 10), (-32, y, -4), pearl if y < 0 else gold, 0.127 * y)
        detail("box", (0.34, 0.5, 5), (-32.9, 0, -14), gold)
    elif label == "shampoo":
        pink = ".86 .031 .76"
        dark = ".39 .012 .38"
        disc(29, -74, -70, dark)
        disc(31, -71, 34, pink)
        oval((31, 31, 20), (0, 0, 34), pink)
        disc(16, 47, 56, dark)
        disc(19, 53, 55, pearl)
        disc(19.5, 55, 70, dark)
        disc(19, 70, 74, pearl)
        oval((6, 11, 1), (-6, 0, 73), pink)
        for z in (-62, -58):
            disc(31.1, z, z + 1, pearl)
        for y in (-5, 5):
            oval((1.2, 4, 11), (-30, y, -10), pearl, 0.113 * y)
        oval((0.9, 3.5, 9), (-30.6, 0, 0), gold)
    elif label == "honey":
        amber = ".99 .61 .018"
        ochre = ".57 .29 .018"
        disc(32, -50, -47, ochre)
        disc(34, -47, 33, amber)
        disc(32, 33, 36, ochre)
        disc(29, 36, 39, gold)
        disc(34, 39, 48, ochre)
        disc(33.5, 48, 50, gold)
        disc(28, 49.8, 50.15, amber)
        for z in (-39, -35, 24, 28):
            disc(34.18, z, z + 1.15, pearl)
        for z in (40, 43.2, 46.4):
            disc(34.1, z, z + 0.8, gold)
        # A striped bee and ivory wings, kept clear of the grasp envelope.
        for sign in (-1, 1):
            oval((1.15, 5, 8), (-33, sign * 5, 1), pearl, 0.55 * sign)
        oval((1, 5, 8), (-33.6, 0, -6), ".26 .11 .026")
        for z in (-10, -5):
            detail("box", (0.44, 4, 0.75), (-34.25, 0, z), gold)
    elif label == "plum":
        violet = ".19 .024 .87"
        oval((34, 34, 29), (0, 0, 0), violet)
        oval((12, 13, 6), (0, 0, 22), ".12 .014 .52")
        detail("cylinder", (1.35, 5.5), (0, 0, 31), ".29 .15 .03", euler="0 -.15 0")
        oval((12, 4.9, 1.3), (9, 0, 33), ".18 .43 .06", -0.28)
        oval((8, 1, 0.45), (7, 0, 34), ".42 .69 .12")
    elif label == "milk":
        green = ".035 .82 .36"
        detail("box", (30, 30, 55.9), (0, 0, 0), green)
        for z in (-51, -42, 39):
            detail("box", (30.08, 30.08, 1.1), (0, 0, z), pearl)
        detail("box", (30.06, 30.06, 4), (0, 0, 50), ".023 .47 .22")
        detail("box", (29.9, 29.9, 0.12), (0, 0, 55.88), green)
        detail("box", (0.55, 30, 0.08), (-6, 0, 56.04), pearl)
        detail("cylinder", (10, 0.65), (12, 0, 56.5), pearl)
        detail("cylinder", (8.6, 0.26), (12, 0, 57), ".87 .91 .87")
        oval((0.28, 10, 11), (-29.95, 0, -5), pearl)
        oval((0.31, 6, 12), (-29.95, 0, 2), pearl)
        for z, y in ((-26, 10), (-30, 7)):
            detail("box", (0.08, y, 0.55), (-30, 0, z), pearl)


def build_props(order):
    catalogue(order)
    root = legacy.build_props(order)
    for label in order:
        if label in NEW:
            _surface(root.find(".//body[@name='" + family(label) + "']"), label)
    return root


def model(seed, order):
    catalogue(order)
    if not any(k in NEW for k in order):
        return legacy.model(seed, order)
    with patch.object(scene, "build", lambda: build_props(order)):
        return scene.model(seed, version=4)


# Additional appearance hypotheses are fitted to metric depth clusters. The
# frozen five-class detector never supplies a class score for a new identity.
HUES = dict(tea=(82, 92), shampoo=(146, 158), honey=(17, 21), plum=(120, 132), milk=(65, 79))


def color(hsv, label):
    if label not in NEW:
        return perception.color(hsv, label)
    lo, hi = HUES[label]
    h, s, v = hsv.T
    return (h >= lo) & (h <= hi) & (s > 126) & (v > 40)


def identify(frame, net, table):
    hits = perception.identify(frame, net, table)
    local, R, center = local_frame(frame, table)
    b = np.r_[0.0, 0.0, table["desk"][2:]]
    for cloud, hsv, box in _clusters(local, b):
        count = {label: int(color(hsv, label).sum()) for label in NEW}
        label = max(count, key=count.get)
        if count[label] < max(14, 0.33 * len(hsv)):
            continue
        name = family(label)
        r, h, _ = SPECS[name]
        if np.percentile(cloud[:, 2], 98) > b[2] + h + 0.018:
            continue
        z = b[2] + h / 2
        try:
            if name == "box":
                xyz, yaw = _box(cloud, local.origin, z)
            else:
                xyz, yaw = _circle(cloud, local.origin, name, z), 0.0
        except NotFound:
            continue
        if (np.abs(xyz[:2]) > b[3:] / 2 - r + 0.01).any():
            continue
        hits = [hit for hit in hits if iou(hit["box"], box) < 0.9]
        hits.append(
            dict(
                name=name,
                label=label,
                xyz=(R.T @ xyz + center).tolist(),
                yaw=float(yaw + table["yaw"]) if name == "box" else 0.0,
                yaw_observable=name == "box",
                height=h,
                box=list(box),
                source="rgbd",
                score=float(min(0.49, count[label] / len(hsv))),
            )
        )
    return hits


class Eyes(perception.Eyes):
    def detect(self, f, desk):
        hits = identify(f, self.net, desk)
        self.events[-1].setdefault("objects", []).extend(hits)
        if desk["kind"] == "source":
            self.memory.update((h["label"], h) for h in hits)
        return hits

    def wrist(self, d, side, prior, stage):
        if self.label not in NEW:
            return super().wrist(d, side, prior, stage)
        f = self.observe(d, side + "_wrist", stage)
        hsv = cv2.cvtColor(f.rgb[::2, ::2], cv2.COLOR_RGB2HSV)
        v, u = np.nonzero(color(hsv.reshape(-1, 3), self.label).reshape(hsv.shape[:2]))
        p = f.world(2 * v, 2 * u)
        p = p[np.linalg.norm(p[:, :2] - np.asarray(prior[:2]), axis=1) < 0.077]
        z = self.frames["A"]["desk"][2] + SPECS[self.name][1] / 2
        if self.name == "box":
            xyz = _box(p, f.origin, z, prior=prior, yaw=self.hit["yaw"])[0]
        else:
            xyz = _circle(p, f.origin, self.name, z)
        if not np.all(np.isfinite(xyz)) or np.linalg.norm(xyz - prior) > 0.033:
            raise NotFound("wrist association failed")
        self.events[-1]["xyz"] = xyz.tolist()
        return xyz
