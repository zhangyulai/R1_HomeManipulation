"""Measured support frames, instance fitting and grasp choice. No object pose inputs."""

from dataclasses import replace
import cv2
import numpy as np
from controllers.locomotion import rot
from simulation.tabletop import SPECS
from simulation.scene_builder import TASK
from vision.detector import NotFound
from vision.yolo import iou
from whole_table.survey import _clusters, _inside, _circle, _box
from whole_table.planning import candidates, reach
from whole_table.skills import Perception
from tasks.state_machine import Fault
from controllers.arm_ik import Arm
from .rig import Impairment
from .objects import CLASSES, family
from .navigation import norm


def color(p, name):
    if name == "lemon":
        return (p[:, 0] >= 22) & (p[:, 0] < 30) & (p[:, 1] > 136) & (p[:, 2] > 58)
    if name == "jam":
        return (p[:, 0] >= 159) & (p[:, 0] < 171) & (p[:, 1] > 112) & (p[:, 2] > 48)
    return _inside(p, name)


def local_frame(f, table):
    R = np.eye(3)
    R[:2, :2] = rot(-table["yaw"])
    center = np.r_[table["desk"][:2], 0.0]
    return (
        replace(f, origin=R @ (f.origin - center), rotation=R @ f.rotation),
        R,
        center,
    )


def identify(f, net, table):
    local, R, center = local_frame(f, table)
    desk = np.r_[0.0, 0.0, table["desk"][2:]]
    detections = net.predict(f.rgb)
    out = []
    for cloud, hsv, box in _clusters(local, desk):
        counts = {k: int(color(hsv, k).sum()) for k in CLASSES}
        label = max(counts, key=counts.get)
        name = family(label)
        if counts[label] < max(14, 0.18 * len(hsv)):
            continue
        r, h, _ = SPECS[name]
        if np.percentile(cloud[:, 2], 98) > desk[2] + h + 0.018:
            continue
        z = desk[2] + h / 2
        try:
            if name == "box":
                xyz, yaw = _box(cloud, local.origin, z)
            else:
                xyz, yaw = _circle(cloud, local.origin, name, z), 0.0
        except NotFound:
            continue
        if (np.abs(xyz[:2]) > desk[3:] / 2 - r + 0.01).any():
            continue
        score = max(
            [
                det["score"]
                for det in detections
                if det["name"] == label and iou(box, det["box"]) > 0.15
            ]
            + [0.0]
        )
        out.append(
            dict(
                name=name,
                label=label,
                xyz=(R.T @ xyz + center).tolist(),
                yaw=float(yaw + table["yaw"]) if name == "box" else 0.0,
                yaw_observable=name == "box",
                height=h,
                score=float(score or min(0.49, counts[label] / len(hsv))),
                box=list(box),
                source="yolo+rgbd" if score else "rgbd",
            )
        )
    return out


class Eyes(Perception):
    def __init__(self, m, net, seed, odom, archive=False):
        super().__init__(m, net, archive)
        self.odom = odom
        self.frames = {}
        self.memory = {}
        self.sensor = Impairment(seed)
        self.gallery = []

    def observe(self, d, cam, stage):
        name = cam + "_camera"
        # The renderer supplies pixels. Drop world extrinsics at this boundary.
        raw = self.camera.capture(d, name)
        pixels = replace(raw, origin=None, rotation=None)
        f = self.odom.reframe(self.sensor(pixels, stage), name, d)
        if self.override:
            f = self.override(f, stage)
        self.events.append(
            dict(
                t=round(d.time, 5),
                cycle=self.cycle,
                stage=stage,
                camera=cam,
                target=self.label,
                origin=f.origin.tolist(),
                rotation=f.rotation.tolist(),
            )
        )
        if self.archive and stage in (
            "survey",
            "search",
            "before_close",
            "after_release",
            "place_scan",
            "explore",
            "traffic",
        ):
            if (
                stage != "traffic"
                or not self.gallery
                or self.gallery[-1][1]["stage"] != "traffic"
            ):
                self.gallery.append((f, self.events[-1]))
        return f

    def detect(self, f, desk):
        hits = identify(f, self.net, desk)
        self.events[-1].setdefault("objects", []).extend(hits)
        for h in hits:
            if desk["kind"] == "source":
                self.memory[h["label"]] = h
        return hits

    def scan(self, d, stage, table="A"):
        f = self.observe(d, "head", stage)
        return [
            h for h in self.detect(f, self.frames[table]) if h["label"] == self.label
        ]

    def wrist(self, d, side, prior, stage):
        f = self.observe(d, side + "_wrist", stage)
        hsv = cv2.cvtColor(f.rgb[::2, ::2], cv2.COLOR_RGB2HSV)
        mask = color(hsv.reshape(-1, 3), self.label).reshape(hsv.shape[:2])
        v, u = np.nonzero(mask)
        p = f.world(2 * v, 2 * u)
        p = p[np.linalg.norm(p[:, :2] - np.asarray(prior[:2]), axis=1) < 0.077]
        z = self.frames["A"]["desk"][2] + SPECS[self.name][1] / 2
        if self.name == "box":
            xyz = _box(p, f.origin, z, prior=prior, yaw=self.hit["yaw"])[0]
        else:
            xyz = _circle(p, f.origin, self.name, z)
        if not np.all(np.isfinite(xyz)) or norm(xyz - prior) > 0.033:
            raise NotFound("wrist association failed")
        self.events[-1]["xyz"] = xyz.tolist()
        return xyz

    def choose(self, m, seen, side=None, previous=None):
        # The V2 reach library is tabulated around a reference worktop. Match
        # its near edge, not its centre. Width and yaw come from this observation.
        d = self.frames["A"]
        yaw = d["yaw"]
        R = rot(-yaw)
        desk = np.array(d["desk"])
        ref = np.array(TASK["table_A"])
        bias = ref[:2].copy()
        bias[0] += (desk[3] - ref[3]) * 0.5

        def canonical(hit):
            p = np.asarray(hit["xyz"]).copy()
            p[:2] = R @ (p[:2] - desk[:2]) + bias
            return dict(hit, xyz=p.tolist(), yaw=hit["yaw"] - yaw)

        batch = candidates(m, canonical(self.hit), [canonical(h) for h in seen])
        options = []
        for plan in batch:
            if plan["edge"] != "west" or (side and plan["side"] != side):
                continue
            st = np.asarray(plan["station"])
            st[:2] = desk[:2] + R.T @ (st[:2] - bias)
            st[2] += yaw
            plan.update(
                station=st.tolist(), grasp_yaw=plan["grasp_yaw"] + yaw, table_yaw=yaw
            )
            if previous is not None and norm(st[:2] - previous[:2]) < 0.03:
                plan["score"] += 0.3
            options.append(plan)
        for plan in sorted(options, key=lambda t: t["score"]):
            # Check joint reach at both endpoints, and the observed approach
            # corridor. No real furniture poses are queried for planning.
            arm = Arm(m, plan["side"])
            xyz = np.asarray(self.hit["xyz"]) + [
                0.0,
                0.0,
                0.007 if self.name == "apple" else 0.0,
            ]
            try:
                reach(arm, plan, xyz)
            except ValueError:
                continue
            plan["alternatives"] = len(options)
            return plan
        raise Fault("no feasible observed approach")
