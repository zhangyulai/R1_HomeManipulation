"""Take a lateral view of concentrated foreground, then run the wrist servo.

No trial ID or placement enters this module. Input to the viewpoint policy
is one measured depth frame, a previously measured surface and the stance.
Only the last RGB-D fit at a crowded stop is allowed to authorize pickup.
"""

import numpy as np
from controllers.locomotion import rot
from field.mission import near
from v54.seek import Delivery
from field.perception import local_frame
from vision.detector import locate, NotFound
from v41.objects import identify as primary


def identify(f, net, desk):
    """Resolve merged depth components with a red-cylinder surface fit."""
    hits = primary(f, net, desk)
    if any(h["label"] == "can" for h in hits):
        return hits
    local, R, center = local_frame(f, desk)
    try:
        fit = locate(local, [0.0, 0.0, *desk["desk"][2:]], measure_plane=False)
    except NotFound:
        return hits
    # Require red support at least 70 mm above the observed table. In
    # particular, do not allow the adjacent 58 mm fruit as a candidate.
    xyz = R.T @ fit["xyz"] + center
    import cv2
    from vision.detector import mask_rgb

    v, u = np.nonzero(mask_rgb(f.rgb))
    pts = f.world(v, u)
    mask = np.linalg.norm(pts[:, :2] - xyz[:2], axis=1) < 0.037
    if (
        np.count_nonzero(
            mask & (pts[:, 2] > xyz[2] + 0.013) & (pts[:, 2] < xyz[2] + 0.06)
        )
        < 15
    ):
        return hits
    return [
        *hits,
        dict(
            name="can",
            label="can",
            xyz=xyz.tolist(),
            box=list(fit["box"]),
            yaw=0.0,
            height=0.115,
            yaw_observable=False,
            score=0.49,
            source="rgbd-cylinder",
            samples=fit["samples"],
        ),
    ]


def viewpoint(f, desk):
    """Find foreground points at least 65 mm above the observed worktop.

    A sufficiently large region near one side of a desk can hide a second
    object. Step beyond the median foreground ray to break that overlap.
    Ignore returns too close to the edge or much taller than a carton.
    """
    x, y, z, width, length = desk["desk"]
    v, u = np.mgrid[0 : f.depth.shape[0] : 3, 0 : f.depth.shape[1] : 3]
    xyz = f.world(v.ravel(), u.ravel())
    p = (xyz[:, :2] - [x, y]) @ rot(desk["yaw"])
    usable = (np.abs(p) < [width / 2 - 0.008, length / 2 - 0.008]).all(axis=1)
    high = xyz[usable & (xyz[:, 2] > z + 0.19) & (xyz[:, 2] < z + 0.31)]
    p = p[usable & (xyz[:, 2] > z + 0.065) & (xyz[:, 2] < z + 0.30)]
    info = dict(points=len(p))
    if len(high) > 40:
        # Compact high foreground is excluded from the approach sweep even
        # if the five-class detector has no category for it.
        med = np.median(high, axis=0)
        info["high_return"] = med.tolist()
    if len(p) < 80:
        return info
    along = float(np.median(p[:, 1]))
    reach = float(np.ptp(np.percentile(p[:, 1], [3, 97])))
    info.update(along=along, extent=reach)
    if reach < 0.091:
        return info
    travel = np.sign(along or 1) * np.clip(
        abs(along) + 0.148, 0.245, min(0.432, 0.5 * length - 0.044)
    )
    info.update(lateral=float(travel))
    return info


class Active(Delivery):
    def run(self):
        self.foreground = []
        self.oblique = []
        out = super().run()
        out.update(foreground=self.foreground, oblique=self.oblique)
        return out

    def scan_face(self, d):
        d, hits, hit = super().scan_face(d)
        stop = self.stops[-1]
        decision = viewpoint(self.images[stop["frame"]], d)
        self.foreground.append(dict(frame=stop["frame"], **decision))
        if "lateral" not in decision:
            return d, hits, hit
        pose = near(d, dy=decision["lateral"])
        p = np.linspace(self.walker.at[:2], pose[:2], 40)
        if np.min(self.nav.grid.clearance(p)) < 0.30:
            return d, hits, hit
        self.walker.tuck()
        self.nav.go(pose)
        center = self.stops.pop()
        self.oblique.append(dict(front=center, decision=decision, goal=pose.tolist()))
        d, hits, hit = super().scan_face(d)
        f = self.images[self.stops[-1]["frame"]]
        check = viewpoint(f, d)
        self.oblique[-1].update(second=self.stops[-1], check=check)
        if "high_return" in check:
            hits = [*hits, dict(xyz=check["high_return"], yaw=0.0)]
        return d, hits, hit
