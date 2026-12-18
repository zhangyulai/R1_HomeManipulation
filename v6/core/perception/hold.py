"""Backup alignment for a short camera dropout at a double-support stop."""

import numpy as np
import cv2
from tasks.state_machine import Fault


def match(a, b):
    """Reproject mutual Lucas-Kanade tracks with metric depth; reject moving foreground."""
    source, now = [cv2.cvtColor(f.rgb, cv2.COLOR_RGB2GRAY) for f in (a, b)]
    valid = (a.depth > 0.73) & (a.depth < 5.2)
    old = cv2.goodFeaturesToTrack(source, 650, 0.003, 5, mask=valid.astype("uint8"))
    if old is None or len(old) < 15:
        return
    new, ok, _ = cv2.calcOpticalFlowPyrLK(source, now, old, None)
    back, rev, _ = cv2.calcOpticalFlowPyrLK(now, source, new, None)
    select = ((ok * rev).ravel() > 0) & (
        np.linalg.norm(back - old, axis=2).ravel() < 0.7
    )
    p, q = [np.rint(x[select, 0]).astype(int) for x in (old, new)]
    h, w = source.shape
    keep = (q[:, 0] >= 1) & (q[:, 0] < w - 1) & (q[:, 1] >= 1) & (q[:, 1] < h - 1)
    if keep.sum() < 15:
        return
    x, y = [f.world(a[keep, 1], a[keep, 0]) for f, a in ((a, p), (b, q))]
    mask = (np.linalg.norm(x - y, axis=1) < 0.024) & (abs(x[:, 2] - y[:, 2]) < 0.009)
    if mask.sum() < 15 or mask.mean() < 0.45:
        return
    x, y = x[mask, :2], y[mask, :2]
    if np.linalg.norm(y.std(0)) < 0.17:
        return
    h = (y - y.mean(0)).T @ (x - x.mean(0))
    yaw = np.arctan2(h[0, 1] - h[1, 0], h.trace())
    from controllers.locomotion import rot

    R = rot(yaw)
    t = (x - y @ R.T).mean(0)
    err = float(np.median(np.linalg.norm(x - (y @ R.T + t), axis=1)))
    if (
        err > 0.006
        or abs(yaw) > 0.006
        or np.linalg.norm(R @ b.origin[:2] + t - b.origin[:2]) > 0.012
    ):
        return
    return dict(
        inliers=len(x), residual_mm=1000 * err, theta=float(yaw), translation=t.tolist()
    )


def install(task):
    r, odo = task.r, task.odom
    graph = odo.map
    vision = task.vision
    observe = vision.observe
    recover = task.recover
    pair = {}

    def latest(d, cam, stage):
        f = observe(d, cam, stage)
        if cam == "head":
            pair["test" if stage == "check_tracking" else "anchor"] = f
        return f

    def verify():
        try:
            return recover()
        except Fault as ex:
            if str(ex) != "awaiting a verified local map match":
                raise
        from controllers.locomotion import rot

        entry = task.tracking[-1]
        # This local test is valid ONLY during short, unbroken double support.
        if r.d.time - entry["start"] > 2 or not all(r.support):
            raise Fault("lost stance reference")
        fit = match(pair["anchor"], pair["test"])
        if fit is None:
            raise Fault("unconfirmed visual standstill")
        yaw = fit["theta"]
        odo.position[:2] = rot(yaw) @ odo.position[:2] + fit["translation"]
        odo.yaw += yaw
        odo._refresh()
        graph.lost = False
        graph.previous_pose = None
        entry.update(
            end=float(r.d.time),
            recovered=True,
            match=fit,
            method="bidirectional RGB-D tracks at standstill",
        )

    vision.observe = latest
    task.recover = verify
