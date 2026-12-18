"""Optional close-view RGB-D verification for an unrecognized purple carton.

Opt in before constructing a mission with
    with patch.object(v41.mission, "Eyes", v41.contrast.Eyes):
        task = v41.mission.Mission(seed, order, detector)

This leaves every existing detection intact. No clock, episode identity, robot
state, simulator labels or world-space object positions enter the fit.
"""

import cv2
import numpy as np
from scipy.optimize import least_squares

from field.perception import local_frame
from simulation.tabletop import SPECS
from whole_table.survey import _clusters, _rot
from . import objects


def _fit(cloud, hsv, origin, desk):
    """Fit visible walls and constrain their finite extent using the top face."""
    radius, height, _ = SPECS["box"]
    z = desk[2] + height / 2
    purple = objects.color(hsv, "box")
    hue = hsv[:, 0]
    # Reject blue plums, pink shampoo, and the green variant of this family.
    if np.mean(purple & (hue >= 133) & (hue <= 145)) < 0.36:
        return None
    if abs(np.percentile(cloud[:, 2], 98) - (desk[2] + height)) > 0.006:
        return None
    side = cloud[np.abs(cloud[:, 2] - z) < height / 2 - 0.011, :2]
    top = cloud[np.abs(cloud[:, 2] - (desk[2] + height)) < 0.0035, :2]
    if len(side) < 70 or len(top) < 30:
        return None
    center, dims, alpha = cv2.minAreaRect(np.ascontiguousarray(top, np.float32))
    if min(dims) < 0.043 or max(dims) > 0.079:
        return None
    center = np.asarray(center)
    angle = (np.deg2rad(alpha) + np.pi / 4) % (np.pi / 2) - np.pi / 4
    facing = np.sign((origin[:2] - center) @ _rot(angle))

    def residual(pose):
        # A side pixel belongs to either of the two camera-facing planes.
        # Both side and top samples must also lie within the square footprint.
        R = _rot(pose[2])
        walls = (side - pose[:2]) @ R
        cover = (top - pose[:2]) @ R
        plane = np.max(walls * facing, axis=1) - radius
        outside = np.maximum(np.abs(np.vstack((walls, cover))) - radius, 0)
        return np.r_[plane, outside.ravel(), 0.4 * (center - pose[:2])]

    fit = least_squares(residual, [*center, angle], loss="soft_l1", f_scale=0.0016, max_nfev=30)
    xy, yaw = fit.x[:2], fit.x[2]
    if not fit.success or not np.isfinite(fit.x).all():
        return None
    if np.linalg.norm(xy - center) > 0.007 or abs(yaw - angle) > 0.18:
        return None
    wall_error = float(np.percentile(np.abs(fit.fun[: len(side)]), 75))
    footprint = (np.vstack((side, top)) - xy) @ _rot(yaw)
    extent = np.ptp(np.percentile(footprint, [0.6, 99.4], axis=0), axis=0)
    if wall_error > 0.003 or np.max(np.abs(extent - 2 * radius)) > 0.008:
        return None
    if (np.abs(xy) + radius > desk[3:] / 2 + 0.01).any():
        return None
    return np.r_[xy, z], float(yaw), wall_error


def supplement(frame, table):
    """Return the best geometrically verified box in a measured worktop frame."""
    local, R, center = local_frame(frame, table)
    desk = np.r_[0.0, 0.0, table["desk"][2:]]
    proposals = []
    for cloud, hsv, box in _clusters(local, desk):
        fitted = _fit(cloud, hsv, local.origin, desk)
        if fitted is None:
            continue
        xyz, yaw, error = fitted
        proposals.append(
            dict(
                name="box",
                label="box",
                xyz=(R.T @ xyz + center).tolist(),
                yaw=float(yaw + table["yaw"]),
                yaw_observable=True,
                height=SPECS["box"][1],
                box=list(box),
                source="rgbd+carton-fit",
                score=float(0.49 / (1 + error / 0.003)),
                wall_p75_mm=error * 1000,
            )
        )
    return min(proposals, key=lambda hit: hit["wall_p75_mm"], default=None)


class Eyes(objects.Eyes):
    """Use the additional fit only for a missing requested carton at close range."""

    def detect(self, f, desk):
        hits = super().detect(f, desk)
        if self.label != "box" or any(h["label"] == self.label for h in hits):
            return hits
        event = self.events[-1]
        if event["stage"] not in {"survey", "search", "retry_search", "reacquire", "after_release"}:
            return hits
        hit = supplement(f, desk)
        if hit is not None:
            hits.append(hit)
            event["objects"].append(hit)
            if desk["kind"] == "source":
                self.memory[hit["label"]] = hit
        return hits
