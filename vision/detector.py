"""An upright red can from pixels, calibrated depth and known object dimensions.

No simulator import. All estimates are in metres and depend on camera images.
"""

from dataclasses import dataclass
import cv2
import numpy as np
from scipy.optimize import least_squares

cv2.setNumThreads(1)
cv2.ocl.setUseOpenCL(False)
RADIUS = 0.033
HEIGHT = 0.115


class NotFound(RuntimeError):
    pass


def mask_rgb(rgb):
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    red = cv2.bitwise_or(
        cv2.inRange(hsv, (0, 108, 58), (6, 255, 255)),
        cv2.inRange(hsv, (170, 108, 58), (179, 255, 255)),
    )
    return cv2.morphologyEx(red, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))


@dataclass(frozen=True)
class Frame:
    rgb: np.ndarray
    depth: np.ndarray
    K: np.ndarray
    origin: np.ndarray
    rotation: np.ndarray  # OpenCV right/down/forward camera to world

    def world(self, v, u):
        pixels = np.column_stack((u + 0.5, v + 0.5, np.ones_like(v)))
        rays = pixels @ np.linalg.inv(self.K).T
        return (rays * self.depth[v, u, None]) @ self.rotation.T + self.origin

    def project(self, xyz):
        point = (np.asarray(xyz) - self.origin) @ self.rotation @ self.K.T
        return point[:2] / point[2] - 0.5


def table_height(frame, xy, expected):
    """Use a ring of real depth samples to measure the horizontal support plane."""
    v, u = np.mgrid[0 : frame.depth.shape[0] : 3, 0 : frame.depth.shape[1] : 3]
    points = frame.world(v.ravel(), u.ravel())
    radius = np.linalg.norm(points[:, :2] - xy, axis=1)
    z = points[(radius > 0.055) & (radius < 0.17) & (abs(points[:, 2] - expected) < 0.04), 2]
    if len(z) < 40:
        raise NotFound("Insufficient visible tabletop")
    z0 = np.median(z)
    if np.median(abs(z - z0)) > 0.002:
        raise NotFound("No flat support plane around the can")
    return float(z0)


def locate(frame, table, measure_plane=True):
    """Find a single red cylinder on the requested worktop, without a seed pose."""
    x, y, zt, sx, sy = table
    mask = mask_rgb(frame.rgb)
    raw = cv2.erode(mask, np.ones((3, 3), np.uint8))
    v, u = np.nonzero(raw)
    if len(v) < 60:
        raise NotFound("No red target")
    points = frame.world(v, u)
    valid = (
        np.isfinite(points).all(axis=1)
        & (abs(points[:, 0] - x) < sx / 2)
        & (abs(points[:, 1] - y) < sy / 2)
        & (points[:, 2] > zt + 0.014)
        & (points[:, 2] < zt + 0.100)
    )
    candidates = np.zeros_like(mask)
    candidates[v[valid], u[valid]] = 255
    n, labels, stats, _ = cv2.connectedComponentsWithStats(
        cv2.dilate(candidates, np.ones((7, 7), np.uint8)), 8
    )
    found = []
    for i in np.argsort(-stats[1:, 4])[:6] + 1:
        indices = valid & (labels[v, u] == i)
        cloud = points[indices]
        if len(cloud) < 60 or np.ptp(cloud[:, 2]) < 0.024:
            continue
        xy = cloud[:, :2]
        if len(xy) > 2200:
            xy = xy[np.linspace(0, len(xy) - 1, 2200).astype(int)]
        mid = np.median(xy, axis=0)
        direction = mid - frame.origin[:2]
        start = mid + direction * RADIUS / max(0.001, np.linalg.norm(direction))

        def residual(c):
            return np.linalg.norm(xy - c, axis=1) - RADIUS

        result = least_squares(residual, start, loss="soft_l1", f_scale=0.0005, max_nfev=22)
        center = result.x
        err = np.abs(residual(center))
        fit = err < 0.0015
        if np.mean(fit) < 0.75:
            continue
        width = np.linalg.norm(np.ptp(xy[fit], axis=0))
        if width < 0.028:
            continue
        if abs(center[0] - x) > sx / 2 - RADIUS or abs(center[1] - y) > sy / 2 - RADIUS:
            continue
        z = table_height(frame, center, zt) if measure_plane else zt
        target = np.r_[center, z + HEIGHT / 2]
        found.append(
            dict(
                xyz=target.tolist(),
                pixel=frame.project(target).tolist(),
                box=cv2.boundingRect(np.column_stack([u[indices], v[indices]]).astype("int32")),
                samples=len(cloud),
                median_fit_mm=float(np.median(err) * 1000),
                inlier_fraction=float(np.mean(fit)),
                table_z_m=float(z),
            )
        )
    if not found:
        raise NotFound("No supported upright red cylinder in the RGB-D image")
    if any(np.linalg.norm(np.subtract(d["xyz"], found[0]["xyz"])) > 0.012 for d in found[1:]):
        raise NotFound("Ambiguous red targets")
    return found[0]
