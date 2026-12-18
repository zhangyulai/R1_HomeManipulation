"""Dedicated full-floor survey. No files produced here are read by the delivery code."""

from unittest.mock import patch
import cv2, numpy as np
from scipy.ndimage import distance_transform_edt
from .house import (
    setup,
    path,
    folder,
    read_json,
    write,
    clean,
    digest,
    require,
    release,
)
from v54 import lock, recheck, survey
from v52.explore_standoff import Standoff
from v52.explore_verify import floor_mask
from v51 import world
from v53 import wrist
from v5.benchmark import score
from v54.recenter_safe import coplanar_echo


def integrate(t):
    g = t.nav.grid
    update = g.update

    def observe(f, base, now):
        result = update(f, base, now)
        # A finer sampling of the very same exposures. Only direct returns
        # from the floor can uncover previously unseen space.
        v, u = np.mgrid[: f.depth.shape[0] : 2, : f.depth.shape[1] : 2]
        xyz = f.world(v.ravel(), u.ravel())
        xy = xyz[:, :2]
        dist = np.linalg.norm(xy - base, axis=1)
        valid = (np.abs(xyz[:, 2]) < 0.032) & (dist > 0.49) & (dist < 6.7)
        ij = g.ij(xy[valid])
        mask = np.zeros_like(g.static)
        mask[ij[:, 1], ij[:, 0]] = 1
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
        g.static[(mask > 0) & (g.static == 0)] = 1
        return result

    g.update = observe


def make(c, net, archive, verbose):
    with setup(c["home"]), patch.object(world, "spawn", lambda *a: np.array(c["pose"])):
        t = wrist.install(Standoff(c["seed"], net, verbose, archive))
        coplanar_echo(t)
        integrate(t)
        return t


def check(c, net, key, sig, verbose=False):
    cv2.setRNGSeed(c["key"])
    with setup(c["home"]), patch.object(Standoff, "survey_corner", recheck.room):
        t = make(c, net, False, verbose)
        r = t.run()
    grid = t.nav.grid
    mask = floor_mask(t.m, grid)
    p = folder(key)
    t.nav.memory.save(p, grid, t.odom)
    np.savez_compressed(
        p / "floor.npz", reference=mask, resolution=grid.resolution, origin=grid.origin
    )
    r.update(
        case=c,
        protocol=sig,
        coverage=world.coverage(t.m, grid),
        assessment=score(r),
        map_sha256={
            f: digest(p / f)
            for f in ["map.npz", "places.json", "slam.npz", "floor.npz"]
        },
    )
    write(path(key), clean(r))
    return r


if __name__ == "__main__":
    from vision.yolo import Detector
    import sys

    cv2.setNumThreads(1)
    data = read_json(path("development"))
    net = Detector()
    for i in map(int, sys.argv[1:]):
        c = dict(data[10 * i], pose=[-0.67, 0.16, 0.4 + i * 0.67])
        r = check(c, net, "floor_dev" + str(i), "pilot", True)
        print("SCORE", i, r["reason"], r["coverage"], flush=True)
        release()
