"""Map from scratch in an unfamiliar apartment. Offline masks stay out of navigation."""

from argparse import ArgumentParser
from unittest.mock import patch
import cv2
import numpy as np
from scripts.check_media import read_json, require, digest
from scripts.safety import inside, guard
from tasks.tabletop_cli import write
from vision.yolo import Detector
from v5.benchmark import score
from v51 import world, survey as first
from v52.explore_standoff import Standoff
from v52.explore_verify import floor_mask
from v53.wrist import install
from .homes import setup, path, directory, dev


def create(h, net, archive=False, verbose=False):
    with setup(h), patch.object(world, "spawn", lambda *a: np.array(h["pose"])):
        t = install(Standoff(h["seed"], net, verbose, archive))
    return t


def run(h, net, name, record=False, signature=None, verbose=False):
    cv2.setRNGSeed(h["seed"])
    with setup(h):
        t = create(h, net, record, verbose)
        if record:
            from .capture import capture

            r = capture(t, name)
        else:
            r = t.run()
    grid = t.nav.grid
    folder = directory(name)
    t.nav.memory.save(folder, grid, t.odom)
    t.atlas.save(folder / "atlas.npz")
    mask = floor_mask(t.m, grid)
    np.savez_compressed(
        folder / "floor.npz",
        reference=mask,
        origin=grid.origin,
        resolution=grid.resolution,
    )
    r.update(
        home=h,
        mode="survey",
        signature=signature,
        coverage=world.coverage(t.m, grid),
        atlas_keys=len(t.atlas),
        map_sha256={
            f: digest(folder / f)
            for f in ["map.npz", "atlas.npz", "places.json", "slam.npz", "floor.npz"]
        },
    )
    r["assessment"] = score(r)
    r = first.clean(r)
    write(path(name), r)
    print(
        "SURVEY",
        h["seed"],
        r["success"],
        r["assessment"],
        r["duration_s"],
        r["coverage"],
        r["collision"][:1],
        flush=True,
    )
    return r


def memory(name, h):
    r = read_json(path(name))
    folder = directory(name)
    require(
        r["home"] == h and r["initial_cells"] == 0 and not r["map_loaded"],
        "unexpected historical map",
    )
    # The only importable files are products of head-camera measurements.
    hashes = {k: v for k, v in r["map_sha256"].items() if k != "floor.npz"}
    for f, v in hashes.items():
        require(digest(folder / f) == v, "altered map")
    track = [q["cart"] for q in r["observations"] if q.get("cart")]
    require(len(track) > 2 and r["atlas_keys"] > 0, "inadequate first visit")
    return folder, dict(
        name=name, map_sha256=hashes, furniture=r["furniture"], track=track
    )


if __name__ == "__main__":
    guard()
    cv2.setNumThreads(1)
    p = ArgumentParser()
    p.add_argument("index", type=int, choices=range(10))
    p.add_argument("--record", action="store_true")
    a = p.parse_args()
    label = ("tour" if a.record else "dev") + str(a.index)
    require(not path(label).exists(), "name in use")
    run(dev(a.index), Detector(), label, a.record, verbose=True)
