"""First visit. Build a reference from actual sensor captures across a physical delivery."""

import argparse, gc, json
from pathlib import Path
import numpy as np
from unittest.mock import patch
from . import core, world, rooms
from .matcher import Atlas
from .core import Base
from v41 import sensors
from v5 import cli as prev
from scripts.safety import guard, inside
from scripts.check_media import digest
from tasks.tabletop_cli import write
from vision.yolo import Detector
from autonomy.benchmark import _canonical
from field.evaluation import _TRIM
from controllers.locomotion import rot
from tasks.state_machine import Fault


def sensor(path):
    return inside(str(path).replace("/v41_", "/v51_"))


def file(seed):
    return inside(f"outputs/maps/v51_{seed}")


def report(name):
    return inside(f"outputs/reports/v51_{name}.json")


def clean(raw):
    return json.loads(_canonical(raw))


def filtered(cloud, clock, step=0.032):
    # Keep the first observed sample in each spatial voxel, in chronological order.
    ok = np.isfinite(cloud).all(axis=1) & np.isfinite(clock)
    p = cloud[ok]
    t = clock[ok]
    xyz = np.floor(p[:, :3] / step).astype(np.int64)
    _, idx = np.unique(
        (xyz[:, 0] * 4096 + xyz[:, 1]) * 4096 + xyz[:, 2], return_index=True
    )
    idx = np.sort(idx)
    return p[idx], t[idx]


def save(task, row, name):
    with patch.object(
        prev, "inside", lambda path: inside(str(path).replace("/v5_", "/v51_"))
    ):
        prev.save_trace(task, row, name)
    path = inside(f"outputs/traces/v51_{name}.npz")
    with np.load(path, allow_pickle=False) as f:
        data = dict(f)
    xyz, clock = filtered(data["cloud_xyzrgb"], data["cloud_t"])
    row.update(raw_points=len(data["cloud_t"]), points_3d=len(clock), voxel_m=0.032)
    data.update(cloud_xyzrgb=xyz, cloud_t=clock, prior_grid=task.prior_grid)
    np.savez_compressed(path, **data)
    row["trace_sha256"] = digest(path)


class Survey(Base):
    def __init__(self, seed, net, verbose=False, archive=False):
        super().__init__(
            seed,
            ["can"],
            net,
            world.spawn(seed, None),
            verbose,
            audit=archive,
            archive=archive,
        )
        self.atlas = Atlas()

    def explore(self):
        self.s.begin("EXPLORE")
        self.panorama()
        self.nav.observe("explore")
        self.first_m2 = float(
            np.count_nonzero(self.nav.grid.static) * self.nav.grid.resolution**2
        )
        self.expand()
        # Look for additional knowledge at both sides of the frontier.

        self.finish("completed active survey")

    def deliver(self):
        begin = self.s.begin
        self.s.limits["STAND"] = 5.0
        # The release hold is an intermediate stand, followed by a survey and a final stand.
        with patch.object(
            self.s,
            "begin",
            lambda state: begin("STAND" if state == "FINAL_STAND" else state),
        ):
            super().deliver()
        # The receiver was approached from one side. Back away before the final survey.
        r, n, s, w = self.r, self.nav, self.s, self.walker
        s.begin("EXPLORE")
        a = w.at.copy()
        w.upper = core.old.REST.copy()
        retreat = np.r_[a[:2] - 0.32 * rot(a[2])[:, 0], a[2]]
        if n.grid.clearance(retreat[:2]) > 0.40:
            n.walk(retreat)
        self.panorama()
        self.finish("lounge survey")
        s.begin("FINAL_STAND")
        r.hold(3.10, r.phase)
        self.finish("standing after survey")


def norm2(x):
    return float(np.linalg.norm(x))


def build(seed, net, archive=False, name=None):
    t = Survey(seed, net, True, archive)
    if archive:
        with patch.object(sensors, "inside", sensor):
            row = sensors.capture(t, name)
    else:
        row = t.run()
    g = t.nav.grid
    row.update(
        coverage=world.coverage(t.m, g),
        first_m2=getattr(t, "first_m2", None),
        atlas_keys=len(t.atlas),
    )
    print(
        "RESULT",
        seed,
        row["success"],
        row["reason"],
        row["collision"][:1],
        row["duration_s"],
        row["coverage"],
        [x["label"] for x in row["furniture"]],
        flush=True,
    )
    if row["success"]:
        folder = inside(f"outputs/maps/v51_{name}") if name else file(seed)
        t.nav.memory.save(folder, g, t.odom)
        t.atlas.save(folder / "atlas.npz")
        row["map_sha256"] = {
            k: digest(folder / k)
            for k in ("slam.npz", "map.npz", "places.json", "atlas.npz")
        }
        if archive:
            save(t, row, name)
    write(report(name or f"map_{seed}"), clean(row))
    del t
    gc.collect()
    if _TRIM is not None:
        _TRIM(0)


if __name__ == "__main__":
    guard()
    p = argparse.ArgumentParser()
    p.add_argument("scenes", nargs="+", type=int)
    p.add_argument("--name")
    o = p.parse_args()
    if o.name and (len(o.scenes) != 1 or o.name != "explore"):
        p.error("Use --name explore for one scene")
    if not o.name and report("plan").exists():
        p.error(
            "The ten reference maps are locked. Use a named survey for additional runs."
        )
    net = Detector()
    for seed in o.scenes:
        build(seed, net, bool(o.name), o.name)
