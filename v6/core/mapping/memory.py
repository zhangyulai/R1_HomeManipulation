"""Time-indexed semantics and colored local surface samples from onboard exposures."""

import numpy as np
import json
from pathlib import Path
from scripts.safety import inside
from tasks.tabletop_cli import write
from scipy.ndimage import distance_transform_edt
from v41.contrast import Eyes as Source


class Memory:
    def __init__(self):
        self.events = []
        self.cloud = []
        self.clock = []
        self.landmarks = {}
        self.recalled = False

    def update(self, f, seen, t, collect):
        for d in seen:
            y = d["desk"][:3]
            nearby = next(
                (
                    k
                    for k, v in self.landmarks.items()
                    if v["kind"] == d["kind"]
                    and np.linalg.norm(np.subtract(v["xyz"][:2], y[:2])) < 0.48
                ),
                None,
            )
            label = "kitchen" if d["kind"] == "source" else "living"
            key = (
                nearby
                or f'{label}_{1+sum(e["kind"]==d["kind"] for e in self.landmarks.values())}'
            )
            self.add(t, key, label, d["kind"], y, desk=d)
        if collect:
            v, u = np.mgrid[4 : f.depth.shape[0] : 10, 4 : f.depth.shape[1] : 10]
            v, u = v.ravel(), u.ravel()
            p = f.world(v, u)
            ok = (
                (p[:, 2] > -0.025)
                & (p[:, 2] < 2.1)
                & (f.depth[v, u] > 0.46)
                & (f.depth[v, u] < 5.8)
            )
            xyzrgb = np.c_[p[ok], f.rgb[v[ok], u[ok]]]
            self.cloud.append(xyzrgb.astype(np.float32))
            self.clock.append(np.full(len(xyzrgb), t, dtype=np.float32))

    def add(self, t, key, label, kind, xyz, **data):
        e = dict(
            t=round(float(t), 5),
            label=label,
            kind=kind,
            xyz=list(map(float, xyz)),
            id=key,
        )
        self.events.append(e)
        self.landmarks[key] = dict(e, **data)

    def objects(self, items, d, t, stage):
        if not items:
            return
        tables = [(k, v) for k, v in self.landmarks.items() if v["kind"] == d["kind"]]
        parent = (
            min(
                tables,
                key=lambda pair: np.linalg.norm(
                    np.subtract(d["desk"][:2], pair[1]["xyz"][:2])
                ),
            )[0]
            if tables
            else None
        )
        for hit in items:
            key = hit["label"]
            if (
                key in self.landmarks
                and self.landmarks[key].get("verified")
                and stage != "after_release"
            ):
                continue
            self.add(
                t,
                key,
                key,
                "object",
                hit["xyz"],
                support=parent,
                verified=stage == "after_release",
                stage=stage,
            )

    def export(self):
        return dict(
            cloud_xyzrgb=np.concatenate(self.cloud) if self.cloud else np.empty((0, 6)),
            cloud_t=np.concatenate(self.clock) if self.clock else np.empty(0),
        )

    def save(self, folder, grid, odom):
        folder = inside(folder)
        folder.mkdir(exist_ok=True, parents=True)
        odom.save(folder / "slam.npz")
        np.savez_compressed(
            folder / "map.npz",
            static=grid.static,
            votes=grid.votes,
            origin=grid.origin,
            resolution=grid.resolution,
            **self.export(),
        )
        write(
            folder / "places.json",
            dict(frame="initial stance", landmarks=self.landmarks, tables=grid.desks),
        )

    def load(self, folder, grid, odom):
        folder = inside(folder)
        d = json.loads(inside(folder / "places.json").read_text())
        with np.load(inside(folder / "map.npz"), allow_pickle=False) as z:
            if (
                z["static"].shape != grid.static.shape
                or not np.array_equal(z["origin"], grid.origin)
                or z["resolution"] != grid.resolution
            ):
                raise ValueError("map frame mismatch")
            grid.static[:] = z["static"]
            grid.votes[:] = z["votes"]
            grid.distance = distance_transform_edt(grid.static != 2) * grid.resolution
            self.cloud = [z["cloud_xyzrgb"]]
            self.clock = [np.zeros(len(self.cloud[0]), dtype=np.float32)]
        self.landmarks = d["landmarks"]
        for e in self.landmarks.values():
            if e["kind"] == "object":
                e["verified"] = False
                e["stage"] = "historical"
        grid.desks = d["tables"]
        odom.load(folder / "slam.npz")
        self.recalled = True


class Eyes(Source):
    def detect(self, f, d):
        hits = super().detect(f, d)
        event = self.events[-1]
        self.book.objects(hits, d, event["t"], event["stage"])
        return hits
