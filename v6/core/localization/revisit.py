"""Align two independent odometry frames before the first navigation command."""

import copy
from pathlib import Path
import json
import cv2
import numpy as np
from scipy.ndimage import distance_transform_edt
from controllers.locomotion import rot
from scripts.safety import inside
from scripts.check_media import digest, require, read_json
from tasks.state_machine import Fault
from .matcher import Atlas, Matcher
from .core import Base
from .survey import file, report
from . import world
from .semantics import SemanticMap


def into_local(xy, fit):
    return (np.asarray(xy) - fit[:2]) @ rot(fit[2])


def align_grid(grid, prior, fit):
    j, i = np.indices(grid.static.shape)
    xy = grid.xy(np.stack((i, j), axis=-1))
    uv = ((xy @ rot(fit[2]).T + fit[:2] - grid.origin) / grid.resolution).astype(int)
    ok = ((uv >= 0) & (uv < 240)).all(-1)
    result = np.zeros_like(grid.static)
    u, v = uv[ok].T
    result[ok] = prior[v, u]
    return result


def memory(grid, book, folder, ref, match):
    # A loaded cell has one weak vote. Contradictory floor and obstacle
    # evidence from the new session can immediately correct it.
    fit = np.array(match["xytheta"])
    t = match["t"]
    with np.load(folder / "map.npz", allow_pickle=False) as data:
        require(
            np.array_equal(data["origin"], grid.origin)
            and data["resolution"] == grid.resolution,
            "grid mismatch",
        )
        prior = align_grid(grid, data["static"], fit)
    grid.static[:] = prior
    grid.votes[:] = np.where(prior == 2, 2, 0)
    grid.distance = distance_transform_edt(grid.static != 2) * grid.resolution
    records = read_json(folder / "places.json")
    for item in records["tables"]:
        d = item["desk"]
        d[:2] = into_local(d[:2], fit).tolist()
        item["yaw"] = float(
            np.arctan2(np.sin(item["yaw"] - fit[2]), np.cos(item["yaw"] - fit[2]))
        )
        item["quality"] -= 0.035
        grid.desks.append(item)
    for key, value in records["landmarks"].items():
        if value["kind"] == "object":
            continue
        y = value["xyz"]
        y[:2] = into_local(y[:2], fit).tolist()
        book.add(t, key, value["label"], value["kind"], y, historical=True)
    grid.record(t, [])
    furniture = copy.deepcopy(ref["furniture"])
    for item in furniture:
        item["xyz"][:2] = into_local(item["xyz"][:2], fit).tolist()
        item["t"] = t
    return prior, furniture


def reference(seed):
    row = read_json(report(f"map_{seed}"))
    folder = file(seed)
    require(
        row["success"] and row["seed"] == seed and len(row["map_sha256"]) == 4,
        "invalid reference",
    )
    for k, h in row["map_sha256"].items():
        require(digest(folder / k) == h, "reference modified")
    return folder, dict(furniture=row["furniture"], map_sha256=row["map_sha256"])


class Revisit(Base):
    def __init__(
        self, seed, order, net, pose, verbose=False, audit=False, archive=False
    ):
        super().__init__(seed, order, net, pose, verbose, audit, archive)
        self.folder, self.ref = reference(seed)
        self.matcher = Matcher(Atlas.load(self.folder / "atlas.npz"))
        self.attempts = []

    def locate(self):
        r = self.r
        pose = r.q.copy()

        def view():
            frame = self.vision.observe(r.d, "head", "relocalize")
            result = self.matcher.observe(frame)
            self.attempts.append(dict(t=round(r.d.time, 5), candidate=result))
            return result

        for sector in range(3):
            if sector:
                self.nav.turn(sector * np.pi * 2 / 3)
            pose = r.q.copy()
            for yaw in [0.0, -0.54, 0.54]:
                q = pose.copy()
                q[20] = yaw * 0.68
                q[35:37] = [0.10, 0.32 * yaw]
                r.move(q, 1.06 if yaw < 0.4 else 1.5, r.phase)
                r.hold(0.16, r.phase)
                candidate = view()
                if candidate and candidate["confidence"] >= 0.31:
                    candidate = dict(
                        candidate, t=round(r.d.time, 5), exposures=len(self.attempts)
                    )
                    self.registration = candidate
                    self.prior_grid, self.prior_furniture = memory(
                        self.nav.grid, self.nav.memory, self.folder, self.ref, candidate
                    )
                    self.sem = SemanticMap(previous=self.prior_furniture)
                    self.nav.memory.recalled = True
                    self.actions.append(dict(kind="relocalized", **candidate))
                    self.nav.log("registered", candidate)
                    r.move(pose, 0.92, r.phase)
                    self.scan("explore")
                    return
            r.move(pose, 0.94, r.phase)
        raise Fault("global RGB-D alignment unconfirmed; translation withheld")

    def explore(self):
        self.s.begin("EXPLORE")
        self.locate()
        if not self.sources() or not self.nav.target("goal"):
            self.panorama()
        self.finish("new-start visual registration and live re-observation")

    def run(self):
        row = super().run()
        row.update(
            reference_files=self.ref["map_sha256"], registration_attempts=self.attempts
        )
        return row


def assess(row):
    delta = world.score_pose(
        world.REFERENCE, np.array(row["apartment_start"]), row.get("registration")
    )
    row.update(
        pose_error=delta,
        localized=bool(delta and delta["xy_mm"] <= 50 and delta["yaw_deg"] <= 3),
    )
    return row
