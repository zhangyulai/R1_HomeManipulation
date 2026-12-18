"""Display V5.1 perception in the current start frame, on the exposure clock."""

from copy import copy

import numpy as np
from PIL import ImageDraw
from scipy.ndimage import distance_transform_edt, maximum_filter

from autonomy.hud import INK, MINT, PANEL, TEXT, X, Y, LiveMap
from v5.hud import Dashboard as Base, GOLD, ICE, card, face, until

STATUS = (28, 244)
STATUS_SIZE = (PANEL[0], 124)
FRONT = "#bd9dff"
PRIOR = "#9fa8bb"


def panel(revisit, meters):
    out = card(PANEL, "LOCAL MAP", "+X   ↑")
    pen = ImageDraw.Draw(out)
    width = round(2 * (PANEL[0] - 2 * X) / meters)
    pen.line([(276 - width, 17), (276 - width, 23), (276, 23), (276, 17)], fill=TEXT, width=2)
    pen.text((268 - width, 20), "2 m", font=face(14), fill=TEXT, anchor="rm")
    keys = [("Trail", GOLD), ("Plan", MINT)]
    keys.extend([("Prior", PRIOR), ("Now", ICE)] if revisit else [("Frontier", FRONT)])
    for i, (name, color) in enumerate(keys):
        x = 15 + i * (86 if revisit else 106)
        y = PANEL[1] - 21
        pen.line((x, y, x + 15, y), fill=color, width=4)
        pen.text((x + 22, y), name, font=face(14), fill=TEXT, anchor="lm")
    return out


def match_panel(match, views):
    """The confidence score belongs to one accepted fit, not to every frame."""
    accent = MINT if match else GOLD
    heading = "RELOCALIZED" if match else "FINDING POSE"
    stamp = f"at {match['t']:.2f} s" if match else f"{views} head views"
    out = card(STATUS_SIZE, heading, stamp, accent)
    pen = ImageDraw.Draw(out)
    pen.text((15, 50), "Match confidence", font=face(15), fill=TEXT, anchor="lm")
    value = f"{match['confidence']:.1%}" if match else "Pending"
    pen.text((341, 50), value, font=face(16), fill=accent, anchor="rm")
    pen.rounded_rectangle((15, 69, 341, 75), 3, fill="#30444e")
    if match and match["confidence"] > 0:
        pen.rounded_rectangle(
            (15, 69, 15 + round(326 * match["confidence"]), 75), 3, fill=accent
        )
    count = str(match["inliers"]) if match else "—"
    error = f"{match['residual_mm']:.2f} mm" if match else "—"
    matched = str(match["views"]) if match else "—"
    pen.text((15, 100), f"Inliers {count}", font=face(14), fill=TEXT, anchor="lm")
    pen.text((118, 100), f"Views {matched}", font=face(14), fill=TEXT, anchor="lm")
    pen.text((341, 100), f"Residual {error}", font=face(14), fill=TEXT, anchor="rm")
    for x in [107, 190]:
        pen.line((x, 90, x, 110), fill="#4a646d")
    return out


def survey_panel(active, cells, count, views, resolution):
    out = card(
        STATUS_SIZE,
        "FRONTIER SCAN" if active else "LOCAL MAPPING",
        f"{views} head views",
        FRONT if active else MINT,
    )
    pen = ImageDraw.Draw(out)
    pen.line((15, 40, 341, 40), fill="#4a646d")
    for x, title, value in (
        (15, "Mapped area", f"{cells*resolution**2:.1f} m²"),
        (201, "Landmarks", str(count)),
    ):
        pen.text((x, 62), title, font=face(15), fill="#b6cbcf", anchor="lm")
        pen.text((x, 94), value, font=face(22), fill=TEXT, anchor="lm")
    return out


def observed_at(source, shape, origin, resolution):
    """Earliest timestamp of an actual current-session RGB-D point per XY cell."""
    points = np.asarray(source["cloud_xyzrgb"])
    indices = np.floor((points[:, :2] - origin) / resolution).astype(int)
    bounded = np.all((indices >= 0) & (indices < shape[::-1]), axis=1)
    first = np.full(shape, np.inf)
    u, v = indices[bounded].T
    np.minimum.at(first, (v, u), np.asarray(source["cloud_t"])[bounded])
    return first.T[:, ::-1]


def fronts(actions):
    windows = []
    for event in actions:
        if event.get("kind") != "frontier" or "t" not in event or "end_s" not in event:
            continue
        start, stop = float(event["t"]), float(event["end_s"])
        goal = np.asarray(event["goal"], float)
        if not 0 <= start < stop or goal.shape != (3,) or not np.isfinite(goal).all():
            raise ValueError("Invalid recorded frontier stop")
        windows.append(dict(t=start, end_s=stop, goal=goal.tolist()))
    return windows


class Dashboard(Base):
    def __init__(self, source, run, sensors, labels):
        self.match = run["registration"]
        self.revisit = self.match is not None
        self.align_s = None
        if self.revisit:
            m = self.match
            self.align_s = float(m["t"])
            if (
                not 0 <= self.align_s <= run["duration_s"]
                or not 0 <= m["confidence"] <= 1
                or m["inliers"] < 0
                or not np.isfinite(m["residual_mm"])
                or m["residual_mm"] < 0
            ):
                raise ValueError("Invalid visual registration")
        # V5 uses the same marker geometry for all named supports. Give
        # furniture its own stable track ID and do not backdate a fitted
        # landmark to its first contributing pixel.
        self.furniture = []
        for item in run["furniture"]:
            label = item["label"]
            t = max(float(item["t"]), self.align_s or 0.0)
            self.furniture.append(
                dict(
                    t=t,
                    kind="furniture",
                    label=label,
                    id=item.get("id", label),
                    xyz=item["xyz"],
                )
            )
        items = [e for e in run["semantic_events"] if e["kind"] != "furniture"]
        items.extend(dict(e, kind="source") for e in self.furniture)
        super().__init__(source, dict(run, semantic_events=items), sensors, labels)
        self.windows = fronts(run.get("actions", []))
        # A scan can start before turning to verify a safe stance. Only
        # mark the committed waypoint after a planned route reaches it.
        for e in self.windows:
            e["committed_s"] = None
            for t, route in zip(self.times, self.paths):
                if e["t"] <= t < e["end_s"]:
                    path = route[np.isfinite(route).all(axis=1)]
                    if len(path) > 1 and np.allclose(
                        path[-1], e["goal"][:2], atol=1e-5, rtol=0
                    ):
                        e["committed_s"] = float(t)
                        break
        self.head_times = np.asarray(
            [e["t"] for e in run["observations"] if e["camera"] == "head"]
        )
        prior = np.asarray(source["prior_grid"])
        shape = self.grid.shape[1:]
        if (
            prior.shape != shape
            or not np.isin(prior, [0, 1, 2]).all()
            or (not self.revisit and prior.any())
        ):
            raise ValueError("Unexpected prior occupancy grid")
        self.prior = prior.T[:, ::-1]
        self.hits = observed_at(source, shape, self.origin, self.resolution)
        self.base = panel(self.revisit, self.meters)
        self.palette = np.array(
            [
                (19, 38, 49),
                (54, 116, 138),
                (220, 244, 251),
                (255, 121, 93),
                (50, 61, 78),
                (149, 157, 176),
                (189, 157, 255),
            ],
            np.uint8,
        )
        self.panel_key = self.layers_key = None

    def background(self, index):
        grid = self.grid[index].copy() if index >= 0 else np.zeros_like(self.prior)
        self.cells = int(np.count_nonzero(grid))
        if self.aligned:
            # The fused trace has no independent visibility mask. Preserve
            # coincident prior cells in grey unless a current cloud hit or a
            # grid change provides positive evidence in this session.
            old = (self.prior > 0) & (self.prior == grid) & (self.hits > self.now)
            if index < 0 or self.times[index] < self.align_s:
                old |= (self.prior > 0) & (grid == 0)
            grid[old] = self.prior[old] + 3
        elif not self.revisit:
            # Match the controller's frontier mask. This band represents
            # potential viewpoints, not a set of approved walking targets.
            edge = maximum_filter(grid == 0, size=5) & (grid == 1)
            clear = distance_transform_edt(grid != 2) * self.resolution
            grid[edge & (clear > 0.46)] = 6
        # Render one snapshot with V5's exact route projection, including
        # its handling of missing path segments and the blank initial map.
        layer = copy(self)
        layer.grid = grid[None]
        layer.paths = self.paths[index : index + 1] if index >= 0 else np.empty((1, 0, 2))
        return LiveMap.background(layer, 0)

    def annotate(self, base, n, target, walked):
        out = super().annotate(base, n, target, walked)
        if self.committed:
            x, y = self.project(self.windows[self.active]["goal"][:2])
            pen = ImageDraw.Draw(out)
            for radius, color in ((10, INK), (8, FRONT)):
                pen.ellipse(
                    (X + x - radius, Y + y - radius, X + x + radius, Y + y + radius),
                    outline=color,
                    width=2,
                )
        return out

    def paste(self, frame, now, q):
        self.now = now
        self.aligned = self.revisit and now >= self.align_s
        self.active = next(
            (i for i, e in enumerate(self.windows) if e["t"] <= now < e["end_s"]), None
        )
        commit = None if self.active is None else self.windows[self.active]["committed_s"]
        self.committed = commit is not None and now >= commit
        # A match or exposure may arrive between grid exports. Update the
        # display then, without incrementing the map's recorded update count.
        layers = (
            self.aligned,
            self.active,
            self.committed,
            until(self.cloud.times, now) if self.aligned else 0,
        )
        if layers != self.layers_key:
            self.index = self.key = None
            self.layers_key = layers
        super().paste(frame, now, q)
        views = int(until(self.head_times, now))
        n = until(self.events, now)
        key = (self.aligned, self.active, self.index, n, views)
        if key != self.panel_key:
            if self.revisit:
                self.status = match_panel(self.match if self.aligned else None, views)
            else:
                count = len({e.get("id", e["label"]) for e in self.objects[:n]})
                self.status = survey_panel(
                    self.active is not None, self.cells, count, views, self.resolution
                )
            self.panel_key = key
        frame.paste(self.status, STATUS, self.status)

    def report(self, grid, clock):
        data = super().report(grid, clock)
        first = None
        if self.revisit:
            first = int(np.searchsorted(clock, self.align_s))
            if first >= len(clock) or clock[first] < self.align_s:
                raise ValueError("Match outside the movie clock")
        data["localization"] = dict(
            xy=list(STATUS),
            size=list(STATUS_SIZE),
            mode="revisit" if self.revisit else "explore",
            match=self.match,
            first_match_frame=first,
            future_frames=0,
        )
        data["grid"].update(
            history_visible_s=self.align_s,
            history_cells=int(np.count_nonzero(self.prior)),
            history_rule="Prior occupancy in grey. Changed cells and current RGB-D surface evidence in blue.",
            furniture_events=self.furniture,
            frontier_intervals=self.windows,
        )
        data["cloud"].update(
            source="current session, voxel-filtered RGB-D", frame="current initial stance"
        )
        return data
