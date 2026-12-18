"""Causal overlays from the V5 odometer, depth map and perception archives."""

from functools import lru_cache
from hashlib import sha256
from math import pi

import numpy as np
from PIL import Image, ImageDraw

from autonomy.hud import INK, MINT, PADDING, PANEL, SIZE, TEXT, X, Y, LiveMap, arrow
from rendering.renderer import font

MAP = (PADDING, 1080 - PADDING - PANEL[1])
CLOUD = (PADDING, MAP[1] - 250)
SAMPLE = (1508, 106)
CSIZE, SSIZE = (PANEL[0], 238), (384, 256)
HOLD = 2.5
GOLD, ICE = "#ffd45e", "#8acbff"


@lru_cache(maxsize=6)
def face(size):
    return font(size, True)


def card(size, title, right, accent=MINT):
    panel = Image.new("RGBA", size)
    w, h = size
    pen = ImageDraw.Draw(panel)
    pen.rounded_rectangle(
        (0, 0, w - 1, h - 1), 12, fill=(7, 22, 29, 234), outline=(223, 242, 237, 205)
    )
    pen.rounded_rectangle((14, 13, 18, 28), 2, fill=accent)
    pen.text((27, 20), title, font=face(16), fill=TEXT, anchor="lm")
    pen.text((w - 14, 20), right, font=face(15), fill=accent, anchor="rm")
    return panel


def until(times, now):
    """Include observations made exactly at the playback time (also for random access)."""
    return np.searchsorted(times, now, side="right")


class Cloud:
    """An oblique RGB rendering with a per-pixel depth buffer in the local frame."""

    def __init__(self, source):
        data = np.asarray(source["cloud_xyzrgb"], np.float32)
        times = np.asarray(source["cloud_t"], float)
        if (
            data.shape != (times.size, 6)
            or times.ndim != 1
            or not len(times)
            or not np.isfinite(times).all()
            or not np.isfinite(data).all()
            or times.min() < 0
            or data[:, 3:].min() < 0
            or data[:, 3:].max() > 255
        ):
            raise ValueError("Invalid time-stamped RGB point cloud")
        if np.any(np.diff(times) < 0):
            order = times.argsort(kind="stable")
            data, times = data[order], times[order]
        self.times = times
        # The fixed orthographic basis is independent of unseen data. The
        # viewport expands only when an observed point crosses its bounds.
        az, el = np.deg2rad([33, 38])
        a, b, c, d = np.sin(az), np.cos(az), np.sin(el), np.cos(el)
        self.basis = np.array([[a, -b, 0], [-b * c, -a * c, -d], [-b * d, -a * d, c]], np.float32)
        self.xyz = data[:, :3] @ self.basis.T
        self.rgb = np.rint(data[:, 3:]).astype(np.uint8)
        self.n = -1

    def panel(self, n):
        stamp = f"{self.times[n-1]:.2f} s" if n else "Awaiting depth"
        out = card(CSIZE, "3D CLOUD", f"{n:,} pts   /   {stamp}" if n else stamp)
        w, h = CSIZE[0] - 20, CSIZE[1] - 48
        window = Image.new("RGB", (w, h), "#102631")
        if n:
            # Include the origin in the visible extent. No future sensor frame
            # enters the framing, colour or occlusion calculations.
            points = self.xyz[:n]
            lo = np.floor(np.minimum(points.min(0)[:2], -1.0) * 2) / 2
            hi = np.ceil(np.maximum(points.max(0)[:2], 1.0) * 2) / 2
            scale = min([w - 14, h - 14] / (hi - lo))
            shift = ([w, h] - (hi + lo) * scale) * 0.5
            grid = ImageDraw.Draw(window)
            for k in range(-10, 11):
                for line in (([k, -10, 0], [k, 10, 0]), ([-10, k, 0], [10, k, 0])):
                    xy = np.array(line) @ self.basis[:2].T * scale + shift
                    grid.line([tuple(p) for p in xy], fill="#31515c" if not k else "#1d3a47")
            x, y = np.rint(points[:, :2] * scale + shift).astype(np.int32).T
            # Splat each sample onto 2x2 pixels. Break equal-depth ties with
            # acquisition order so a resumed segment reproduces the same view.
            ids = y * w + x
            depth = points[:, 2]
            z = np.full(w * h, -np.inf, np.float32)
            for offset in (0, 1, w, w + 1):
                np.maximum.at(z, ids + offset, depth)
            index = np.full(w * h, -1, np.int32)
            for offset in (0, 1, w, w + 1):
                slot = ids + offset
                match = np.flatnonzero(depth == z[slot])
                np.maximum.at(index, slot[match], match)
            visible = index >= 0
            pixels = np.array(window).reshape(-1, 3)
            pixels[visible] = self.rgb[index[visible]]
            window = Image.fromarray(pixels.reshape(h, w, 3))
        out.paste(window, (10, 38))
        return out

    def paste(self, frame, now):
        n = until(self.times, now)
        if n != self.n:
            self.cached = self.panel(n)
            self.n = n
        frame.paste(self.cached, CLOUD, self.cached)


def rgb_sample(rgb, event, labels):
    """Crop from a single archived exposure; box coordinates are OpenCV xywh."""
    stamp = f"{event['t']:.2f} s"
    name = {"left_wrist": "L WRIST", "right_wrist": "R WRIST"}.get(
        event["camera"], event["camera"].upper()
    )
    out = card(SSIZE, f"{name} / RGB CROP", "SAMPLE  " + stamp, GOLD)
    w, h = SSIZE[0] - 16, SSIZE[1] - 48
    im = Image.fromarray(rgb)
    hits = event["objects"]
    boxes = np.asarray([d["box"] for d in hits], float)
    if boxes.shape != (len(hits), 4) or not np.isfinite(boxes).all() or (boxes[:, 2:] <= 0).any():
        raise ValueError("Invalid detection boxes")
    boxes[:, 2:] += boxes[:, :2]
    lo, hi = boxes[:, :2].min(0), boxes[:, 2:].max(0)
    if (lo < 0).any() or (hi > im.size).any():
        raise ValueError("Detection outside the recorded exposure")
    # Keep all detections in view, zooming when objects occupy very few pixels.
    dims = np.array([w, h])
    ratio = min(np.min(im.size / dims), max(0.78, np.max((hi - lo) * 1.34 / dims)))
    size = np.rint(dims * ratio).astype(int)
    pos = np.clip(np.rint((lo + hi - size) * 0.5), 0, im.size - size).astype(int)
    crop = im.crop((*pos, *(pos + size))).resize((w, h), Image.Resampling.LANCZOS)
    pen = ImageDraw.Draw(crop)
    boxes = np.rint((boxes.reshape(-1, 2) - pos) * dims / size).astype(int).reshape(-1, 4)
    occupied = list(boxes)
    for det, box in zip(hits, boxes):
        label = det["label"]
        title, color = labels.get(label, (label.title(), MINT))
        x, y, r, b = map(int, box)
        pen.rectangle((x - 1, y - 1, r + 1, b + 1), outline=INK, width=3)
        pen.rectangle((x, y, r, b), outline=color, width=2)
        width = round(face(14).getlength(title)) + 12

        # Prefer the space above or below the box, keeping labels away from
        # every other detection. The coloured frame itself remains exact.
        def overlap(a):
            u, v, j, k = a
            return sum(
                max(0, min(j, x1) - max(u, x0)) * max(0, min(k, y1) - max(v, y0))
                for x0, y0, x1, y1 in occupied
            )

        slots = []
        for top in (y - 25, b + 3, y - 50, b + 28):
            for left in ((x + r - width) // 2, x, r - width):
                u = max(1, min(left, w - width - 1))
                v = max(1, min(top, h - 23))
                slots.append((u, v, u + width, v + 22))
        tag = min(slots, key=overlap)
        occupied.append(tag)
        pen.rounded_rectangle(tag, 4, fill=INK, outline=color)
        pen.text((tag[0] + 6, tag[1] + 11), title, fill=TEXT, font=face(14), anchor="lm")
    out.paste(crop, (8, 39))
    return out


class Samples:
    """Show a time-stamped snapshot only after a positive recorded detection."""

    def __init__(self, run, sensors, labels):
        self.sensors, self.labels = sensors, labels
        self.events = run["observations"]
        for key in ("t", "camera", "cycle", "stage", "target"):
            if not np.array_equal(sensors[key], [e[key] for e in self.events]):
                raise ValueError("Exposure and recognition mismatch: " + key)
        if not np.array_equal(sensors["order"], run["order"]) or not np.array_equal(
            sensors["seed"], [run["seed"]]
        ):
            raise ValueError("Exposure mission mismatch")
        self.hashes = sensors["hashes"][:, run["sensors"]["fields"].index("rgb")]
        self.indices = [i for i, e in enumerate(self.events) if e.get("objects")]
        self.times = np.array([self.events[i]["t"] for i in self.indices], float)
        if (
            len(self.hashes) != len(self.events)
            or len(self.events) != run["sensors"]["frames"]
            or not len(self.indices)
            or not np.isfinite(self.times).all()
            or np.any(np.diff(self.times) < 0)
        ):
            raise ValueError("Missing or unordered detection records")
        self.index = -1

    def paste(self, frame, now):
        j = until(self.times, now) - 1
        if j < 0 or now - self.times[j] >= HOLD:
            return
        if self.index != j:
            i = self.indices[j]
            rgb = self.sensors[f"rgb_{i:04d}"]
            if (
                rgb.dtype != np.uint8
                or rgb.ndim != 3
                or rgb.shape[2] != 3
                or sha256(rgb.tobytes()).hexdigest() != self.hashes[i]
            ):
                raise ValueError(f"Corrupt RGB sample {i}")
            self.cached = rgb_sample(rgb, self.events[i], self.labels)
            self.index = j
        frame.paste(self.cached, SAMPLE, self.cached)


def map_panel(meters):
    out = card(PANEL, "SEMANTIC MAP", "+X   ↑")
    pen = ImageDraw.Draw(out)
    width = round(2 * SIZE / meters)
    pen.line([(276 - width, 17), (276 - width, 23), (276, 23), (276, 17)], fill=TEXT, width=2)
    pen.text((268 - width, 20), "2 m", font=face(14), fill=TEXT, anchor="rm")
    for i, (text, tint) in enumerate((("Trail", GOLD), ("Route", MINT), ("Moving", "#ff795d"))):
        x, y = (17, 120, 230)[i], PANEL[1] - 21
        pen.line((x, y, x + 18, y), fill=tint, width=4)
        pen.text((x + 27, y), text, font=face(15), fill=TEXT, anchor="lm")
    return out


class Dashboard(LiveMap):
    """Keep map layers in the robot's initial frame, independent of the film camera."""

    def __init__(self, source, run, sensors, labels):
        super().__init__(source)
        # Input storage order is [y,x], axis 0 increasing with y. With +x
        # forward (up) and +y left we need [x,-y] before LiveMap flips rows.
        self.grid = self.grid.transpose(0, 2, 1)[:, :, ::-1]
        self.base = map_panel(self.meters)
        self.cloud = Cloud(source)
        self.samples = Samples(run, sensors, labels)
        self.labels = labels
        self.objects = sorted(run["semantic_events"], key=lambda e: e["t"])
        self.events = np.array([e["t"] for e in self.objects], float)
        if (
            not len(self.events)
            or not np.isfinite(self.events).all()
            or any(
                e["kind"] not in {"source", "goal", "object"}
                or np.shape(e["xyz"]) != (3,)
                or not np.isfinite(e["xyz"]).all()
                for e in self.objects
            )
        ):
            raise ValueError("Missing or invalid semantic events")
        self.t = np.asarray(source["time"])
        self.odom = np.asarray(source["odom"])
        self.targets = source["label"]
        if self.odom.shape != (len(self.t), 3) or not np.isfinite(self.odom).all():
            raise ValueError("Expected one odometry estimate per trace sample")
        # Keep only pixel transitions. At display time use the prefix ending
        # at the CURRENT odometry sample, never a simplified future polyline.
        uv = np.rint(
            SIZE - (self.odom[:, [1, 0]] - self.origin[::-1]) * SIZE / self.meters
        ).astype(int)
        steps = np.r_[True, np.any(np.diff(uv, axis=0), axis=1)]
        self.walk_time = self.t[steps]
        self.trail = [tuple(p) for p in uv[steps].tolist()]
        self.key = None

    def project(self, point):
        x, y = super().project(point)
        return y, SIZE - x

    def annotate(self, base, n, target, walked):
        image = base.crop((X, Y, X + SIZE, Y + SIZE))
        pen = ImageDraw.Draw(image)
        if walked > 1:
            pen.line(self.trail[:walked], fill=INK, width=4)
            pen.line(self.trail[:walked], fill=GOLD, width=2)
        # Latest remembered location per track, not a live free-body position.
        known = {e.get("id", e["label"]): e for e in self.objects[:n]}
        tags = []
        for e in known.values():
            x, y = self.project(e["xyz"][:2])
            if not (0 <= x < SIZE and 0 <= y < SIZE):
                continue
            name = e["label"]
            if e["kind"] == "object":
                title, color = self.labels.get(name, (name.title(), MINT))
                if name == target:
                    tags.insert(0, (x, y, title, color))
                pen.ellipse((x - 3, y - 3, x + 3, y + 3), fill=color, outline=INK)
            else:
                alias = e.get("id", name).replace("_", " ").title()
                tags.append((x, y, alias, ICE))
                pen.rectangle((x - 4, y - 4, x + 4, y + 4), outline=ICE, width=2)
        # Keep text at the outer edge of the map, offsetting crowded tags.
        occupied = [[], []]
        for x, y, title, color in tags:
            left = x < SIZE // 2
            rows = occupied[int(left)]
            free = [k for k in range(15, SIZE - 14) if all(abs(k - r) >= 27 for r in rows)]
            if not free:
                continue
            row = min(free, key=lambda k: abs(k - y))
            rows.append(row)
            w = round(face(14).getlength(title)) + 14
            u = 6 if left else SIZE - w - 6
            v = u + w if left else u
            line = [(x, y), ((x + v) // 2, row), (v, row)]
            pen.line(line, fill=INK, width=3)
            pen.line(line, fill=color, width=1)
            pen.rounded_rectangle((u, row - 11, u + w, row + 11), 5, fill=INK, outline=color)
            pen.text((u + 7, row), title, font=face(14), fill=TEXT, anchor="lm")
        card = base.copy()
        card.paste(image, (X, Y))
        return card

    def paste(self, frame, now, q):
        self.cloud.paste(frame, now)
        self.samples.paste(frame, now)
        i = self.snapshot(now)
        if i != self.index:
            self.card = self.background(i)
            self.index = i
        j = until(self.t, now) - 1
        if j < 0:
            raise ValueError("No odometry for displayed instant")
        key = (i, until(self.events, now), self.targets[j], until(self.walk_time, now))
        if key != self.key:
            self.annotated = self.annotate(self.card, *key[1:])
            self.key = key
        frame.paste(self.annotated, MAP, self.annotated)
        x, y = self.project(self.odom[j, :2])
        marker = arrow(float(self.odom[j, 2]) + pi / 2)
        frame.paste(marker, (MAP[0] + X + x - 18, MAP[1] + Y + y - 18), marker)

    def report(self, grid, clock):
        def audit(times):
            indices = until(times, clock)
            valid = indices > 0
            if not valid.any() or np.any(times[indices[valid] - 1] > clock[valid]):
                raise ValueError("Invalid overlay timing")
            return indices

        points = audit(self.cloud.times)
        seen = audit(self.events)
        captures = audit(self.samples.times)
        grid.pop("north")
        grid.update(
            axes="initial +X up, +Y left",
            trail="odom",
            semantic_events=len(self.events),
            events_used=int(seen[-1]),
        )
        cloud = dict(
            xy=list(CLOUD),
            size=list(CSIZE),
            points=len(self.cloud.times),
            displayed_points=int(points[-1]),
            updates=len(np.unique(points[points > 0])),
            frame="initial stance",
            projection="orthographic",
            future_frames=0,
        )
        intervals = []
        for j, i in enumerate(self.samples.indices):
            t = float(self.samples.times[j])
            ids = np.flatnonzero((captures == j + 1) & (clock - t < HOLD))
            if not len(ids):
                continue
            e = self.samples.events[i]
            intervals.append(
                dict(
                    exposure=i,
                    t=t,
                    first=int(ids[0]),
                    stop=int(ids[-1] + 1),
                    camera=e["camera"],
                    labels=[d["label"] for d in e["objects"]],
                )
            )
        detections = dict(
            xy=list(SAMPLE),
            size=list(SSIZE),
            source="controller RGB crop",
            hold_s=HOLD,
            exposures=len(self.samples.indices),
            intervals=intervals,
            future_frames=0,
        )
        return dict(grid=grid, cloud=cloud, detections=detections)
