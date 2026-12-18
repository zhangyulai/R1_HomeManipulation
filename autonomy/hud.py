"""Time-indexed V3 overlays. All map coordinates are in the recorded world frame."""

from functools import lru_cache
from math import atan2, cos, sin

import numpy as np
from PIL import Image, ImageDraw

from rendering.renderer import font
from rendering.tabletop import TARGETS

PHASE = {
    "INIT": "Start",
    "STAND": "Stabilize",
    "SCAN": "Scan the room",
    "EXPLORE": "Explore",
    "NAV_SOURCE": "Approach pickup table",
    "NAV_GOAL": "Approach delivery table",
    "YIELD": "Yield to obstacle",
    "SURVEY_B": "Survey delivery table",
    "RELOCALIZE": "Relocalize",
    "DWA": "Local navigation",
    "VERIFY_DELIVERY": "Check delivery",
    "NAVIGATE_TO_TABLE_A": "Approach pickup table",
    "NAVIGATE_TO_TABLE_B": "Approach delivery table",
    "ALIGN_TABLE_A": "Align for pickup",
    "ALIGN_TABLE_B": "Align for delivery",
    "PRE_GRASP": "Reach",
    "OPEN_GRIPPER": "Open gripper",
    "APPROACH_CAN": "Approach object",
    "CLOSE_GRIPPER": "Grasp",
    "VERIFY_GRASP": "Check grasp",
    "LIFT_CAN": "Lift",
    "CARRY_POSE": "Secure load",
    "TURN_TO_TARGET": "Turn",
    "PRE_PLACE": "Reach",
    "LOWER_CAN": "Lower object",
    "VERIFY_TABLE_CONTACT": "Check table contact",
    "RELEASE_CAN": "Release",
    "RETRACT_ARM": "Retract",
    "FINAL_STAND": "Stand",
    "SUCCESS": "Delivered",
}

INK = "#08191f"
TEXT = "#f4f8f5"
MINT = "#62f0d1"
OCCUPIED = "#e7e9df"
MOVING = "#ff795d"
SIZE = 336
X, Y = 10, 44
PANEL = (SIZE + 2 * X, Y + SIZE + 42)
PADDING = 28


@lru_cache(maxsize=96)
def title(phase, target, side):
    """Only show the arm after it has been selected in the telemetry."""
    name, color = TARGETS.get(target, ("", MINT))
    action = PHASE.get(phase, phase.replace("_", " ").capitalize())
    detail = "   /   ".join(
        label
        for label in (name, side.title() + " arm" if side in ("left", "right") else "")
        if label
    )
    face, sub = font(22, True), font(19, True)
    divider = round(face.getlength(action)) + 57
    label = Image.new(
        "RGBA", (divider + (round(sub.getlength(detail)) + 34 if detail else 0), 50)
    )
    pen = ImageDraw.Draw(label)
    pen.rounded_rectangle((0, 0, label.width - 1, 49), 12, fill=(7, 22, 29, 224))
    pen.ellipse((16, 18, 30, 32), fill=color)
    pen.text((41, 24), action, font=face, fill=TEXT, anchor="lm")
    if detail:
        pen.line((divider, 13, divider, 37), fill="#709393")
        pen.text((divider + 16, 24), detail, font=sub, fill="#d5e5e7", anchor="lm")
    return label


def panel(meters):
    canvas = Image.new("RGBA", PANEL)
    draw = ImageDraw.Draw(canvas)
    draw.rounded_rectangle(
        (0, 0, canvas.width - 1, canvas.height - 1),
        13,
        fill=(7, 22, 29, 230),
        outline=(234, 243, 237, 173),
    )
    draw.text((15, 22), "OCCUPANCY MAP", font=font(17, True), fill=TEXT, anchor="lm")
    # A scale and north arrow refer to the grid axes, not the camera yaw.
    tick = round(2 * SIZE / meters)
    draw.line(
        [(238, 18), (238, 24), (238 + tick, 24), (238 + tick, 18)], fill=TEXT, width=2
    )
    draw.text((229, 22), "2 m", font=font(15, True), fill=TEXT, anchor="rm")
    draw.text((311, 22), "N", font=font(16, True), fill=TEXT, anchor="mm")
    draw.polygon([(333, 11), (341, 31), (333, 27), (325, 31)], fill=TEXT)
    y = Y + SIZE + 21
    draw.line((16, y, 36, y), fill=MINT, width=3)
    for x, name, color in [
        (46, "Route", None),
        (142, "Occupied", OCCUPIED),
        (268, "Moving", MOVING),
    ]:
        if color:
            draw.rounded_rectangle((x - 23, y - 6, x - 11, y + 6), 2, fill=color)
        draw.text((x, y), name, font=font(16, True), fill=TEXT, anchor="lm")
    return canvas


def arrow(yaw):
    # Render only the small marker at 4x to keep turns smooth without
    # blurring the boundaries between occupied and unknown cells.
    icon = Image.new("RGBA", (144, 144))
    draw = ImageDraw.Draw(icon)
    points = []
    for forward, left in [(14, 0), (-10, 10), (-6, 0), (-10, -10)]:
        x = cos(yaw) * forward - sin(yaw) * left
        y = sin(yaw) * forward + cos(yaw) * left
        points.append((round(72 + 4 * x), round(72 - 4 * y)))
    draw.polygon(points, fill="#ffd45e")
    draw.line([*points, points[0]], fill=INK, width=8, joint="curve")
    return icon.resize((36, 36), Image.Resampling.LANCZOS)


class LiveMap:
    """Render the latest known occupancy and *its own* planned route together."""

    def __init__(self, source):
        self.times = np.asarray(source["grid_time"], float)
        self.grid = np.asarray(source["grid"])
        self.paths = np.asarray(source["paths"], float)
        self.origin = np.asarray(source["origin"], float)
        self.resolution = float(source["resolution"])
        if (
            self.grid.ndim != 3
            or self.grid.shape[1] != self.grid.shape[2]
            or not self.grid.size
            or self.grid.dtype != np.uint8
            or self.grid.max() > 3
            or self.times.shape != (len(self.grid),)
            or not np.isfinite(self.times).all()
            or np.any(np.diff(self.times) < 0)
            or self.paths.ndim != 3
            or len(self.paths) != len(self.grid)
            or self.paths.shape[2] != 2
            or self.origin.shape != (2,)
            or not np.isfinite(self.origin).all()
            or not np.isfinite(self.resolution)
            or self.resolution <= 0
        ):
            raise ValueError("Invalid occupancy trace")
        self.meters = self.resolution * self.grid.shape[1]
        self.base = panel(self.meters)
        self.palette = np.array(
            [[19, 38, 49], [65, 100, 110], [231, 233, 223], [255, 121, 93]], np.uint8
        )
        self.index = None
        self.card = None
        self.lattice = Image.new("RGBA", (SIZE, SIZE))
        lines = ImageDraw.Draw(self.lattice)
        for p in np.arange(0, self.meters, 1.0):
            z = round(p * SIZE / self.meters)
            lines.line((z, 0, z, SIZE), fill=(230, 246, 248, 16))
            lines.line((0, SIZE - z, SIZE, SIZE - z), fill=(230, 246, 248, 16))

    def snapshot(self, now):
        # Before the first observation the empty grid is entirely unknown.
        return int(np.searchsorted(self.times, now, side="right")) - 1

    def project(self, point):
        x, y = (np.asarray(point) - self.origin) * SIZE / self.meters
        return round(float(x)), round(float(SIZE - y))

    def background(self, index):
        grid = (
            self.grid[index] if index >= 0 else np.zeros(self.grid.shape[1:], np.uint8)
        )
        image = Image.fromarray(self.palette[grid[::-1]]).resize(
            (SIZE, SIZE), Image.Resampling.NEAREST
        )
        image.paste(self.lattice, (0, 0), self.lattice)
        if index >= 0:
            path = self.paths[index]
            good = np.flatnonzero(np.isfinite(path).all(axis=1))
            draw = ImageDraw.Draw(image)
            for ids in np.split(good, np.flatnonzero(np.diff(good) > 1) + 1):
                if not len(ids):
                    continue
                line = [self.project(p) for p in path[ids]]
                if len(line) > 1:
                    draw.line(line, fill=INK, width=6, joint="curve")
                    draw.line(line, fill=MINT, width=3, joint="curve")
                x, y = line[-1]
                draw.ellipse(
                    (x - 5, y - 5, x + 5, y + 5), fill=MINT, outline=INK, width=2
                )
        card = self.base.copy()
        card.paste(image, (X, Y))
        return card

    def paste(self, frame, now, q):
        index = self.snapshot(now)
        if index != self.index:
            self.card = self.background(index)
            self.index = index
        x, y = self.project(q[:2])
        w, a, b, c = q[3:7]
        yaw = atan2(2 * (w * c + a * b), 1 - 2 * (b * b + c * c))
        base = frame.height - PADDING - PANEL[1]
        frame.paste(self.card, (PADDING, base), self.card)
        icon = arrow(yaw)
        frame.paste(icon, (PADDING + X + x - 18, base + Y + y - 18), icon)
