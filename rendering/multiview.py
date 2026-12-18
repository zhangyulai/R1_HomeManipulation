"""Frame-locked head and wrist movies with a per-image RGB overlay.

The outlines are computed on decoded camera pixels for visualization only.
The phase strip is separate telemetry. It never supplies input to the detector.
"""

from contextlib import contextmanager, ExitStack
import json
import subprocess

import cv2
import numpy as np
from PIL import Image, ImageDraw

from rendering.renderer import Film, font, digest, FPS
from scripts.safety import inside, guard


# Name, physical camera, screen label, upper left corner and 16:9 viewport.
PANELS = [
    ("08_first_person", "head_camera", "HEAD", (48, 164), (1216, 684)),
    ("13_left_wrist", "left_wrist_camera", "LEFT WRIST", (1296, 164), (576, 324)),
    ("12_wrist", "right_wrist_camera", "RIGHT WRIST", (1296, 524), (576, 324)),
]
PAPER = "#f6f6ef"
PAPER_RGB = (246, 246, 239)
SUBTLE = "#a6bfbd"
COPPER = "#fcaf75"
MINT = (101, 255, 209)
DARK = (7, 36, 34)


@contextmanager
def frames(panel, expected, count):
    name, camera, _, _, (w, h) = panel
    path = inside(f"outputs/videos/{name}.mp4")
    info = json.loads(inside(f"outputs/reports/{name}.json").read_text())
    require = dict(camera=camera, frames=count, file=path.name, fps=FPS, start_s=0.,
                   source_sha256=expected["source_sha256"], robot_sha256=expected["robot_sha256"])
    for key, value in require.items():
        if info.get(key) != value:
            raise ValueError(f"Camera {name} differs in {key}")
    if info["sha256"] != digest(path):
        raise ValueError(f"Modified camera movie {name}")
    args = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-threads", "2", "-i", str(path),
        "-map", "0:v:0", "-filter_threads", "1", "-vf", f"scale={w}:{h}:flags=lanczos",
        "-vsync", "0", "-pix_fmt", "rgb24", "-threads", "1", "-f", "rawvideo", "-",
    ]
    with subprocess.Popen(args, stdout=subprocess.PIPE) as proc:
        def get():
            raw = proc.stdout.read(w * h * 3)
            if len(raw) != w * h * 3:
                raise RuntimeError(f"Short camera stream {name}")
            return np.frombuffer(raw, dtype=np.uint8).reshape(h, w, 3)

        try:
            yield get
            if proc.stdout.read(1):
                raise ValueError(f"Extra frames in {name}")
        finally:
            proc.stdout.close()
        if proc.wait():
            raise RuntimeError(f"Camera decode error {name}")


def find_can(rgb):
    """Choose an unambiguous red component in this image. Never reuse an old location."""
    from vision.detector import mask_rgb

    height, width = rgb.shape[:2]
    mask = mask_rgb(rgb)
    if mask.shape != (height, width) or mask.dtype != np.uint8:
        raise ValueError("mask_rgb must return a uint8 mask at the input resolution")
    minimum = max(55, round(width * height * .00010))
    if cv2.countNonZero(mask) < minimum:
        return None
    # Bridge narrow lettering and the gold stripe, preserving the external silhouette.
    side = max(3, round(width * .008) | 1)
    joined = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, np.ones((side, side), np.uint8))
    contours, _ = cv2.findContours(joined, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    candidates = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if (min(w, h) < 7 or not .28 < w / h < 2.6 or x < 2 or y < 2
                or x + w >= width - 1 or y + h >= height - 1):
            continue
        area = cv2.contourArea(contour)
        if not minimum <= area <= width * height * .28 or area < .29 * w * h:
            continue
        hull = cv2.contourArea(cv2.convexHull(contour))
        if area < .59 * hull:
            continue
        roi = np.zeros((h, w), np.uint8)
        cv2.drawContours(roi, [contour], 0, 255, cv2.FILLED, offset=(-x, -y))
        pixels = cv2.bitwise_and(roi, mask[y:y+h, x:x+w])
        n = cv2.countNonZero(pixels)
        if n < max(minimum, .44 * area):
            continue
        red, green, blue, _ = cv2.mean(rgb[y:y+h, x:x+w], mask=pixels)
        if green > blue + 7 or red < max(68, 2.2 * green + 12, 1.25 * blue + 12):
            continue
        # A C-shaped region around a white gripper may have a centroid on the
        # occlusion. Preserve the centre of the visible red pixels in that case.
        moments = cv2.moments(pixels, binaryImage=True)
        centre = x + moments["m10"] / n, y + moments["m01"] / n
        if n < .45 * w * h and cv2.pointPolygonTest(contour, centre, False) < 0:
            continue
        candidates.append((n, contour, centre))
    candidates.sort(key=lambda item: item[0], reverse=True)
    if not candidates:
        return None
    # The gripping fingers can split the label into two visible red regions.
    # Draw both boundaries without filling in the fingers between them.
    n, main, centre = candidates[0]
    x, y, w, h = cv2.boundingRect(main)
    if len(candidates) > 1:
        m, second, other = candidates[1]
        a, b, u, v = cv2.boundingRect(second)
        overlap = min(x + w, a + u) - max(x, a)
        gap = max(y, b) - min(y + h, b + v)
        ratio = (w + u - overlap) / (h + v + gap)
        if (m > .10 * n and overlap > .35 * min(w, u) and gap < .55 * min(w, u)
                and .28 < ratio < 1.7):
            centre = tuple(round((n * q + m * r) / (n + m)) for q, r in zip(centre, other))
            return [main, second], centre
        if m > .48 * n:
            return None
    if w > 1.95 * h:
        return None
    return [main], tuple(map(round, centre))


def annotate(rgb):
    target = find_can(rgb)
    if target is None:
        return Image.fromarray(rgb), False
    contours, centre = target
    layer = rgb.copy()
    x, y = centre
    radius = min(10, max(5, round(np.sqrt(cv2.contourArea(contours[0])) * .10)))
    for color, thickness in ((DARK, 3), (MINT, 1)):
        cv2.drawContours(layer, contours, -1, color, thickness, cv2.LINE_AA)
        cv2.circle(layer, centre, radius, color, thickness, cv2.LINE_AA)
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a = (x + dx * (radius - 2), y + dy * (radius - 2))
            b = (x + dx * (radius + 5), y + dy * (radius + 5))
            cv2.line(layer, a, b, color, thickness, cv2.LINE_AA)
    cv2.circle(layer, centre, 2, PAPER_RGB, -1, cv2.LINE_AA)
    return Image.fromarray(layer), True


def backdrop():
    base = Image.new("RGB", (1920, 1080), "#0f2024")
    draw = ImageDraw.Draw(base)
    draw.text((48, 59), "R1", font=font(39, True), fill=COPPER, anchor="lm")
    draw.line((128, 41, 128, 77), fill="#4c6567", width=2)
    draw.text((160, 59), "ONBOARD VISION", font=font(34, True), fill=PAPER, anchor="lm")
    draw.text((1872, 59), "3 CAMERAS     /     SYNCHRONIZED     /     30 FPS",
              font=font(19, True), fill=SUBTLE, anchor="rm")
    draw.line((48, 108, 1872, 108), fill="#384e53", width=2)
    for number, (_, _, title, (x, y), _) in enumerate(PANELS, 1):
        draw.text((x, y - 19), f"0{number}", font=font(17, True), fill=COPPER, anchor="lm")
        draw.text((x + 40, y - 19), title, font=font(17, True), fill=PAPER, anchor="lm")
    draw.text((48, 895), "TASK PHASE", font=font(16, True), fill=SUBTLE, anchor="lm")
    draw.text((1872, 895), "SIMULATION TIME", font=font(16, True), fill=SUBTLE, anchor="rm")
    draw.line((48, 992, 1872, 992), fill="#364c50", width=5)
    draw.ellipse((49, 1025, 62, 1038), outline=MINT, width=2)
    draw.line((46, 1031, 65, 1031), fill=MINT, width=1)
    draw.line((55, 1022, 55, 1041), fill=MINT, width=1)
    draw.text((80, 1032), "RGB OVERLAY    /    RED CAN CONTOUR + CENTROID",
              font=font(16, True), fill=SUBTLE, anchor="lm")
    return base


def panel_frame(base, images, phase, index, count, limit):
    frame = base.copy()
    draw = ImageDraw.Draw(frame)
    detected = []
    for rgb, (_, _, _, offset, size) in zip(images, PANELS, strict=True):
        image, seen = annotate(rgb)
        if image.size != size:
            raise ValueError("Unexpected camera size")
        frame.paste(image, offset)
        detected.append(seen)
        if seen:
            pos = (offset[0] + size[0], offset[1] - 19)
            draw.text(pos, "CAN", font=font(16, True), fill=MINT, anchor="rm")
            x, y = pos
            draw.ellipse((x - 56, y - 4, x - 48, y + 4), fill=MINT)
    t = min(index / FPS, limit)
    draw.text((48, 941), phase.replace("_", " "), font=font(36, True), fill=PAPER, anchor="lm")
    draw.text((1872, 941), f"{t:05.2f}   /   {limit:05.2f} s", font=font(30), fill=PAPER, anchor="rm")
    draw.line((48, 992, 48 + round(1824 * t / limit), 992), fill=COPPER, width=5)
    draw.text((1872, 1032), f"FRAME   {index+1:04d}   /   {count:04d}",
              font=font(16, True), fill=SUBTLE, anchor="rm")
    return frame, detected


def compose():
    guard()
    with np.load(inside("outputs/traces/demo.npz"), allow_pickle=False) as trace:
        phase = trace["phase"]
        hz = float(trace["fps"])
        limit = (len(phase) - 1) / hz
    count = round(limit * FPS) + 1
    base = backdrop()
    with Film("09_multi_camera", "demo", "three_synchronized_cameras") as sink, ExitStack() as stack:
        sources = [stack.enter_context(frames(panel, sink.info, count)) for panel in PANELS]
        names = [panel[0] for panel in PANELS]
        sink.info["inputs"] = names
        sink.info["input_sha256"] = {n: digest(f"outputs/videos/{n}.mp4") for n in names}
        hits = dict.fromkeys(names, 0)
        sink.info["overlay"] = {
            "method": "RGB mask, silhouette and centroid on decoded images",
            "visualization_only": True,
            "frames_marked": hits,
        }
        for i in range(count):
            idx = min(round(i * hz / FPS), len(phase) - 1)
            frame, seen = panel_frame(base, [get() for get in sources], phase[idx], i, count, limit)
            for name, valid in zip(names, seen):
                hits[name] += int(valid)
            sink.write(frame)


if __name__ == "__main__":
    compose()
