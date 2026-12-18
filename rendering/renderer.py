"""Uncut, constant-rate MuJoCo movies from verified physical trajectories."""

import argparse, json, subprocess, hashlib, time
from contextlib import ExitStack
from functools import lru_cache
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from rendering.player import Player
from scripts.safety import inside, guard

FPS = 30


def digest(path):
    return hashlib.sha256(inside(path).read_bytes()).hexdigest()


class Film:
    def __init__(self, name, trace, cam, begin=0.0):
        self.name = name
        self.output = inside(f"outputs/videos/{name}.mp4")
        self.partial = inside(".tmp/" + name + ".partial.mp4")
        self.trace = "outputs/traces/" + trace + ".npz"
        self.info = dict(
            file=self.output.name,
            trace=self.trace,
            source_sha256=digest(self.trace),
            robot_sha256=digest("assets/robots/r1/r1.xml"),
            camera=cam,
            start_s=begin,
            fps=FPS,
        )
        self.count = 0

    def __enter__(self):
        self.start = time.monotonic()
        self.p = subprocess.Popen(
            [
                "ffmpeg",
                "-nostdin",
                "-loglevel",
                "error",
                "-y",
                "-f",
                "rawvideo",
                "-s",
                "1920x1080",
                "-pix_fmt",
                "rgb24",
                "-r",
                str(FPS),
                "-i",
                "-",
                "-an",
                "-c:v",
                "libx264",
                "-threads",
                "3",
                "-preset",
                "veryfast",
                "-crf",
                "17",
                "-pix_fmt",
                "yuv420p",
                "-movflags",
                "+faststart",
                str(self.partial),
            ],
            stdin=subprocess.PIPE,
        )
        return self

    def write(self, image):
        frame = np.asarray(image, dtype=np.uint8)
        assert frame.shape == (1080, 1920, 3)
        self.p.stdin.write(frame.tobytes())
        self.count += 1
        if self.count % 300 == 0:
            print(self.name, self.count, round(time.monotonic() - self.start, 2), flush=True)

    def __exit__(self, kind, error, trace):
        self.p.stdin.close()
        status = self.p.wait()
        if status:
            raise RuntimeError("encoding failed " + self.name)
        if kind is None and self.count > 0:
            self.partial.replace(self.output)
            self.info.update(sha256=digest(self.output), frames=self.count)
            inside("outputs/reports/" + self.name + ".json").write_text(
                json.dumps(self.info, indent=2)
            )
            print(
                "completed",
                self.name,
                self.count,
                round(time.monotonic() - self.start, 2),
                flush=True,
            )


@lru_cache(None)
def font(size, bold=False):
    return ImageFont.truetype(
        "/usr/share/fonts/truetype/dejavu/DejaVuSans" + ("-Bold" if bold else "") + ".ttf", size
    )


def stats(a):
    p = a["stand_xy"]
    # Path distance from successive mid-foot centres, independent of pelvis sway.
    delta = np.linalg.norm(p[1:] - p[:-1], axis=1)
    return np.r_[0, np.cumsum(delta)]


def hud(rgb, t, a, dist):
    im = Image.fromarray(rgb)
    i = min(len(a["time"]) - 1, round(t * float(a["fps"])))
    dr = ImageDraw.Draw(im, "RGBA")

    def txt(x, y, s, sz, color="#f8f8f8", bold=False):
        dr.text((x, y), s, font=font(sz, bold), fill=color)

    dr.rounded_rectangle((38, 34, 638, 146), 17, fill=(15, 25, 30, 221))
    label = a["phase"][i]
    txt(64, 51, "R1   /   HOME MANIPULATION                     %05.2f s" % t, 20, "#a1dad0", True)
    txt(63, 87, label.replace("_", " "), 29, bold=True)
    dr.rounded_rectangle((38, 944, 1882, 1046), 17, fill=(15, 25, 30, 226))
    status = (
        "SUCCESS"
        if label == "SUCCESS"
        else (
            "RELEASED"
            if a["table"][i, 1] and not a["carry"][i]
            else ("SECURED" if a["carry"][i] else "RUNNING")
        )
    )
    items = [
        ("BASE SPEED", f"{np.linalg.norm(a['qvel'][i,:2]):.2f} m/s"),
        ("JAW WIDTH", f"{1000*a['width'][i]:.1f} mm"),
        ("PAD LOADS", f"{a['force'][i,0]:.1f} / {a['force'][i,1]:.1f} N"),
        ("CAN TILT", f"{a['tilt'][i]:.2f}°"),
        ("IN-HAND SLIP", f"{a['slip'][i]*1000:.2f} mm"),
        ("PATH", f"{dist[i]:.2f} m"),
        ("STATUS", status),
    ]
    for j, (k, v) in enumerate(items):
        txt(64 + j * 260, 961, k, 17, "#a1dad0", True)
        txt(64 + j * 260, 992, v, 26, bold=True)
    return im


def single(stem, trace, view):
    with Player(trace) as p, Film(stem, trace, view) as vid:
        if view == "stationary":
            original = p.cam["film"]

            def still(t):
                from rendering.camera import view as camera
                import numpy as np

                offset = original.pos(t + 6.08)
                base = np.r_[original.smooth(t), 0.0]
                return camera(base + offset[:3], base + offset[3:6]), offset[-1]

            p.cam["stationary"] = still
        for n in range(round(p.end * FPS) + 1):
            t = min(n / FPS, p.end)
            vid.write(p.frame(t, view))


def follow():
    with Player() as p, ExitStack() as st:
        files = [
            ("07_full_task", 0.0, p.end),
            ("04_locomotion", 0.0, 7.7),
            ("05_carry_can", 18.2, 45.2),
            ("06_place_can", 44.0, p.end),
        ]
        movies = [
            (
                st.enter_context(
                    Film(name, "demo", "place_camera" if name.startswith("06") else "follow", start)
                ),
                start,
                stop,
            )
            for name, start, stop in files
        ]
        technical = st.enter_context(Film("11_debug", "demo", "telemetry"))
        cumulative = stats(p.a)
        for n in range(round(p.end * FPS) + 1):
            t = min(n / FPS, p.end)
            im = p.frame(t, "follow")
            for video, a, b in movies:
                if a <= t <= b:
                    video.write(p.frame(t, "place_camera") if video.name.startswith("06") else im)
            technical.write(hud(im, t, p.a, cumulative))


def main():
    guard()
    ap = argparse.ArgumentParser()
    ap.add_argument(
        "--view",
        choices=["film", "follow", "first", "wrist", "left", "grasp", "multi", "all"],
        default="all",
    )
    args = ap.parse_args()
    for choice in (
        ["grasp", "follow", "first", "wrist", "left", "film", "multi"]
        if args.view == "all"
        else [args.view]
    ):
        if choice == "follow":
            follow()
        if choice == "film":
            from rendering.insets import record

            record()
        if choice == "first":
            single("08_first_person", "demo", "head_camera")
        if choice == "wrist":
            single("12_wrist", "demo", "right_wrist_camera")
        if choice == "grasp":
            single("03_stationary_grasp", "grasp", "stationary")
        if choice == "left":
            from rendering.left import main as left

            left()
        if choice == "multi":
            from rendering.multiview import compose

            compose()


if __name__ == "__main__":
    main()
