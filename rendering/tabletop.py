"""Uncut V2 table-to-table films. All four views use one pose per output frame."""

import argparse
from contextlib import contextmanager
import json
import re
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import PchipInterpolator
from scipy.ndimage import gaussian_filter1d

from rendering.camera import FILM, view
from rendering.insets import WIDTH, HEIGHT, SLOTS, layout, overlay
from rendering.renderer import FPS, font
from scripts.check_media import digest, probe
from scripts.safety import guard, inside
from simulation.tabletop import model

W, H = 1920, 1080
TARGETS = {
    "can": ("Cola can", "#ff736d"),
    "bottle": ("Water bottle", "#66baf8"),
    "cup": ("Coffee cup", "#ffb86b"),
    "apple": ("Apple", "#c1e87a"),
    "box": ("Carton", "#c89dff"),
}
# Key times in the original dolly move. Only the camera follows this mapping.
# Every simulation sample keeps its original timestamp, including retries.
BEATS = [
    ("NAVIGATE_TO_TABLE_A", 0.66),
    ("ALIGN_TABLE_A", 6.74),
    ("PRE_GRASP", 7.72),
    ("OPEN_GRIPPER", 9.76),
    ("APPROACH_CAN", 10.22),
    ("CLOSE_GRIPPER", 11.22),
    ("LIFT_CAN", 12.06),
    ("CARRY_POSE", 18.30),
    ("TURN_TO_TARGET", 20.18),
    ("NAVIGATE_TO_TABLE_B", 30.56),
    ("ALIGN_TABLE_B", 44.14),
    ("PRE_PLACE", 45.12),
    ("LOWER_CAN", 46.98),
    ("RELEASE_CAN", 48.74),
    ("RETRACT_ARM", 49.34),
    ("FINAL_STAND", 52.48),
]


def clock(t, phase):
    # Read the first frame of each phase, allowing an earlier failed approach.
    cuts = np.r_[0, 1 + np.flatnonzero(phase[1:] != phase[:-1])]
    stamps = [(0.0, 0.0)]
    for label, reference in BEATS:
        idx = cuts[phase[cuts] == label]
        if len(idx):
            actual = t[max(0, int(idx[0]) - 1)]
            if stamps[-1][1] < actual < t[-1]:
                stamps.append((reference, actual))
    stamps.append((55.72, float(t[-1])))
    return PchipInterpolator(*zip(*stamps))


def framing(t, phase, q, side, obj):
    """Keep the working arm nearest the viewer and track the actual pickup location."""
    beats = clock(t, phase)
    keys = np.array(FILM, dtype=float)
    # Wider overhead reveal of the five objects, then a closer, elevated grip view.
    keys[2:9, 1:] = [
        [0.70, -1.97, 1.46, 0.30, 0, 0.71, 43],
        [0.93, -1.63, 1.66, 0.385, -0.02, 0.77, 42],
        [0.65, -0.96, 1.35, 0.40, -0.175, 0.813, 34],
        [0.58, -0.759, 1.235, 0.45, -0.20, 0.806, 30],
        [0.47, -0.788, 1.25, 0.44, -0.20, 0.91, 30],
        [0.31, -0.975, 1.132, 0.395, -0.19, 0.913, 34],
        [0.68, -1.59, 1.194, 0.20, -0.05, 0.75, 43],
    ]
    if side == "left":
        keys[:11, [2, 5]] *= -1
        keys[15:, [1, 4]] *= -1
        # The library partition makes a literal reflection of the second orbit unsafe.
        keys[11:16, 1:4] = [
            [1.44, 0.74, 1.90],
            [0.68, 1.39, 1.86],
            [-0.41, 1.67, 1.49],
            [-1.0, 1.74, 1.31],
            [-1.35, 1.11, 1.27],
        ]
        keys[12:17, -1] = [50, 49, 44, 50, 55]
        keys[16, 1:4] = [-1.31, 0.31, 1.1]
        keys[17, 1:4] = [-1.27, 0.45, 1.25]
        keys[17, -1] = 48
        keys[21:, 1:4] = [[-1.28, 0.38, 1.20], [-1.31, -0.56, 1.31], [-1.26, -1.94, 1.51]]
        keys[21:, -1] = [48, 53, 45]
    # The object transform is used exclusively here for presentation framing.
    sign = 1 if side == "right" else -1
    delta = q[0, obj : obj + 3] - [0.42, -0.2 * sign, 0.7975]
    keys[4:8, 1:4] += delta
    keys[4:8, 4:7] += delta
    keys[18:21, 3] += delta[2]
    keys[18:21, 6] += delta[2]
    pos = PchipInterpolator(beats(keys[:, 0]), keys[:, 1:])
    base = PchipInterpolator(t, gaussian_filter1d(q[:, :2], 10, axis=0, mode="nearest"))

    def camera(now):
        row = pos(now)
        origin = np.r_[base(now), 0.0]
        eye = origin + row[:3]
        look = origin + row[3:6]
        # Leave negative space at image right for the three onboard views.
        lateral = np.cross(look - eye, [0, 0, 1])
        lateral /= np.linalg.norm(lateral)
        look += lateral * 0.17 * np.linalg.norm(look - eye) * np.tan(np.deg2rad(row[-1] / 2))
        return view(eye, look), row[-1]

    return camera, float(beats(12.35))


def badge(target, side):
    name, accent = TARGETS[target]
    label = name + "    /    " + side.title() + " arm"
    face = font(21, True)
    image = Image.new("RGBA", (round(face.getlength(label)) + 58, 48))
    pen = ImageDraw.Draw(image)
    pen.rounded_rectangle((0, 0, image.width - 1, 47), 12, fill=(7, 22, 29, 214))
    pen.ellipse((16, 17, 30, 31), fill=accent)
    pen.text((41, 23), label, font=face, fill="#fafbf7", anchor="lm")
    return image


@contextmanager
def raster(m):
    """One offscreen framebuffer with a 384 px wide strip for onboard images."""
    m.vis.global_.offwidth = W + WIDTH
    m.vis.global_.offheight = H
    gl = mj.GLContext(W + WIDTH, H)
    try:
        gl.make_current()
        ctx = mj.MjrContext(m, mj.mjtFontScale.mjFONTSCALE_100)
        try:
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, ctx)
            sc = mj.MjvScene(m, maxgeom=max(2600, m.ngeom + 200))
            opt = mj.MjvOption()
            opt.geomgroup[:] = [1, 1, 1, 0, 1, 1]
            main = mj.MjrRect(0, 0, W, H)
            full = mj.MjrRect(0, 0, W + WIDTH, H)
            data = np.empty((H, W + WIDTH, 3), np.uint8)
            cameras = []
            for i, (_, name, _, _, _) in enumerate(SLOTS):
                c = mj.MjvCamera()
                mj.mjv_defaultCamera(c)
                c.type = mj.mjtCamera.mjCAMERA_FIXED
                c.fixedcamid = m.camera(name).id
                cameras.append((c, mj.MjrRect(W, H - HEIGHT * (i + 1), WIDTH, HEIGHT)))

            def draw(d, cam, fov):
                m.vis.global_.fovy = fov
                mj.mjv_updateScene(m, d, opt, None, cam, mj.mjtCatBit.mjCAT_ALL, sc)
                mj.mjr_render(main, sc, ctx)
                for c, viewport in cameras:
                    # Update headlight and camera-dependent scene objects too.
                    mj.mjv_updateScene(m, d, opt, None, c, mj.mjtCatBit.mjCAT_ALL, sc)
                    mj.mjr_render(viewport, sc, ctx)
                mj.mjr_readPixels(data, None, full, ctx)
                frame = data[::-1]
                return overlay(
                    frame[:, :W],
                    [frame[i * HEIGHT : (i + 1) * HEIGHT, W:] for i in range(len(cameras))],
                )

            yield draw
        finally:
            ctx.free()
    finally:
        gl.free()


class Sequence:
    """Read positions only into a private display buffer. No stepping or branch edits."""

    def __init__(self, m, trace, target, side):
        self.m = m
        self.d = mj.MjData(m)
        with np.load(inside(trace), allow_pickle=False) as source:
            self.t = np.asarray(source["time"], float)
            self.q = np.asarray(source["qpos"], float)
            phase = source["phase"].astype(str)
            self.hz = float(source["fps"])
        n = len(self.t)
        if (
            n < 2
            or self.hz <= 0
            or self.q.shape != (n, m.nq)
            or phase.shape != (n,)
            or not np.isfinite(self.q).all()
            or not np.allclose(self.t, np.arange(n) / self.hz, rtol=0, atol=1e-7)
        ):
            raise ValueError("Invalid pose data or missing time sample")
        self.end = float(self.t[-1])
        self.count = round(self.end * FPS) + 1
        self.quats = []
        for i in np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_FREE):
            a = int(m.jnt_qposadr[i]) + 3
            self.quats.append(slice(a, a + 4))
        obj = int(m.joint(target + "_free").qposadr[0])
        self.camera, pick = framing(self.t, phase, self.q, side, obj)
        self.still = round(pick * FPS)
        self.badge = badge(target, side)

    def frame(self, i, draw):
        now = self.end if i == self.count - 1 else i / FPS
        k = now * self.hz
        j = min(len(self.q) - 2, int(k))
        alpha = np.clip(k - j, 0.0, 1.0)
        a, b = self.q[j : j + 2]
        self.d.qpos[:] = a + (b - a) * alpha
        for s in self.quats:
            if a[s] @ b[s] < 0:
                self.d.qpos[s] -= 2 * alpha * b[s]
            mj.mju_normalize4(self.d.qpos[s])
        self.d.time = now
        mj.mj_fwdPosition(self.m, self.d)
        im = draw(self.d, *self.camera(now))
        im.paste(self.badge, (28, 28), self.badge)
        return im


def record(name, side=None, target=None):
    guard()
    if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9_-]{0,63}", name):
        raise ValueError("Invalid recording name")
    stem = "v2_" + name
    trace = f"outputs/traces/{stem}.npz"
    src = digest(trace)
    trial = inside(f"outputs/reports/{stem}.json")
    trial_digest = digest(trial) if trial.is_file() else None
    if trial_digest:
        metrics = json.loads(trial.read_text())["metrics"]
        side = side or metrics.get("side")
        target = target or metrics.get("target")
        if side != metrics.get("side", side) or target != metrics.get("target", target):
            raise ValueError("Video label and recorded target/arm disagree")
    if side not in ("left", "right") or target not in TARGETS:
        raise ValueError("Specify --side and --target or provide the matching trial report")
    m = model()
    seq = Sequence(m, trace, target, side)
    tmp = inside(f".tmp/{stem}.partial.mp4")
    dest = inside(f"outputs/videos/{stem}.mp4")
    thumb = inside(f"outputs/images/{stem}.png")
    report = inside(f"outputs/reports/{stem}_video.json")
    args = [
        "ffmpeg",
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-f",
        "rawvideo",
        "-s",
        f"{W}x{H}",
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
        str(tmp),
    ]
    with raster(m) as draw, subprocess.Popen(args, stdin=subprocess.PIPE) as enc:
        for i in range(seq.count):
            enc.stdin.write(seq.frame(i, draw).tobytes())
            if (i + 1) % 300 == 0:
                print(stem, i + 1, seq.count, flush=True)
    if enc.returncode:
        raise RuntimeError(f"ffmpeg failed for {stem}")
    checked = probe(tmp)
    if trial_digest and digest(trial) != trial_digest:
        raise ValueError("Trial changed during rendering")
    if checked["frames"] != seq.count or digest(trace) != src:
        raise ValueError("Frame count or trajectory hash mismatch")
    picture = inside(f".tmp/{stem}.png")
    subprocess.run(
        [
            "ffmpeg",
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-threads",
            "2",
            "-ss",
            f"{seq.still/FPS:.9f}",
            "-i",
            str(tmp),
            "-frames:v",
            "1",
            str(picture),
        ],
        check=True,
    )
    info = dict(
        file=dest.name,
        sha256=digest(tmp),
        trace=trace,
        source_sha256=src,
        trial_sha256=trial_digest,
        renderer_sha256=digest("rendering/tabletop.py"),
        robot_sha256=digest("assets/robots/r1/r1.xml"),
        scene_builder_sha256=digest("simulation/tabletop.py"),
        frames=seq.count,
        fps=FPS,
        target=target,
        side=side,
        start_s=0.0,
        end_s=seq.end,
        camera="tracking",
        insets=layout(),
        synchronized_views=4,
        probe=checked,
        still=thumb.name,
        still_frame=seq.still,
        still_sha256=digest(picture),
        ok=True,
    )
    tmp.replace(dest)
    picture.replace(thumb)
    report.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    print("Verified", dest.name, seq.count, "frames", flush=True)
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="demo")
    parser.add_argument("--side", choices=("left", "right"))
    parser.add_argument("--target", choices=TARGETS)
    args = parser.parse_args()
    record(args.name, args.side, args.target)


if __name__ == "__main__":
    main()
