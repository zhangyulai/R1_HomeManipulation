"""Film a continuous V2.1 run. Resume the global 30 Hz timeline on interruption."""

import argparse
from contextlib import contextmanager
import json
import re
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from rendering.camera import view
from rendering.insets import WIDTH, HEIGHT, SLOTS, layout, overlay
from rendering.renderer import FPS, font
from rendering.tabletop import W, H, TARGETS, Sequence
from scripts.check_media import digest, probe
from scripts.safety import guard, inside
from simulation.tabletop import model

# Whole-second chunks keep exact frame boundaries in both FFmpeg clocks.
CHUNK = 30 * FPS
FFMPEG = ["ffmpeg", "-nostdin", "-hide_banner", "-loglevel", "error", "-y"]


def smoothstep(u):
    u = np.clip(u, 0, 1)
    return u**3 * (10 + u * (-15 + 6 * u))


def title(i, count, target, arm):
    name, color = TARGETS[target]
    text = f"{name}    /    {arm.title()} arm"
    face = font(21, True)
    number = f"{i+1:02} / {count:02}"
    label = Image.new("RGBA", (int(face.getlength(text)) + 161, 48))
    pen = ImageDraw.Draw(label)
    pen.rounded_rectangle((0, 0, label.width - 1, 47), 12, fill=(7, 22, 29, 214))
    pen.text((16, 23), number, font=font(18, True), fill="#d3e5e4", anchor="lm")
    pen.line((101, 12, 101, 36), fill="#6c8588")
    pen.ellipse((117, 17, 131, 31), fill=color)
    pen.text((142, 23), text, font=face, fill="#fafbf7", anchor="lm")
    return label


def plan(m, t, phase, target, side, cycle):
    """Use the object's motion solely for the cinematographer's close-ups."""
    cuts = np.r_[0, np.flatnonzero(np.diff(cycle)) + 1, len(t)]
    if not np.array_equal(cycle[cuts[:-1]], np.arange(len(cuts) - 1)):
        raise ValueError("Cycle indices must start at zero and be consecutive")
    shots = []
    for i, (a, b) in enumerate(zip(cuts, cuts[1:])):

        def event(name, last=False):
            ids = np.flatnonzero(phase[a:b] == name)
            if not len(ids):
                raise ValueError(f"Cycle {i} is missing {name}")
            return int(a + ids[-1 if last else 0])

        grip = event("CLOSE_GRIPPER")
        lift = event("LIFT_CAN", last=True)
        release = event("RELEASE_CAN")
        if not grip < lift < release:
            raise ValueError("Invalid grasp / lift / release order")
        picked = np.flatnonzero(np.isin(side[grip:release], ["left", "right"]))
        if not len(picked):
            raise ValueError(f"Missing arm for cycle {i}")
        arm = str(side[grip + picked[-1]])
        name = str(target[release])
        if name not in TARGETS:
            raise ValueError(f"Missing target for cycle {i}")
        obj = int(m.joint(name + "_free").qposadr[0])
        shots.append(
            dict(
                cycle=i,
                target=name,
                side=arm,
                address=obj,
                start_s=float(t[a]),
                end_s=float(t[b - 1]),
                grasp_s=float(t[grip]),
                lift_end_s=float(t[lift]),
                place_s=float(t[release]),
            )
        )
    return shots


def tracking(t, q, shots):
    """A smooth arm-side orbit, rising when a wall limits dolly clearance."""
    hz = (len(t) - 1) / t[-1]

    def lowpass(a, seconds):
        return gaussian_filter1d(a, hz * seconds, mode="nearest", axis=0)

    def between(lo, hi):
        return smoothstep((t - lo) / max(hi - lo, 1e-6))

    base = lowpass(q[:, :2], 0.22)
    yaw = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_euler("ZYX")[:, 0]
    heading = lowpass(np.unwrap(yaw), 0.57)
    zoom = np.zeros_like(t)
    near = np.zeros((len(t), 3))
    offset = np.zeros_like(t)
    previous = None
    for shot in shots:
        sign = 1 if shot["side"] == "left" else -1
        grip, lift, release = (shot[k] for k in ["grasp_s", "lift_end_s", "place_s"])
        if previous is None:
            offset[:] = sign
        else:
            # Orbit in front when changing arms, after the previous hand retracts.
            offset += (sign - previous) * between(
                shot["start_s"], min(grip - 3, shot["start_s"] + 10)
            )
        previous = sign
        pickup = between(grip - 4.2, grip - 0.4) * (
            1 - between(grip + 2.2, min(grip + 7.1, lift + 1.2))
        )
        place = between(release - 5, release - 1.35) * (1 - between(release + 0.45, release + 4.1))
        weight = np.maximum(pickup, place)
        a = shot["address"]
        near += weight[:, None] * lowpass(q[:, a : a + 3], 0.12)
        zoom += weight

    # Keep both the torso and the active hand visible in the travelling shots.
    wide = np.c_[base + 0.16 * np.c_[np.cos(heading), np.sin(heading)], np.full(len(t), 0.70)]
    center = wide * (1 - zoom[:, None]) + near
    yaw = heading + np.deg2rad(offset * (66 + 11 * np.sin(0.31 * t) + 11 * zoom))
    reach = (2.04 + 0.17 * np.cos(0.31 * t)) * (1 - zoom) + 0.596 * zoom
    ray = np.c_[np.cos(yaw), np.sin(yaw)] * reach[:, None]
    # The convex corridor is bounded by the oak screen, TV wall, dining
    # chandelier and the plant beside table B. The eye stays below the ceiling.
    normals = np.array([[1, 0], [-1, 0], [0, 1], [0, -1], [-1, -1]])
    limits = np.array([2.10, 1.83, 4.36, 2.90, 2.62])
    scale = ((limits - center[:, :2] @ normals.T) / np.maximum(1e-6, ray @ normals.T)).min(axis=1)
    if np.min(scale) <= 0:
        raise ValueError("Camera aim outside the verified room corridor")
    scale = np.minimum(1, scale)
    planar = reach * scale
    height = (0.91 + 0.24 * np.sin(0.25 * t)) * (1 - zoom) + 0.40 * zoom
    rise = np.sqrt(height**2 + reach**2 - planar**2)
    eye = lowpass(np.c_[center[:, :2] + scale[:, None] * ray, center[:, 2] + rise], 0.24)
    if np.any(eye[:, 2] > 3.04) or np.any(eye[:, 2] < 1.08):
        raise ValueError("Camera clearance failure")
    fov = (44 + 3 * (1 - scale)) * (1 - zoom) + 29.5 * zoom
    # Framing offset leaves negative space at the right for all three cameras.
    lateral = np.cross(center - eye, [0, 0, 1])
    lateral /= np.linalg.norm(lateral, axis=1)[:, None]
    center += (
        lateral
        * (0.2 * np.linalg.norm(center - eye, axis=1) * np.tan(np.deg2rad(fov / 2)))[:, None]
    )
    track = CubicSpline(t, np.c_[eye, center, fov])

    def camera(now):
        row = track(now)
        return view(row[:3], row[3:6]), float(row[6])

    return camera


class Tour(Sequence):
    """Reuse V2 display-only pose interpolation, including quaternion signs."""

    def __init__(self, m, source):
        self.m, self.d = m, mj.MjData(m)
        self.t, self.q = np.asarray(source["time"], float), np.asarray(source["qpos"], float)
        self.hz = float(source["fps"])
        phase, target, side = [
            np.asarray(source[k]).astype(str) for k in ("phase", "target", "side")
        ]
        self.cycle = np.asarray(source["cycle"], int)
        n = len(self.t)
        if (
            n < 2
            or not np.isfinite(self.hz)
            or self.hz <= 0
            or self.q.shape != (n, m.nq)
            or not np.isfinite(self.q).all()
            or any(x.shape != (n,) for x in (phase, target, side, self.cycle))
            or not np.allclose(self.t, np.arange(n) / self.hz, rtol=0, atol=1e-7)
        ):
            raise ValueError("Corrupt trace or nonuniform clock")
        self.end = float(self.t[-1])
        self.count = round(self.end * FPS) + 1
        self.quats = []
        for i in np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_FREE):
            a = int(m.jnt_qposadr[i]) + 3
            self.quats.append(slice(a, a + 4))
        self.shots = plan(m, self.t, phase, target, side, self.cycle)
        self.camera = tracking(self.t, self.q, self.shots)
        self.badges = [
            title(i, len(self.shots), s["target"], s["side"]) for i, s in enumerate(self.shots)
        ]
        self.still = round((self.shots[0]["grasp_s"] + 1.35) * FPS)

    def frame(self, i, draw):
        j = min(len(self.cycle) - 1, int(i * self.hz / FPS))
        self.badge = self.badges[self.cycle[j]]
        return super().frame(i, draw)


@contextmanager
def raster(m):
    """Read the film and three camera ports back together as packed RGB rows."""
    m.vis.global_.offwidth, m.vis.global_.offheight = W + WIDTH, H
    gl = mj.GLContext(W + WIDTH, H)
    try:
        gl.make_current()
        ctx = mj.MjrContext(m, mj.mjtFontScale.mjFONTSCALE_100)
        try:
            mj.mjr_setBuffer(mj.mjtFramebuffer.mjFB_OFFSCREEN, ctx)
            sc = mj.MjvScene(m, maxgeom=max(2600, m.ngeom + 200))
            opt = mj.MjvOption()
            opt.geomgroup[:] = [1, 1, 1, 0, 1, 1]
            main, full = mj.MjrRect(0, 0, W, H), mj.MjrRect(0, 0, W + WIDTH, H)
            data = np.empty((H, W + WIDTH, 3), np.uint8)
            onboard = []
            for i, (_, name, _, _, _) in enumerate(SLOTS):
                cam = mj.MjvCamera()
                mj.mjv_defaultCamera(cam)
                cam.type = mj.mjtCamera.mjCAMERA_FIXED
                cam.fixedcamid = m.camera(name).id
                onboard.append((cam, mj.MjrRect(W, H - (i + 1) * HEIGHT, WIDTH, HEIGHT)))

            def draw(d, cam, fov):
                m.vis.global_.fovy = fov
                for c, rect in [(cam, main), *onboard]:
                    mj.mjv_updateScene(m, d, opt, None, c, mj.mjtCatBit.mjCAT_ALL, sc)
                    mj.mjr_render(rect, sc, ctx)
                mj.mjr_readPixels(data, None, full, ctx)
                frame = data[::-1]
                # Avoid the per-pixel conversion of negative-stride arrays by PIL.
                return overlay(
                    np.ascontiguousarray(frame[:, :W]),
                    [
                        np.ascontiguousarray(frame[i * HEIGHT : (i + 1) * HEIGHT, W:])
                        for i in range(len(onboard))
                    ],
                )

            yield draw
        finally:
            ctx.free()
    finally:
        gl.free()


def segments(count):
    # Keep a full second at the tail. Very short H.264 streams can have a
    # different B-frame delay, shifting decode timestamps on concatenation.
    first = 0
    while first < count:
        stop = count if count - first < CHUNK + FPS else first + CHUNK
        yield first, stop
        first = stop


def encode(seq, draw, part, first, stop):
    temp = inside(part.with_suffix(".partial.mp4"))
    args = FFMPEG + [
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
        str(temp),
    ]
    with subprocess.Popen(args, stdin=subprocess.PIPE) as enc:
        for i in range(first, stop):
            enc.stdin.write(seq.frame(i, draw).tobytes())
    if enc.returncode:
        raise RuntimeError("Encoder returned an error")
    temp.replace(part)


def assemble(folder, parts, filename):
    # Chunks all begin with IDR frames. Concatenation only remuxes the existing
    # video packets, preserving every frame without a second encode.
    listing = inside(folder / "frames.txt")
    listing.write_text("".join(f"file {p.name}\n" for p in parts))
    subprocess.run(
        FFMPEG
        + [
            "-f",
            "concat",
            "-safe",
            "1",
            "-i",
            str(listing),
            "-c:v",
            "copy",
            "-an",
            "-movflags",
            "+faststart",
            str(filename),
        ],
        check=True,
    )
    return probe(filename)


def record(name="five", max_segments=None):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid run name")
    if max_segments is not None and max_segments < 1:
        raise ValueError("Expected a positive segment limit")
    guard()
    stem = "v21_" + name
    trace = f"outputs/traces/{stem}.npz"
    trial = inside(f"outputs/reports/{stem}.json")
    sources = dict(
        source_sha256=trace,
        renderer_sha256="rendering/whole_table.py",
        player_sha256="rendering/tabletop.py",
        insets_sha256="rendering/insets.py",
        robot_sha256="assets/robots/r1/r1.xml",
        scene_builder_sha256="simulation/tabletop.py",
    )
    if trial.is_file():
        sources["trial_sha256"] = trial
    hashes = {k: digest(v) for k, v in sources.items()}
    folder = inside(f".tmp/{stem}_film")
    folder.mkdir(exist_ok=True)
    dest = inside(f"outputs/videos/{stem}.mp4")
    still = inside(f"outputs/images/{stem}.png")
    report = inside(f"outputs/reports/{stem}_video.json")
    if report.exists() and dest.exists() and still.exists():
        old = json.loads(report.read_text())
        if (
            old.get("ok")
            and all(old.get(k) == v for k, v in hashes.items())
            and old["sha256"] == digest(dest)
            and old["still_sha256"] == digest(still)
        ):
            print("Already verified", dest.name, old["frames"], "frames")
            return old

    m = model()
    with np.load(inside(trace), allow_pickle=False) as source:
        seq = Tour(m, source)
    if name == "five" and (len(seq.shots) != 5 or {s["target"] for s in seq.shots} != set(TARGETS)):
        raise ValueError("Expected a single run with all five targets")
    print(stem, len(seq.shots), "cycles", seq.count, "frames", flush=True)
    parts, metadata, done = [], [], 0
    with raster(m) as draw:
        for first, stop in segments(seq.count):
            part = inside(folder / f"f{first:08}.mp4")
            sidecar = inside(part.with_suffix(".json"))
            key = dict(first=first, stop=stop, frames=stop - first, source=hashes)
            previous = json.loads(sidecar.read_text()) if sidecar.exists() else {}
            if (
                part.exists()
                and all(previous.get(k) == v for k, v in key.items())
                and previous.get("sha256") == digest(part)
            ):
                row = previous
            else:
                if done == max_segments:
                    print("Checkpoint", first, "/", seq.count, flush=True)
                    return None
                encode(seq, draw, part, first, stop)
                row = dict(**key, sha256=digest(part))
                tmp = inside(sidecar.with_suffix(".tmp"))
                tmp.write_text(json.dumps(row))
                tmp.replace(sidecar)
                done += 1
                print(stem, "frames", first, "to", stop - 1, "of", seq.count, flush=True)
            parts.append(part)
            metadata.append({k: v for k, v in row.items() if k != "source"})

    video = inside(folder / "film.mp4")
    check = assemble(folder, parts, video)
    if check["frames"] != seq.count or hashes != {k: digest(v) for k, v in sources.items()}:
        raise ValueError("Missing frames or a source changed during recording")
    image = inside(folder / "still.png")
    subprocess.run(
        FFMPEG
        + [
            "-threads",
            "2",
            "-ss",
            f"{seq.still/FPS:.9f}",
            "-i",
            str(video),
            "-frames:v",
            "1",
            str(image),
        ],
        check=True,
    )
    info = dict(
        file=dest.name,
        sha256=digest(video),
        trace=trace,
        **hashes,
        frames=seq.count,
        fps=FPS,
        start_s=0.0,
        end_s=seq.end,
        cycles=seq.shots,
        segments=metadata,
        camera="tracking",
        insets=layout(),
        synchronized_views=4,
        probe=check,
        still=still.name,
        still_frame=seq.still,
        still_sha256=digest(image),
        ok=True,
    )
    video.replace(dest)
    image.replace(still)
    tmp = inside(folder / "report.json")
    tmp.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    tmp.replace(report)
    print("Verified", dest.name, seq.count, "frames", flush=True)
    for part in parts:
        inside(part).unlink()
        inside(part.with_suffix(".json")).unlink()
    inside(folder / "frames.txt").unlink()
    if not any(folder.iterdir()):
        folder.rmdir()
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="five")
    parser.add_argument(
        "--max-segments", type=int, help="Stop after N more chunks. Re-run to resume."
    )
    args = parser.parse_args()
    record(args.name, args.max_segments)


if __name__ == "__main__":
    main()
