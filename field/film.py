"""Record a complete V4 mission on one uninterrupted 30 Hz presentation clock."""

import argparse
from functools import lru_cache
import json
import re
import subprocess

import mujoco as mj
import numpy as np
from PIL import Image, ImageDraw
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from autonomy.film import chunks, orbit
from autonomy.hud import LiveMap, MINT, PANEL, PADDING, TEXT, PHASE
from field.objects import family, model
from rendering.camera import view
from rendering.insets import layout
from rendering.renderer import FPS, font
from rendering.tabletop import H, Sequence, TARGETS
from rendering.whole_table import FFMPEG, assemble, plan, smoothstep
from scripts.check_media import digest
from scripts.safety import guard, inside

LABELS = {**TARGETS, "jam": ("Jam jar", "#ff78b6"), "lemon": ("Lemon", "#ffda45")}


@lru_cache(maxsize=180)
def badge(cycle, count, phase, target, side):
    """Show the current item number beside the same phase and arm labels as V3."""
    name, color = LABELS[target]
    action = PHASE.get(phase, phase.replace("_", " ").capitalize())
    detail = name + (
        "   /   " + side.title() + " arm" if side in ("left", "right") else ""
    )
    main, sub = font(22, True), font(19, True)
    split = 172 + round(main.getlength(action))
    label = Image.new("RGBA", (split + round(sub.getlength(detail)) + 34, 50))
    pen = ImageDraw.Draw(label)
    pen.rounded_rectangle((0, 0, 104, 49), 12, fill=(7, 22, 29, 224))
    face = font(20, True)
    pen.text((29, 24), f"{cycle+1:02}", fill=MINT, font=face, anchor="mm")
    pen.text((52, 24), "/", fill="#74a0a2", font=face, anchor="mm")
    pen.text((76, 24), f"{count:02}", fill=TEXT, font=face, anchor="mm")
    pen.rounded_rectangle((115, 0, label.width - 1, 49), 12, fill=(7, 22, 29, 224))
    pen.ellipse((131, 18, 145, 32), fill=color)
    pen.text((156, 24), action, font=main, fill=TEXT, anchor="lm")
    pen.line((split, 13, split, 37), fill="#709393")
    pen.text((split + 16, 24), detail, font=sub, fill="#d5e5e7", anchor="lm")
    return label


def follow(m, t, q, phase, shots):
    """Plan the external camera over all cycles, including returns between tables."""
    hz = (len(t) - 1) / t[-1]

    def smooth(a, seconds):
        return gaussian_filter1d(a, hz * seconds, axis=0, mode="nearest")

    def ramp(start, end):
        return smoothstep((t - start) / (end - start))

    heading = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_euler("ZYX")[:, 0]
    heading = smooth(np.unwrap(heading), 0.55)
    forward = np.c_[np.cos(heading), np.sin(heading)]
    center = np.c_[smooth(q[:, :2], 0.26) + 0.16 * forward, np.full(len(t), 0.70)]
    zoom, loaded, placing, crossing = np.zeros((4, len(t)))
    arm = np.ones_like(t)
    previous = None
    for shot in shots:
        sign = 1 if shot["side"] == "left" else -1
        grip, release = shot["grasp_s"], shot["place_s"]
        if previous is None:
            arm.fill(sign)
        elif previous != sign:
            # A gradual pan during the empty-handed return, never a cut.
            start = shot["start_s"]
            arm += (sign - previous) * ramp(start, start + 10)
        previous = sign
        pickup = ramp(grip - 4.35, grip - 0.5) * (1 - ramp(grip + 2.6, grip + 7))
        drop = ramp(release - 5, release - 1.4) * (
            1 - ramp(release + 0.65, release + 4.6)
        )
        weight = np.maximum(pickup, drop)
        zoom = np.maximum(zoom, weight)
        loaded = np.maximum(
            loaded, ramp(grip - 7, grip - 2) * (1 - ramp(release + 1, release + 5))
        )
        placing = np.maximum(placing, drop)
        a = shot["address"]
        center += weight[:, None] * (smooth(q[:, a : a + 3], 0.115) - center)

    # A return can encounter the courier again. Each yielding interval gets
    # its own wide shot, so intervening pickups are never framed as crossings.
    transitions = np.flatnonzero(np.diff(np.r_[False, phase == "YIELD", False]))
    for a, b in transitions.reshape(-1, 2):
        start, end = t[a], t[b - 1]
        crossing = np.maximum(
            crossing,
            ramp(start - 4.3, start) * (1 - ramp(max(start, end - 3.8), end + 1.6)),
        )
    crossing *= 1 - zoom
    if crossing.any() and mj.mj_name2id(m, mj.mjtObj.mjOBJ_JOINT, "sweep") >= 0:
        xy = np.broadcast_to(m.body("courier").pos[:2], (len(t), 2)).copy()
        xy[:, 0] += q[:, m.joint("sweep").qposadr[0]]
        # Camera composition alone uses the actor pose. The map remains the
        # sensor's time-indexed record and never sees these coordinates.
        delta = xy - center[:, :2]
        span = np.maximum(1.0, np.linalg.norm(delta, axis=1) / 1.8)
        center[:, :2] += (0.38 * crossing / span)[:, None] * delta
        center[:, 2] -= 0.07 * crossing

    preferred = heading + arm * np.deg2rad(
        61 + 12 * np.sin(0.3 * t) + 13 * zoom + 38 * crossing - 10 * placing
    )
    reach = (2.13 + 0.13 * np.cos(0.23 * t)) * (1 - zoom) + 0.63 * zoom
    az = smooth(orbit(t, center, preferred, reach, 0.8 + 4 * loaded + 52 * zoom), 0.55)
    xy = center[:, :2] + reach[:, None] * np.c_[np.cos(az), np.sin(az)]
    xy[:, 1] = np.clip(xy[:, 1], -3.18, 4.53)
    xy[:, 0] = np.clip(
        xy[:, 0], -2.58 + 0.72 * smoothstep((xy[:, 1] - 0.25) / 1.15), 2.14
    )
    height = (
        (1.10 + 0.22 * np.sin(0.25 * t)) * (1 - zoom)
        + 0.43 * zoom
        + 0.75 * crossing
        + 0.15 * placing
    )
    clipped = np.linalg.norm(xy - center[:, :2], axis=1)
    rise = np.sqrt(height**2 + np.maximum(0, reach**2 - clipped**2))
    eye = smooth(np.c_[xy, np.minimum(2.95, center[:, 2] + rise)], 0.23)
    fov = (45 + 2 * (1 - loaded)) * (1 - zoom) + 30 * zoom + 7 * crossing
    lateral = np.cross(center - eye, [0, 0, 1])
    lateral /= np.maximum(1e-9, np.linalg.norm(lateral, axis=1)[:, None])
    center += (
        lateral
        * (0.08 * np.linalg.norm(center - eye, axis=1) * np.tan(np.deg2rad(fov / 2)))[
            :, None
        ]
    )
    track = CubicSpline(t, np.c_[eye, center, fov])

    def camera(now):
        row = track(now)
        return view(row[:3], row[3:6]), float(row[6])

    return camera


class Mission(Sequence):
    """Only interpolate the display buffer. No stepping or writes to the trace."""

    def __init__(self, m, source):
        self.m, self.d = m, mj.MjData(m)
        self.t, self.q = np.asarray(source["time"], float), np.asarray(
            source["qpos"], float
        )
        self.hz = float(source["fps"])
        self.phase, self.target, self.side = [
            np.asarray(source[k]).astype(str) for k in ("phase", "target", "side")
        ]
        self.cycle = np.asarray(source["cycle"])
        n = len(self.t)
        if (
            n < 2
            or not np.isfinite(self.hz)
            or self.hz <= 0
            or self.q.shape != (n, m.nq)
            or not np.isfinite(self.q).all()
            or not np.issubdtype(self.cycle.dtype, np.integer)
            or any(
                x.shape != (n,)
                for x in (self.phase, self.target, self.side, self.cycle)
            )
            or not np.allclose(self.t, np.arange(n) / self.hz, rtol=0, atol=1e-7)
        ):
            raise ValueError("Expected one continuous, uniformly sampled trajectory")
        self.end = float(self.t[-1])
        self.count = round(self.end * FPS) + 1
        self.quats = []
        for i in np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_FREE):
            a = int(m.jnt_qposadr[i]) + 3
            self.quats.append(slice(a, a + 4))
        self.shots = plan(m, self.t, self.phase, self.target, self.side, self.cycle)
        # Appearance labels drive titles, joint families drive camera framing.
        labels = (
            np.asarray(source["label"]).astype(str)
            if "label" in source
            else self.target
        )
        if labels.shape != (n,):
            raise ValueError("Expected an appearance label per motion sample")
        self.order = []
        for shot in self.shots:
            label = str(labels[np.searchsorted(self.t, shot["place_s"])])
            if label not in LABELS or family(label) != shot["target"]:
                raise ValueError("Mismatched appearance and free-body family")
            shot["label"] = label
            self.order.append(label)
        self.camera = follow(m, self.t, self.q, self.phase, self.shots)
        self.still = round((self.shots[0]["grasp_s"] + 1.35) * FPS)
        self.map = LiveMap(source)
        self.odom = None
        if "odom" in source:
            odom = np.asarray(source["odom"], float)
            if odom.shape != (n, 3) or not np.isfinite(odom).all():
                raise ValueError(
                    "Expected finite x, y, yaw values for each odometry sample"
                )
            # LiveMap consumes a planar position and a quaternion. These seven
            # columns are solely for the arrow, not the displayed robot pose.
            self.odom = np.zeros((n, 7))
            self.odom[:, :2] = odom[:, :2]
            self.odom[:, 3] = np.cos(odom[:, 2] / 2)
            self.odom[:, 6] = np.sin(odom[:, 2] / 2)

    def frame(self, i, draw):
        now = self.end if i == self.count - 1 else i / FPS
        j = max(0, int(np.searchsorted(self.t, now, side="right")) - 1)
        cycle = int(self.cycle[j])
        self.badge = badge(
            cycle, len(self.shots), self.phase[j], self.order[cycle], self.side[j]
        )
        image = super().frame(i, draw)
        pose = self.d.qpos if self.odom is None else self.odom[j]
        self.map.paste(image, self.d.time, pose)
        return image

    def map_report(self):
        now = np.arange(self.count) / FPS
        now[-1] = self.end
        ids = np.searchsorted(self.map.times, now, side="right") - 1
        valid = ids >= 0
        route = np.isfinite(self.map.paths).all(axis=2).sum(axis=1) >= 2
        if not valid.any() or np.any(self.map.times[ids[valid]] > now[valid]):
            raise ValueError("Invalid map timing")
        return dict(
            xy=[PADDING, H - PADDING - PANEL[1]],
            size=list(PANEL),
            resolution_m=self.map.resolution,
            origin=self.map.origin.tolist(),
            observations=len(self.map.times),
            snapshots_used=len(np.unique(ids[valid])),
            frames_before_map=int((~valid).sum()),
            frames_with_route=int(route[ids[valid]].sum()),
            future_frames=0,
            pose="odom" if self.odom is not None else "current rendered base",
            north="up",
        )


def record(name="demo", max_segments=None):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid run name")
    if max_segments is not None and max_segments < 1:
        raise ValueError("Expected a positive segment limit")
    guard()
    stem = "v4_" + name
    trace = f"outputs/traces/{stem}.npz"
    trial = inside(f"outputs/reports/{stem}.json")
    sources = dict(
        source_sha256=trace,
        trial_sha256=trial,
        renderer_sha256="field/film.py",
        hud_sha256="autonomy/hud.py",
        shared_renderer_sha256="autonomy/film.py",
        screen_sha256="rendering/whole_table.py",
        player_sha256="rendering/tabletop.py",
        insets_sha256="rendering/insets.py",
        robot_sha256="assets/robots/r1/r1.xml",
        scene_builder_sha256="field/scene.py",
        rig_sha256="field/rig.py",
        objects_sha256="field/objects.py",
        table_sha256="simulation/tabletop.py",
        layout_sha256="autonomy/tables.py",
    )
    hashes = {k: digest(v) for k, v in sources.items()}
    run = json.loads(trial.read_text())
    if not run["success"]:
        raise ValueError("The delivery mission was not completed")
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

    m = model(run["seed"], run["order"])
    with np.load(inside(trace), allow_pickle=False) as source:
        if "seed" in source and int(source["seed"]) != run["seed"]:
            raise ValueError("Trace does not match scene seed")
        seq = Mission(m, source)
    if seq.order != run["order"]:
        raise ValueError("Delivery order differs between report and trace")
    grid = seq.map_report()
    folder = inside(f".tmp/{stem}_film")
    folder.mkdir(exist_ok=True)
    print(
        stem,
        len(seq.shots),
        "cycles",
        seq.count,
        "frames",
        grid["observations"],
        "maps",
        flush=True,
    )
    files, spans = chunks(seq, folder, hashes, max_segments)
    if not files:
        return None

    video = inside(folder / "film.mp4")
    check = assemble(folder, files, video)
    if check["frames"] != seq.count or hashes != {
        k: digest(v) for k, v in sources.items()
    }:
        raise ValueError("Missing frames or source changed")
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
        seed=run["seed"],
        order=seq.order,
        cycles=seq.shots,
        segments=spans,
        camera="tracking",
        insets=layout(),
        synchronized_views=4,
        inset_source="MuJoCo RGB replay at the displayed pose, before exposure impairment",
        grid=grid,
        probe=check,
        still=still.name,
        still_frame=seq.still,
        still_sha256=digest(image),
        ok=True,
    )
    temp = inside(folder / "report.json")
    temp.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    video.replace(dest)
    image.replace(still)
    temp.replace(report)
    print("Verified", dest.name, seq.count, "frames", flush=True)
    for part in files:
        inside(part).unlink()
        inside(part.with_suffix(".json")).unlink()
    inside(folder / "frames.txt").unlink()
    if not any(folder.iterdir()):
        folder.rmdir()
    return info


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--name", default="demo")
    parser.add_argument(
        "--max-segments", type=int, help="Stop after N new chunks. Repeat to resume."
    )
    args = parser.parse_args()
    record(args.name, args.max_segments)


if __name__ == "__main__":
    main()
