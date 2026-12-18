"""Record one autonomous search, pickup and delivery on a single video clock."""

import argparse
import json
import re
import subprocess

import mujoco as mj
import numpy as np
from scipy.interpolate import CubicSpline
from scipy.ndimage import gaussian_filter1d
from scipy.spatial.transform import Rotation

from autonomy.hud import LiveMap, PANEL, PADDING, title
from rendering.camera import view
from rendering.insets import layout
from rendering.renderer import FPS
from rendering.tabletop import H, Sequence
from rendering.whole_table import (
    FFMPEG,
    assemble,
    encode,
    plan,
    raster,
    segments,
    smoothstep,
)
from scripts.check_media import digest
from scripts.safety import guard, inside


def orbit(t, aim, preferred, reach, strength):
    """Choose smooth film angles around the island, partition and dining lamp.

    This offline camera path only changes the view of the recorded room. It is
    separate from the robot's own planner and never contributes to the map.
    """
    # Dynamic programming on azimuth samples at 5 Hz. Penalize high angular
    # speed so a fast scanning turn does not spin the audience around the room.
    stride = max(1, round(0.2 / (t[1] - t[0])))
    sample = np.arange(0, len(t), stride)
    angles = np.arange(72) * np.pi / 36
    x = aim[sample, 0, None] + reach[sample, None] * np.cos(angles)
    y = aim[sample, 1, None] + reach[sample, None] * np.sin(angles)
    cost = strength[sample, None] * (1 - np.cos(angles - preferred[sample, None]))
    # Stay on the open side of the library screen at the north end.
    west = -2.55 + 0.73 * smoothstep((y - 0.25) / 1.15)
    dx = np.maximum(west - x, x - 2.1)
    dy = np.maximum(-3.13 - y, y - 4.5)
    cost += 28 * np.maximum(0, np.maximum(dx, dy) + 0.12) ** 2
    # The eye and the upper part of its viewing ray must clear the pendant.
    for fraction in (0.66, 0.84, 1.0):
        px = aim[sample, 0, None] * (1 - fraction) + x * fraction
        py = aim[sample, 1, None] * (1 - fraction) + y * fraction
        cost += 18 * np.exp(-(((px + 1.95) / 1.15) ** 4) - ((py + 2.1) / 0.81) ** 4)
    turn = np.abs(angles - angles[:, None])
    turn = np.minimum(turn, 2 * np.pi - turn)
    movement = (turn / np.deg2rad(6.5)) ** 2
    movement[turn > np.deg2rad(10.1)] = np.inf
    back = np.empty(cost.shape, np.int32)
    score = cost[0]
    for i in range(1, len(cost)):
        links = score[:, None] + movement
        back[i] = links.argmin(axis=0)
        score = cost[i] + links.min(axis=0)
    best = np.empty(len(sample), int)
    best[-1] = score.argmin()
    for i in reversed(range(1, len(sample))):
        best[i - 1] = back[i, best[i]]
    return np.interp(t, t[sample], np.unwrap(angles[best]))


def camera_path(m, t, q, phase, shot):
    hz = (len(t) - 1) / t[-1]

    def smooth(a, seconds):
        return gaussian_filter1d(a, hz * seconds, axis=0, mode="nearest")

    def window(a, b):
        return smoothstep((t - a) / (b - a))

    grip, release = shot["grasp_s"], shot["place_s"]
    zoom = np.maximum(
        window(grip - 4.35, grip - 0.5) * (1 - window(grip + 2.6, grip + 7.0)),
        window(release - 5.0, release - 1.4)
        * (1 - window(release + 0.6, release + 4.5)),
    )
    carry = window(grip - 7, grip - 2) * (1 - window(release + 1, release + 5))
    yaw = Rotation.from_quat(q[:, [4, 5, 6, 3]]).as_euler("ZYX")[:, 0]
    yaw = smooth(np.unwrap(yaw), 0.55)
    sign = 1 if shot["side"] == "left" else -1
    wide = np.c_[
        smooth(q[:, :2], 0.26) + 0.16 * np.c_[np.cos(yaw), np.sin(yaw)],
        np.full(len(t), 0.70),
    ]
    a = shot["address"]
    center = wide + zoom[:, None] * (smooth(q[:, a : a + 3], 0.115) - wide)
    # During a crossing, lift the external camera and keep both travellers in
    # view. No world coordinates from this shot enter the occupancy overlay.
    crossing = np.zeros_like(t)
    yield_frames = t[phase == "YIELD"]
    if len(yield_frames):
        crossing = (
            window(yield_frames[0] - 4.3, yield_frames[0])
            * (1 - window(yield_frames[-1] - 3.8, yield_frames[-1] + 1.6))
            * (1 - zoom)
        )
        xy = np.broadcast_to(m.body("courier").pos[:2], (len(t), 2)).copy()
        xy[:, 0] += q[:, m.joint("sweep").qposadr[0]]
        center[:, :2] += 0.38 * crossing[:, None] * (xy - center[:, :2])
        center[:, 2] -= 0.07 * crossing
    preferred = yaw + sign * np.deg2rad(
        61 + 12 * np.sin(0.3 * t) + 13 * zoom + 38 * crossing
    )
    # Pull back slightly from the planter during the release.
    placing = window(release - 4, release - 1.2) * (
        1 - window(release + 1, release + 4)
    )
    preferred -= sign * np.deg2rad(12) * placing
    reach = (2.12 + 0.14 * np.cos(0.23 * t)) * (1 - zoom) + 0.615 * zoom
    az = smooth(orbit(t, center, preferred, reach, 0.8 + 4 * carry + 52 * zoom), 0.55)
    xy = center[:, :2] + reach[:, None] * np.c_[np.cos(az), np.sin(az)]
    xy[:, 1] = np.clip(xy[:, 1], -3.18, 4.53)
    xy[:, 0] = np.clip(
        xy[:, 0], -2.58 + 0.72 * smoothstep((xy[:, 1] - 0.25) / 1.15), 2.14
    )
    height = (
        (1.09 + 0.23 * np.sin(0.25 * t)) * (1 - zoom)
        + 0.415 * zoom
        + 0.73 * crossing
        + 0.11 * placing
    )
    clipped = np.linalg.norm(xy - center[:, :2], axis=1)
    rise = np.sqrt(height**2 + np.maximum(0, reach**2 - clipped**2))
    eye = smooth(np.c_[xy, np.minimum(2.95, center[:, 2] + rise)], 0.23)
    fov = (45.0 + 2.0 * (1 - carry)) * (1 - zoom) + 30.0 * zoom + 7.0 * crossing
    # Leave room for both overlays without moving the working hand into either.
    lateral = np.cross(center - eye, [0, 0, 1])
    lateral /= np.linalg.norm(lateral, axis=1)[:, None]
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
    """Replay all free bodies, including moving obstacles, from the same trace."""

    def __init__(self, m, source):
        self.m, self.d = m, mj.MjData(m)
        self.t, self.q = np.asarray(source["time"], float), np.asarray(
            source["qpos"], float
        )
        self.hz = float(source["fps"])
        self.phase, self.target, self.side = [
            np.asarray(source[k]).astype(str) for k in ("phase", "target", "side")
        ]
        cycle = np.asarray(source["cycle"], int)
        n = len(self.t)
        if (
            n < 2
            or not np.isfinite(self.hz)
            or self.hz <= 0
            or self.q.shape != (n, m.nq)
            or not np.isfinite(self.q).all()
            or any(x.shape != (n,) for x in (self.phase, self.target, self.side, cycle))
            or np.any(cycle != 0)
            or not np.allclose(self.t, np.arange(n) / self.hz, rtol=0, atol=1e-7)
        ):
            raise ValueError("Expected a single continuous motion trace")
        self.end = float(self.t[-1])
        self.count = round(self.end * FPS) + 1
        self.quats = []
        for i in np.flatnonzero(m.jnt_type == mj.mjtJoint.mjJNT_FREE):
            a = int(m.jnt_qposadr[i]) + 3
            self.quats.append(slice(a, a + 4))
        self.shot = plan(m, self.t, self.phase, self.target, self.side, cycle)[0]
        self.camera = camera_path(m, self.t, self.q, self.phase, self.shot)
        self.still = round((self.shot["grasp_s"] + 1.35) * FPS)
        self.map = LiveMap(source)

    def frame(self, i, draw):
        now = self.end if i == self.count - 1 else i / FPS
        j = max(0, int(np.searchsorted(self.t, now, side="right")) - 1)
        self.badge = title(self.phase[j], self.target[j], self.side[j])
        image = super().frame(i, draw)
        self.map.paste(image, self.d.time, self.d.qpos)
        return image


def chunks(seq, folder, hashes, limit):
    """Restart from any complete, verified prefix on the *same* global clock."""
    files = []
    spans = []
    made = 0
    with raster(seq.m) as draw:
        for first, stop in segments(seq.count):
            path = inside(folder / f"f{first:08}.mp4")
            stamp = inside(path.with_suffix(".json"))
            key = dict(source=hashes, first=first, stop=stop, frames=stop - first)
            old = json.loads(stamp.read_text()) if stamp.is_file() else {}
            if (
                path.is_file()
                and all(old.get(k) == v for k, v in key.items())
                and old.get("sha256") == digest(path)
            ):
                row = old
            else:
                if made == limit:
                    print("Checkpoint", first, "/", seq.count, flush=True)
                    return [], []
                encode(seq, draw, path, first, stop)
                row = dict(**key, sha256=digest(path))
                temp = inside(stamp.with_suffix(".tmp"))
                temp.write_text(json.dumps(row))
                temp.replace(stamp)
                made += 1
                print("Frames", first, "to", stop - 1, "of", seq.count, flush=True)
            files.append(path)
            spans.append({k: v for k, v in row.items() if k != "source"})
    return files, spans


def record(name="demo", max_segments=None):
    from autonomy.scene import model

    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid run name")
    if max_segments is not None and max_segments < 1:
        raise ValueError("Expected a positive segment limit")
    guard()
    stem = "v3_" + name
    trace = f"outputs/traces/{stem}.npz"
    trial = inside(f"outputs/reports/{stem}.json")
    sources = dict(
        source_sha256=trace,
        trial_sha256=trial,
        renderer_sha256="autonomy/film.py",
        hud_sha256="autonomy/hud.py",
        screen_sha256="rendering/whole_table.py",
        player_sha256="rendering/tabletop.py",
        insets_sha256="rendering/insets.py",
        robot_sha256="assets/robots/r1/r1.xml",
        scene_builder_sha256="autonomy/scene.py",
        table_sha256="simulation/tabletop.py",
        layout_sha256="autonomy/tables.py",
    )
    hashes = {k: digest(v) for k, v in sources.items()}
    run = json.loads(trial.read_text())
    if not run["success"]:
        raise ValueError(
            "A successful mission report is required for the delivery demo"
        )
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

    moving = bool(run.get("moving", False))
    m = model(run["seed"], moving=moving)
    with np.load(inside(trace), allow_pickle=False) as source:
        if "seed" in source and int(source["seed"]) != run["seed"]:
            raise ValueError("Trace does not match scene seed")
        seq = Mission(m, source)
    if any(seq.shot[key] != run[key] for key in ("target", "side")):
        raise ValueError("Mission and trajectory disagree")
    folder = inside(f".tmp/{stem}_film")
    folder.mkdir(exist_ok=True)
    print(stem, seq.count, "frames", len(seq.map.times), "map observations", flush=True)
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

    times = np.arange(seq.count) / FPS
    times[-1] = seq.end
    indices = np.searchsorted(seq.map.times, times, side="right") - 1
    valid = indices >= 0
    ages = times[valid] - seq.map.times[indices[valid]]
    route = np.isfinite(seq.map.paths).all(axis=2).sum(axis=1) >= 2
    grid = dict(
        xy=[PADDING, H - PADDING - PANEL[1]],
        size=list(PANEL),
        resolution_m=seq.map.resolution,
        origin=seq.map.origin.tolist(),
        observations=len(seq.map.times),
        snapshots_used=len(np.unique(indices[valid])),
        frames_before_map=int((~valid).sum()),
        frames_with_route=int(route[indices[valid]].sum()),
        future_frames=int((ages < 0).sum()),
        pose="current rendered base",
        north="up",
    )
    if not grid["snapshots_used"] or grid["future_frames"]:
        raise ValueError("Invalid map timing")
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
        moving=moving,
        target=run["target"],
        side=run["side"],
        shot=seq.shot,
        segments=spans,
        camera="tracking",
        insets=layout(),
        synchronized_views=4,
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
