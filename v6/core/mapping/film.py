"""Render a complete V5 run with synchronized onboard perception and exploration."""

import argparse
from functools import lru_cache
import json
import re
import subprocess
from unittest.mock import patch

import numpy as np

from field import film as v4
from v41 import film as v41, objects
from .hud import Dashboard
from scripts.check_media import digest
from scripts.safety import guard, inside


def sources(stem):
    """Invalidate partial footage on a change of run, archive or rendering pipeline."""
    files = v41.sources(stem)
    for key in ("hud", "mission"):
        if key + "_sha256" in files:
            files["legacy_" + key + "_sha256"] = files.pop(key + "_sha256")
    files.update(
        sensor_sha256=f"outputs/sensors/{stem}.npz",
        renderer_sha256="v5/film.py",
        hud_sha256="v5/hud.py",
        rooms_sha256="v5/rooms.py",
        world_sha256="v5/world.py",
    )
    return files


def sequence(model, run, trace, sensors):
    from .world import presentation

    with np.load(inside(trace), allow_pickle=False) as source:
        # Do not keep unrelated control or IMU histories in memory during encoding.
        data = {
            k: source[k]
            for k in (
                "seed",
                "time",
                "qpos",
                "fps",
                "phase",
                "target",
                "side",
                "cycle",
                "label",
                "odom",
                "grid",
                "grid_time",
                "paths",
                "origin",
                "resolution",
                "cloud_xyzrgb",
                "cloud_t",
            )
        }
    if int(data["seed"]) != run["seed"]:
        raise ValueError("Scene seed differs from trajectory")
    # Only MuJoCo's four presentation views are in apartment coordinates.
    # Every HUD layer uses the recorded sensor data and the initial local frame.
    data["qpos"] = presentation(model, data["qpos"], run["seed"])
    with patch.object(v4, "LiveMap", lambda s: Dashboard(s, run, sensors, v4.LABELS)):
        seq = v4.Mission(model, data)
    if seq.order != run["order"] or abs(seq.end - run["duration_s"]) > 1e-6:
        raise ValueError("Delivery order or duration differs from trajectory")
    clock = np.arange(seq.count) / v4.FPS
    clock[-1] = seq.end
    overlays = seq.map.report(seq.map_report(), clock)
    return seq, overlays


def record(name="demo", max_segments=None):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid recording name")
    if max_segments is not None and max_segments < 1:
        raise ValueError("Expected a positive segment limit")
    guard()
    stem = "v5_" + name
    files = sources(stem)
    hashes = {key: digest(path) for key, path in files.items()}
    trace = files["source_sha256"]
    run = json.loads(inside(files["trial_sha256"]).read_text())
    if not run["success"]:
        raise ValueError("Incomplete delivery mission")
    video = inside(f"outputs/videos/{stem}.mp4")
    poster = inside(f"outputs/images/{stem}.png")
    report = inside(f"outputs/reports/{stem}_video.json")
    if all(path.is_file() for path in (video, poster, report)):
        old = json.loads(report.read_text())
        if (
            old.get("ok")
            and all(old.get(k) == v for k, v in hashes.items())
            and old.get("sha256") == digest(video)
            and old.get("still_sha256") == digest(poster)
        ):
            print("Already verified", video.name, old["frames"], "frames")
            return old

    from .rooms import model

    if run["sensors"]["sha256"] != hashes["sensor_sha256"]:
        raise ValueError("Sensor archive does not match this run")

    folder = inside(f".tmp/{stem}_film")
    folder.mkdir(exist_ok=True)
    m = model(run["seed"], run["order"])
    # The V4 player validates each appearance against its physical joint
    # family. Keep the extra labels and their badge cache local to this run.
    with np.load(inside(files["sensor_sha256"]), allow_pickle=False) as sensors, patch.multiple(
        v4,
        LABELS={**v4.LABELS, **objects.LABELS},
        family=objects.family,
        badge=lru_cache(maxsize=180)(v4.badge.__wrapped__),
    ):
        seq, overlays = sequence(m, run, trace, sensors)
        print(
            stem,
            len(seq.shots),
            "cycles",
            seq.count,
            "frames",
            overlays["grid"]["observations"],
            "maps",
            overlays["cloud"]["points"],
            "points",
            len(overlays["detections"]["intervals"]),
            "snapshots",
            flush=True,
        )
        parts, spans = v4.chunks(seq, folder, hashes, max_segments)
    if not parts:
        return None

    # Only a fully decoded, continuous movie may replace an earlier export.
    film = inside(folder / "film.mp4")
    check = v4.assemble(folder, parts, film)
    if check["frames"] != seq.count or any(digest(p) != hashes[k] for k, p in files.items()):
        raise ValueError("Frame count mismatch or input changed during rendering")
    image = inside(folder / "still.png")
    subprocess.run(
        v4.FFMPEG
        + [
            "-threads",
            "2",
            "-ss",
            f"{seq.still/v4.FPS:.9f}",
            "-i",
            str(film),
            "-frames:v",
            "1",
            str(image),
        ],
        check=True,
    )
    info = dict(
        file=video.name,
        sha256=digest(film),
        trace=trace,
        **hashes,
        frames=seq.count,
        fps=v4.FPS,
        start_s=0.0,
        end_s=seq.end,
        seed=run["seed"],
        order=seq.order,
        cycles=seq.shots,
        segments=spans,
        camera="tracking",
        insets=v4.layout(),
        synchronized_views=4,
        inset_source="MuJoCo RGB replay at the displayed pose, before exposure impairment",
        **overlays,
        probe=check,
        still=poster.name,
        still_frame=seq.still,
        still_sha256=digest(image),
        ok=True,
    )
    temp = inside(folder / "report.json")
    temp.write_text(json.dumps(info, indent=2, allow_nan=False) + "\n")
    film.replace(video)
    image.replace(poster)
    temp.replace(report)
    print("Verified", video.name, seq.count, "frames", flush=True)
    for part in parts:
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
        "--max-segments", type=int, help="Render N new segments. Repeat to resume."
    )
    args = parser.parse_args()
    record(args.name, args.max_segments)


if __name__ == "__main__":
    main()
