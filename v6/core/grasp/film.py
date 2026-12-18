"""Continuous V4.1 playback, with the original V4 cameras, timing and HUD."""

import argparse
from functools import lru_cache
import json
import re
import subprocess
from unittest.mock import patch

import numpy as np

from field import film as v4
from scripts.check_media import digest
from scripts.safety import guard, inside


def sources(stem):
    """Include both V4.1 overrides and their frozen V4 dependencies in the cache key."""
    files = dict(
        source_sha256=f"outputs/traces/{stem}.npz",
        trial_sha256=f"outputs/reports/{stem}.json",
        renderer_sha256="v41/film.py",
        objects_sha256="v41/objects.py",
        base_renderer_sha256="field/film.py",
        base_objects_sha256="field/objects.py",
        scene_builder_sha256="field/scene.py",
        rig_sha256="field/rig.py",
        hud_sha256="autonomy/hud.py",
        shared_renderer_sha256="autonomy/film.py",
        screen_sha256="rendering/whole_table.py",
        player_sha256="rendering/tabletop.py",
        insets_sha256="rendering/insets.py",
        robot_sha256="assets/robots/r1/r1.xml",
        table_sha256="simulation/tabletop.py",
        layout_sha256="autonomy/tables.py",
    )
    if inside("v41/mission.py").is_file():
        files["mission_sha256"] = "v41/mission.py"
    return files


def record(name="five", max_segments=None):
    if not re.fullmatch(r"[a-zA-Z0-9_-]+", name):
        raise ValueError("Invalid recording name")
    if max_segments is not None and max_segments < 1:
        raise ValueError("Expected a positive segment limit")
    guard()
    stem = "v41_" + name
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

    from . import objects

    model = objects.model
    if "mission_sha256" in files:
        from . import mission

        model = getattr(mission, "model", model)

    folder = inside(f".tmp/{stem}_film")
    folder.mkdir(exist_ok=True)
    m = model(run["seed"], run["order"])
    # The V4 player validates each appearance against its physical joint
    # family. Keep the extra labels and their badge cache local to this run.
    with patch.multiple(
        v4,
        LABELS={**v4.LABELS, **objects.LABELS},
        family=objects.family,
        badge=lru_cache(maxsize=180)(v4.badge.__wrapped__),
    ):
        with np.load(inside(trace), allow_pickle=False) as source:
            if "seed" in source and int(source["seed"]) != run["seed"]:
                raise ValueError("Scene seed differs from trajectory")
            seq = v4.Mission(m, source)
        if seq.order != run["order"] or abs(seq.end - run["duration_s"]) > 1e-6:
            raise ValueError("Delivery order or duration differs from trajectory")
        grid = seq.map_report()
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
        parts, spans = v4.chunks(seq, folder, hashes, max_segments)
    if not parts:
        return None

    # Only a fully decoded, continuous movie may replace an earlier export.
    film = inside(folder / "film.mp4")
    check = v4.assemble(folder, parts, film)
    if check["frames"] != seq.count or any(
        digest(p) != hashes[k] for k, p in files.items()
    ):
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
        grid=grid,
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
    parser.add_argument("--name", default="five")
    parser.add_argument(
        "--max-segments", type=int, help="Render N new segments. Repeat to resume."
    )
    args = parser.parse_args()
    record(args.name, args.max_segments)


if __name__ == "__main__":
    main()
