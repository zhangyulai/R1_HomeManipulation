"""Film all twenty transfers on the 1:1 simulation clock, including every pause."""

from functools import lru_cache
from unittest.mock import patch
import subprocess
import numpy as np
from PIL import ImageDraw
from field import film
from scripts.safety import inside, guard
from scripts.check_media import read_json, digest, require
from tasks.tabletop_cli import write
from v5.hud import card, face, MINT, TEXT, ICE
from v51 import rooms, world
from .homes import path as report
from v53.ten import ORDER


def inputs():
    paths = [
        "v54/marathon.py",
        "v53/ten_gentle.py",
        "v53/ten.py",
        "v54/twenty.py",
        "v51/rooms.py",
        "v51/world.py",
        "v5/hud.py",
        "field/film.py",
        "autonomy/film.py",
        "rendering/whole_table.py",
        "rendering/tabletop.py",
        "rendering/insets.py",
        "outputs/traces/v54_twenty_main.npz",
        "outputs/reports/v54_twenty_main.json",
    ]
    return {p: digest(p) for p in paths}


@lru_cache(maxsize=140)
def panel(i, completed, reverse, side):
    image = card((348, 128), "ROUND TRIPS", "1x   /   MuJoCo")
    pen = ImageDraw.Draw(image)
    route = "Living room  →  Kitchen" if reverse else "Kitchen  →  Living room"
    pen.text((15, 41), route, font=face(20), fill=TEXT)
    for k in range(20):
        col = MINT if k < completed else ICE if k == i else "#395359"
        pen.rounded_rectangle((15 + 16 * k, 78, 27 + 16 * k, 85), 3, fill=col)
    pen.text((15, 94), f"{completed:02d} / 20 completed", font=face(16), fill=MINT)
    pen.text((332, 94), side.title(), font=face(16), fill=ICE, anchor="ra")
    return image


class Counter:
    def __init__(self, data, row):
        self.t, self.cycle, self.side = (data[k] for k in ("time", "cycle", "side"))
        self.legs = row["legs"]

    def paste(self, image, now, pose):
        j = max(0, np.searchsorted(self.t, now, side="right") - 1)
        i = int(self.cycle[j])
        completed = sum(x["end_s"] <= now + 1e-7 for x in self.legs)
        card = panel(i, completed, self.legs[i]["reverse"], str(self.side[j]))
        image.paste(card, (28, 108), card)


def record():
    guard()
    dst = inside("outputs/videos/v54_twenty.mp4")
    folder = inside(".tmp/v54_twenty_film")
    folder.mkdir(exist_ok=True)
    hashes = inputs()
    row = read_json(report("twenty_main"))
    require(
        row["success"]
        and row["completed"] == 20
        and row["trace_sha256"] == hashes["outputs/traces/v54_twenty_main.npz"],
        "incomplete twenty",
    )
    path = report("twenty_video")
    if path.exists() and dst.exists():
        info = read_json(path)
        if info["inputs"] == hashes and info["sha256"] == digest(dst):
            return info
    model = rooms.model(row["seed"], ORDER)
    with np.load(inside("outputs/traces/" + row["trace"]), allow_pickle=False) as z:
        data = {k: z[k] for k in "time qpos phase cycle target label side fps".split()}
    data["qpos"] = world.presentation(model, data["qpos"], row)
    with patch.object(film, "LiveMap", lambda s: Counter(s, row)):
        seq = film.Mission(model, data)
    require(
        seq.order == row["order"] and abs(seq.end - row["duration_s"]) < 1e-6, "timing"
    )
    print(seq.order, seq.count, seq.end, flush=True)
    parts, spans = film.chunks(seq, folder, hashes, None)
    video = inside(folder / "film.mp4")
    check = film.assemble(folder, parts, video)
    require(check["frames"] == seq.count and hashes == inputs(), "video integrity")
    still = inside("outputs/images/v54_twenty.png")
    subprocess.run(
        film.FFMPEG
        + [
            "-threads",
            "2",
            "-ss",
            str(seq.still / film.FPS),
            "-i",
            str(video),
            "-frames:v",
            "1",
            str(still),
        ],
        check=True,
    )
    info = dict(
        file=dst.name,
        inputs=hashes,
        sha256=digest(video),
        frames=seq.count,
        fps=film.FPS,
        start_s=0.0,
        end_s=seq.end,
        cycles=seq.shots,
        segments=spans,
        probe=check,
        insets=film.layout(),
        still_sha256=digest(still),
        speed=1,
        synchronized_views=4,
        ok=True,
    )
    video.replace(dst)
    write(path, info)
    print("Verified", dst.name, seq.count, flush=True)
    for part in parts:
        inside(part).unlink()
        inside(part.with_suffix(".json")).unlink()
    return info


if __name__ == "__main__":
    record()
