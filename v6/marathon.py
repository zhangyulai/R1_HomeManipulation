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
from .house import path as report
from v54.media import probe
from rendering import whole_table
from autonomy import film as encoder
from argparse import ArgumentParser
from v53.ten import ORDER


def inputs():
    paths = [
        "v6/marathon.py",
        "v53/ten_gentle.py",
        "v53/ten.py",
        "v6/relay.py",
        "v51/rooms.py",
        "v51/world.py",
        "v5/hud.py",
        "field/film.py",
        "autonomy/film.py",
        "rendering/whole_table.py",
        "rendering/tabletop.py",
        "rendering/insets.py",
        "outputs/traces/v6_relay_repeat.npz",
        "outputs/reports/v6_relay_repeat.json",
    ]
    return {p: digest(p) for p in paths}


@lru_cache(maxsize=140)
def panel(i, completed, reverse, side):
    image = card((348, 128), "TRANSFERS", "1x   /   MuJoCo")
    pen = ImageDraw.Draw(image)
    route = "Living room  →  Kitchen" if reverse else "Kitchen  →  Living room"
    pen.text((15, 41), route, font=face(20), fill=TEXT)
    for k in range(20):
        col = MINT if k < completed else ICE if k == i else "#395359"
        pen.rounded_rectangle((15 + 16 * k, 78, 27 + 16 * k, 85), 3, fill=col)
    pen.text((15, 94), f"{completed:02d} / 20 completed", font=face(16), fill=MINT)
    pen.text(
        (332, 94), side.title() or "Searching", font=face(16), fill=ICE, anchor="ra"
    )
    return image


class Counter:
    def __init__(self, data, row):
        self.t, self.cycle, self.side = (data[k] for k in ("time", "cycle", "side"))
        self.legs = row["legs"]
        self.force = data["force"]
        self.table = data["table"]

    def paste(self, image, now, pose):
        j = max(0, np.searchsorted(self.t, now, side="right") - 1)
        i = int(self.cycle[j])
        completed = sum(x["end_s"] <= now + 1e-7 for x in self.legs)
        card = panel(i, completed, self.legs[i]["reverse"], str(self.side[j]))
        image.paste(card, (28, 108), card)

        contact = tuple(bool(v) for v in self.table[j])
        xy = tuple(round(float(v), 1) for v in self.force[j])
        chart = instrument(xy, contact, int(now))
        image.paste(chart, (28, 248), chart)


@lru_cache(maxsize=320)
def instrument(xy, contact, t):
    im = card((348, 126), "GRIPPER CONTACT", f"{t//60:02d}:{t%60:02d}   /   50 Hz")
    pen = ImageDraw.Draw(im)
    for k, f in enumerate(xy):
        y = 47 + 23 * k
        pen.text((15, y), "Pad " + str(k + 1), font=face(14), fill=ICE, anchor="lm")
        pen.rounded_rectangle((78, y - 4, 251, y + 4), 4, fill="#395359")
        length = min(173, max(0, 173 * f / 18))
        if length > 1:
            pen.rounded_rectangle((78, y - 4, 78 + length, y + 4), 3, fill=MINT)
        pen.text((332, y), f"{f:.1f} N", font=face(15), fill=TEXT, anchor="rm")
    pen.text((15, 101), "Table contact", font=face(15), fill=TEXT, anchor="lm")
    state = "Pickup" if contact[0] else "Destination" if contact[1] else "Off table"
    pen.text(
        (332, 101),
        state,
        font=face(15),
        fill=MINT if any(contact) else ICE,
        anchor="rm",
    )
    return im


def record(span=None):
    guard()
    dst = inside("outputs/videos/v6_relay.mp4")
    folder = inside(".tmp/v6_relay_film")
    folder.mkdir(exist_ok=True)
    hashes = inputs()
    row = read_json(report("relay_repeat"))
    require(
        row["success"]
        and row["completed"] == 20
        and row["trace_sha256"] == hashes["outputs/traces/v6_relay_repeat.npz"],
        "incomplete twenty",
    )
    path = report("relay_video")
    if path.exists() and dst.exists():
        info = read_json(path)
        if info["inputs"] == hashes and info["sha256"] == digest(dst):
            return info
    model = rooms.model(row["seed"], ORDER)
    with np.load(inside("outputs/traces/" + row["trace"]), allow_pickle=False) as z:
        data = {
            k: z[k]
            for k in "time qpos phase cycle target label side fps force table".split()
        }
    data["qpos"] = world.presentation(model, data["qpos"], row)
    with patch.object(film, "LiveMap", lambda s: Counter(s, row)):
        seq = film.Mission(model, data)
    require(
        seq.order == row["order"] and abs(seq.end - row["duration_s"]) < 1e-6, "timing"
    )
    print(seq.order, seq.count, seq.end, flush=True)
    if span:
        original = encoder.segments

        def partial(total):
            for i, seg in enumerate(original(total)):
                if span[0] <= i < span[1]:
                    yield seg

        with patch.object(encoder, "segments", partial):
            film.chunks(seq, folder, hashes, None)
        return
    parts, spans = film.chunks(seq, folder, hashes, None)
    video = inside(folder / "film.mp4")
    with patch.object(whole_table, "probe", probe):
        check = film.assemble(folder, parts, video)
    require(check["frames"] == seq.count and hashes == inputs(), "video integrity")
    still = inside("outputs/images/v6_relay.png")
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
    p = ArgumentParser()
    p.add_argument("--span", nargs=2, type=int)
    record(p.parse_args().span)
