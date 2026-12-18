"""Export V5.2 sessions on the original physical clock using the four-view V5.1 rig."""

import argparse
from functools import lru_cache
from unittest.mock import patch
from PIL import ImageDraw
from scripts.safety import inside
from v51 import film as base
from v51.hud import Dashboard as Legacy
from v5.hud import card, face, ICE, GOLD, MINT, TEXT

original = base.sources


def sources(stem):
    stem = stem.replace("v51_", "v52_", 1)
    return dict(original(stem), v52_renderer_sha256="v52/film.py")


@lru_cache(maxsize=128)
def counter(done, total, mode, detail, warning):
    accent = GOLD if warning else MINT
    image = card((356, 123), "DELIVERY LOG", f"{done} / {total} placed", accent)
    d = ImageDraw.Draw(image)
    d.text((15, 56), mode, font=face(17), fill=TEXT, anchor="lm")
    d.text((15, 82), detail, font=face(14), fill=ICE, anchor="lm")
    step = 332 / total
    for j in range(total):
        d.rounded_rectangle(
            (15 + step * j, 101, 9 + step * (j + 1), 107),
            3,
            fill=accent if j < done else "#425862",
        )
    return image


class Dashboard(Legacy):
    def __init__(self, source, run, sensors, labels):
        self.ends = [leg["end_s"] for leg in run["legs"]]
        self.fixes = run["registration_attempts"]
        self.cross = run["guarded_crossings"]
        self.inventory = run["inventory_frames"]
        # Each inventory frame is valid only from completion of the observation.
        events = list(run["furniture"])
        for snap in self.inventory:
            for item in snap["current"]:
                events.append(dict(item, t=snap["t"]))
        super().__init__(source, dict(run, furniture=events), sensors, labels)

    def paste(self, frame, now, q):
        super().paste(frame, now, q)
        done = sum(t <= now for t in self.ends)
        observed = [f for f in self.fixes if f["t"] <= now]
        missing = sum(f["missing"] for f in observed)
        crossing = next((e for e in self.cross if e["start"] <= now < e["end"]), None)
        inventory = next((f for f in reversed(self.inventory) if f["t"] <= now), None)
        if now < self.align_s:
            mode = "Reacquiring location" if missing else "Finding initial pose"
            detail = (
                f"Withheld matcher inputs   {missing}"
                if missing
                else "Waiting for a verified RGB-D match"
            )
        elif crossing:
            mode = "Loaded crossing" if crossing["loaded"] else "Unloaded crossing"
            detail = "Monitoring the moving cart"
        elif done == len(self.ends):
            mode, detail = "Delivery complete", "All objects supported on the table"
        else:
            passes = sum(e["end"] <= now for e in self.cross)
            mode = f"Safe crossings    {passes}"
            detail = (
                "Prior map aligned"
                if not inventory
                else f'Furniture in current map    {len(inventory["current"])} / 3'
            )
        tile = counter(done, len(self.ends), mode, detail, not self.aligned)
        frame.paste(tile, (28, 108), tile)

    def report(self, grid, clock):
        info = super().report(grid, clock)
        info["progress"] = dict(
            deliveries=self.ends,
            crossings=self.cross,
            inventory_times=[s["t"] for s in self.inventory],
            omitted_inputs=[s["t"] for s in self.fixes if s["missing"]],
        )
        return info


def record(name, max_segments=None):
    # Redirect only the renderer's versioned outputs. All original inputs stay immutable.
    def local(path):
        return inside(str(path).replace("/v51_" + name, "/v52_" + name))

    with patch.multiple(base, sources=sources, inside=local, Dashboard=Dashboard):
        return base.record(name, max_segments)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--name", default="five")
    p.add_argument("--max-segments", type=int)
    args = p.parse_args()
    record(args.name, args.max_segments)
