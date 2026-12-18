"""Recover the wrist point estimates directly from stored noisy images.

The only nonpixel inputs are the calibrated camera intrinsics, estimated
onboard camera poses, the previously measured worktop and selected object,
and the controller's incoming reference. No simulator state is loaded.
"""

from argparse import ArgumentParser
import numpy as np
from field.archive import FIELDS, META, array_hash
from scripts.safety import inside, guard
from scripts.check_media import require, read_json, digest
from v5.memory import Eyes
from vision.detector import Frame, NotFound
from .wrist import GATE_M


class Archived(Eyes):
    def __init__(self):
        self.events = []

    def observe(self, d, cam, stage):
        self.events.append({})
        return self.frame


def check(row, npz_path):
    dest = inside(npz_path)
    events = row["observations"]
    info = row["sensors"]
    require(
        info["sha256"] == digest(dest) and len(events) == info["frames"],
        "wrong exposures",
    )
    eyes = Archived()
    plans = {
        (i, u["t"]): u["before"]
        for i, leg in enumerate(row["legs"])
        for u in leg.get("updates", [])
    }
    # Additional before_close corrections are also recorded during noisy retries.
    for attempt in row.get("servo", {}).get("attempts", []):
        for sample in attempt["samples"]:
            plans[(attempt["cycle"], sample["t"])] = sample["before"]
    n = 0
    missing = 0
    largest = 0.0
    with np.load(dest, allow_pickle=False) as archive:
        for key in META:
            require(
                np.array_equal(archive[key], [e[key] for e in events]),
                "exposure metadata " + key,
            )
        hashes = archive["hashes"]
        for i, e in enumerate(events):
            cycle = e["cycle"]
            leg = row["legs"][cycle]
            stage = e["stage"]
            if stage == "retry_search":
                chosen = [q for q in e.get("objects", []) if q["label"] == leg["label"]]
                if chosen:
                    eyes.hit = chosen[0]
                    near = [
                        d
                        for d in e.get("desks", [])
                        if d["kind"] == "source"
                        and np.linalg.norm(
                            np.subtract(d["desk"][:2], leg["source"]["desk"][:2])
                        )
                        < 0.52
                    ]
                    if near:
                        eyes.frames["A"] = max(near, key=lambda d: d["quality"])
                continue
            if stage not in ("approach", "before_close") or not e["camera"].endswith(
                "_wrist"
            ):
                continue
            if getattr(eyes, "cycle", -1) != cycle:
                eyes.cycle = cycle
                eyes.name = leg.get("target", leg["label"])
                eyes.label = leg["label"]
                eyes.hit = leg["survey"]
                eyes.frames = {"A": leg["source"]}
                prior = eyes.hit["xyz"]
            incoming = np.array(plans.get((cycle, e["t"]), prior))
            data = [archive[f"{key}_{i:04d}"] for key in FIELDS]
            require(
                [array_hash(q) for q in data] == list(hashes[i]), "changed wrist pixels"
            )
            eyes.frame = Frame(
                *data, np.asarray(e["origin"]), np.asarray(e["rotation"])
            )
            try:
                point = eyes.wrist(None, leg["side"], incoming, stage)
            except NotFound:
                require("xyz" not in e, "missing recorded fit")
                missing += 1
                continue
            error = float(np.linalg.norm(np.subtract(point, e["xyz"])))
            require(error < 1e-9, "RGB-D replay disagreement")
            largest = max(largest, error)
            n += 1
            if np.linalg.norm(point - incoming) <= GATE_M:
                updates = [u for u in leg["updates"] if u["t"] == e["t"]]
                if updates:
                    prior = updates[0]["command"]
    require(n > 0, "no usable wrist images")
    return dict(
        sha256=info["sha256"], fit_frames=n, no_fit_frames=missing, max_error_m=largest
    )


def main():
    guard()
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("report")
    args = parser.parse_args()
    row = read_json(inside(args.report))
    print(check(row, "outputs/sensors/" + row["sensors"]["file"]))


if __name__ == "__main__":
    main()
