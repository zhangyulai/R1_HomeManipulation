"""Freeze a two-pass randomized sequence before the first physics integration."""

from argparse import ArgumentParser
import re
import numpy as np

from scripts.safety import guard, inside
from scripts.check_media import require, digest, read_json
from tasks.tabletop_cli import write
from v53.ten import ORDER, prep

RANDOM = 540053
LAYOUT = 8510


def paths(label):
    require(re.fullmatch(r"[a-z][a-z0-9]{0,18}", label), "bad name")
    stem = "v54_twenty_" + label
    return inside("outputs/reports/" + stem + ".json"), inside(
        "outputs/traces/" + stem + ".npz"
    )


def protocol():
    rng = np.random.default_rng(RANDOM)
    permutations = [rng.permutation(ORDER).tolist() for _ in range(2)]
    return dict(
        random=RANDOM,
        seed=LAYOUT,
        initial_items=ORDER,
        pose=prep(LAYOUT, 0).tolist(),
        permutations=permutations,
        transfers=[x for group in permutations for name in group for x in (name, name)],
        scope="Two random permutations of five targets, out and back consecutively. One persistent scene and visual map throughout.",
        thresholds=dict(
            lift_m=0.08, grip_sec=5, loaded_m=2.9, standing_s=3, placement_mm=30
        ),
        code=digest("v54/twenty_plan.py"),
    )


def locked():
    path = paths("plan")[0]
    data = read_json(path)
    require(data == protocol(), "pre-registered schedule changed")
    return data


if __name__ == "__main__":
    guard()
    path = paths("plan")[0]
    if not path.exists():
        write(path, protocol())
    print(locked()["permutations"], digest(path))
