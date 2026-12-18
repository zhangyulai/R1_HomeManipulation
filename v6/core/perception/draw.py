"""Sample physical starts independently of the V5.2 rows, before any rollout."""

from unittest.mock import patch
import numpy as np
from scripts.safety import guard, inside
from scripts.check_media import read_json, require
from tasks.tabletop_cli import write
from v51 import wide, world
from v5.benchmark import TARGETS

SEED = 53017001


def report(name):
    return inside("outputs/reports/v53_" + name + ".json")


def draw():
    out = report("starts")
    if out.exists():
        data = read_json(out)
        require(data["random"] == SEED, "unexpected test set")
        return data
    rows = []
    masks = {}
    rng = np.random.default_rng(SEED)
    with patch.multiple(wide, RANDOM=SEED, RADIUS=0.58):
        for seed in world.SCENES:
            tasklist = list(rng.permutation(TARGETS))
            g = wide.sample_plan(seed)
            masks[str(seed)] = dict(area=g["eligible_area_m2"], digest=g["mask_sha256"])
            for j, point in enumerate(g["starts"]):
                target = str(tasklist[j % 5])
                rows.append(
                    dict(
                        key=530000 + len(rows),
                        seed=seed,
                        order=[target],
                        pose=point["start"],
                        clearance=point["static_clearance_m"],
                        distance=point["offset_m"],
                        rail_gap=point["rail_gap_m"],
                        kind=("visitor", "chair")[(j + seed) % 2],
                        shift=round(float(rng.uniform(0.214, 0.254)), 5),
                        miss=j == 3,
                        loss=j in (1, 4, 8),
                        hide=3 if j == 0 else 0,
                        move_can=target == "can" and j >= 5,
                    )
                )
    data = dict(cases=rows, masks=masks, random=SEED)
    write(out, data)
    return data


if __name__ == "__main__":
    guard()
    print("sampled", len(draw()["cases"]))
