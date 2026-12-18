"""Apartment generator, only used by the reset, renderer and offline evaluator."""

from dataclasses import replace, asdict
from unittest.mock import patch
import gc
import numpy as np
from v51 import rooms
from v5.test_rooms import links
from field.evaluation import _TRIM
from scripts.safety import inside, guard
from scripts.check_media import read_json, digest, require
from tasks.tabletop_cli import write
from v51.survey import clean

# Independent modules attached at the four doorways. Keep the structural shell
# and the original visual and collision assemblies together.
MODULES = rooms.PLANS
TITLES = (
    "松木回廊",
    "一字横厅",
    "南窗餐室",
    "书房边厅",
    "半岛长廊",
    "双面屏风",
    "转角餐厅",
    "东西双厅",
    "中央岛台",
    "折角回廊",
)


def design(index, nonce):
    p = MODULES
    rng = np.random.default_rng(18963 + 503 * index + nonce)
    living = p[(index + 3) % 10]
    meal = p[(index * 3 + 4) % 10]
    desk = p[(index * 7 + 2) % 10]
    cook = p[(index * 9 + 5) % 10]
    walls = []
    # Screens extend from the existing room walls. The opening varies in
    # width, height, material and location, while the central aisle stays open.
    material = lambda: str(rng.choice(["walnut", "oak", "sage", "clay", "plaster"]))
    if index not in (0, 6, 9):
        length = float(rng.uniform(1.17, 1.85))
        walls.append(
            (
                2.115,
                -3.5 + length / 2,
                length,
                90,
                round(rng.uniform(1.25, 2.94), 3),
                material(),
            )
        )
    if index not in (1, 4, 7):
        length = float(rng.uniform(0.35, 0.49))
        walls.append(
            (
                -2.84 + length / 2,
                -0.64,
                length,
                0,
                round(rng.uniform(1.25, 2.88), 3),
                material(),
            )
        )
        if index in (2, 6, 9):
            b = float(rng.uniform(0.42, 0.61))
            walls.append((-2.51, -0.56 + b / 2, b, 90, 1.58, material()))
    if living.tv[1] > 2.60:
        length = float(rng.uniform(1.9, 2.91))
        walls.append(
            (
                5 - length / 2,
                2.235,
                length,
                0,
                round(rng.uniform(1.1, 1.57), 3),
                material(),
            )
        )
    return replace(
        living,
        name=TITLES[index],
        kitchen=cook.kitchen,
        dining=meal.dining,
        study=desk.study,
        walls=tuple(walls),
    )


def setup(h):
    return patch.object(rooms, "PLANS", (design(h["index"], h["nonce"]),))


def path(name):
    return inside(f"outputs/reports/v54_{name}.json")


def directory(name):
    return inside("outputs/maps/v54_" + name)


def apartment(index, seed, nonce):
    rng = np.random.default_rng(nonce + 9039 + seed)
    pose = rng.uniform([-0.85, -0.06, -np.pi], [-0.54, 0.31, np.pi]).tolist()
    return clean(
        dict(
            seed=seed,
            index=index,
            nonce=nonce,
            layout=asdict(design(index, nonce)),
            pose=pose,
        )
    )


def dev(i):
    return apartment(i, 10540 + i, 76199)


def inspect(h):
    with setup(h):
        m = rooms.model(h["seed"], ["can"])
        record = links(m, h["seed"])
    return record


def release():
    gc.collect()
    if _TRIM is not None:
        _TRIM(0)


if __name__ == "__main__":
    guard()
    for i in range(10):
        h = dev(i)
        try:
            print(i, h["layout"]["name"], inspect(h), flush=True)
        except Exception as ex:
            print("ERROR", i, repr(ex), flush=True)
        release()
