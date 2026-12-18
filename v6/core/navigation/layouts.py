"""Admit starts on the static free-space component before running any control."""

import gc
from unittest.mock import patch
from scripts.check_media import read_json, digest, require
from scripts.safety import guard, inside
from tasks.tabletop_cli import write
from v51 import survey, wide, world, holdout
from v5.benchmark import TARGETS


def report(name):
    return inside(f"outputs/reports/v52_{name}.json")


def reference(seed):
    group = holdout.SOURCES.get(seed, "map")
    name = f"{group}_{seed}"
    row = read_json(survey.report(name))
    folder = holdout.atlas(seed).parent
    for f, h in row["map_sha256"].items():
        require(digest(folder / f) == h, "map changed")
    meta = read_json(folder / "furniture.json")
    require(meta["input_sha256"] == row["map_sha256"]["map.npz"], "stale furniture")
    fixes = [q["cart"] for q in row["observations"] if q.get("cart")]
    return folder, dict(
        map_sha256=row["map_sha256"],
        furniture=meta["furniture"],
        track=fixes,
        name=name,
    )


def settings():
    return dict(
        random=8205617,
        radius=0.54,
        rail_exclusion=0.54,
        min_displacement=0.64,
        spacing=0.04,
        xy_mm=50,
        yaw_deg=3,
        targets=list(TARGETS),
        cases_per_room=10,
    )


def plan():
    p = report("starts")
    if p.exists():
        data = read_json(p)
        require(data["settings"] == settings(), "different setup")
        return data
    cases = []
    masks = {}
    params = settings()
    with patch.multiple(wide, RANDOM=params["random"], RADIUS=params["radius"]):
        for seed in world.SCENES:
            g = wide.sample_plan(seed)
            masks[str(seed)] = {
                k: g[k] for k in ("eligible_count", "mask_sha256", "eligible_area_m2")
            }
            for j, point in enumerate(g["starts"]):
                cases.append(
                    dict(
                        key=520000 + 10 * (seed % 10) + j,
                        seed=seed,
                        order=[TARGETS[(seed + j) % 5]],
                        pose=point["start"],
                        clearance=point["static_clearance_m"],
                        rail_gap=point["rail_gap_m"],
                        distance=point["offset_m"],
                    )
                )
            print(seed, g["eligible_area_m2"], flush=True)
            gc.collect()
    data = dict(settings=params, mask=masks, cases=cases)
    write(p, data)
    return data


if __name__ == "__main__":
    guard()
    print("drawn", len(plan()["cases"]))
