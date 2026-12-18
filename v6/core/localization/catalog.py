"""Finish measured landmark records and produce temporally filtered local point clouds."""

import argparse
import numpy as np
from scipy.spatial import cKDTree
from scripts.safety import guard, inside
from scripts.check_media import digest, read_json, require
from tasks.tabletop_cli import write
from .cloud import enhance
from .survey import clean, filtered, report
from .test_cloud import LABELS, _score, _summary


def merge(past, current):
    records = {x["label"]: dict(x, historical=True) for x in past}
    moved = []
    for item in current:
        key = item["label"]
        previous = records.get(key)
        if previous is not None:
            if item["views"] < 2:
                continue
            distance = float(
                np.linalg.norm(np.subtract(item["xyz"][:2], previous["xyz"][:2]))
            )
            if distance >= 0.22:
                moved.append(
                    dict(
                        label=key,
                        previous=previous["xyz"],
                        xyz=item["xyz"],
                        distance_m=distance,
                        t=item["t"],
                    )
                )
        records[key] = dict(item, historical=False)
    return dict(furniture=list(records.values()), moved=moved)


def static_points(xyzrgb, times):
    # Retain observations having a nearby return from another exposure at least
    # 0.5s apart. Suppress isolated rays and transient returns before voxelization.
    tree = cKDTree(xyzrgb[:, :3])
    mask = np.zeros(len(times), bool)
    for start in range(0, len(times), 8192):
        sl = slice(start, start + 8192)
        d, i = tree.query(xyzrgb[sl, :3], k=16, distance_upper_bound=0.057)
        mask[sl] = (
            (d < 0.057)
            & (np.abs(times[i.clip(0, len(times) - 1)] - times[sl, None]) > 0.5)
        ).any(1)
    return filtered(xyzrgb[mask], times[mask])


def publish(source, folder, trial, save=True):
    with np.load(inside(folder / "map.npz"), allow_pickle=False) as z:
        x, t = z["cloud_xyzrgb"], z["cloud_t"]
    current = trial["new_furniture"]
    enhanced = enhance(x, t, current)
    past = []
    if trial["map_loaded"]:
        for item in trial["furniture"]:
            # The live relocalizer already projects centres into this session.
            yaw = item["yaw"] - trial["registration"]["xytheta"][2]
            past.append(dict(item, yaw=float(np.arctan2(np.sin(yaw), np.cos(yaw)))))
    merged = merge(past, enhanced)
    if save:
        path = inside(folder / "stable.npz")
        points, clock = static_points(x, t)
        np.savez_compressed(path, cloud_xyzrgb=points, cloud_t=clock)
        write(
            folder / "furniture.json",
            clean(
                dict(
                    **merged,
                    raw_points=len(t),
                    stable_points=len(clock),
                    source=source,
                    input_sha256=digest(folder / "map.npz"),
                    stable_sha256=digest(path),
                    scope="Offline filtered map. The moving cart is tracked separately during navigation.",
                )
            ),
        )
    return current, enhanced


def run():
    guard()
    from .world import SCENES, REFERENCE
    from .rooms import PLANS

    summaries = {}
    updated = (8512, 8513, 8515, 8517)
    for group, seeds in (("map", SCENES), ("tour", updated), ("corner", updated)):
        rows = []
        for seed in seeds:
            label = f"{group}_{seed}"
            folder = inside(
                "outputs/maps/v51_" + (str(seed) if group == "map" else label)
            )
            r = read_json(report(label))
            require(
                r["success"]
                and digest(folder / "map.npz") == r["map_sha256"]["map.npz"],
                "bad survey",
            )
            before, after = publish(label, folder, r)
            expected = {
                k: np.array(getattr(PLANS[seed % 10], a)[:2]) - REFERENCE[:2]
                for k, a in LABELS.items()
            }
            rows.append(
                dict(
                    seed=seed,
                    baseline=_score(before, expected),
                    enhanced=_score(after, expected),
                    coverage=r["coverage"],
                    catalog_sha256=digest(folder / "furniture.json"),
                )
            )
        summaries[group] = dict(
            baseline=_summary(rows, "baseline"),
            enhanced=_summary(rows, "enhanced"),
            rows=rows,
        )
        print(
            group,
            summaries[group]["baseline"]["true_positive"],
            summaries[group]["enhanced"],
            flush=True,
        )
    for name in ("explore", "revisit", "interior_8513"):
        publish(name, inside("outputs/maps/v51_" + name), read_json(report(name)))
    for label, rs in [
        ("initial", summaries["map"]["rows"]),
        (
            "supplemented",
            [x for x in summaries["map"]["rows"] if x["seed"] not in updated]
            + summaries["corner"]["rows"],
        ),
    ]:
        data = [r["coverage"] for r in rs]
        summaries[label] = dict(
            total=sum(x["total"] for x in data),
            known=sum(x["known"] for x in data),
            recall=sum(x["known"] for x in data) / sum(x["total"] for x in data),
            free_recall=sum(x["marked_free"] for x in data)
            / sum(x["total"] for x in data),
            minimum=min(x["free_recall"] for x in data),
            below_90=sum(x["free_recall"] < 0.9 for x in data),
        )
        print(label, summaries[label], flush=True)
    d = read_json(report("semantics"))
    for name in ("unchanged", "changed"):
        merged = merge(d["layouts"][0]["landmarks"], d["revisits"][name]["landmarks"])
        require(len(merged["moved"]) == int(name == "changed"), "incorrect update")
        summaries[name] = merged
    write(
        report("catalog"),
        clean(
            dict(
                **summaries,
                sha256={
                    p: digest(p)
                    for p in ("v51/cloud.py", "v51/catalog.py", "v51/test_cloud.py")
                },
            )
        ),
    )


if __name__ == "__main__":
    run()
